from __future__ import annotations

import pickle
import re
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from votekit.ballot_generator import BlocSlateConfig
from votekit.elections.election_types.ranking.stv.numpy_stv_base import NumpySTVBase
from votekit.experiment.generators import Generator, generate
from votekit.experiment.parameters import (
    ConfigParameters,
    ElectionParameters,
    apply_settings,
    config_from_settings,
    config_settings,
)
from votekit.experiment.saving import (
    SaveSettings,
    append_results,
    table_cell,
    write_profile,
    zip_profiles,
)
from votekit.experiment.sweep_utils import (
    PROFILE_KEY,
    ElectionMethod,
    check_generators,
    create_run_dir,
    election_rows,
    generate_profile,
    iteration_config,
    make_profile_id,
    next_seed,
    run_elections,
)
from votekit.models import Election

_PROFILE_ID_PATTERN = re.compile(r"config_(\d+)_iter_(\d+)_gen_(\d+)_")


def sweep(
    base_config: BlocSlateConfig,
    config_params: ConfigParameters | None = None,
    resample_alphas: bool = False,
    generators: Sequence[Generator] = [],
    election_methods: Sequence[ElectionMethod] = [],
    election_params: ElectionParameters | None = None,
    n_iterations: int = 1,
    save_settings: SaveSettings | None = None,
    *,
    rng_seed: int | None = None,
) -> pd.DataFrame:
    """
    Run every combination of config settings, generators, and election methods.

    Each combination of ``config_params`` will be applied on the ``base_config`` to create a new
    ``BlocSlateConfig``. That configuration will be feed to each generator to create a profile, and
    every election method, with parameters from ``election_params`` runs on that profile.
    This process will have for ``n_iterations``. For each iteration, the config's preference
    interval(s) will be resampled from its alpha settings if ``resample_alphas`` is True.
    Thus, for each possible combination of config settings, profile generators, and election methods
    constructed with its election parameter values, a set of winners are elected.

    The constructed profiles will be saved to the path specified in ``save_settings`` along with
    the sweep settings to be able to reproduce generated profiles and election results.

    Profile generators must be in ``BLOC_SLATE_GENERATORS`` or ``STD_GENERATORS`` (see
    ``votekit.experiment.generators``); custom generators aren't supported. The
    ``BLOC_SLATE_GENERATORS`` are feed the ``BlocSlateConfig`` objects built for each combination
    of the base config and its parameter values to sweep over. The ``STD_GENERATORS`` do not accept
    a ``BlocSlateConfig``. Instead, the config object parameters are adapted to create the
    arguments the standard generators need. For instance, ``ic_profile_generator``, the
    ``candidates`` are the concatenated list of each slate's candidates from the config's
    ``slate_to_candidates``. Set a generator's other arguments with ``functools.partial``.

    Args:
        base_config (BlocSlateConfig): The base config settings that every combination of
            ``config_params`` is applied to.
        config_params (ConfigParameters | None): Config settings to sweep: a list of values for
            each ``BlocSlateConfig`` setting to vary. See ``ConfigParameters``. Defaults to None,
            which runs only the base config settings.
        resample_alphas (bool): Redraw intervals from Dirichlet alphas every iteration, so
            iterations differ in candidate support. If False, the intervals are drawn once. Defaults
            to False.
        generators (Sequence[Generator]): Supported VoteKit profile generators.
        election_methods (Sequence[ElectionMethod]): Election classes to run on every profile.
        election_params (ElectionParameters | None): Election settings to sweep. Every method
            runs with every combination; a method that doesn't take a parameter ignores it or
            fails that run. See ``ElectionParameters``. Defaults to None, which runs each method
            with its defaults.
        n_iterations (int): Iterations per config. Defaults to 1.
        save_settings (SaveSettings | None): Where to save the run folder. Defaults to None,
            which keeps results in memory only.
        rng_seed (int | None): The root seed, or None. The root seed is recorded in
            ``settings.json``.

    Returns:
        pd.DataFrame: One row per election run:
        ``profile_id``, ``config_id``, one column per swept config key, ``iteration``,
        ``generator``, ``election_method``, one column per election parameter, ``error`` (empty
        if the election ran), and ``winners`` (a JSON list of elected tiers). Mapping values,
        such as a cohesion mapping, are JSON strings. This will be saved to ``results.csv`` at
        the path specified by your save settings.

    Raises:
        TypeError: On arguments of the wrong type, generator arguments that don't fit, or
            inputs that can't be pickled when saving.
        ValueError: If a generator isn't supported or a setting is invalid.
        FileExistsError: If the run folder exists and ``overwrite`` is off.
    """
    config_params = ConfigParameters() if config_params is None else config_params
    election_params = ElectionParameters() if election_params is None else election_params

    # Validate argument types.
    if not isinstance(config_params, ConfigParameters):
        raise TypeError(
            f"config_params must be a ConfigParameters, got {type(config_params).__name__}."
        )
    if not isinstance(election_params, ElectionParameters):
        raise TypeError(
            f"election_params must be an ElectionParameters, got {type(election_params).__name__}."
        )

    if isinstance(n_iterations, bool) or not isinstance(n_iterations, int) or n_iterations < 1:
        raise ValueError(f"n_iterations ({n_iterations!r}) must be a positive integer.")

    if not isinstance(resample_alphas, bool):
        raise TypeError(f"resample_alphas must be a bool, got {type(resample_alphas)}.")

    if rng_seed is not None and (
        isinstance(rng_seed, bool) or not isinstance(rng_seed, (int, np.integer))
    ):
        raise TypeError(f"rng_seed must be an int or None, got {type(rng_seed)}.")

    for election in election_methods:
        if not (isinstance(election, type) and issubclass(election, (Election, NumpySTVBase))):
            raise TypeError(
                f"election_methods must be election classes such as STV, got {election!r}."
            )

    sweep_configs = config_params.make_configs(base_config)
    if resample_alphas and all(config.read_dirichlet_alphas() is None for config in sweep_configs):
        raise ValueError(
            "resample_alphas=True, but no config draws its intervals from Dirichlet alphas. Set "
            "alphas on the base config or sweep 'dirichlet_alphas'."
        )

    generator_names = check_generators(generators, sweep_configs[0], election_methods)

    election_runs = [
        (method, settings) for method in election_methods for settings in election_params.settings
    ]

    root_seed = cast(int, np.random.SeedSequence(rng_seed).entropy)

    run_dir = None
    if save_settings is not None:
        inputs = {
            "base_config": config_settings(base_config),
            "config_params": config_params,
            "generators": list(generators),
            "election_methods": list(election_methods),
            "election_params": election_params,
            "n_iterations": n_iterations,
            "resample_alphas": resample_alphas,
            "root_seed": root_seed,
        }

        create_run_dir(save_settings, inputs, generator_names)
        run_dir = save_settings.run_dir

    result_columns = [
        "profile_id",
        "config_id",
        *config_params.keys,
        "iteration",
        "generator",
        "election_method",
        *election_params.keys,
        "error",
        "winners",
    ]

    results = []
    for config_id, (settings, config) in enumerate(
        zip(config_params.settings, sweep_configs, strict=True)
    ):
        config_columns = {key: table_cell(settings.get(key)) for key in config_params.keys}
        for iteration in range(n_iterations):
            iter_config = iteration_config(config, root_seed, iteration, resample_alphas)
            rows = []
            for generator_idx, generator in enumerate(generators):
                profile_id = make_profile_id(
                    config_id,
                    len(sweep_configs),
                    iteration,
                    n_iterations,
                    generator_names[generator_idx],
                )

                profile_key = (PROFILE_KEY, iteration, generator_idx)
                profile_rng = np.random.default_rng(
                    np.random.SeedSequence(root_seed, spawn_key=profile_key)
                )

                try:
                    profile, positions = generate_profile(generator, iter_config, profile_rng)
                except Exception as err:  # one failed generator must not stop the sweep
                    failed = (f"Generator failed. {type(err).__name__}: {err}", "")
                    outcomes = [failed] * len(election_runs)
                else:
                    outcomes = run_elections(profile, election_runs, profile_rng)
                    if run_dir is not None and save_settings is not None:
                        write_profile(
                            run_dir / "profiles" / profile_id,
                            profile,
                            positions,
                            iter_config.preference_df,
                            save_settings.profile_format,
                        )

                profile_columns = {
                    "profile_id": profile_id,
                    "config_id": config_id,
                    **config_columns,
                    "iteration": iteration,
                    "generator": generator_names[generator_idx],
                }
                rows.extend(election_rows(profile_columns, election_runs, outcomes))

            # Saved after every (config, iteration), so a crash keeps what's done.
            iteration_df = pd.DataFrame(rows, columns=result_columns)
            results.append(iteration_df)
            if run_dir is not None:
                append_results(run_dir, iteration_df)

    if run_dir is not None and save_settings is not None and save_settings.zip_profiles:
        zip_profiles(run_dir)

    return pd.concat(results, ignore_index=True)


def reproduce_profile(path: str | PathLike, profile_id: str) -> Any:
    """
    Regenerate one profile of a saved run.

    Loads the sweep's inputs from ``sweep.pkl`` and reruns only this profile's generator, from
    the same seed key, so nothing else in the sweep is regenerated. Useful for checking a saved
    run reproduces, or for getting a profile back when its folder isn't available. If the
    generator failed in the sweep, it raises the same error here.

    Args:
        path (str | PathLike): The run folder, ``SaveSettings.path / experiment_name``.
        profile_id (str): Such as ``config_0003_iter_0042_gen_01_slate_bt``.

    Returns:
        Any: What the generator returns: the profile, or for spatial generators that return
        positions, ``(profile, candidate_positions, voter_positions)``.

    Raises:
        ValueError: If the profile ID is malformed or out of range for the run.
    """
    match = _PROFILE_ID_PATTERN.match(profile_id)
    if match is None:
        raise ValueError(
            f"profile_id ({profile_id!r}) must look like 'config_0003_iter_0042_gen_01_slate_bt'."
        )

    config_id, iteration, generator_idx = (int(group) for group in match.groups())

    saved = pickle.loads((Path(path) / "sweep.pkl").read_bytes())
    config_params: ConfigParameters = saved["config_params"]
    if (
        config_id >= len(config_params.settings)
        or iteration >= saved["n_iterations"]
        or generator_idx >= len(saved["generators"])
    ):
        raise ValueError(f"{profile_id} is not a profile of the run at {path}.")

    config = apply_settings(
        config_from_settings(saved["base_config"]), config_params.settings[config_id]
    )
    config = iteration_config(config, saved["root_seed"], iteration, saved["resample_alphas"])

    profile_key = (PROFILE_KEY, iteration, generator_idx)
    profile_rng = np.random.default_rng(
        np.random.SeedSequence(saved["root_seed"], spawn_key=profile_key)
    )

    return generate(saved["generators"][generator_idx], config, rng_seed=next_seed(profile_rng))
