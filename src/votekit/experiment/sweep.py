from __future__ import annotations

import pickle
import re
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from votekit.ballot_generator import BlocSlateConfig
from votekit.elections.election_types.ranking.stv.numpy_stv_base import NumpySTVBase
from votekit.experiment.generators import Generator, run_profile_generator
from votekit.experiment.parameter_grids import (
    ConfigParameterGrid,
    ElectionParameterGrid,
    apply_settings,
)
from votekit.experiment.saving import SaveSettings, append_results_to_csv, zip_profiles
from votekit.experiment.sweep_job import make_sweep_jobs, run_sweep_job
from votekit.experiment.sweep_utils import (
    ElectionMethod,
    _validate_generators,
    create_pref_interval_seed,
    create_profile_seed,
    create_sweep_dir,
    make_generator_names,
    pair_election_methods_with_params,
    pickle_sweep_inputs,
    write_settings_json,
)
from votekit.models import Election

_PROFILE_ID_PATTERN = re.compile(r"config_(\d+)_iter_(\d+)_gen_(\d+)_")


def sweep(
    base_config: BlocSlateConfig,
    config_params: ConfigParameterGrid | None = None,
    resample_alphas: bool = False,
    generators: Sequence[Generator] = [],
    election_methods: Sequence[ElectionMethod] = [],
    election_params: ElectionParameterGrid | None = None,
    n_iterations: int = 1,
    save_settings: SaveSettings | None = None,
    *,
    rng_seed: int | None = None,
    progress_bar: bool = True,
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

    Each (config, iteration) is a job (``sweep_job.SweepJob``) with all of its seeds made up
    front, so jobs don't depend on each other. A job that fails doesn't stop the sweep: an
    invalid config, a failed generator, or a failed election is recorded in the ``error`` column
    of the rows it affects. Bloc-slate generators check their config with
    ``BlocSlateConfig.is_valid``, so an invalid config fails when its profiles are generated.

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

    Election methods are classes, such as ``STV``, or ``functools.partial`` of them, such as
    ``partial(STV, transfer=random_transfer)``. A partial's arguments are kept as given, and each
    method gets only the ``election_params`` its constructor names, other than the ones its
    partial sets. See ``ElectionParameterGrid``.

    Args:
        base_config (BlocSlateConfig): The base config settings that every combination of
            ``config_params`` is applied to.
        config_params (ConfigParameterGrid | None): Config settings to sweep: a list of values
            for each ``BlocSlateConfig`` setting to vary. See ``ConfigParameterGrid``. Defaults to
            None, which runs only the base config settings.
        resample_alphas (bool): Redraw intervals from Dirichlet alphas every iteration, so
            iterations differ in candidate support. If False, the intervals are drawn once. Defaults
            to False.
        generators (Sequence[Generator]): Supported VoteKit profile generators.
        election_methods (Sequence[ElectionMethod]): Election classes, or partials of them, to run
            on every profile.
        election_params (ElectionParameterGrid | None): Election settings to sweep. Every method
            runs with every combination of the settings it takes. See ``ElectionParameterGrid``.
            Defaults to None, which runs each method with its defaults.
        n_iterations (int): Iterations per config. Defaults to 1.
        save_settings (SaveSettings | None): Where to save the run folder. Defaults to None,
            which keeps results in memory only.
        rng_seed (int | None): The root seed, or None. The root seed is recorded in
            ``settings.json``.
        progress_bar (bool): Show a progress bar of finished jobs. Defaults to True.

    Returns:
        pd.DataFrame: One row per election run: ``profile_id``, ``config_id``, one column per
        swept config setting (the value as given in ``config_params``), ``iteration``,
        ``generator``, ``election_id``, ``election_method``, one column per election setting,
        ``error`` (empty if the election ran), and ``winners`` (a tuple of the elected candidates,
        or None if the election didn't run). ``election_id`` indexes the election setups that
        ``settings.json`` lists. Saved to ``results.csv`` when ``save_settings`` is given, where
        values that aren't numbers or strings, such as a cohesion mapping or the winners, are
        written as their ``repr``.

    Raises:
        TypeError: On arguments of the wrong type, or inputs that can't be pickled when saving.
        ValueError: If a generator isn't supported, no election method takes one of the election
            settings, or ``resample_alphas`` is True without Dirichlet alphas.
        FileExistsError: If the run folder exists and ``overwrite`` is off.
    """
    if not isinstance(base_config, BlocSlateConfig):
        raise TypeError(f"base_config must be a BlocSlateConfig, got {type(base_config).__name__}.")

    config_params = ConfigParameterGrid() if config_params is None else config_params
    election_params = ElectionParameterGrid() if election_params is None else election_params
    if not isinstance(config_params, ConfigParameterGrid):
        raise TypeError(
            f"config_params must be a ConfigParameterGrid, got {type(config_params).__name__}."
        )
    if not isinstance(election_params, ElectionParameterGrid):
        raise TypeError(
            "election_params must be an ElectionParameterGrid, got "
            f"{type(election_params).__name__}."
        )

    if isinstance(n_iterations, bool) or not isinstance(n_iterations, int) or n_iterations < 1:
        raise ValueError(f"n_iterations ({n_iterations!r}) must be a positive integer.")

    if not isinstance(resample_alphas, bool):
        raise TypeError(f"resample_alphas must be a bool, got {type(resample_alphas)}.")

    if rng_seed is not None and (
        isinstance(rng_seed, bool) or not isinstance(rng_seed, (int, np.integer))
    ):
        raise TypeError(f"rng_seed must be an int or None, got {type(rng_seed)}.")

    _validate_election_methods(election_methods)

    if (
        resample_alphas
        and base_config.read_dirichlet_alphas() is None
        and config_params.dirichlet_alphas is None
    ):
        raise ValueError(
            "resample_alphas=True, but no config draws its intervals from Dirichlet alphas. Set "
            "alphas on the base config or sweep 'dirichlet_alphas'."
        )

    _validate_generators(generators)

    election_setups = pair_election_methods_with_params(election_methods, election_params)
    root_seed = cast(int, np.random.SeedSequence(rng_seed).entropy)

    run_dir = None
    if save_settings is not None:
        inputs = {
            "base_config": base_config.to_dict(),
            "config_params": config_params,
            "generators": list(generators),
            "election_methods": list(election_methods),
            "election_params": election_params,
            "n_iterations": n_iterations,
            "resample_alphas": resample_alphas,
            "root_seed": root_seed,
        }

        pickled_inputs = pickle_sweep_inputs(inputs)
        create_sweep_dir(save_settings)
        run_dir = save_settings.run_dir
        (run_dir / "sweep.pkl").write_bytes(pickled_inputs)
        write_settings_json(
            save_settings, inputs, make_generator_names(generators), election_setups
        )

    sweep_jobs = make_sweep_jobs(
        base_config,
        config_params,
        generators,
        election_setups,
        n_iterations,
        root_seed,
        resample_alphas,
        run_dir=run_dir,
        profile_format=save_settings.profile_format if save_settings is not None else "csv",
    )
    result_columns = [
        "profile_id",
        "config_id",
        *config_params.keys,
        "iteration",
        "generator",
        "election_id",
        "election_method",
        *election_params.keys,
        "error",
        "winners",
    ]

    results = []
    for job in tqdm(sweep_jobs, desc="sweep", unit="job", disable=not progress_bar):
        job_df = pd.DataFrame(run_sweep_job(job), columns=result_columns)
        results.append(job_df)
        if run_dir is not None:
            append_results_to_csv(run_dir, job_df)

    if run_dir is not None and save_settings is not None and save_settings.zip_profiles:
        zip_profiles(run_dir)

    return pd.concat(results, ignore_index=True)


def _validate_election_methods(election_methods: Sequence[ElectionMethod]):
    """
    Validate the election method is an instance of the parent election classes.

    Partials of the election methods are allowed and need to be unwrapped to validate.

    Args:
        election_methods (Sequence[ElectionMethod]): List of election methods.

    Raises:
        TypeError:

    """
    for election in election_methods:
        base_obj = getattr(election, "func", election)
        if not isinstance(base_obj, type) or not issubclass(base_obj, (Election, NumpySTVBase)):
            raise TypeError(
                "election_methods must be instances of election methods such as STV, or partials of"
                f" of them, got {election!r}."
            )


def reproduce_profile(path: str | PathLike, profile_id: str) -> Any:
    """
    Regenerate one profile of a saved run.

    Loads the sweep's inputs from ``sweep.pkl`` and reruns only this profile's generator, from
    the same seeds, so nothing else in the sweep is regenerated. Useful for checking a saved
    run reproduces, or for getting a profile back when its folder isn't available. If the
    config or generator failed in the sweep, it raises the same error here.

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
    config_params: ConfigParameterGrid = saved["config_params"]
    if (
        config_id >= len(config_params)
        or iteration >= saved["n_iterations"]
        or generator_idx >= len(saved["generators"])
    ):
        raise ValueError(f"{profile_id} is not a profile of the run at {path}.")

    root_seed = saved["root_seed"]
    config = apply_settings(
        BlocSlateConfig.from_dict(saved["base_config"]),
        list(config_params)[config_id],
        rng_seed=create_pref_interval_seed(root_seed, iteration, saved["resample_alphas"]),
    )
    return run_profile_generator(
        saved["generators"][generator_idx],
        config,
        rng_seed=create_profile_seed(root_seed, iteration, generator_idx),
    )
