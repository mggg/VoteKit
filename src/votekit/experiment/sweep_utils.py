from __future__ import annotations

import datetime
import importlib.metadata
import inspect
import json
import pickle
import shutil
from collections.abc import Mapping, Sequence
from typing import Any, TypeAlias, cast

import numpy as np
import pandas as pd

from votekit.ballot_generator import BlocSlateConfig
from votekit.elections.election_types.ranking.stv.numpy_stv_base import NumpySTVBase
from votekit.experiment.generators import (
    BLOC_SLATE_GENERATORS,
    STD_GENERATORS,
    Generator,
    base_function,
    check_arguments,
    generate,
    profile_type,
)
from votekit.experiment.saving import SaveSettings, table_cell, write_json
from votekit.models import Election
from votekit.pref_profile import PreferenceProfile, RankProfile, ScoreProfile

# FastSTV and the other NumPy STV classes don't inherit from Election.
ElectionMethod: TypeAlias = type[Election] | type[NumpySTVBase]

# One election to run on every profile: a method and the settings it's constructed with.
ElectionRun: TypeAlias = tuple[ElectionMethod, dict[str, Any]]

# First entry of every seed key, so interval keys and profile keys never collide.
INTERVALS_KEY = 0
PROFILE_KEY = 1


def short_name(generator: Generator) -> str:
    """The function name without its ``_profile_generator`` suffix, such as ``slate_pl``."""
    name = getattr(base_function(generator), "__name__", "generator")
    for suffix in ("_profile_and_positions_generator", "_profile_generator"):
        name = name.replace(suffix, "")
    return name


def accepted_profile_types(method: ElectionMethod) -> tuple[type[PreferenceProfile], ...]:
    """
    The profile types an election method takes, read from its ``profile`` annotation.

    A method whose annotation names neither ``RankProfile`` nor ``ScoreProfile`` is assumed to
    take any profile.
    """
    annotation = inspect.signature(method.__init__).parameters["profile"].annotation
    annotation_text = annotation if isinstance(annotation, str) else repr(annotation)
    profile_types = tuple(
        profile_type
        for profile_type in (RankProfile, ScoreProfile)
        if profile_type.__name__ in annotation_text
    )
    return profile_types or (PreferenceProfile,)


def profile_type_mismatch(method: ElectionMethod, profile_type: type[PreferenceProfile]) -> str:
    """Explain why a method can't take profiles of this type, or return ``""`` if it can."""
    accepted = accepted_profile_types(method)
    if issubclass(profile_type, accepted):
        return ""
    accepted_names = " or ".join(t.__name__ for t in accepted)
    return (
        f"{method.__name__} takes {accepted_names}; this generator makes {profile_type.__name__}."
    )


def check_generators(
    generators: Sequence[Generator],
    config: BlocSlateConfig,
    election_methods: Sequence[ElectionMethod],
) -> list[str]:
    """
    Check every generator can run from a config, and return their names, such as
    ``gen_01_slate_bt``.

    Raises:
        TypeError: If a generator's arguments don't fit its signature.
        ValueError: If there are no generators, a generator isn't supported, or none of the
            election methods take its profiles.
    """
    if len(generators) == 0:
        raise ValueError("sweep needs at least one generator.")

    width = max(2, len(str(len(generators) - 1)))
    names = [f"gen_{i:0{width}d}_{short_name(g)}" for i, g in enumerate(generators)]
    supported = [*BLOC_SLATE_GENERATORS, *STD_GENERATORS]
    for name, generator in zip(names, generators, strict=True):
        if base_function(generator) not in supported:
            raise ValueError(
                f"{name} is not a supported generator. Supported generators are "
                f"{[getattr(f, '__name__', f) for f in supported]}."
            )
        try:
            check_arguments(generator, config)
        except TypeError as err:
            raise TypeError(f"{name} can't be called from a config: {err}") from err
        made = profile_type(generator)
        if election_methods and all(profile_type_mismatch(m, made) for m in election_methods):
            raise ValueError(
                f"{name} makes {made.__name__}s, which none of the election methods "
                f"({[m.__name__ for m in election_methods]}) take."
            )
    return names


def iteration_config(
    config: BlocSlateConfig, root_seed: int, iteration: int, resample_alphas: bool
) -> BlocSlateConfig:
    """
    The config every profile generator in this iteration reads.

    A config with fixed preferences is used as it is regardless of whether resample alphas is True.
    A config with Dirichlet alphas gets a copy with intervals drawn from the config's alphas.

    ``resample_alphas`` dictates whether the preference intervals sampled are per iteration or
    per config. If True, the preference intervals are resampled each iteration. If False,
    the preference intervals are resampled for each new alpha setting but uses the same key to
    create the RNG.
    """
    if config.read_dirichlet_alphas() is None:
        return config

    resampled_config = config.copy()
    alpha_key = (INTERVALS_KEY, iteration) if resample_alphas else (INTERVALS_KEY,)
    resampled_config.resample_preference_intervals_from_dirichlet_alphas(
        numpy_rng=np.random.default_rng(np.random.SeedSequence(root_seed, spawn_key=alpha_key))
    )
    return resampled_config


def next_seed(rng: np.random.Generator) -> int:
    """The next seed from a random generator."""
    return int(rng.integers(2**63))


def make_profile_id(
    config_id: int, n_configs: int, iteration: int, n_iterations: int, generator_name: str
) -> str:
    """Such as ``config_0003_iter_0042_gen_01_slate_bt``."""
    config_width = max(4, len(str(n_configs - 1)))
    iter_width = max(4, len(str(n_iterations - 1)))
    return f"config_{config_id:0{config_width}d}_iter_{iteration:0{iter_width}d}_{generator_name}"


def generate_profile(
    generator: Generator, config: BlocSlateConfig, rng: np.random.Generator
) -> tuple[RankProfile | ScoreProfile, tuple[object, ...]]:
    """
    Make one profile, seeded by the first draw of the profile's random generator.

    Returns:
        tuple[RankProfile | ScoreProfile, tuple[object, ...]]: The profile, and its positions
        (``(candidate_positions, voter_positions)`` for spatial generators that return them,
        otherwise ``()``).

    Raises:
        Exception: Whatever the generator raises.
    """
    output = generate(generator, config, rng_seed=next_seed(rng))
    profile, *positions = output if isinstance(output, tuple) else (output,)
    if not isinstance(profile, (RankProfile, ScoreProfile)):  # pragma: no cover
        raise TypeError(f"The generator returned '{type(profile).__name__}', not a profile.")
    return profile, tuple(positions)


def _takes_rng_seed(method: ElectionMethod) -> bool:
    return "rng_seed" in inspect.signature(method.__init__).parameters


def _winners_json(elected: Sequence[frozenset]) -> str:
    """Elected tiers as JSON, with candidates sorted within each tier."""
    tiers = [sorted(tier, key=lambda c: (isinstance(c, str), c)) for tier in elected]
    return json.dumps(tiers)


def run_election(
    method: ElectionMethod,
    settings: Mapping[str, Any],
    profile: PreferenceProfile,
    seed: int,
) -> tuple[str, str]:
    """
    Run one election on one profile, recording errors instead of raising them.

    The method gets every setting. A method that doesn't take one either ignores it, if it
    accepts ``**kwargs``, or raises ``TypeError``, which is recorded as an error. A method that
    doesn't take this type of profile isn't run, and the reason is recorded as an error.

    Args:
        method (ElectionMethod): The election class.
        settings (Mapping[str, Any]): Keyword arguments the method receives.
        profile (PreferenceProfile): The profile.
        seed (int): The election seed, passed as ``rng_seed`` when the method takes it.

    Returns:
        tuple[str, str]: The error message (``""`` if the election ran), and the winners as a
        JSON list of elected tiers (``""`` if it didn't).
    """
    reason = profile_type_mismatch(method, type(profile))
    if reason:
        return reason, ""

    kwargs: dict[str, Any] = dict(settings)
    if _takes_rng_seed(method):
        kwargs["rng_seed"] = seed

    try:
        # The profile's type was checked above, and the settings are checked by the method.
        elected = method(cast(Any, profile), **kwargs).get_elected()
    except Exception as err:  # one failed election must not stop the sweep
        return f"{type(err).__name__}: {err}", ""
    return "", _winners_json(elected)


def run_elections(
    profile: RankProfile | ScoreProfile,
    election_runs: Sequence[ElectionRun],
    rng: np.random.Generator,
) -> list[tuple[str, str]]:
    """
    Run every election on one profile, in order.

    Every run takes a seed from the profile's random generator, even one that doesn't use it,
    so each run's seed depends only on its position.
    """
    return [
        run_election(method, settings, profile, next_seed(rng))
        for method, settings in election_runs
    ]


def election_rows(
    profile_columns: Mapping[str, object],
    election_runs: Sequence[ElectionRun],
    outcomes: Sequence[tuple[str, str]],
) -> list[dict[str, object]]:
    """One result row per election run on one profile."""
    return [
        {
            **profile_columns,
            "election_method": method.__name__,
            **{key: table_cell(value) for key, value in settings.items()},
            "error": error,
            "winners": winners,
        }
        for (method, settings), (error, winners) in zip(election_runs, outcomes, strict=True)
    ]


def create_run_dir(
    save_settings: SaveSettings, inputs: dict[str, Any], generator_names: Sequence[str]
) -> None:
    """
    Create the run folder and write ``sweep.pkl`` and ``settings.json``.

    Raises:
        TypeError: If the inputs can't be pickled. Checked before the folder is created.
        FileExistsError: If the run folder exists and ``overwrite`` is off.
    """
    try:
        pickled_inputs = pickle.dumps(inputs)
    except (pickle.PicklingError, AttributeError, TypeError) as err:
        raise TypeError(
            "The sweep's inputs must be picklable to save the run, so reproduce_profile() can "
            f"rerun it. Use module-level functions, not lambdas or local functions. {err}"
        ) from err

    run_dir = save_settings.run_dir
    if run_dir.exists():
        if not save_settings.overwrite:
            raise FileExistsError(
                f"Run folder {run_dir} already exists. Choose another experiment_name or pass "
                "SaveSettings(..., overwrite=True)."
            )
        shutil.rmtree(run_dir)
    (run_dir / "profiles").mkdir(parents=True)
    (run_dir / "sweep.pkl").write_bytes(pickled_inputs)

    # settings.json is a readable record of the sweep. DataFrames are written as nested dicts,
    # and functions and classes by name.
    base_config = dict(inputs["base_config"])
    if base_config["dirichlet_alphas"] is not None:
        del base_config["preference_df"]  # a placeholder: the sweep draws its own intervals
    readable_settings = {
        "experiment_name": save_settings.experiment_name,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "votekit_version": importlib.metadata.version("votekit"),
        "numpy_version": np.__version__,
        "root_seed": inputs["root_seed"],
        "n_iterations": inputs["n_iterations"],
        "resample_alphas": inputs["resample_alphas"],
        "profile_format": save_settings.profile_format,
        "zip_profiles": save_settings.zip_profiles,
        "base_config": {
            key: value.to_dict(orient="index") if isinstance(value, pd.DataFrame) else value
            for key, value in base_config.items()
        },
        "config_params": {
            key: [
                value.to_dict(orient="index")
                if isinstance(value, pd.DataFrame)
                else value.to_dict()
                if isinstance(value, pd.Series)
                else value
                for value in values
            ]
            for key, values in inputs["config_params"].param_grid.items()
        },
        "generators": [
            {
                "name": name,
                "function": getattr(base_function(generator), "__name__", repr(generator)),
                "args": [getattr(arg, "__name__", arg) for arg in getattr(generator, "args", ())],
                "keywords": {
                    key: getattr(value, "__name__", value)
                    for key, value in getattr(generator, "keywords", {}).items()
                },
            }
            for name, generator in zip(generator_names, inputs["generators"], strict=True)
        ],
        "election_methods": [method.__name__ for method in inputs["election_methods"]],
        "election_params": {
            key: [getattr(value, "__name__", value) for value in values]
            for key, values in inputs["election_params"].param_grid.items()
        },
    }
    write_json(run_dir / "settings.json", readable_settings)
