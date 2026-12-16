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

from votekit.ballot_generator import BlocSlateConfig
from votekit.experiment.generators import (
    BLOC_SLATE_GENERATORS,
    STD_GENERATORS,
    Generator,
    run_profile_generator,
)
from votekit.experiment.parameter_grids import ElectionParameterGrid
from votekit.experiment.saving import SaveSettings, convert_to_json_format
from votekit.pref_profile import PreferenceProfile, RankProfile, ScoreProfile

# An election class such as STV, or a functools.partial of one. FastSTV and the other NumPy STV
# classes don't inherit from Election. So, all are either subclasses of Election or NumpySTVBase.
ElectionMethod: TypeAlias = Any

# First entry of every seed key, so interval, profile, and election keys never collide.
INTERVALS_KEY = 0
PROFILE_KEY = 1
ELECTION_KEY = 2

# Election arguments the sweep supplies.
SUPPLIED_ELECTION_ARGUMENTS = frozenset({"profile", "rng_seed"})


def create_pref_interval_seed(root_seed: int, iteration: int, resample_alphas: bool) -> int:
    """
    The seed for drawing an iteration's preference intervals from Dirichlet alphas.

    It doesn't depend on the config, so every config at an iteration gets the same intervals. If
    ``resample_alphas`` is False, it doesn't depend on the iteration either, so the intervals are
    drawn the same way every iteration.

    Every seed depends only on the root seed and its ``spawn_key``. Seeds are ints, not
    ``SeedSequence`` objects, because some generators and elections pass them to ``random.Random``,
    which only takes ints.

    Args:

    """
    spawn_key = (INTERVALS_KEY, iteration) if resample_alphas else (INTERVALS_KEY,)
    seed_seq = np.random.SeedSequence(root_seed, spawn_key=spawn_key)
    return int(seed_seq.generate_state(1, dtype=np.uint64)[0])


def create_profile_seed(root_seed: int, iteration: int, generator_idx: int) -> int:
    """
    The seed for one generator's profile at an iteration, shared by every config.
    """
    seed_seq = np.random.SeedSequence(root_seed, spawn_key=(PROFILE_KEY, iteration, generator_idx))
    return int(seed_seq.generate_state(1, dtype=np.uint64)[0])


def create_election_seed(root_seed: int, iteration: int, generator_idx: int, setup_idx: int) -> int:
    """
    The seed for one election run on one generator's profile at an iteration.

    """
    seed_seq = np.random.SeedSequence(
        root_seed, spawn_key=(ELECTION_KEY, iteration, generator_idx, setup_idx)
    )
    return int(seed_seq.generate_state(1, dtype=np.uint64)[0])


def get_generator_short_name(generator: Generator) -> str:
    """
    The function name without its ``_profile_generator`` suffix, such as ``slate_pl``.

    Partials of profile generators are unwrapped prior to dropping its suffix.
    `_profile_and_positions_generator` is used by spacial generators. `_profile_generator` is used
    by standard and bloc-slate generators.

    Args:
        generator (Generator): profile generator.

    Returns:
        str: Short name of profile generator for generator and profile IDs as well as folder names.

    Raises:
        ValueError: If a generator name cannot be shortened, then its not a defined profile
            generator in VoteKit.

    """
    generator_name = getattr(getattr(generator, "func", generator), "__name__", "generator")

    if "_profile_and_positions_generator" in generator_name:
        generator_short_name = generator_name.replace("_profile_and_positions_generator", "")
    elif "_profile_generator" in generator_name:
        generator_short_name = generator_name.replace("_profile_generator", "")
    else:
        raise ValueError(
            "Profile generator name is not defined in VoteKit and thus, cannot be"
            f" shortened. Received {generator_name}"
        )

    return generator_short_name


def _validate_generators(generators: Sequence[Generator]) -> None:
    """
    Validate the provided profile generators are defined in VoteKit and are not custom generators.

    Partials of profile generators are allowed and need to be unwrapped to validate.

    Raises:
        ValueError: If there are no generators, or one isn't in ``BLOC_SLATE_GENERATORS`` or
            ``STD_GENERATORS``.
    """
    if len(generators) == 0:
        raise ValueError("sweep needs at least one generator.")

    defined_generators = [*BLOC_SLATE_GENERATORS, *STD_GENERATORS]
    for idx, generator in enumerate(generators):
        if getattr(generator, "func", generator) not in defined_generators:
            raise ValueError(
                f"Generator {idx} ({generator!r}) is not a generator defined in VoteKit. Use any "
                f"generator here: {[getattr(f, '__name__', f) for f in defined_generators]}."
            )


def make_generator_names(profile_generators: Sequence[Generator]) -> list[str]:
    """
    Each generator's name, such as ``gen_01_slate_bt``: its position in the list and its short name.

    A generator's ID ensures generators run in a specified order for reproducibility and are
    differentiable from partials of the same generator. It's also used as part of the profile ID and
    corresponding profile folders for the profile(s) it generates.

    Args:
        profile_generators (Sequence[Generator]): List of profile generators to get shortened names.

    Returns:
        list[str]: Shortened profile generator names to be used for profile IDs and folder names.
    """
    width = max(2, len(str(len(profile_generators) - 1)))
    return [
        f"gen_{i:0{width}d}_{get_generator_short_name(g)}" for i, g in enumerate(profile_generators)
    ]


def make_profile_id(
    config_id: int, n_configs: int, iteration: int, n_iterations: int, generator_name: str
) -> str:
    """
    Create the ID of one profile, which also names its folder in ``profiles/``.

    The config and iteration are zero-padded to at least 4 digits, or to the digits of the
    largest one, so IDs sort in run order and every ID in a sweep has the same width.

    Args:
        config_id (int): The config's position in the ``ConfigParameterGrid``.
        n_configs (int): Number of configs in the sweep.
        iteration (int): The iteration.
        n_iterations (int): Number of iterations in the sweep.
        generator_name (str): The generator's name from ``make_generator_names``, such as
            ``gen_01_slate_bt``.

    Returns:
        str: The profile ID, such as ``config_0003_iter_0042_gen_01_slate_bt``.
    """
    config_width = max(4, len(str(n_configs - 1)))
    iter_width = max(4, len(str(n_iterations - 1)))
    return f"config_{config_id:0{config_width}d}_iter_{iteration:0{iter_width}d}_{generator_name}"


def generate_profile(
    generator: Generator, config: BlocSlateConfig, rng_seed: int
) -> RankProfile | ScoreProfile:
    """
    Make one profile.

    Spatial generators that return ``(profile, candidate_positions, voter_positions)`` give just
    the profile. Their positions aren't kept: ``reproduce_profile`` regenerates them.

    Raises:
        Exception: Whatever the generator raises.
    """
    output = run_profile_generator(generator, config, rng_seed=rng_seed)
    return cast(RankProfile | ScoreProfile, output[0] if isinstance(output, tuple) else output)


def get_election_name(method: ElectionMethod) -> str:
    """
    The class name, such as ``STV``, with a partial's arguments, such as
    ``STV(transfer=random_transfer)``.
    """
    name = getattr(method, "func", method).__name__

    arguments = [repr(arg) for arg in getattr(method, "args", ())] + [
        f"{key}={getattr(value, '__name__', repr(value))}"
        for key, value in getattr(method, "keywords", {}).items()
    ]
    return f"{name}({', '.join(arguments)})" if arguments else name


def get_election_parameters(election_method: ElectionMethod) -> set[str]:
    """
    Get the arguments an election's constructor names, removing those the partial or sweep supplies.

    The sweep supplies the profile and the rng_seed. Partial arguments take precedence over any from
    the election parameter grid. So, both are subtracted from the set of election arguments to
    prevent the election grid parameters from overriding them.

    ``**kwargs`` doesn't count: VoteKit's election methods only use it for deprecated names.

    Args:
        election_method (ElectionMethod): Election method to extract its parameters.

    Returns:
        set[str]: Set of parameters to be filled by the election parameter grid.
    """
    election_parameters = inspect.signature(election_method).parameters
    election_named_args = {
        name
        for name, parameter in election_parameters.items()
        if parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    }
    partial_args = set(getattr(election_method, "keywords", {}))
    return election_named_args - SUPPLIED_ELECTION_ARGUMENTS - partial_args


def pair_election_methods_with_params(
    election_methods: Sequence[ElectionMethod], election_grid: ElectionParameterGrid
) -> list[tuple[ElectionMethod, dict[str, Any]]]:
    """
    Pair each election method with every combination of the grid parameters it takes, in order.

    Each method gets only the settings its constructor names. If two sets of grid parameters differ
    only in the parameter(s) the election method does not use, then only one election setup is added
    to avoid duplicate runs. Partial arguments are used over any matching grid parameters.

    Election methods do have **kwargs which will drop unused parameters but excluding them prior
    to calling the election method ensures the results reflect the relevant parameter settings.

    Args:
        election_methods (Sequence[ElectionMethod]): List of election methods.
        election_grid (ElectionParameterGrid): Grid parameters to apply upon election methods.

    Returns:
        list[tuple[ElectionMethod, dict[str, Any]]]: Each election method paired with grid
        parameters to use. A method appears once per combination of the parameters it takes.

    Raises:
        ValueError: If no method takes one of the grid's settings.
    """
    params_by_election = [get_election_parameters(method) for method in election_methods]

    all_election_params = set().union(*params_by_election)
    unused_param = [param for param in election_grid.keys if param not in all_election_params]
    if unused_param:
        raise ValueError(
            f"None of the election methods listed take {unused_param}. Remove them from "
            "election_params."
        )

    election_setups: list[tuple[ElectionMethod, dict[str, Any]]] = []
    for election, election_params in zip(election_methods, params_by_election, strict=True):
        election_settings: list[dict[str, Any]] = []
        for grid_params in election_grid:
            # Only grid parameters that exist in the election's parameters are applied.
            accepted_grid_params = {
                param_name: param_value
                for param_name, param_value in grid_params.items()
                if param_name in election_params
            }
            # Check if the same param settings already exist for this election to drop duplicates.
            if accepted_grid_params not in election_settings:
                election_settings.append(accepted_grid_params)
        election_setups.extend((election, settings) for settings in election_settings)
    return election_setups


def run_election(
    election_method: ElectionMethod,
    election_settings: Mapping[str, Any],
    profile: PreferenceProfile,
    seed: int,
) -> tuple[str, tuple[str, ...] | None]:
    """
    Run one election on one profile, recording errors instead of raising them.

    A method given a profile type it doesn't take raises, and that error is recorded like any
    other.

    Args:
        election_method (ElectionMethod): The election class, or a partial of one.
        election_settings (Mapping[str, Any]): Keyword arguments the method receives.
        profile (PreferenceProfile): The profile.
        seed (int): The election seed, passed as ``rng_seed`` when the method takes it.

    Returns:
        tuple[str, tuple[str, ...] | None]: The error message (``""`` if the election ran), and
        the elected candidates (None if it didn't run). ``get_elected`` returns tiers of tied
        candidates; they're flattened into one tuple, in tier order.
    """
    kwargs: dict[str, Any] = dict(election_settings)
    if "rng_seed" in inspect.signature(election_method).parameters:
        kwargs["rng_seed"] = seed

    try:
        # The method checks the profile's type and the settings.
        elected = election_method(profile, **kwargs).get_elected()
    except Exception as err:  # one failed election must not stop the sweep
        return f"{type(err).__name__}: {err}", None
    return "", tuple(candidate for tier in elected for candidate in tier)


def pickle_sweep_inputs(inputs: dict[str, Any]) -> bytes:
    """
    The sweep's inputs pickled, for ``sweep.pkl``.

    Called before the sweep folder is created, so inputs that can't be pickled raise before
    anything is written.

    Args:
        inputs (dict[str, Any]): Sweep inputs to pickle.

    Raises:
        TypeError: If the inputs can't be pickled, such as a lambda generator.
    """
    try:
        return pickle.dumps(inputs)
    except (pickle.PicklingError, AttributeError, TypeError) as err:
        raise TypeError(
            "The sweep's inputs must be picklable to save the run, so reproduce_profile() can "
            f"rerun it. Use module-level functions, not lambdas or local functions. {err}"
        ) from err


def create_sweep_dir(save_settings: SaveSettings) -> None:
    """
    Create the sweep folder and its empty ``profiles/`` folder.

    Args:
        save_settings (SaveSettings): Contains the path to save all sweep results.

    Raises:
        FileExistsError: If the sweep folder exists and ``overwrite`` is off.
    """
    run_dir = save_settings.run_dir
    if run_dir.exists():
        if not save_settings.overwrite:
            raise FileExistsError(
                f"Run folder {run_dir} already exists. Choose another experiment_name or pass "
                "SaveSettings(..., overwrite=True)."
            )
        shutil.rmtree(run_dir)
    (run_dir / "profiles").mkdir(parents=True)


def write_settings_json(
    save_settings: SaveSettings,
    inputs: dict[str, Any],
    generator_names: Sequence[str],
    election_setups: Sequence[tuple[ElectionMethod, dict[str, Any]]],
) -> None:
    """
    Write ``settings.json``: a readable record of the sweep, for people rather than code.

    ``sweep.pkl`` holds the inputs themselves, which ``reproduce_profile`` reruns. This file
    holds the same settings in plain JSON, with functions and classes by name and DataFrames as
    nested dicts (see ``convert_to_json_format``). Its keys:

    - ``experiment_name``, ``created``, ``votekit_version``, ``numpy_version``: which run this
      is, when it ran, and with which versions.
    - ``root_seed``, ``n_iterations``, ``resample_alphas``: the seed every other seed is made
      from, and the sweep's iteration settings.
    - ``profile_format``, ``zip_profiles``: how profiles were saved.
    - ``base_config``: the base config's settings from ``BlocSlateConfig.to_dict``. If it has
      Dirichlet alphas, ``preference_df`` is left out, since the sweep draws its own intervals.
    - ``configs``: every config, in ``config_id`` order, with its swept settings.
    - ``profile_generators``: every generator, in order, with its name in the results table
      (such as ``gen_01_slate_bt``), its function, and any partial arguments.
    - ``election_setups``: every election run on each profile, in ``election_id`` order, with
      its method and the settings it was run with.

    The results table repeats each run's config and election settings as columns. ``configs``
    and ``election_setups`` list them once per id, along with everything the table doesn't hold.

    Args:
        save_settings (SaveSettings): Contains the path where to save the settings.json.
        inputs (dict[str, Any]): Sweep inputs to save, same as what's given to the pickle file.
        generator_names (Sequence[str]): List of profile generators.
        election_setups (Sequence[tuple[ElectionMethod, dict[str, Any]]]): List of each election
            method and its settings to be mapped to the ``election_id``.
    """
    base_config = dict(inputs["base_config"])
    if base_config["dirichlet_alphas"] is not None:
        del base_config["preference_df"]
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
        "base_config": base_config,
        "configs": [
            {"config_id": config_id, **config_settings}
            for config_id, config_settings in enumerate(inputs["config_params"])
        ],
        "profile_generators": [
            {
                "name": name,
                "function": getattr(
                    getattr(generator, "func", generator), "__name__", repr(generator)
                ),
                "args": list(getattr(generator, "args", ())),
                "keywords": getattr(generator, "keywords", {}),
            }
            for name, generator in zip(generator_names, inputs["generators"], strict=True)
        ],
        "election_setups": [
            {
                "election_id": election_id,
                "election_method": get_election_name(election_method),
                **election_settings,
            }
            for election_id, (election_method, election_settings) in enumerate(election_setups)
        ],
    }
    (save_settings.run_dir / "settings.json").write_text(
        json.dumps(readable_settings, indent=2, default=convert_to_json_format)
    )
