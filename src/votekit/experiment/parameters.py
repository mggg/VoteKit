"""
The config and election settings a sweep runs through.

``ConfigParameters`` has one attribute per config setting that can be swept. Each takes a list
of values to try, and the settings to run are the cartesian product of the lists that are set.
``ElectionParameters`` takes election settings like scikit-learn's ``param_grid``: a dict
mapping each parameter to a list of values to try.

``ConfigParameters.settings`` lists every combination of config settings, and
``apply_settings`` applies one of them to a copy of the base config, the way ``GridSearchCV``
does ``clone(estimator).set_params(**params)``. A config's position in the list is its
``config_id``. ``ElectionParameters.settings`` lists every combination of election settings the
same way.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import pandas as pd

from votekit.ballot_generator import BlocSlateConfig
from votekit.ballot_generator.bloc_slate_generator.config import UNSET_VALUE, ConfigurationWarning
from votekit.ballot_generator.bloc_slate_generator.config.validation import (
    BlocProportionMapping,
    CohesionMapping,
    PreferenceMapping,
)
from votekit.types import Candidate

# Election parameters the sweep supplies.
RESERVED_ELECTION_PARAMETERS: frozenset[str] = frozenset({"self", "profile", "rng_seed"})

# The config attribute each non-preference setting is assigned to, in the order they're applied
# to a copy of the base config. Changing slates or blocs resets preferences, so those come first;
# the preference source is applied after all of these.
_ATTRIBUTE_FOR_KEY: dict[str, str] = {
    "slate_to_candidates": "slate_to_candidates",
    "bloc_proportions": "bloc_proportions",
    "cohesion_mapping": "cohesion_df",
    "n_voters": "n_voters",
    "allow_zero_support_candidates": "allow_zero_support_candidates",
}


def _check_value_list(name: str, key: str, values: object) -> None:
    """
    Check a parameter's values are a non-empty list.

    Raises:
        TypeError: If the values aren't a list of values.
        ValueError: If the list is empty.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(
            f"{name} value for '{key}' must be a list of values to try, got "
            f"'{type(values).__name__}'. Wrap a single value in a list."
        )
    if len(values) == 0:
        raise ValueError(f"{name} value list for '{key}' is empty.")


def _normalize_grid_dicts(
    param_grid: dict[str, list[Any]] | list[dict[str, list[Any]]], name: str
) -> list[dict[str, list[Any]]]:
    """
    Check the settings' shape and return them as a list of dicts of lists.

    Raises:
        TypeError: If the settings aren't a dict or list of dicts, a key isn't a string, or a
            value isn't a list of values.
        ValueError: If the list of dicts is empty or any value list is empty.
    """
    if isinstance(param_grid, Mapping):
        grid_dicts: list[object] = [param_grid]
    elif isinstance(param_grid, Sequence) and not isinstance(param_grid, str):
        grid_dicts = list(param_grid)
    else:
        raise TypeError(
            f"{name} must be a dict of parameter lists or a list of such dicts, got "
            f"'{type(param_grid).__name__}'."
        )
    if not grid_dicts:
        raise ValueError(f"{name} must contain at least one dict.")

    normalized = []
    for grid_idx, grid_dict in enumerate(grid_dicts):
        if not isinstance(grid_dict, Mapping):
            raise TypeError(
                f"{name} entry {grid_idx} must be a dict, got '{type(grid_dict).__name__}'."
            )
        for key, values in grid_dict.items():
            if not isinstance(key, str):
                raise TypeError(f"{name} keys must be strings, got {key!r}.")
            _check_value_list(name, key, values)
        normalized.append({key: list(values) for key, values in grid_dict.items()})
    return normalized


def _expand_grid_dict(grid_dict: Mapping[str, Sequence[Any]]) -> Iterator[dict[str, Any]]:
    """Yield every combination of one grid dict's values. The first key varies slowest."""
    keys = list(grid_dict)
    for values in itertools.product(*(grid_dict[key] for key in keys)):
        yield dict(zip(keys, values, strict=True))


def _keys_in_order(settings_list: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every key in any settings dict, in order of first appearance."""
    keys: list[str] = []
    for settings in settings_list:
        keys.extend(key for key in settings if key not in keys)
    return keys


@dataclass(kw_only=True)
class ConfigParameters:
    """
    The config settings to sweep, and every combination of them in the order the sweep runs them.

    Each attribute is a list of values to try for one config setting, in the forms the
    ``BlocSlateConfig`` constructor takes. Leave an attribute as None to keep the base config's
    value. The combinations are the cartesian product of the lists that are set, with the
    attributes nested in the order listed here: the first one set varies slowest.
    ``make_configs`` applies each combination to a copy of the base config.

    Attributes:
        n_voters (list[int] | None): Numbers of voters.
        slate_to_candidates (list[Mapping[str, Sequence[Candidate]]] | None): Slates, each
            mapping slate names to their candidates.
        bloc_proportions (list[BlocProportionMapping] | None): Bloc proportions, each mapping
            bloc names to their share of voters.
        preference_mapping (list[PreferenceMapping] | None): Fixed preference intervals, each
            mapping bloc to slate to candidate support.
        dirichlet_alphas (list[Mapping[str, Mapping[str, float]] | pd.DataFrame] | None):
            Dirichlet alphas, each mapping bloc to slate to alpha. The sweep draws the intervals
            from its seed. Can't be set with ``preference_mapping``.
        cohesion_mapping (list[CohesionMapping] | None): Cohesion, each mapping bloc to slate to
            cohesion.
        allow_zero_support_candidates (list[bool] | None): Whether candidates may have zero
            support.
        settings (list[dict[str, Any]]): Every combination, in order, as dicts mapping attribute
            names to one value each. A combination's position is its ``config_id``. With no
            attributes set, it's ``[{}]``: the base config unchanged. Built at construction.

    Raises:
        TypeError: If a set attribute isn't a list of values.
        ValueError: If a list is empty, or both ``preference_mapping`` and ``dirichlet_alphas``
            are set.

    Example:
        ``ConfigParameters(cohesion_mapping=[high, low], n_voters=[500, 1000])`` has four
        combinations: (500, high), (500, low), (1000, high), (1000, low).
    """

    n_voters: list[int] | None = None
    slate_to_candidates: list[Mapping[str, Sequence[Candidate]]] | None = None
    bloc_proportions: list[BlocProportionMapping] | None = None
    preference_mapping: list[PreferenceMapping] | None = None
    dirichlet_alphas: list[Mapping[str, Mapping[str, float]] | pd.DataFrame] | None = None
    cohesion_mapping: list[CohesionMapping] | None = None
    allow_zero_support_candidates: list[bool] | None = None
    settings: list[dict[str, Any]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for key, values in self.param_grid.items():
            _check_value_list("ConfigParameters", key, values)
        if self.preference_mapping is not None and self.dirichlet_alphas is not None:
            raise ValueError(
                "ConfigParameters can't set both 'preference_mapping' and 'dirichlet_alphas'."
            )
        self.settings = list(_expand_grid_dict(self.param_grid))

    @property
    def param_grid(self) -> dict[str, list[Any]]:
        """The attributes that are set, mapped to their lists of values, in attribute order."""
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.init and getattr(self, f.name) is not None
        }

    @property
    def keys(self) -> list[str]:
        """The names of the attributes that are set, in attribute order."""
        return list(self.param_grid)

    def make_configs(self, base_config: BlocSlateConfig) -> list[BlocSlateConfig]:
        """
        Every combination of settings applied to a copy of the base config, in order, so the
        list index is the ``config_id``.

        Raises:
            TypeError: If ``base_config`` isn't a ``BlocSlateConfig``.
            ValueError: If a combination doesn't make a valid config.
        """
        if not isinstance(base_config, BlocSlateConfig):
            raise TypeError(
                f"base_config must be a BlocSlateConfig, got {type(base_config).__name__}."
            )

        configs = []
        for config_id, settings in enumerate(self.settings):
            try:
                configs.append(apply_settings(base_config, settings))
            except ValueError as err:
                raise ValueError(
                    f"Config {config_id} {settings!r} is not a valid config: {err}"
                ) from err
        return configs


def apply_settings(base_config: BlocSlateConfig, settings: Mapping[str, object]) -> BlocSlateConfig:
    """
    Apply settings to a copy of the base config, and check the result.

    ``slate_to_candidates``, ``bloc_proportions``, ``n_voters``, and
    ``allow_zero_support_candidates`` are assigned to the attribute of the same name,
    ``cohesion_mapping`` to ``cohesion_df``, and ``preference_mapping`` to ``preference_df``.
    ``dirichlet_alphas`` is passed to ``set_dirichlet_alphas``.

    The preferences come from the first of these that exists: the settings'
    ``preference_mapping``, the settings' ``dirichlet_alphas``, the base config's alphas, or the
    base config's fixed preferences. Intervals drawn from alphas here are placeholders: the sweep
    draws its own from its seed.

    Raises:
        ValueError: If a setting can't be applied or the config isn't valid.
    """
    config = base_config.copy()
    base_alphas = base_config.read_dirichlet_alphas()
    try:
        with warnings.catch_warnings():
            # Configs are often incomplete partway through applying settings. The finished config
            # is checked with is_valid below.
            warnings.simplefilter("ignore", ConfigurationWarning)
            for key, attribute in _ATTRIBUTE_FOR_KEY.items():
                if key in settings:
                    setattr(config, attribute, settings[key])

            if "preference_mapping" in settings:
                preference_mapping: Any = settings["preference_mapping"]
                config.preference_df = preference_mapping
            elif "dirichlet_alphas" in settings:
                alphas: Any = settings["dirichlet_alphas"]
                config.set_dirichlet_alphas(alphas, rng_seed=0)
            elif base_alphas is not None:
                # Changing slates or blocs clears a config's alphas, so they're set again here.
                _set_base_alphas(config, base_alphas)

        if (config.preference_df.to_numpy() == UNSET_VALUE).all():
            raise ValueError(
                "it has no preferences. The base config has none and these settings set neither "
                "'preference_mapping' nor 'dirichlet_alphas'."
            )
        config.is_valid(raise_errors=True, raise_warnings=False)
    except (KeyError, TypeError) as err:
        raise ValueError(str(err)) from err
    return config


def _set_base_alphas(config: BlocSlateConfig, base_alphas: pd.DataFrame) -> None:
    """Set the base config's alphas on a config whose blocs or slates may have changed."""
    missing = [b for b in config.blocs if b not in base_alphas.index] + [
        s for s in config.slates if s not in base_alphas.columns
    ]
    if missing:
        raise ValueError(
            f"the base config's Dirichlet alphas don't cover blocs or slates {missing}. Sweep "
            "'dirichlet_alphas' to set alphas for them."
        )
    config.set_dirichlet_alphas(
        base_alphas.reindex(index=config.blocs, columns=config.slates), rng_seed=0
    )


def config_settings(config: BlocSlateConfig) -> dict[str, Any]:
    """A config's settings as plain objects, which can be pickled or written to JSON."""
    return {
        "n_voters": config.n_voters,
        "slate_to_candidates": config.slate_to_candidates.to_dict(),
        "bloc_proportions": config.bloc_proportions.copy(),
        "cohesion_mapping": config.cohesion_df.copy(),
        "allow_zero_support_candidates": config.allow_zero_support_candidates,
        "preference_df": config.preference_df.copy(),
        "dirichlet_alphas": config.read_dirichlet_alphas(),
    }


def config_from_settings(settings: Mapping[str, Any]) -> BlocSlateConfig:
    """Rebuild a config from ``config_settings``. ``BlocSlateConfig`` itself can't be pickled."""
    settings = dict(settings)
    preference_df = settings.pop("preference_df")
    alphas = settings.pop("dirichlet_alphas")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConfigurationWarning)
        config = BlocSlateConfig(**settings)
        if alphas is not None:
            config.set_dirichlet_alphas(alphas, rng_seed=0)
        elif not (preference_df.to_numpy() == UNSET_VALUE).all():
            config.preference_df = preference_df
    return config


@dataclass
class ElectionParameters:
    """
    Election settings to sweep. Every election method runs with every combination.

    Keys are election constructor arguments such as ``n_seats``, ``tiebreak``, and ``transfer``.
    Every method gets every setting. A method that doesn't take a parameter either ignores it,
    if its constructor accepts ``**kwargs`` (most do), or raises ``TypeError``, which is recorded
    on that run's row (``IRV``, ``Alaska``, ``DominatingSets``, ``TopTwo``, ``BlocPlurality``).

    Attributes:
        param_grid (dict[str, list[Any]] | list[dict[str, list[Any]]]): A dict mapping parameter
            names to lists of values to try, or a list of such dicts. Within a dict, the first key
            varies slowest. Defaults to ``{}``, which runs each method with its defaults.
        settings (list[dict[str, Any]]): Every combination of ``param_grid``, in order. Built
            from ``param_grid``.

    Raises:
        TypeError: If ``param_grid`` has the wrong shape.
        ValueError: If a key is ``rng_seed`` or ``profile``, or a value list is empty.

    Example:
        ``ElectionParameters({"n_seats": [3, 5], "tiebreak": ["random"]})`` runs every method
        with 3 seats and with 5 seats.
    """

    param_grid: dict[str, list[Any]] | list[dict[str, list[Any]]] = field(default_factory=dict)
    settings: list[dict[str, Any]] = field(init=False)

    def __post_init__(self) -> None:
        grid_dicts = _normalize_grid_dicts(self.param_grid, "ElectionParameters")
        for grid_dict in grid_dicts:
            reserved = [key for key in grid_dict if key in RESERVED_ELECTION_PARAMETERS]
            if reserved:
                raise ValueError(
                    f"ElectionParameters cannot set {reserved}. The sweep supplies the profile "
                    "and rng_seed."
                )
        self.settings = [
            settings for grid_dict in grid_dicts for settings in _expand_grid_dict(grid_dict)
        ]

    @property
    def keys(self) -> list[str]:
        """Every swept key, in order of first appearance."""
        return _keys_in_order(self.settings)
