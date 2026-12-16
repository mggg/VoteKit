from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import pandas as pd

from votekit.ballot_generator import BlocSlateConfig
from votekit.ballot_generator.bloc_slate_generator.config import ConfigurationWarning
from votekit.ballot_generator.bloc_slate_generator.config.validation import (
    BlocProportionMapping,
    CohesionMapping,
    PreferenceMapping,
)
from votekit.types import Candidate

# The config attribute each setting is assigned to. Changing slates or blocs resets preferences,
# so those come first. ``dirichlet_alphas`` isn't here: it's passed to ``set_dirichlet_alphas``
# after all of these, so the intervals are drawn from the finished slates with the sweep's seed.
GRID_TO_ATTRIBUTE: dict[str, str] = {
    "slate_to_candidates": "slate_to_candidates",
    "bloc_proportions": "bloc_proportions",
    "cohesion_mapping": "cohesion_df",
    "preference_mapping": "preference_df",
    "n_voters": "n_voters",
    "allow_zero_support_candidates": "allow_zero_support_candidates",
}


@dataclass(kw_only=True)
class _ParameterGrid:
    """
    Parent class of ``ConfigParameterGrid`` and ``ElectionParameterGrid``.

    Validates each attribute is a list of values or None, and iterates over every combination of the
    attributes that are set.

    Attributes:
        params_grid (dict[str, Sequence[Any]]): Grid of parameters to sweep over.
    """

    params_grid: dict[str, Sequence[Any]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """
        Validates each attribute is None or a non-empty sequence.

        Raises:
            TypeError: A key's value in ``params_grid`` must be a sequence.
            ValueError: The sequence must be non-empty.
        """
        for grid_field in fields(self):
            if not grid_field.init:
                continue
            field_value = getattr(self, grid_field.name)
            if field_value is None:
                continue
            if isinstance(field_value, (str, bytes)) or not isinstance(field_value, Sequence):
                raise TypeError(
                    f"{grid_field.name} must be a sequence, but got {field_value!r}. Wrap in a "
                    "list."
                )
            if len(field_value) == 0:
                raise ValueError(
                    f"{grid_field.name} received an empty list. Remove the list or add "
                    "parameter values to sweep through."
                )

        self.params_grid = {
            grid_field.name: getattr(self, grid_field.name)
            for grid_field in fields(self)
            if grid_field.init and getattr(self, grid_field.name) is not None
        }

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """
        Iterate over the settings in the parameter grid to yield every combination of its values.

        Dictionary keys are sorted for reproducibility, like scikit-learn's ``ParameterGrid``: the
        first key alphabetically varies slowest. With no attributes set, yields one empty dict.

        Yields:
            dict[str, Any]: One combination, mapping parameter names to their values.
        """
        if not self.params_grid:
            yield {}
            return

        param_keys, param_values = zip(*sorted(self.params_grid.items()), strict=True)
        for value_combo in itertools.product(*param_values):
            yield dict(zip(param_keys, value_combo, strict=True))

    def __len__(self) -> int:
        """
        The number of params_grid combinations.
        """
        return math.prod(len(values) for values in self.params_grid.values())

    @property
    def keys(self) -> list[str]:
        """The names of the attributes that are set, in the order ``__iter__`` nests them."""
        return sorted(self.params_grid)


@dataclass(kw_only=True)
class ConfigParameterGrid(_ParameterGrid):
    """
    The config settings to sweep, and every combination of them in the order the sweep runs them.

    Each attribute is a list of values to try for one config setting, in the forms the
    ``BlocSlateConfig`` constructor takes. Leave an attribute as None to keep the base config's
    value. Iterating over the grid yields the cartesian product of the lists that are set, with
    the attribute names sorted: the first one alphabetically varies slowest. A combination's
    position is its ``config_id``.

    Attributes:
        n_voters (Sequence[int] | None): Numbers of voters.
        slate_to_candidates (Sequence[Mapping[str, Sequence[Candidate]]] | None): Slates, each
            mapping slate names to their candidates.
        bloc_proportions (Sequence[BlocProportionMapping] | None): Bloc proportions, each
            mapping bloc names to their share of voters.
        preference_mapping (Sequence[PreferenceMapping] | None): Fixed preference intervals,
            each mapping bloc to slate to candidate support.
        dirichlet_alphas (Sequence[Mapping[str, Mapping[str, float]] | pd.DataFrame] | None):
            Dirichlet alphas, each mapping bloc to slate to alpha. The sweep draws the intervals
            from its seed. Can't be set with ``preference_mapping``.
        cohesion_mapping (Sequence[CohesionMapping] | None): Cohesion, each mapping bloc to
            slate to cohesion.
        allow_zero_support_candidates (Sequence[bool] | None): Whether candidates may have zero
            support.
        params_grid (dict[str, Sequence[Any]]): The attributes that are set, mapped to their
            lists of values. Built at construction.

    Raises:
        TypeError: If a set attribute isn't a list of values.
        ValueError: If a list is empty, or both ``preference_mapping`` and ``dirichlet_alphas``
            are set.

    Example:
        ``ConfigParameterGrid(n_voters=[500, 1000], cohesion_mapping=[high, low])`` has four
        combinations. ``cohesion_mapping`` sorts first, so it varies slowest: (high, 500),
        (high, 1000), (low, 500), (low, 1000).
    """

    n_voters: Sequence[int] | None = None
    slate_to_candidates: Sequence[Mapping[str, Sequence[Candidate]]] | None = None
    bloc_proportions: Sequence[BlocProportionMapping] | None = None
    preference_mapping: Sequence[PreferenceMapping] | None = None
    dirichlet_alphas: Sequence[Mapping[str, Mapping[str, float]] | pd.DataFrame] | None = None
    cohesion_mapping: Sequence[CohesionMapping] | None = None
    allow_zero_support_candidates: Sequence[bool] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.preference_mapping is not None and self.dirichlet_alphas is not None:
            raise ValueError(
                "ConfigParameterGrid can't set both 'preference_mapping' and 'dirichlet_alphas'"
                " because setting alpha overwrite preference intervals and vice versa."
            )

    def make_configs(
        self, base_config: BlocSlateConfig, rng_seed: int | None = None
    ) -> list[BlocSlateConfig]:
        """
        Every combination of settings applied to a copy of the base config, in order, so the
        list index is the ``config_id``.

        The configs aren't validated; a generator checks the config it's given. ``sweep`` doesn't
        use this: it builds each config inside the job that uses it.

        Args:
            base_config (BlocSlateConfig): Base configuration.
            rng_seed (int | None): Seed for drawing preference intervals from Dirichlet alphas.
                Defaults to None.

        Returns:
            list[BlocSlateConfig]: List of configs to sweep over.
        """
        return [
            apply_settings(base_config, config_settings, rng_seed=rng_seed)
            for config_settings in self
        ]


def apply_settings(
    base_config: BlocSlateConfig,
    config_settings: Mapping[str, Any],
    rng_seed: int | None = None,
) -> BlocSlateConfig:
    """
    Apply settings to a copy of the base config.

    ``GRID_TO_ATTRIBUTE`` is used to map the ``ConfigParameterGrid`` fields to the
    ``BlocSlateConfig`` attributes, in its order. Almost all are a 1:1 mapping except for
    ``preference_mapping`` and ``cohesion_mapping`` input arguments that become ``preference_df``
    and ``cohesion_df`` attributes respectively.

    The preference intervals are set by the settings' ``preference_mapping`` if it's given.
    Otherwise they're drawn with ``rng_seed`` from the settings' ``dirichlet_alphas``, or from the
    base config's alphas. If neither has alphas, the base config's fixed preferences are kept. The
    intervals are drawn once, here: ``sweep`` passes each job's ``pref_interval_seed``.

    The base config is allowed to be incomplete as we apply the settings to sweep through.
    The finished config will be validated by the generator method that calls it.

    Args:
        base_config (BlocSlateConfig): The config to copy. It isn't modified.
        config_settings (Mapping[str, Any]): One combination from a ``ConfigParameterGrid``.
        rng_seed (int | None): Seed for drawing preference intervals from Dirichlet alphas.
            Defaults to None.

    Returns:
        BlocSlateConfig: The new config.

    Raises:
        TypeError: If a setting's value is of the wrong type, such as a bloc proportion that
            isn't a number.
        ValueError: If a setting's value is invalid, such as cohesion or alphas whose blocs or
            slates don't match the config's, or a non-positive ``n_voters``.
        KeyError: If ``bloc_proportions`` adds a bloc the base config doesn't have while the base
            config has preferences. ``BlocSlateConfig`` can't add rows to its filled preference
            table.

    Each error carries a note with the settings being applied and the base config.
    """
    config = base_config.copy()
    alphas = config_settings.get("dirichlet_alphas", base_config.read_dirichlet_alphas())
    try:
        with warnings.catch_warnings():
            # Configs are often incomplete partway through applying settings.
            warnings.simplefilter("ignore", ConfigurationWarning)
            for param_name, attribute in GRID_TO_ATTRIBUTE.items():
                if param_name in config_settings:
                    setattr(config, attribute, config_settings[param_name])

            # Changing slates or blocs clears a config's alphas, so they're set again here.
            if "preference_mapping" not in config_settings and alphas is not None:
                config.set_dirichlet_alphas(alphas, rng_seed=rng_seed)
    except (TypeError, ValueError, KeyError) as err:
        err.add_note(
            f"Raised while applying config settings {dict(config_settings)!r} to a copy of the "
            f"base config:\n{base_config!r}"
        )
        raise
    return config


@dataclass(kw_only=True)
class ElectionParameterGrid(_ParameterGrid):
    """
    Election settings to sweep, and every combination of them.

    Each attribute is a list of values to try for one election method. If none is specified for an
    attribute, then the election method will use its default value. The attributes are every
    argument VoteKit's election methods take, other than ``profile`` and ``rng_seed``, which
    the sweep supplies.

    Iterating over the grid yields every combination, with the attribute names sorted.

    Each method only gets the settings its constructor names, so a setting never reaches a method
    that would ignore it through ``**kwargs`` or reject it. Combinations that differ only in
    settings a method doesn't accept as inputs are the same run for that method, so it runs once.
    ``sweep`` raises if no method takes a setting.

    Attributes:
        n_seats (Sequence[int] | None): Seats to fill. Most methods.
        tiebreak (Sequence[str | None] | None): Tiebreak, such as ``"random"`` or ``"borda"``.
            Most methods.
        transfer (Sequence[Any] | None): STV transfer: a function such as
            ``fractional_transfer`` for ``STV`` and ``Alaska``, or a name such as
            ``"fractional"`` for ``FastSTV``.
        quota (Sequence[str | None] | None): ``"droop"`` or ``"hare"``. STV methods, ``IRV``,
            ``SequentialRCV``, ``Alaska``.
        simultaneous (Sequence[bool] | None): Elect everyone over quota at once. STV methods,
            ``SequentialRCV``, ``Alaska``.
        exact (Sequence[bool] | None): Exact fractions. ``STV``, ``IRV``, ``SequentialRCV``.
        budget (Sequence[int] | None): Votes per voter. ``BlockPlurality``, ``BlocPlurality``,
            ``Limited``, ``GeneralRating``.
        per_candidate_limit (Sequence[float] | None): Most score per candidate. ``Rating``,
            ``GeneralRating``.
        fpv_tie_convention (Sequence[str] | None): How tied first-place votes count.
            ``Plurality``, ``TopTwo``, ``Alaska``, the random dictator methods.
        scoring_tie_convention (Sequence[str] | None): How tied rankings score.
            ``BlockPlurality``, ``Borda``, the veto methods.
        score_vector (Sequence[Sequence[float]] | None): Points per ranking position. ``Borda``.
        score_function (Sequence[Any] | None): Scores a profile. ``RankingElection``.
        sort_high_low (Sequence[bool] | None): Higher scores win. ``RankingElection``.
        candidate_weights (Sequence[Any] | None): Candidate weights. ``SimultaneousVeto``.
        return_all_tied_winners (Sequence[bool] | None): Return every tied winner.
            ``SimultaneousVeto``.
        m_1 (Sequence[int] | None): Seats in the first round. ``Alaska``.
        m_2 (Sequence[int] | None): Seats in the second round. ``Alaska``.
        params_grid (dict[str, Sequence[Any]]): The attributes that are set, mapped to their
            lists of values. Built at construction.

    Raises:
        TypeError: If a set attribute isn't a list of values, or a name is misspelled.
        ValueError: If a list is empty.

    Example:
        ``ElectionParameterGrid(n_seats=[3, 5], tiebreak=["random"])`` runs every method with 3
        seats and with 5 seats.
    """

    n_seats: Sequence[int] | None = None
    tiebreak: Sequence[str | None] | None = None
    transfer: Sequence[Any] | None = None
    quota: Sequence[str | None] | None = None
    simultaneous: Sequence[bool] | None = None
    exact: Sequence[bool] | None = None
    budget: Sequence[int] | None = None
    per_candidate_limit: Sequence[float] | None = None
    fpv_tie_convention: Sequence[str] | None = None
    scoring_tie_convention: Sequence[str] | None = None
    score_vector: Sequence[Sequence[float]] | None = None
    score_function: Sequence[Any] | None = None
    sort_high_low: Sequence[bool] | None = None
    candidate_weights: Sequence[Any] | None = None
    return_all_tied_winners: Sequence[bool] | None = None
    m_1: Sequence[int] | None = None
    m_2: Sequence[int] | None = None
