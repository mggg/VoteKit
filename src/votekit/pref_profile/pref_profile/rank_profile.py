from __future__ import annotations

import csv
import io
import warnings
from collections.abc import Callable, Iterator, Sequence
from functools import cached_property
from numbers import Real
from os import PathLike
from pathlib import Path
from typing import Self, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from votekit._df_schema import (
    BALLOT_INDEX_NAME,
    RANKING_COLUMN_PREFIX,
    VOTER_SET_COLUMN,
    WEIGHT_COLUMN,
)
from votekit.ballot import Ballot, RankBallot
from votekit.constants import EMPTY_CANDIDATE_SET, EMPTY_VOTER_SET, END_OF_RANKING_SET
from votekit.exceptions import ProfileError, TransformContractError
from votekit.pref_profile.csv_utils import (
    _parse_ballot_from_rank_csv,
    _parse_profile_data_from_rank_csv,
    _validate_rank_csv_format,
)
from votekit.pref_profile.pref_profile._candidate_names import (
    _normalize_candidate_name,
    _normalize_unique_candidates,
)
from votekit.pref_profile.pref_profile.preference_profile import PreferenceProfile
from votekit.pref_profile.profile_matrix import RankMatrix
from votekit.pref_profile.profile_matrix.rank_matrix import _concatenate_rank_matrices
from votekit.pref_profile.profile_transform.protocol import (
    ProfileTransform,
    RankingRow,
    RankRowTransformFn,
)
from votekit.pref_profile.profile_transform.transform import (
    _build_rank_matrix,
    _validate_profile_transform,
    _validate_ranking,
    _validate_row_transform_fn,
)
from votekit.pref_profile.profile_transform.transform_utils import (
    _int_weights,
    _validate_one_voter_per_unit_weight,
)
from votekit.pref_profile.utils import _subtract_rank_profiles, _sum_rank_profiles
from votekit.types import Candidate
from votekit.utils import (
    _validate_candidate_names,
    sort_candidates_pseudo_lexicographically,
)


def _normalize_rank_df_candidates(df: pd.DataFrame, context: str = "ranking cells") -> pd.DataFrame:
    """
    Normalize distinct ranking sets without modifying the supplied dataframe.

    Equal sets reuse normalized names. Candidate types are checked before reusing an equal set
    because boolean and floating-point values can compare equal to integer candidates.

    Args:
        df (pd.DataFrame): Dataframe with ranking columns containing candidate sets.
        context (str, optional): Source name used in validation errors. Defaults to "ranking cells".

    Returns:
        pd.DataFrame: Copy of the dataframe with normalized candidate names in ranking columns.
            Empty sets and literal tilde padding sets are preserved; spelling variants merge.

    Raises:
        TypeError: A ranking cell is not a set or a candidate has an unsupported type.
        ValueError: A normalized candidate name contains a prohibited value or character.
    """
    normalized_df = df.copy()
    ranking_cols = [
        column
        for column in df.columns
        if isinstance(column, str) and column.startswith(RANKING_COLUMN_PREFIX)
    ]

    # Include types in the keys so an invalid boolean cannot disappear behind an integer.
    candidate_names: dict[tuple[type, Candidate], None] = {}
    normalized_sets: dict[
        frozenset[Candidate], tuple[frozenset[Candidate], frozenset[Candidate]]
    ] = {}

    def normalize_ranking_set(candidate_set: frozenset[Candidate]) -> frozenset[Candidate]:
        if not isinstance(candidate_set, (set, frozenset)):
            raise TypeError("Ranking cells must contain sets or frozensets of candidates.")
        if candidate_set == END_OF_RANKING_SET:
            return END_OF_RANKING_SET

        frozen_set = frozenset(candidate_set)
        cached = normalized_sets.get(frozen_set)
        if cached is not None:
            original_set, normalized_set = cached
            if frozen_set is not original_set:
                invalid_candidates = [
                    candidate
                    for candidate in frozen_set
                    if not isinstance(candidate, (str, int)) or isinstance(candidate, bool)
                ]
                if invalid_candidates:
                    _validate_candidate_names(invalid_candidates, context)
            return normalized_set

        normalized = tuple(_normalize_candidate_name(candidate) for candidate in frozen_set)
        candidate_names.update(((type(candidate), candidate), None) for candidate in normalized)
        normalized_set = frozenset(normalized)
        normalized_sets[frozen_set] = (frozen_set, normalized_set)
        return normalized_set

    normalized_df[ranking_cols] = df[ranking_cols].map(normalize_ranking_set)
    _validate_candidate_names([candidate for _, candidate in candidate_names], context)
    return normalized_df


class RankProfile(PreferenceProfile[RankMatrix, RankBallot]):
    """
    Store ranked ballots in a frozen profile backed by a RankMatrix, including when empty.

    This specializes PreferenceProfile with RankMatrix and RankBallot. Shared candidate and
    weight validation follows the PreferenceProfile contract.

    Candidates contains every candidate on a ballot of any weight, but candidates_cast contains only
    the candidates ranked on positive-weight ballots. Candidate names and ballot structure are
    validated regardless of weight.

    Args:
        ballots (Sequence[Ballot], optional): Ranked ballots. Other ballot types are rejected.
            Defaults to empty tuple.
        candidates (Sequence[Candidate], optional): Declared candidates. Defaults to empty tuple,
            which infers every candidate from all ballots or dataframe rows.
        max_ranking_length (int | None, optional): Maximum permitted ranking length. Defaults to
            None. None and 0 infer the length from ballots. A nonempty dataframe requires an
            explicit nonzero length.
        df (pd.DataFrame, optional): Ranked ballot dataframe, supplied instead of ballots.
            Defaults to an empty dataframe.
        include_zero_score (bool | None, optional): Deprecated as of VoteKit 3.6.0 and scheduled
            for removal in VoteKit 3.7.0. It no longer does anything, and passing it emits a
            DeprecationWarning. Defaults to None.
    """

    max_ranking_length: int

    def __new__(cls, **kwargs) -> Self:
        """
        Preserve the explicitly requested profile type, including subclasses.
        """
        return cast(Self, super().__new__(cls, **kwargs))

    def __init__(
        self,
        *,
        ballots: Sequence[Ballot] = tuple(),
        candidates: Sequence[Candidate] = tuple(),
        max_ranking_length: int | None = None,
        df: pd.DataFrame = pd.DataFrame(),
        include_zero_score: bool | None = None,
    ):
        if include_zero_score is not None:
            warnings.warn(
                "include_zero_score is deprecated as of VoteKit 3.6.0 and will be removed in "
                "VoteKit 3.7.0. It no longer does anything: ScoreBallot always keeps explicit zero "
                "scores, and a ballot read from a ScoreProfile has a score for every candidate, "
                "including zeros.",
                DeprecationWarning,
                stacklevel=2,
            )
        for index, ballot in enumerate(ballots):
            if not isinstance(ballot, RankBallot):
                raise ProfileError(
                    f"RankProfile requires RankBallots; ballot at index {index} "
                    f"is {type(ballot).__name__}."
                )

        self.candidates = _normalize_unique_candidates(
            candidates, f"{type(self).__name__}.candidates"
        )

        self.max_ranking_length = 0 if max_ranking_length is None else max_ranking_length

        if df.equals(pd.DataFrame()):
            rank_df, self.candidates_cast, ranked_cands = self._init_from_rank_ballots(
                cast(Sequence[RankBallot], ballots)
            )

        else:
            rank_df, self.candidates_cast, ranked_cands = self._init_from_rank_df(df)

        if self.candidates == tuple():
            self.candidates = _normalize_unique_candidates(
                ranked_cands, f"{type(self).__name__}.candidates"
            )

        self._validate_candidates()
        self._matrix = RankMatrix.from_df(rank_df, self.candidates)

        self.max_ranking_length = self._find_max_ranking_length()

        if self.max_ranking_length > 0:
            if self.max_candidates_ranked > self.max_ranking_length:
                msg = (
                    "This preference profile contains ballot(s) whose number of candidates "
                    "exceeds the length of the longest ranking. "
                    "It's likely that you need to clean the profile to remove ties. "
                    "If the profile is exactly as you expect, "
                    f"pass max_ranking_length={self.max_candidates_ranked} "
                    "to RankProfile()."
                )
                raise ValueError(msg)

        self._finalize_profile()

    def __update_ballot_ranking_data(
        self,
        rank_ballot_data: dict[str, list],
        idx: int,
        rank_ballot: RankBallot,
        candidates_cast: list[Candidate],
        ranked_cands: list[Candidate],
        num_ballots: int,
    ):
        """
        Update the ranking data from a ballot.

        Args:
            rank_ballot_data (dict[str, list]): Per-column ballot lists, updated in place.
            idx (int): Index of ballot.
            rank_ballot (RankBallot): Ballot.
            candidates_cast (list[Candidate]): Candidates cast, updated in place.
                Only positive-weight ballots contribute. Names can be strings or integers.
            ranked_cands (list[Candidate]): Candidates on any ballot, updated in place. All ballots,
                including zero-weight ballots, contribute. Names can be strings or integers.
            num_ballots (int): Total number of ballots.
        """

        if rank_ballot.ranking is None:
            return

        for j, cand_set in enumerate(rank_ballot.ranking):
            for c in cand_set:
                if self.candidates and c not in self.candidates:
                    raise ProfileError(
                        f"Candidate {c} found in ballot {rank_ballot} but not in "
                        f"candidate list {self.candidates}."
                    )
                if c not in ranked_cands:
                    ranked_cands.append(c)
                if rank_ballot.weight > 0 and c not in candidates_cast:
                    candidates_cast.append(c)

            if f"{RANKING_COLUMN_PREFIX}{j + 1}" not in rank_ballot_data:
                assert self.max_ranking_length is not None

                if self.max_ranking_length > 0:
                    raise ProfileError(
                        f"Max ranking length {self.max_ranking_length} given but "
                        f"ballot {rank_ballot} has length at least {j + 1}."
                    )
                rank_ballot_data[f"{RANKING_COLUMN_PREFIX}{j + 1}"] = [
                    END_OF_RANKING_SET
                ] * num_ballots
            rank_ballot_data[f"{RANKING_COLUMN_PREFIX}{j + 1}"][idx] = cand_set

    def __update_rank_ballot_data_attrs(
        self,
        rank_ballot_data: dict[str, list],
        idx: int,
        rank_ballot: RankBallot,
        candidates_cast: list[Candidate],
        ranked_cands: list[Candidate],
        num_ballots: int,
    ):
        """
        Update ballot data from a rank ballot.

        Args:
            rank_ballot_data (dict[str, list]): Per-column ballot lists, updated in place.
            idx (int): Index of ballot.
            rank_ballot (RankBallot): Ballot.
            candidates_cast (list[Candidate]): Candidates cast, updated in place.
                Only positive-weight ballots contribute. Names can be strings or integers.
            ranked_cands (list[Candidate]): Candidates ranked on any ballot, updated in place.
                All ballots, including zero-weight ballots, contribute. Names can be strings or
                integers.
            num_ballots (int): Total number of ballots.
        """
        rank_ballot_data[WEIGHT_COLUMN][idx] = rank_ballot.weight

        if rank_ballot.voter_set != EMPTY_VOTER_SET:
            rank_ballot_data[VOTER_SET_COLUMN][idx] = rank_ballot.voter_set

        if rank_ballot.ranking is not None:
            self.__update_ballot_ranking_data(
                rank_ballot_data=rank_ballot_data,
                idx=idx,
                rank_ballot=rank_ballot,
                candidates_cast=candidates_cast,
                ranked_cands=ranked_cands,
                num_ballots=num_ballots,
            )

    def __init_rank_ballot_data(
        self,
        rank_ballots: Sequence[RankBallot],
    ) -> tuple[int, dict[str, list]]:
        """
        Create the ballot data objects.

        Args:
            rank_ballots (Sequence[RankBallot]): Ballots in dataframe row order.

        Returns:
            tuple[int, dict[str, list]]: Ballot count and allocated shared/ranking column lists.
                Ranking slots begin with tilde markers for unranked positions.
        """
        num_ballots = len(rank_ballots)

        rank_ballot_data: dict[str, list] = {
            WEIGHT_COLUMN: [np.nan] * num_ballots,
            VOTER_SET_COLUMN: [set()] * num_ballots,
        }
        assert self.max_ranking_length is not None

        if self.max_ranking_length > 0:
            rank_ballot_data.update(
                {
                    f"{RANKING_COLUMN_PREFIX}{i + 1}": [END_OF_RANKING_SET] * num_ballots
                    for i in range(self.max_ranking_length)
                }
            )
        return num_ballots, rank_ballot_data

    def __init_formatted_rank_df(
        self,
        rank_ballot_data: dict[str, list],
    ) -> pd.DataFrame:
        """
        Create a pandas dataframe from the ballot data.

        Args:
            rank_ballot_data (dict[str, list]): Dictionary storing ballot data.

        Returns:
            pd.DataFrame: Dataframe of profile.
        """
        df = pd.DataFrame(rank_ballot_data)
        col_order = [c for c in df.columns if RANKING_COLUMN_PREFIX in c] + [
            VOTER_SET_COLUMN,
            WEIGHT_COLUMN,
        ]

        df = df.loc[:, col_order]
        df.index.name = BALLOT_INDEX_NAME
        return df

    def _init_from_rank_ballots(
        self, ballots: Sequence[RankBallot]
    ) -> tuple[pd.DataFrame, tuple[Candidate, ...], tuple[Candidate, ...]]:
        """
        Build candidate-set dataframe rows and collect candidates on ballots.

        Args:
            ballots (Sequence[RankBallot]): Ballots in the order their rows should appear.

        Returns:
            tuple[pd.DataFrame, tuple[Candidate, ...], tuple[Candidate, ...]]: Ranking dataframe,
                candidates cast, and candidates ranked on any ballot.
                Dataframe cells contain candidate sets; matrix construction assigns their IDs.

        Raises:
            ProfileError: A ballot contains an undeclared candidate or exceeds a supplied maximum
                ranking length.
        """
        # `rank_ballot_data` sends {Weight, Voter Set} keys to a list to be
        # indexed in the same order as the output df containing information
        # for each ballot. So rank_ballot_data[<weight>][<index>] is the weight value for
        # the ballot at index <index> in the df.
        num_ballots, rank_ballot_data = self.__init_rank_ballot_data(ballots)

        candidates_cast: list[Candidate] = []
        ranked_cands: list[Candidate] = []

        for i, b in enumerate(ballots):
            self.__update_rank_ballot_data_attrs(
                rank_ballot_data=rank_ballot_data,
                idx=i,
                rank_ballot=b,
                candidates_cast=candidates_cast,
                ranked_cands=ranked_cands,
                num_ballots=num_ballots,
            )

        df = self.__init_formatted_rank_df(
            rank_ballot_data=rank_ballot_data,
        )

        return df, tuple(candidates_cast), tuple(ranked_cands)

    def __validate_init_rank_df_params(self, df: pd.DataFrame) -> None:
        """
        Validate that the correct params were passed to the init method when constructing
        from a dataframe.

        Args:
            df (pd.DataFrame): Dataframe representation of ballots.

        Raises:
            ProfileError: A nonempty dataframe was supplied with max_ranking_length set to 0.
        """
        boiler_plate = "When providing a dataframe and no ballot list to the init method, "
        if len(df) == 0:
            return

        if self.max_ranking_length == 0:
            ranking_cols = [c for c in df.columns if c.startswith(RANKING_COLUMN_PREFIX)]
            if (
                not df[ranking_cols]
                .map(lambda cand_set: cand_set == frozenset({"~"}))
                .all(axis=None)
            ):
                raise ProfileError(
                    boiler_plate + "max_ranking_length must be provided and be non-zero."
                )

    def __validate_init_rank_df(self, df: pd.DataFrame) -> None:
        """
        Validate that the df passed to the init method is of valid type.

        Args:
            df (pd.DataFrame): Dataframe representation of ballots.

        Raises:
            ProfileError: A ranking column is missing, unexpected, or duplicated.
            ProfileError: Weight column is missing.
            ProfileError: Voter set column is missing.
            ProfileError: Index column is misformatted.

        """
        if WEIGHT_COLUMN not in df.columns:
            raise ProfileError(f"Weight column not in dataframe: {df.columns}")
        if VOTER_SET_COLUMN not in df.columns:
            raise ProfileError(f"Voter Set column not in dataframe: {df.columns}")
        if df.index.name != BALLOT_INDEX_NAME:
            raise ProfileError(f"Index not named 'Ballot Index': {df.index.name}")
        expected_columns = {
            f"{RANKING_COLUMN_PREFIX}{rank}" for rank in range(1, self.max_ranking_length + 1)
        }
        for rank in range(1, self.max_ranking_length + 1):
            column = f"{RANKING_COLUMN_PREFIX}{rank}"
            if column not in df.columns:
                raise ProfileError(f"Ranking column '{column}' not in dataframe: {df.columns}")

        unexpected_columns = set(df.columns) - expected_columns - {WEIGHT_COLUMN, VOTER_SET_COLUMN}
        if unexpected_columns:
            raise ProfileError(f"Unexpected columns in ranked dataframe: {unexpected_columns}")
        if not df.columns.is_unique:
            raise ProfileError("Ranked dataframe columns must be unique.")

    def __find_candidates_cast_from_init_rank_df(self, df: pd.DataFrame) -> tuple[Candidate, ...]:
        """
        Find candidates ranked on positive-weight dataframe rows, excluding tilde markers.

        Args:
            df (pd.DataFrame): Profile dataframe with ranking columns of candidate sets and weights.

        Returns:
            tuple[Candidate, ...]: Distinct candidates in pseudo-lexicographic order when names
                support sorting. Invalid names are retained for subsequent candidate validation.
        """

        mask = df[WEIGHT_COLUMN] > 0

        candidates_cast: set[Candidate] = set()

        ranking_cols = [c for c in df.columns if c.startswith(RANKING_COLUMN_PREFIX)]
        sets = df.loc[mask, ranking_cols].to_numpy().ravel()
        candidates_cast |= set().union(*sets)

        candidates_cast.discard("~")

        try:
            candidates_cast_list = sort_candidates_pseudo_lexicographically(candidates_cast)
        except TypeError:
            # catch when an invalid candidate is casted, defer error handling to validation
            candidates_cast_list = list(candidates_cast)

        return tuple(candidates_cast_list)

    def __find_ranked_candidates_from_init_rank_df(self, df: pd.DataFrame) -> tuple[Candidate, ...]:
        """
        Find candidates ranked on any dataframe row, including zero-weight rows, excluding tilde.

        Args:
            df (pd.DataFrame): Profile dataframe with ranking columns of candidate sets and weights.

        Returns:
            tuple[Candidate, ...]: Distinct candidates in pseudo-lexicographic order when names
                support sorting. Invalid names are retained for subsequent candidate validation.
        """
        ranking_cols = [c for c in df.columns if c.startswith(RANKING_COLUMN_PREFIX)]
        ranked_cands: set[Candidate] = set().union(*df[ranking_cols].to_numpy().ravel())

        ranked_cands.discard("~")

        try:
            return tuple(sort_candidates_pseudo_lexicographically(ranked_cands))
        except TypeError:
            # catch when an invalid candidate is ranked, defer error handling to validation
            return tuple(ranked_cands)

    def _init_from_rank_df(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, tuple[Candidate, ...], tuple[Candidate, ...]]:
        """
        Normalize a ranking dataframe and identify candidates on positive-weight rows and all rows.

        An empty dataframe resets the profile's maximum ranking length to zero.

        Args:
            df (pd.DataFrame): Profile dataframe with candidate-set ranking columns, shared columns,
                and an index named Ballot Index.

        Returns:
            tuple[pd.DataFrame, tuple[Candidate, ...], tuple[Candidate, ...]]: A copy with
                normalized ranking sets, candidates cast, and candidates on any row.
                Candidate-set IDs are encoded during matrix construction.

        Raises:
            ProfileError: Required construction parameters, columns, or the index name are invalid.
            TypeError: Ranking cells or candidate names have unsupported types.
            ValueError: Raw or normalized candidate names contain prohibited values or characters.
        """
        self.__validate_init_rank_df_params(df)
        self.__validate_init_rank_df(df)
        df = _normalize_rank_df_candidates(df, f"{type(self).__name__}.candidates_cast")
        candidates_cast = self.__find_candidates_cast_from_init_rank_df(df)
        ranked_cands = self.__find_ranked_candidates_from_init_rank_df(df)

        if len(df) == 0:
            self.max_ranking_length = 0

        return df, candidates_cast, ranked_cands

    def _find_max_ranking_length(self) -> int:
        """
        Resolve a zero ranking limit from the matrix, or retain the explicit limit.

        Returns:
            int: Maximum ranking length; zero for an empty matrix with no ranking positions.

        """
        if self.max_ranking_length == 0:
            return self._matrix.num_ranking_positions

        return self.max_ranking_length

    @cached_property
    def max_candidates_ranked(self) -> int:
        """
        The maximum number of candidates ranked on any ballot in the profile.

        Can be longer than max_ranking_length if a ballot has ties.
        E.g., a ballot that ranks two candidates tied for first and ranks no other candidates
        has length 1, but ranks 2 candidates in total.
        """
        return self._matrix.max_candidates_ranked()

    def get_ballot(self, row: int) -> RankBallot:
        """
        Materialize one ballot without constructing or caching the full ballot tuple.

        Args:
            row (int): Positional row index, with negative indices counted from the end.
                Source dataframe labels do not affect positional lookup.

        Returns:
            RankBallot: Ballot with the stored weight and voters, including zero-weight rows.

        Raises:
            IndexError: The row is outside the profile.
        """
        ranking = self._matrix.get_ranking(row)
        ballot_data = self._matrix.voter_weight_data
        voters = (
            ballot_data.voter_sets[row] if ballot_data.voter_sets is not None else EMPTY_VOTER_SET
        )
        return RankBallot(
            ranking=ranking or None, weight=ballot_data.weights[row], voter_set=voters
        )

    def iter_ballots(self) -> Iterator[RankBallot]:
        """
        Yield ballots in source row order without materializing or caching the full tuple.

        Yields:
            RankBallot: One ballot at a time, including zero-weight rows. Each iteration builds
                fresh ballot objects from the matrix; an existing ballot cache is not used.
        """
        for row in range(len(self._matrix)):
            yield self.get_ballot(row)

    @cached_property
    def ballots(self) -> tuple[RankBallot, ...]:
        """
        Materialize and cache ballots directly from matrix rows in source order.

        Returns:
            tuple[RankBallot, ...]: Ballots with weights and voters, including zero-weight rows.
        """
        return tuple(self.iter_ballots())

    def __add__(self, other) -> RankProfile:
        """
        Add two PreferenceProfiles by combining their ballot lists.
        """
        return _sum_rank_profiles([self, other])

    def __sub__(self, other) -> RankProfile:
        """
        Remove the ballots of another profile, matched by identical rankings.

        See ``subtract_profiles``: the result is grouped, and ballots whose weight is exhausted
        are removed. Voter sets of this profile are retained.

        Raises:
            ValueError: A subtracted weight cannot be represented exactly in this profile's
                weights.
        """
        return _subtract_rank_profiles(self, other)

    def map(
        self,
        row_transform_fn: RankRowTransformFn,
        per_voter_probability: float | Callable[[RankingRow], float] = 1.0,
        *,
        apply_by_ballot_type: bool = False,
        group_ballots: bool = True,
        rng: int | np.random.Generator | None = None,
    ) -> RankProfile:
        """
        Apply a function to each ranking in the profile with some probability.

        ``row_transform_fn`` is called as ``row_transform_fn(row, rng)``. ``row`` is the ranking
        given as a 1D array of candidate sets. ``rng`` is the random noise generator made from this
        call's ``rng``. A deterministic function still accepts ``rng`` but ignores it. To pass extra
        arguments to ``row_transform_fn``, curry them first.

        For example,
            profile.map(``functools.partial(row_transform_fn, candidate="A")``)

        You may edit and return the supplied row. If you return your own array, keep its contents
        stable until ``map()`` returns. If you reuse a work buffer, return ``buffer.copy()``.

        The ``row_transform_fn`` can be applied per ballot type or per voter. If
        ``apply_by_ballot_type`` is True, the profile's ballots are grouped by their rankings and
        the function is applied to each group. If False, the function is applied to each unit of
        weight in the profile where each unit of weight is one voter.

        ``per_voter_probability`` selects the voters to map, leaving the others unchanged.
        A probability of 1 maps every row including zero-weight ballots. A probability of 0 returns
        the profile unchanged. Otherwise, each voter is selected independently with the given
        probability. If a row's voter set is non-empty, the voter sets will be partitioned into
        selected and unselected voters.

        Mapped rankings only need to form a valid profile. ``max_ranking_length`` will be the
        length of the longest ranking within the profile after mapping, accounting for ties.
        Candidate(s) added by ``row_transform_fn`` are appended to the profile's candidates.

        Args:
            row_transform_fn (RankRowTransformFn): Function applied to each selected ranking of the
                profile.
            per_voter_probability (float | Callable[[NDArray], float], optional): Probability that
                each voter is mapped. A float applies to all voters. A callable is evaluated once
                per ranking row. Defaults to 1.0.
            apply_by_ballot_type (bool, optional): Applies ``row_transform_fn`` once per unique
                ranking rather than once per voter. Defaults to False.
            group_ballots (bool, optional): Whether to group the resulting profile by ballot type.
                Defaults to True.
            rng (int | np.random.Generator, optional): Seed or generator for voter selection,
                voter set sampling, and ``row_transform_fn``. Defaults to None.

        Returns:
            RankProfile: The transformed profile, including unselected voters.

        Raises:
            TypeError: Scalar probability is not a real number.
            ValueError: Scalar probability lies outside [0, 1], or the probability function returns
                a value outside [0, 1].
            TypeError: The result adds a candidate that is a boolean, or is not a string or integer.
            ValueError: The function adds an invalid candidate name, such as "~", a name containing
                ":", or a negative integer.
            ProfileError: The result adds a name reserved for ranking columns.
            ValueError: The result adds an unnormalized candidate name with surrounding whitespace.
            ValueError: Profile has non-integral weights when voters are sampled or
                ``apply_by_ballot_type`` is False.
            ValueError: A row's non-empty voter set does not match its weight when voters are
                sampled or ``apply_by_ballot_type`` is False.
            TransformContractError: ``row_transform_fn`` is not a function that accepts ``row``
                and ``rng``.
            TransformContractError: ``row_transform_fn`` returns a ranking that is not a sequence of
                candidate sets.
            ValueError: A mapped ranking has an invalid candidate set or tilde following a candidate
                set.
        """

        _validate_row_transform_fn(row_transform_fn)

        if not callable(per_voter_probability):
            if isinstance(per_voter_probability, bool) or not isinstance(
                per_voter_probability, Real
            ):
                raise TypeError(
                    "per_voter_probability must be a real number, received"
                    f" {type(per_voter_probability)}."
                )
            if not 0 <= float(per_voter_probability) <= 1:
                raise ValueError(
                    f"per_voter_probability must lie in [0, 1], received {per_voter_probability}."
                )

        if len(self._matrix) == 0 or per_voter_probability == 0:
            return self

        if (per_voter_probability != 1) or not apply_by_ballot_type:
            _validate_one_voter_per_unit_weight(self._matrix)

        rng = np.random.default_rng(rng)

        if per_voter_probability == 1:
            selected_matrix, unselected_matrix = self._matrix, None
        else:
            int_weights = _int_weights(self._matrix.voter_weight_data)
            probabilities = (
                [per_voter_probability(ranking) for ranking in self._matrix.get_ranking_array()]
                if callable(per_voter_probability)
                else per_voter_probability
            )
            try:
                probability_array = np.asarray(probabilities, dtype=np.float64)
                if callable(per_voter_probability) and probability_array.shape != (
                    len(self._matrix),
                ):
                    raise ValueError(
                        "per_voter_probability must return a real number that lies in [0,1] for"
                        " every ballot. Check your per_voter_probability callable."
                    )
                weight_selected = rng.binomial(int_weights, probability_array)
            except (TypeError, ValueError) as error:
                raise type(error)(
                    "per_voter_probability must return a real number that lies in [0,1] for every"
                    " ballot. Check your per_voter_probability callable."
                ) from error
            selected_matrix, unselected_matrix = self._matrix._apply_bin_mask(
                weight_selected, rng_func=rng
            )

        if apply_by_ballot_type:
            selected_matrix = selected_matrix.group_ballots()
        else:
            selected_matrix = selected_matrix._split_into_unit_weight_rows()

        # The matrix keeps these validated frozensets alive throughout the map.
        source_set_ids = {id(cand_set) for cand_set in selected_matrix.cand_sets}
        transformed_rankings = [
            _validate_ranking(
                row_transform_fn(ranking, rng), selected_matrix, ranking_idx, source_set_ids
            )
            for ranking_idx, ranking in enumerate(selected_matrix.get_ranking_array())
        ]
        transformed_matrix = _build_rank_matrix(transformed_rankings, selected_matrix)

        if unselected_matrix is not None and len(unselected_matrix):
            max_ranking_length = max(
                unselected_matrix.num_ranking_positions, transformed_matrix.num_ranking_positions
            )
            result_matrix = _concatenate_rank_matrices(
                [unselected_matrix, transformed_matrix],
                transformed_matrix.candidates,
                max_ranking_length,
            )
        else:
            result_matrix = transformed_matrix

        # a valid profile needs valid candidate names, so names added by the transform are checked
        existing_cands = set(self.candidates)
        new_cands = [cand for cand in result_matrix.candidates if cand not in existing_cands]
        if new_cands:
            _validate_candidate_names(
                new_cands, "the candidates added by row_transform_fn", require_stripped_names=True
            )

        if group_ballots:
            result_matrix = result_matrix.group_ballots()

        return RankProfile._from_matrix(
            result_matrix, max_ranking_length=result_matrix.num_ranking_positions
        )

    def transform(
        self,
        profile_transform: ProfileTransform[RankMatrix],
        per_voter_probability: float | Callable[[RankingRow], float] = 1.0,
        *,
        group_ballots: bool = True,
        rng: int | np.random.Generator | None = None,
    ) -> RankProfile:
        """
        Apply a ProfileTransform to the profile's matrix with some probability.

        ``profile_transform`` is called as ``profile_transform.transform_matrix(matrix, rng)``.
        ``matrix`` is the RankMatrix of the selected voters' rankings. ``rng`` is the random noise
        generator made from this call's ``rng``. See
        :class:`~votekit.pref_profile.profile_transform.ProfileTransform` for how transformed
        and unselected rows are combined.

        ``per_voter_probability`` selects the voters to transform, leaving the others unchanged.
        A probability of 1 transforms every ballot including zero-weight ballots. A probability of
        0 returns the profile unchanged. Otherwise, each voter is selected independently with the
        given probability. If a row's voter set is non-empty, the voter sets will be partitioned
        into selected and unselected voters.

        Transformed rankings only need to form a valid profile. ``max_ranking_length`` will be the
        length of the longest ranking within the profile after transforming, accounting for ties.
        Candidate(s) added by ``profile_transform`` are appended to the profile's candidates.

        Args:
            profile_transform (ProfileTransform[RankMatrix]): Transform applied to the selected
                voters' rankings.
            per_voter_probability (float | Callable[[NDArray], float], optional): Probability that
                each voter is transformed. A float applies to all voters. A callable is evaluated
                once per ranking row. Defaults to 1.0.
            group_ballots (bool, optional): Whether to group the resulting profile by ballot type.
                Defaults to True.
            rng (int | np.random.Generator, optional): Seed or generator for voter selection,
                voter set sampling, and ``profile_transform``. Defaults to None.

        Returns:
            RankProfile: The transformed profile, including unselected voters.

        Raises:
            TypeError: Scalar probability is not a real number.
            ValueError: Scalar probability lies outside [0, 1], or the probability function returns
                a value outside [0, 1].
            TypeError: The result adds a candidate that is a boolean, or is not a string or integer.
            ValueError: The transform adds an invalid candidate name, such as "~", a name
                containing ":", or a negative integer.
            ProfileError: The result adds a name reserved for ranking columns.
            ValueError: The result adds an unnormalized candidate name with surrounding whitespace.
            ValueError: The result has duplicate candidates.
            ValueError: Profile has non-integral weights when voters are sampled.
            ValueError: A row's non-empty voter set does not match its weight when voters are
                sampled.
            ProfileError: The transformed weights cannot be combined with the profile's weights.
            TransformContractError: ``profile_transform`` is not a ProfileTransform instance, or
                does not return a RankMatrix.
        """
        _validate_profile_transform(profile_transform)

        if not callable(per_voter_probability):
            if isinstance(per_voter_probability, bool) or not isinstance(
                per_voter_probability, Real
            ):
                raise TypeError(
                    "per_voter_probability must be a real number, received"
                    f" {type(per_voter_probability)}."
                )
            if not 0 <= float(per_voter_probability) <= 1:
                raise ValueError(
                    f"per_voter_probability must lie in [0, 1], received {per_voter_probability}."
                )

        if len(self._matrix) == 0 or per_voter_probability == 0:
            return self

        if per_voter_probability != 1:
            _validate_one_voter_per_unit_weight(self._matrix)

        rng = np.random.default_rng(rng)

        if per_voter_probability == 1:
            selected_matrix, unselected_matrix = self._matrix, None
        else:
            int_weights = _int_weights(self._matrix.voter_weight_data)
            probabilities = (
                [per_voter_probability(ranking) for ranking in self._matrix.get_ranking_array()]
                if callable(per_voter_probability)
                else per_voter_probability
            )
            try:
                probability_array = np.asarray(probabilities, dtype=np.float64)
                if callable(per_voter_probability) and probability_array.shape != (
                    len(self._matrix),
                ):
                    raise ValueError(
                        "per_voter_probability must return a real number that lies in [0,1] for"
                        " every ballot. Check your per_voter_probability callable."
                    )
                weight_selected = rng.binomial(int_weights, probability_array)
            except (TypeError, ValueError) as error:
                raise type(error)(
                    "per_voter_probability must return a real number that lies in [0,1] for every"
                    " ballot. Check your per_voter_probability callable."
                ) from error
            selected_matrix, unselected_matrix = self._matrix._apply_bin_mask(
                weight_selected, rng_func=rng
            )

        transformed_matrix = profile_transform.transform_matrix(selected_matrix, rng)
        if not isinstance(transformed_matrix, RankMatrix):
            raise TransformContractError(
                f"profile_transform must return a RankMatrix, got {type(transformed_matrix)}."
            )
        # RankMatrix constructor has validated the matrix except for max_candidates_ranked
        if transformed_matrix.has_ties().any():
            max_candidates_ranked = transformed_matrix.max_candidates_ranked()
            if max_candidates_ranked > transformed_matrix.num_ranking_positions:
                transformed_matrix = transformed_matrix._pad_rankings(max_candidates_ranked)

        # the profile is already valid, so only the candidates profile_transform returns are checked
        if len(set(transformed_matrix.candidates)) != len(transformed_matrix.candidates):
            raise ValueError(
                "Candidates must be unique. Two or more candidates have the same identity after"
                " transform."
            )

        # validate candidates on zero-weight ballots and candidates added by profile_transform.
        table_cands = [cand for cand_set in transformed_matrix.cand_sets[2:] for cand in cand_set]
        cands_to_check = (*transformed_matrix.candidates, *table_cands)
        _validate_candidate_names(
            cands_to_check, "the candidates added by profile_transform", require_stripped_names=True
        )

        transformed_matrix._validate_candidate_sets(transformed_matrix.cand_sets)

        if unselected_matrix is not None and len(unselected_matrix):
            existing_cands = set(self.candidates)
            candidates = self.candidates + tuple(
                cand for cand in transformed_matrix.candidates if cand not in existing_cands
            )
            max_ranking_length = max(
                unselected_matrix.num_ranking_positions,
                transformed_matrix.num_ranking_positions if len(transformed_matrix) else 0,
            )
            result_matrix = _concatenate_rank_matrices(
                [unselected_matrix, transformed_matrix], candidates, max_ranking_length
            )
        else:
            result_matrix = transformed_matrix

        if group_ballots:
            result_matrix = result_matrix.group_ballots()
        return RankProfile._from_matrix(
            result_matrix, max_ranking_length=result_matrix.num_ranking_positions
        )

    def where(self, row: pd.Series) -> pd.Index:
        """
        Find the ballots with a ranking, by their Ballot Index.

        Args:
            row (pd.Series): A row of ``to_df()``, or any mapping from the ranking columns to sets
                or frozensets of candidates, including trailing ``frozenset({"~"})`` padding. Other
                entries, such as Weight and Voter Set, are ignored.

        Returns:
            pd.Index: Ballot Index of each ballot with exactly this ranking, in profile order.

        Raises:
            KeyError: ``row`` lacks one of the profile's ranking columns.
            TypeError: A ranking entry is not a set or frozenset.
        """
        ranking = [row[column] for column in self._matrix.ranking_columns]
        if any(not isinstance(cand_set, (set, frozenset)) for cand_set in ranking):
            raise TypeError("ranking entries must be sets or frozensets of candidates.")

        # the matrix compares candidate-set IDs, so the ranking is encoded with its table here
        cand_set_to_id = {
            cand_set: cand_set_id for cand_set_id, cand_set in self._matrix.iter_candidate_sets()
        }
        ranking_ids = [cand_set_to_id.get(frozenset(cand_set)) for cand_set in ranking]
        if None in ranking_ids:
            row_idxs = np.empty(0, dtype=np.intp)
        else:
            row_idxs = self._matrix.where(np.array(ranking_ids, dtype=np.intp))

        ballot_index = self._matrix.voter_weight_data.ballot_index
        labels = row_idxs if ballot_index is None else ballot_index[row_idxs]
        return pd.Index(labels, name=BALLOT_INDEX_NAME)

    def group_ballots(self) -> RankProfile:
        """
        Combine equal rankings in first-appearance order, summing weights and unioning voters.

        Declared candidates and the ranking limit are preserved. Ballot indices reset to a
        default index. Fraction sums remain exact; float sums use NumPy accumulation.

        Returns:
            RankProfile: New profile with one ballot per distinct ranking.

        Raises:
            ProfileError: A grouped floating-point weight overflows to a nonfinite value.
        """
        return RankProfile._from_matrix(
            self._matrix.group_ballots(),
            max_ranking_length=self.max_ranking_length,
        )

    def copy(self) -> RankProfile:
        """
        Returns a shallow copy of the immutable RankProfile.

        Returns:
            RankProfile: New RankProfile object
        """
        return RankProfile._from_matrix(
            self._matrix,
            max_ranking_length=self.max_ranking_length,
        )

    def __eq__(self, other):
        if not isinstance(other, RankProfile):
            return False

        if self.max_ranking_length != other.max_ranking_length:
            return False

        return super().__eq__(other)

    def __str__(self) -> str:
        repr_str = "RankProfile\n"
        repr_str += f"Maximum ranking length: {self.max_ranking_length}\n"

        repr_str += (
            f"Candidates: {self.candidates}\n"
            f"Candidates who received votes: {self.candidates_cast}\n"
            f"Total number of Ballot objects: {self.num_ballots}\n"
            f"Total weight of Ballot objects: {self.total_ballot_wt}\n"
        )

        return repr_str

    __repr__ = __str__

    def __to_rank_csv_header(
        self, candidate_mapping: dict[Candidate, str], include_voter_set: bool
    ) -> list[list]:
        """
        Construct the header rows for the PrefProfile a custom CSV format.

        Args:
            candidate_mapping (dict[Candidate, str]): Mapping of candidate to ID.
                Candidates can be strings, integers, or mix of both.
            include_voter_set (bool): Whether or not to include the voter set of each
                ballot.
        """
        header = [
            ["VoteKit RankProfile", "v2"],
            ["Candidates"],
            [
                f"({str(c)}:{type(c).__name__}:{cand_label})"
                for c, cand_label in candidate_mapping.items()
            ],
        ]
        header += [["Max Ranking Length"], [str(self.max_ranking_length)]]
        header += [["Includes Voter Set"], [str(include_voter_set)]]
        header += [["="] * 10]

        return header

    def __to_rank_csv_ranking_list(
        self, rank_ballot: RankBallot, candidate_mapping: dict[Candidate, str]
    ) -> list:
        """
        Create the list of ranking data for a ballot in the profile.

        Args:
            rank_ballot (RankBallot): Ballot.
            candidate_mapping (dict[Candidate, str]): Mapping candidate names to IDs.
                Candidates can be strings, integers, or mix of both.

        """
        assert self.max_ranking_length is not None

        if rank_ballot.ranking is not None:
            ranking_list = [
                (
                    set([candidate_mapping[c] for c in cand_set])
                    if cand_set != EMPTY_CANDIDATE_SET
                    else "{}"
                )
                for cand_set in rank_ballot.ranking
            ]
            if len(ranking_list) != self.max_ranking_length:
                ranking_list += [""] * (self.max_ranking_length - len(ranking_list))

            return ranking_list

        return [""] * self.max_ranking_length

    def __to_rank_csv_ballot_row(
        self,
        ballot: RankBallot,
        include_voter_set: bool,
        candidate_mapping: dict[Candidate, str],
        weight_precision: int,
    ) -> list[list]:
        """
        Create the row for a ballot in the profile.

        Args:
            ballot (Ballot): Ballot.
            include_voter_set (bool): Whether or not to include the voter set of each
                ballot.
            candidate_mapping (dict[Candidate, int]): Mapping candidate names to
                integers. Candidates can be strings, integers, or mix of both.
            weight_precision (int): Number of decimals to round float weights to.

        """
        row = self.__to_rank_csv_ranking_list(ballot, candidate_mapping)
        row += ["&"]

        row += [round(ballot.weight, weight_precision), "&"]

        if include_voter_set:
            row += [v for v in sorted(ballot.voter_set)]

        return row

    def __to_rank_csv_data_column_names(
        self, include_voter_set: bool, candidate_mapping: dict[Candidate, str]
    ) -> list:
        """
        Create the data column header.

        Args:
            include_voter_set (bool): Whether or not to include the voter set of each
                ballot.
            candidate_mapping (dict[Candidate, str]): Maps candidate names to
                prefixes. Candidates can be strings, integers, or mix of both.
        """
        data_col_names = list(self._matrix.ranking_columns)
        # NOTE: CSV layout puts Weight before Voter Set, the reverse of df. CSV does not affect the
        # df column order. Don't reorder here: from_csv reads Weight by position, so existing CSVs
        # will break if the order is changed.
        data_col_names += ["&", WEIGHT_COLUMN, "&"]

        if include_voter_set:
            data_col_names += [VOTER_SET_COLUMN]

        return data_col_names

    def to_csv(
        self,
        fpath: str | PathLike | Path | None = None,
        include_voter_set: bool = False,
        weight_precision: int = 2,
    ) -> str | None:
        """
        Saves PreferenceProfile to a custom CSV format.

        Args:
            fpath (str | PathLike | Path | None, optional): Path to the saved csv. If None,
                returns the CSV content as a string instead of writing to disk. Defaults to None.
            include_voter_set (bool, optional): Whether or not to include the voter set of each
                ballot. Defaults to False.
            weight_precision (int): Number of decimals to round float weights to. Defaults to 2.

        Returns:
            str | None: The CSV content as a string when ``fpath`` is None, otherwise None.

        Raises:
            ProfileError: Cannot write a profile with no ballots to a csv.
            ValueError: File path must be provided.
        """
        if fpath is not None and str(fpath) == "":
            raise ValueError("File path must be provided.")

        if len(self.ballots) == 0:
            raise ProfileError("Cannot write a profile with no ballots to a csv.")

        if self._matrix.voter_weight_data.has_fraction_weights:
            raise ValueError(
                "RankProfile CSV does not support rational weights. Convert a copied profile "
                "to float first if a lossy export is acceptable."
            )

        candidate_mapping = {c: str(i) for i, c in enumerate(self.candidates)}

        header = self.__to_rank_csv_header(candidate_mapping, include_voter_set)
        data_col_names = self.__to_rank_csv_data_column_names(include_voter_set, candidate_mapping)
        ballot_rows = [
            self.__to_rank_csv_ballot_row(b, include_voter_set, candidate_mapping, weight_precision)
            for b in self.ballots
        ]
        rows = header + [data_col_names] + ballot_rows

        if fpath is None:
            sio = io.StringIO(newline="")
            writer = csv.writer(sio)
            writer.writerows(rows)
            return sio.getvalue()

        with open(
            str(fpath),
            "w",
            newline="",
            encoding="utf-8",
        ) as csvfile:
            writer = csv.writer(csvfile)
            writer.writerows(rows)
        return None

    @classmethod
    def from_csv(cls, fpath: str | PathLike | Path) -> Self:
        """
        Load a ranked profile from the CSV format produced by ``to_csv``.

        Args:
            fpath (str | PathLike | Path): Path to csv.

        Returns:
            Self: Profile constructed using the class this method is called on.

        Raises:
            ValueError: If csv is improperly formatted for VoteKit.
            ProfileError: If the loaded ballots or candidates violate profile constraints.

        """
        with open(str(fpath), "r") as file:
            reader = csv.reader(file)
            csv_data = list(reader)

        _validate_rank_csv_format(csv_data)

        (
            inv_candidate_mapping,
            max_ranking_length,
            includes_voter_set,
            break_indices,
        ) = _parse_profile_data_from_rank_csv(csv_data)

        ballots = [
            _parse_ballot_from_rank_csv(
                row,
                includes_voter_set,
                break_indices,
                inv_candidate_mapping,
            )
            for row in csv_data[9:]
        ]

        return cls(
            ballots=tuple(ballots),
            candidates=tuple(inv_candidate_mapping.values()),
            max_ranking_length=max_ranking_length,
        )

    # Need the classmethod so that CleanedRankProfile returns a CleanedRankProfile instance
    @classmethod
    def _from_matrix(cls, matrix: RankMatrix, *, max_ranking_length: int) -> Self:
        """
        Create a frozen profile from a matrix, bypassing ballot or df parsing.

        Subclass factories must attach any additional state before returning the profile.

        Args:
            matrix (RankMatrix): Validated matrix whose candidates become the profile's
                candidates.
            max_ranking_length (int): Must equal the matrix's number of ranking columns. Stored
                ballots must already rank no more distinct candidates than max_ranking_length.

        Returns:
            Self: Profile of the requested class with initialized matrix-derived attributes.

        Raises:
            ValueError: max_ranking_length differs from the number of ranking columns.
        """

        if len(matrix.ranking_columns) != max_ranking_length:
            raise ValueError(
                "max_ranking_length must be equivalent to number of ranking columns in"
                f" matrix, got {max_ranking_length}, expected"
                f" {len(matrix.ranking_columns)}."
            )

        profile = object.__new__(cls)
        profile._matrix = matrix
        profile.candidates = matrix.candidates
        profile.max_ranking_length = max_ranking_length
        profile.candidates_cast = tuple(
            sort_candidates_pseudo_lexicographically(matrix.get_candidates_cast())
        )

        profile._finalize_profile()
        return profile

    def to_matrix(self) -> RankMatrix:
        """
        Returns a deep copy of the RankMatrix representation of the RankProfile.

        Returns:
            RankMatrix: A RankMatrix object.
        """
        return self._matrix.copy()

    def _with_weights(self, weights: NDArray) -> RankProfile:
        """
        Replace ballot weights while sharing immutable rankings, voters, and index labels.

        A profile's candidates_cast can change if the new weights change which candidates received
        votes, but the profile's candidates remain the same.

        Args:
            weights (NDArray): One replacement weight per ballot, in source row order.

        Returns:
            RankProfile: Plain rank profile with owned weights, the same candidates, and recomputed
                totals and candidates cast.

        Raises:
            ProfileError: Replacement weights are invalid.
        """
        new_matrix = self._matrix.with_weights(weights)
        return RankProfile._from_matrix(new_matrix, max_ranking_length=self.max_ranking_length)
