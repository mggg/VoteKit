from __future__ import annotations

import csv
import io
from collections.abc import Callable, Iterator, Sequence
from functools import cached_property
from numbers import Real
from os import PathLike
from pathlib import Path
from typing import Self, cast

import numpy as np
import pandas as pd

from votekit._df_schema import (
    BALLOT_INDEX_NAME,
    VOTER_SET_COLUMN,
    WEIGHT_COLUMN,
)
from votekit.ballot import Ballot, ScoreBallot
from votekit.constants import EMPTY_VOTER_SET
from votekit.exceptions import ProfileError, TransformContractError
from votekit.pref_profile.csv_utils import (
    _parse_ballot_from_score_csv,
    _parse_profile_data_from_score_csv,
    _validate_score_csv_format,
)
from votekit.pref_profile.pref_profile._candidate_names import _normalize_unique_candidates
from votekit.pref_profile.pref_profile.preference_profile import PreferenceProfile
from votekit.pref_profile.profile_matrix import ScoreMatrix
from votekit.pref_profile.profile_matrix.score_matrix import _concatenate_score_matrices
from votekit.pref_profile.profile_transform.protocol import (
    ProfileTransform,
    ScoreRowTransformFn,
    ScoresRow,
)
from votekit.pref_profile.profile_transform.transform import (
    _build_score_matrix,
    _validate_profile_transform,
    _validate_row_transform_fn,
    _validate_scores,
)
from votekit.pref_profile.profile_transform.transform_utils import (
    _int_weights,
    _validate_one_voter_per_unit_weight,
)
from votekit.pref_profile.utils import _subtract_score_profiles, _sum_score_profiles
from votekit.types import Candidate, Numeric
from votekit.utils import _validate_candidate_names, sort_candidates_pseudo_lexicographically


def _normalize_score_df_candidates(
    df: pd.DataFrame, context: str = "score columns"
) -> pd.DataFrame:
    """
    Normalize score-column names without modifying the supplied dataframe.

    Args:
        df (pd.DataFrame): Dataframe with candidate-labelled score columns and shared columns.
        context (str, optional): Source name used in validation errors. Defaults to "score columns".

    Returns:
        pd.DataFrame: Copy with normalized candidate-column names in their original order.

    Raises:
        ProfileError: Normalized score names collide with each other or a shared column name.
        TypeError: A candidate column has an unsupported label type.
        ValueError: A normalized label contains a prohibited value or character.
    """
    shared_columns = {WEIGHT_COLUMN, VOTER_SET_COLUMN}
    score_columns = [column for column in df.columns if column not in shared_columns]
    normalized_columns = _normalize_unique_candidates(score_columns, context)
    if shared_columns.intersection(normalized_columns):
        raise ProfileError("Candidate names cannot normalize to reserved dataframe column names.")

    column_mapping = dict(zip(score_columns, normalized_columns, strict=True))
    return df.rename(columns=column_mapping)


class ScoreProfile(PreferenceProfile[ScoreMatrix, ScoreBallot]):
    """
    Store scored ballots with nonnegative scores and matrix-owned storage.

    Unscored candidates receive a score of zero; explicit zeros remain scored entries. Both
    denote a candidate that received zero points so they are not distinguished. Every candidate
    has a score column, so a ballot read from the profile has a score for every candidate,
    including zeros. Candidates contains every candidate on a ballot regardless of weight or
    score, but candidates_cast contains only candidates with positive scores on positive-weight
    ballots.

    Construction raises ValueError for negative scores, including scores on zero-weight ballots;
    election-specific limits are validated separately.

    This specializes PreferenceProfile with ScoreMatrix and ScoreBallot. Even an empty profile
    has a score matrix. Its max_ranking_length attribute is always None.

    Candidate names and ballot structure are validated regardless of weight.

    Args:
        ballots (Sequence[Ballot], optional): Scored ballots. Other ballot types are rejected.
            Defaults to empty tuple.
        candidates (Sequence[Candidate], optional): Declared candidates. Defaults to empty tuple,
            which infers candidates from all ballots. Required for a nonempty dataframe.
        max_ranking_length (int | None, optional): Unused compatibility argument. Defaults to None.
        df (pd.DataFrame, optional): Score ballot dataframe, supplied instead of ballots.
            Defaults to an empty dataframe.
    """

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
    ):
        for index, ballot in enumerate(ballots):
            if not isinstance(ballot, ScoreBallot):
                raise ProfileError(
                    f"ScoreProfile requires ScoreBallots; ballot at index {index} "
                    f"is {type(ballot).__name__}."
                )

        self.candidates = _normalize_unique_candidates(
            candidates, f"{type(self).__name__}.candidates"
        )

        if df.equals(pd.DataFrame()):
            score_df, self.candidates_cast, scored_cands = self._init_from_score_ballots(
                cast(Sequence[ScoreBallot], ballots)
            )

        else:
            score_df, self.candidates_cast, scored_cands = self._init_from_score_df(df)

        if self.candidates == tuple():
            self.candidates = _normalize_unique_candidates(
                scored_cands, f"{type(self).__name__}.candidates"
            )

        self._validate_candidates()

        self._matrix = ScoreMatrix.from_df(score_df, self.candidates)
        candidates_with_positive_scores = self._matrix.get_candidates_cast()
        self.candidates_cast = tuple(
            candidate
            for candidate in self.candidates_cast
            if candidate in candidates_with_positive_scores
        )

        self.max_ranking_length = None
        self._finalize_profile()

    def __update_ballot_scores_data(
        self,
        score_ballot_data: dict[str | int, list],
        idx: int,
        ballot: ScoreBallot,
        candidates_cast: list[Candidate],
        num_ballots: int,
        seen_candidates: list[Candidate],
    ) -> None:
        """
        Update the score data from a ballot.

        Args:
            score_ballot_data (dict[str | int, list]): Per-column ballot lists, updated in place.
                Dictionary keys represent the column names.
            idx (int): Index of ballot.
            ballot (ScoreBallot): Ballot.
            candidates_cast (list[Candidate]): Candidates cast, updated in place.
                Only positive-weight ballots contribute. Names can be strings or integers.
            num_ballots (int): Total number of ballots.
            seen_candidates (list[Candidate]): Encountered candidates, updated in place.
                Starts with declared candidates and appends new candidates in encounter order.
        """
        if ballot.scores is None:
            return

        for c, score in ballot.scores.items():
            if self.candidates and c not in self.candidates:
                raise ProfileError(
                    f"Candidate {c} found in ballot {ballot} but not in "
                    f"candidate list {self.candidates}."
                )
            if c not in seen_candidates:
                seen_candidates.append(c)
            if ballot.weight > 0 and c not in candidates_cast:
                candidates_cast.append(c)
            if c not in score_ballot_data:
                score_ballot_data[c] = [0.0] * num_ballots
            score_ballot_data[c][idx] = score

    def __update_score_ballot_data_attrs(
        self,
        score_ballot_data: dict[str | int, list],
        idx: int,
        ballot: ScoreBallot,
        candidates_cast: list[Candidate],
        num_ballots: int,
        seen_candidates: list[Candidate],
    ) -> None:
        """
        Update all ballot data from a ballot.

        Args:
            score_ballot_data (dict[Candidate, list]): Per-column ballot lists, updated in place.
                Dictionary keys represent the column names.
                Candidates can be strings, integers, or mix of both.
            idx (int): Index of ballot.
            ballot (ScoreBallot): Ballot.
            candidates_cast (list[Candidate]): Candidates cast, updated in place.
                Only positive-weight ballots contribute. Names can be strings or integers.
            num_ballots (int): Total number of ballots.
            seen_candidates (list[Candidate]): Candidates encountered so far, in column order.
        """
        score_ballot_data[WEIGHT_COLUMN][idx] = ballot.weight

        if ballot.voter_set != EMPTY_VOTER_SET:
            score_ballot_data[VOTER_SET_COLUMN][idx] = ballot.voter_set

        if ballot.scores is not None:
            self.__update_ballot_scores_data(
                score_ballot_data=score_ballot_data,
                idx=idx,
                ballot=ballot,
                candidates_cast=candidates_cast,
                num_ballots=num_ballots,
                seen_candidates=seen_candidates,
            )

    def __init_score_ballot_data(
        self, ballots: Sequence[ScoreBallot]
    ) -> tuple[int, dict[str | int, list]]:
        """
        Create the ballot data objects.

        Args:
            ballots (Sequence[ScoreBallot]): Ballots in dataframe row order.

        Returns:
            tuple[int, dict[str | int, list]]: Ballot count and allocated column lists.
                Declared candidate columns begin with 0 for unscored entries.
        """
        num_ballots = len(ballots)

        score_ballot_data: dict[str | int, list] = {
            WEIGHT_COLUMN: [np.nan] * num_ballots,
            VOTER_SET_COLUMN: [set()] * num_ballots,
        }

        if self.candidates != tuple():
            score_ballot_data.update({cand: [0.0] * num_ballots for cand in self.candidates})

        return num_ballots, score_ballot_data

    def __init_formatted_score_df(
        self,
        score_ballot_data: dict[str | int, list],
        candidates_cast: list[Candidate],
        seen_candidates: list[Candidate],
    ) -> pd.DataFrame:
        """
        Create a pandas dataframe from the ballot data.

        Args:
            score_ballot_data (dict[str | int, list]): Per-column ballot lists keyed by candidate or
                shared-column name.
            candidates_cast (list[Candidate]): Candidates on positive-weight ballots.
                Candidates can be strings, integers, or mix of both.
            seen_candidates (list[Candidate]): Candidates in column order.
                Candidates can be strings, integers, or mix of both.

        Returns:
            pd.DataFrame: Candidate-labelled scores, followed by Voter Set and Weight.
                Columns follow declared candidate order, or pseudo-lexicographic order when
                candidates are inferred from ballots.
        """
        df = pd.DataFrame(score_ballot_data)
        temp_col_order = [
            VOTER_SET_COLUMN,
            WEIGHT_COLUMN,
        ]

        col_order = list(seen_candidates) + temp_col_order

        if self.candidates == tuple():
            remaining_cands = set(candidates_cast) - set(df.columns)
            empty_df_cols = np.zeros((len(df), len(remaining_cands)))
            df[list(remaining_cands)] = empty_df_cols
            col_order = (
                list(sort_candidates_pseudo_lexicographically(seen_candidates)) + temp_col_order
            )

        df = df.loc[:, col_order]
        df.index.name = BALLOT_INDEX_NAME
        return df

    def _init_from_score_ballots(
        self, ballots: Sequence[ScoreBallot]
    ) -> tuple[pd.DataFrame, tuple[Candidate, ...], tuple[Candidate, ...]]:
        """
        Build candidate-labelled score rows and collect candidates from ballots.

        Args:
            ballots (Sequence[ScoreBallot]): Ballots in the order their rows should appear.

        Returns:
            tuple[pd.DataFrame, tuple[Candidate, ...], tuple[Candidate, ...]]: Score dataframe,
                candidates cast, and candidates on any ballot. Declared candidate order is retained;
                otherwise columns use pseudo-lexicographic order.

        Raises:
            ProfileError: A ballot scores a candidate outside an explicitly supplied candidate list.
        """
        # `score_ballot_data` sends {Weight, Voter Set} keys to a list to be
        # indexed in the same order as the output df containing information
        # for each ballot. So ballot_data[<weight>][<index>] is the weight value for
        # the ballot at index <index> in the df.
        num_ballots, score_ballot_data = self.__init_score_ballot_data(ballots)

        candidates_cast: list[Candidate] = []
        seen_candidates: list[Candidate] = list(self.candidates)

        for i, b in enumerate(ballots):
            self.__update_score_ballot_data_attrs(
                score_ballot_data=score_ballot_data,
                idx=i,
                ballot=b,
                candidates_cast=candidates_cast,
                num_ballots=num_ballots,
                seen_candidates=seen_candidates,
            )

        df = self.__init_formatted_score_df(
            score_ballot_data=score_ballot_data,
            candidates_cast=candidates_cast,
            seen_candidates=seen_candidates,
        )
        return df, tuple(candidates_cast), tuple(seen_candidates)

    def __validate_init_score_df_params(self, df: pd.DataFrame) -> None:
        """
        Validate that the correct params were passed to the init method when constructing
        from a dataframe.

        Args:
            df (pd.DataFrame): Dataframe representation of ballots.

        Raises:
            ProfileError: Candidates were not provided for a nonempty dataframe.
        """
        boiler_plate = "When providing a dataframe and no ballot list to the init method, "
        if len(df) == 0:
            return

        if self.candidates == tuple():
            raise ProfileError(boiler_plate + "candidates must be provided.")

    def __validate_init_score_df(self, df: pd.DataFrame) -> None:
        """
        Validate shared columns and the index before normalizing score-column names.

        Args:
            df (pd.DataFrame): Dataframe representation of ballots.

        Raises:
            ProfileError: Weight or voter-set columns are missing, or the index name is invalid.

        """
        if WEIGHT_COLUMN not in df.columns:
            raise ProfileError(f"Weight column not in dataframe: {df.columns}")
        if VOTER_SET_COLUMN not in df.columns:
            raise ProfileError(f"Voter Set column not in dataframe: {df.columns}")
        if df.index.name != BALLOT_INDEX_NAME:
            raise ProfileError(f"Index not named 'Ballot Index': {df.index.name}")

    def __find_candidates_cast_from_init_score_df(self, df: pd.DataFrame) -> tuple[Candidate, ...]:
        """
        Compute which candidates received votes from the df and set the candidates_cast and
        candidates attr.

        Args:
            df (pd.DataFrame): Dataframe representation of ballots.

        Returns:
            tuple[str | int]: Candidates cast.
        """

        mask = df[WEIGHT_COLUMN] > 0

        candidates_cast: set[Candidate] = set()
        cand_cols = df.columns.difference([VOTER_SET_COLUMN, WEIGHT_COLUMN])
        positive = df.loc[mask, list(cand_cols)].gt(0).any()
        # .any() applies along the columns, so we get a boolean series where the
        # value is True the candidate has any positive score the column
        candidates_cast |= set(positive[positive].index)
        try:
            candidates_cast_list = sort_candidates_pseudo_lexicographically(candidates_cast)
        except TypeError:
            # catch when an invalid candidate is casted, defer error handling to validation
            candidates_cast_list = list(candidates_cast)

        return tuple(candidates_cast_list)

    def _init_from_score_df(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, tuple[Candidate, ...], tuple[Candidate, ...]]:
        """
        Normalize a score dataframe and find candidates cast and candidates on any ballot.

        Candidates cast are candidates with positive scores on positive-weight ballots. The
        candidates are every score column regardless of its scores or the ballot weights.

        Args:
            df (pd.DataFrame): Profile dataframe with candidate-labelled scores, shared columns,
                and an index named Ballot Index.

        Returns:
            tuple[pd.DataFrame, tuple[Candidate, ...], tuple[Candidate, ...]]: A copy with
                normalized score-column names, candidates cast, and all candidates in the df.

        Raises:
            ProfileError: Required candidates or columns are missing, the index name is invalid,
                or normalized score names collide with each other or a shared column name.
            TypeError: Candidate-column labels have unsupported types.
            ValueError: Raw or normalized candidate names contain prohibited values or characters.
        """
        self.__validate_init_score_df_params(df)
        self.__validate_init_score_df(df)
        df = _normalize_score_df_candidates(df, f"{type(self).__name__}.candidates_cast")

        for candidate in self.candidates:
            if candidate not in df.columns:
                raise ProfileError(f"Candidate column '{candidate}' not in dataframe: {df.columns}")

        candidates_cast = self.__find_candidates_cast_from_init_score_df(df)
        all_candidates = tuple(df.columns.difference([VOTER_SET_COLUMN, WEIGHT_COLUMN], sort=False))
        return df, candidates_cast, all_candidates

    def get_ballot(self, row: int) -> ScoreBallot:
        """
        Materialize one ballot without constructing or caching the full ballot tuple.

        Args:
            row (int): Positional row index, with negative indices counted from the end.
                Source dataframe labels do not affect positional lookup.

        Returns:
            ScoreBallot: Ballot with the stored weight and voters, including zero-weight rows.
                The ballot has a score for every candidate, including zeros.

        Raises:
            IndexError: The row is outside the profile.
        """
        scores = self._matrix.get_scores(row)
        ballot_data = self._matrix.voter_weight_data
        voters = (
            ballot_data.voter_sets[row] if ballot_data.voter_sets is not None else EMPTY_VOTER_SET
        )
        return ScoreBallot(
            scores=scores or None,
            weight=ballot_data.weights[row],
            voter_set=voters,
        )

    def iter_ballots(self) -> Iterator[ScoreBallot]:
        """
        Yield ballots in source row order without materializing or caching the full tuple.

        Yields:
            ScoreBallot: One ballot at a time, including zero-weight rows. Each iteration builds
                fresh ballot objects from the matrix; an existing ballot cache is not used.
        """
        for row in range(len(self._matrix)):
            yield self.get_ballot(row)

    @cached_property
    def ballots(self) -> tuple[ScoreBallot, ...]:
        """
        Materialize and cache ballots directly from matrix rows in source order.

        Returns:
            tuple[ScoreBallot, ...]: Ballots with weights and voters, including zero-weight rows.
        """
        return tuple(self.iter_ballots())

    def __add__(self, other):
        """
        Add two PreferenceProfiles by combining their ballot lists.
        """
        return _sum_score_profiles([self, other])

    def __sub__(self, other):
        """
        Remove the ballots of another profile, matched by identical scores.

        See ``subtract_profiles``: the result is grouped, and ballots whose weight is exhausted
        are removed. Voter sets of this profile are retained.

        Raises:
            ValueError: A subtracted weight cannot be represented exactly in this profile's
                weights.
        """
        return _subtract_score_profiles(self, other)

    def map(
        self,
        row_transform_fn: ScoreRowTransformFn,
        per_voter_probability: float | Callable[[ScoresRow], float] = 1.0,
        *,
        apply_by_ballot_type: bool = False,
        group_ballots: bool = True,
        rng: int | np.random.Generator | None = None,
    ) -> ScoreProfile:
        """
        Apply a function to each ballot's scores in the profile with some probability.

        ``row_transform_fn`` is called as ``row_transform_fn(row, rng)``. ``row`` is the ballot's
        scores given as a 1D float array, one score per score column of ``to_df()``, with 0 for
        unscored candidates. ``rng`` is the random noise generator made from this call's ``rng``. A
        deterministic function still accepts ``rng`` but ignores it. To pass extra arguments to
        ``row_transform_fn``, curry them first.

        For example,
            ``profile.map(functools.partial(row_transform_fn, candidate="A"))``

        You may edit and return the supplied row. If you return your own array, keep its contents
        stable until ``map()`` returns. If you reuse a work buffer, return ``buffer.copy()``.

        The ``row_transform_fn`` can be applied per ballot type or per voter. If
        ``apply_by_ballot_type`` is True, the profile's ballots are grouped by their scores and the
        function is applied to each group. If False, the function is applied to each unit of
        weight in the profile where each unit of weight is one voter.

        ``per_voter_probability`` selects the voters to map, leaving the others unchanged.
        A probability of 1 maps every row including zero-weight ballots. A probability of 0 returns
        the profile unchanged. Otherwise, each voter is selected independently with the given
        probability. If a row's voter set is non-empty, the voter sets will be partitioned into
        selected and unselected voters.

        Mapped scores only need to form a valid profile. Mapping can only change the scores of
        existing candidates, so candidates are never added by the map function.

        Args:
            row_transform_fn (ScoreRowTransformFn): Function applied to each selected ballot's
                scores.
            per_voter_probability (float | Callable[[NDArray], float], optional): Probability that
                each voter is mapped. A float applies to all voters. A callable is evaluated once
                per scores row. Defaults to 1.0.
            apply_by_ballot_type (bool, optional): Applies ``row_transform_fn`` once per unique
                set of scores rather than once per voter. Defaults to False.
            group_ballots (bool, optional): Whether to group the resulting profile by ballot type.
                Defaults to True.
            rng (int | np.random.Generator, optional): Seed or generator for voter selection,
                voter set sampling, and ``row_transform_fn``. Defaults to None.

        Returns:
            ScoreProfile: The transformed profile, including unselected voters.

        Raises:
            TypeError: Scalar probability is not a real number.
            ValueError: Scalar probability lies outside [0, 1], or the probability function returns
                a value outside [0, 1].
            ValueError: Profile has non-integral weights when voters are sampled or
                ``apply_by_ballot_type`` is False.
            ValueError: A row's non-empty voter set does not match its weight when voters are
                sampled or ``apply_by_ballot_type`` is False.
            TransformContractError: ``row_transform_fn`` is not a function that accepts ``row``
                and ``rng``.
            TransformContractError: ``row_transform_fn`` returns scores that are not one
                non-negative number per score column.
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
                [per_voter_probability(scores) for scores in self._matrix.scores]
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

        scores_rows = [
            _validate_scores(row_transform_fn(scores, rng), selected_matrix, scores_idx)
            for scores_idx, scores in enumerate(selected_matrix.scores.copy())
        ]
        transformed_matrix = _build_score_matrix(scores_rows, selected_matrix)

        if unselected_matrix is not None and len(unselected_matrix):
            result_matrix = _concatenate_score_matrices(
                [unselected_matrix, transformed_matrix],
                self._matrix.candidates,
                self._matrix.score_columns,
            )
        else:
            result_matrix = transformed_matrix

        if group_ballots:
            result_matrix = result_matrix.group_ballots()
        return ScoreProfile._from_matrix(result_matrix)

    def transform(
        self,
        profile_transform: ProfileTransform[ScoreMatrix],
        per_voter_probability: float | Callable[[ScoresRow], float] = 1.0,
        *,
        group_ballots: bool = True,
        rng: int | np.random.Generator | None = None,
    ) -> ScoreProfile:
        """
        Apply a ProfileTransform to the profile's matrix with some probability.

        ``profile_transform`` is called as ``profile_transform.transform_matrix(matrix, rng)``.
        ``matrix`` is the ScoreMatrix of the selected voters' scores. ``rng`` is the random noise
        generator made from this call's ``rng``. See
        :class:`~votekit.pref_profile.profile_transform.ProfileTransform` for how transformed
        and unselected rows are combined.

        ``per_voter_probability`` selects the voters to transform, leaving the others unchanged.
        A probability of 1 transforms every ballot including zero-weight ballots. A probability of
        0 returns the profile unchanged. Otherwise, each voter is selected independently with the
        given probability. If a row's voter set is non-empty, the voter sets will be partitioned
        into selected and unselected voters.

        Transformed scores only need to form a valid profile. Candidate(s) added by
        ``profile_transform`` are appended to the profile's candidates.

        Args:
            profile_transform (ProfileTransform[ScoreMatrix]): Transform applied to the selected
                voters' scores.
            per_voter_probability (float | Callable[[NDArray], float], optional): Probability that
                each voter is transformed. A float applies to all voters. A callable is evaluated
                once per scores row. Defaults to 1.0.
            group_ballots (bool, optional): Whether to group the resulting profile by ballot type.
                Defaults to True.
            rng (int | np.random.Generator, optional): Seed or generator for voter selection,
                voter set sampling, and ``profile_transform``. Defaults to None.

        Returns:
            ScoreProfile: The transformed profile, including unselected voters.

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
                does not return a ScoreMatrix.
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
                [per_voter_probability(scores) for scores in self._matrix.scores]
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
        if not isinstance(transformed_matrix, ScoreMatrix):
            raise TransformContractError(
                f"profile_transform must return a ScoreMatrix, got {type(transformed_matrix)}."
            )

        # the profile is already valid, so only the candidates profile_transform returns are checked
        if len(set(transformed_matrix.candidates)) != len(transformed_matrix.candidates):
            raise ValueError(
                "All candidates must be unique. Two or more candidates have the same identity after"
                " transform."
            )

        transformed_matrix._validate_score_columns()
        # validate candidates with non-positive score or on zero-weight ballots
        cands_to_check = (*transformed_matrix.candidates, *transformed_matrix.score_columns)
        _validate_candidate_names(
            cands_to_check, "the candidates added by profile_transform", require_stripped_names=True
        )

        if unselected_matrix is not None and len(unselected_matrix):
            existing_cands = set(self.candidates)
            new_cands = tuple(
                cand for cand in transformed_matrix.candidates if cand not in existing_cands
            )
            candidates = self.candidates + new_cands

            existing_cols = set(self._matrix.score_columns)
            new_cols = tuple(
                col for col in transformed_matrix.score_columns if col not in existing_cols
            )
            score_columns = self._matrix.score_columns + new_cols

            result_matrix = _concatenate_score_matrices(
                [unselected_matrix, transformed_matrix], candidates, score_columns
            )
        else:
            result_matrix = transformed_matrix

        if group_ballots:
            result_matrix = result_matrix.group_ballots()
        return ScoreProfile._from_matrix(result_matrix)

    def where(self, row: pd.Series) -> pd.Index:
        """
        Find the ballots with given scores, by their Ballot Index.

        Args:
            row (pd.Series): A row of ``to_df()``, or any mapping from the score columns to
                scores. Other entries, such as Weight and Voter Set, are ignored.

        Returns:
            pd.Index: Ballot Index of each ballot with exactly these scores, in profile order.

        Raises:
            KeyError: ``row`` lacks one of the profile's score columns.
        """
        scores = np.array([row[column] for column in self._matrix.score_columns], dtype=float)
        row_idxs = self._matrix.where(scores)

        ballot_index = self._matrix.voter_weight_data.ballot_index
        labels = row_idxs if ballot_index is None else ballot_index[row_idxs]
        return pd.Index(labels, name=BALLOT_INDEX_NAME)

    def group_ballots(self) -> ScoreProfile:
        """
        Combine equal scores in first-appearance order, summing weights and unioning voters.

        Declared candidates and score-column order are preserved. Ballot indices reset to a
        default index. Fraction sums remain exact; float sums use NumPy accumulation.
        An unscored candidate is treated as scored 0, so ``{A: 1}`` and ``{A: 1, B: 0}`` are
        grouped together.

        Returns:
            ScoreProfile: New profile with one ballot per distinct score row.

        Raises:
            ProfileError: A grouped floating-point weight overflows to a nonfinite value.
        """
        return ScoreProfile._from_matrix(self._matrix.group_ballots())

    def copy(self) -> ScoreProfile:
        """
        Return a new profile sharing the immutable score matrix.

        Returns:
            ScoreProfile: New ScoreProfile object
        """
        return ScoreProfile._from_matrix(
            matrix=self._matrix,
        )

    def __eq__(self, other):
        if not isinstance(other, ScoreProfile):
            return False

        return super().__eq__(other)

    def __str__(self) -> str:
        repr_str = "ScoreProfile\n"

        repr_str += (
            f"Candidates: {self.candidates}\n"
            f"Candidates who received votes: {self.candidates_cast}\n"
            f"Total number of Ballot objects: {self.num_ballots}\n"
            f"Total weight of Ballot objects: {self.total_ballot_wt}\n"
        )

        return repr_str

    __repr__ = __str__

    def __to_score_csv_header(
        self, candidate_mapping: dict[Candidate, str], include_voter_set: bool
    ) -> list[list]:
        """
        Construct the header rows for the PrefProfile a custom CSV format.

        Args:
            candidate_mapping (dict[Candidate, str]): Candidate name mapped to integer IDs.
                integer IDs are cast to strings for csv.
                Candidates can be strings, integers, or mix of both.
            include_voter_set (bool): Whether or not to include the voter set of each
                ballot.
        """
        header = [
            ["VoteKit ScoreProfile", "v2"],
            ["Candidates"],
            [
                f"({c}:{type(c).__name__}:{cand_label})"
                for c, cand_label in candidate_mapping.items()
            ],
        ]
        header += [["Includes Voter Set"], [str(include_voter_set)]]
        header += [["="] * 10]

        return header

    def __to_score_csv_score_list(self, score_ballot: ScoreBallot) -> list[float | str]:
        """
        Create CSV score cells in declared candidate order.

        Args:
            score_ballot (ScoreBallot): Ballot to export.

        Returns:
            list[float | str]: Score cells in declared candidate order; each candidate has a
                positive score or 0.
        """
        if score_ballot.scores is not None:
            return [score_ballot.scores.get(c, "") for c in self.candidates]

        return [""] * len(self.candidates)

    def __to_score_csv_ballot_row(
        self,
        score_ballot: ScoreBallot,
        include_voter_set: bool,
        weight_precision: int,
    ) -> list[Numeric | str]:
        """
        Create the row for a ballot in the profile.

        Args:
            score_ballot (ScoreBallot): Ballot.
            include_voter_set (bool): Whether or not to include the voter set of each
                ballot.
            weight_precision (int): Number of decimals to round float weights to.

        Returns:
            list[Numeric | str]: CSV cells containing scores, weight, separators, and optional
                voter names.
        """
        row: list[Numeric | str] = [
            *self.__to_score_csv_score_list(score_ballot),
            "&",
            round(score_ballot.weight, weight_precision),
            "&",
        ]

        if include_voter_set:
            row += [v for v in sorted(score_ballot.voter_set)]

        return row

    def __to_score_csv_data_column_names(
        self, include_voter_set: bool, candidate_mapping: dict[Candidate, str]
    ) -> list:
        """
        Create the data column header.

        Args:
            include_voter_set (bool): Whether or not to include the voter set of each
                ballot.
            candidate_mapping (dict[Candidate, str]): Maps candidate names to IDs.
                Candidates can be strings, integers, or mix of both.
        """
        data_col_names = [f"{cand_label}" for cand_label in candidate_mapping.values()]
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
            ValueError: The file path is empty or the profile contains Fraction weights.
        """
        if fpath is not None and str(fpath) == "":
            raise ValueError("File path must be provided.")

        if len(self.ballots) == 0:
            raise ProfileError("Cannot write a profile with no ballots to a csv.")

        if self._matrix.voter_weight_data.has_fraction_weights:
            raise ValueError(
                "ScoreProfile CSV does not support rational weights. Convert a copied profile "
                "to float first if a lossy export is acceptable."
            )

        candidate_mapping = {c: str(i) for i, c in enumerate(self.candidates)}

        header = self.__to_score_csv_header(candidate_mapping, include_voter_set)
        data_col_names = self.__to_score_csv_data_column_names(include_voter_set, candidate_mapping)
        ballot_rows = [
            self.__to_score_csv_ballot_row(b, include_voter_set, weight_precision)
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
        Load a score profile from the CSV format produced by ``to_csv``.

        Blank score cells are read as 0, the same as numeric zeros.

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

        _validate_score_csv_format(csv_data)

        (
            inv_candidate_mapping,
            includes_voter_set,
            break_indices,
        ) = _parse_profile_data_from_score_csv(csv_data)

        ballots = [
            _parse_ballot_from_score_csv(
                row,
                includes_voter_set,
                break_indices,
                inv_candidate_mapping,
            )
            for row in csv_data[7:]
        ]

        return cls(
            ballots=tuple(ballots),
            candidates=tuple(inv_candidate_mapping.values()),
        )

    @staticmethod
    def _from_matrix(matrix: ScoreMatrix) -> ScoreProfile:
        """
        Create a ScoreProfile from a ScoreMatrix.

        Args:
            matrix (ScoreMatrix): Validated, owned score matrix to share with the new profile.

        Returns:
            ScoreProfile: Ordinary profile with derived metadata and frozen attributes.
        """
        profile = object.__new__(ScoreProfile)
        profile._matrix = matrix
        profile.max_ranking_length = None
        profile.candidates = matrix.candidates
        profile.candidates_cast = tuple(
            sort_candidates_pseudo_lexicographically(matrix.get_candidates_cast())
        )
        profile._finalize_profile()
        return profile

    def to_matrix(self) -> ScoreMatrix:
        """
        Export the score matrix with independent, read-only array storage.

        Returns:
            ScoreMatrix: New matrix preserving scores, weights, voters, labels, and candidate
                metadata. Immutable candidate names and voter sets may be shared.
        """
        return self._matrix.copy()
