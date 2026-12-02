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
from votekit.exceptions import ProfileError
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
    _apply_profile_transform,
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

    NaN denotes an unscored candidate; explicit zeros remain scored entries. Inferred candidates
    include candidates scored zero on positive-weight ballots, but candidates_cast contains only
    candidates with positive scores on positive-weight ballots.

    Construction raises ValueError for negative scores, including scores on zero-weight ballots;
    election-specific limits are validated separately.

    This specializes PreferenceProfile with ScoreMatrix and ScoreBallot. Even an empty profile
    has a score matrix. Its max_ranking_length attribute is always None.

    Zero-weight ballots may name candidates outside the declared candidate universe. Their data
    remain stored in the matrix, but they do not contribute to candidates_cast. Candidate names
    and ballot structure are still validated regardless of weight.

    Args:
        ballots (Sequence[Ballot], optional): Scored ballots. Other ballot types are rejected.
            Defaults to empty tuple.
        candidates (Sequence[Candidate], optional): Declared candidates. Defaults to empty tuple,
            which infers candidates from positive-weight ballots. Required for a nonempty dataframe.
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
            score_df, self.candidates_cast = self._init_from_score_ballots(
                cast(Sequence[ScoreBallot], ballots)
            )

        else:
            score_df, self.candidates_cast = self._init_from_score_df(df)

        if self.candidates == tuple():
            self.candidates = _normalize_unique_candidates(
                self.candidates_cast, f"{type(self).__name__}.candidates"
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
            if ballot.weight > 0 and self.candidates and c not in self.candidates:
                raise ProfileError(
                    f"Candidate {c} found in ballot {ballot} but not in "
                    f"candidate list {self.candidates}."
                )
            if c not in seen_candidates:
                seen_candidates.append(c)
            if ballot.weight > 0 and c not in candidates_cast:
                candidates_cast.append(c)
            if c not in score_ballot_data:
                score_ballot_data[c] = [np.nan] * num_ballots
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
                Declared candidate columns begin with NaN for unscored entries.
        """
        num_ballots = len(ballots)

        score_ballot_data: dict[str | int, list] = {
            WEIGHT_COLUMN: [np.nan] * num_ballots,
            VOTER_SET_COLUMN: [set()] * num_ballots,
        }

        if self.candidates != tuple():
            score_ballot_data.update({cand: [np.nan] * num_ballots for cand in self.candidates})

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
            empty_df_cols = np.full((len(df), len(remaining_cands)), np.nan)
            df[list(remaining_cands)] = empty_df_cols
            col_order = (
                list(sort_candidates_pseudo_lexicographically(seen_candidates)) + temp_col_order
            )

        df = df.loc[:, col_order]
        df.index.name = BALLOT_INDEX_NAME
        return df

    def _init_from_score_ballots(
        self, ballots: Sequence[ScoreBallot]
    ) -> tuple[pd.DataFrame, tuple[Candidate, ...]]:
        """
        Build candidate-labelled score rows and collect candidates on positive-weight ballots.

        Args:
            ballots (Sequence[ScoreBallot]): Ballots in the order their rows should appear.

        Returns:
            tuple[pd.DataFrame, tuple[Candidate, ...]]: Score dataframe and candidates cast.
                Declared candidate order is retained; otherwise columns use pseudo-lexicographic
                order.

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
        return df, tuple(candidates_cast)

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

    def _init_from_score_df(self, df: pd.DataFrame) -> tuple[pd.DataFrame, tuple[Candidate, ...]]:
        """
        Normalize a score dataframe and find candidates with positive scores and ballot weights.

        Args:
            df (pd.DataFrame): Profile dataframe with candidate-labelled scores, shared columns,
                and an index named Ballot Index.

        Returns:
            tuple[pd.DataFrame, tuple[Candidate, ...]]: A copy with normalized score-column names
                and candidates cast.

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
        return df, candidates_cast

    def get_ballot(self, row: int) -> ScoreBallot:
        """
        Materialize one ballot without constructing or caching the full ballot tuple.

        Args:
            row (int): Positional row index, with negative indices counted from the end.
                Source dataframe labels do not affect positional lookup.

        Returns:
            ScoreBallot: Ballot with the stored weight and voters, including zero-weight rows.
                Explicit zero scores are retained; missing scores are omitted.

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
        Apply a function to each ballot's scores within the profile, for some or all voters.

        ``row_transform_fn`` is called as ``row_transform_fn(row, rng)``, by position. ``row`` is
        a ballot's scores as a writeable 1D float array copy, in the order of the score columns of
        ``to_df()``, with NaN meaning unscored. Score columns can include undeclared candidates
        beyond ``candidates``, with a score of 0 or NaN. It may modify the array in place and
        return it, or return a new 1D array or sequence of scores, one per score column. ``rng`` is
        the random noise generator made from this call's ``rng``. A deterministic function still
        accepts ``rng`` and ignores it. To pass extra arguments to ``row_transform_fn``, curry them
        first, e.g. ``functools.partial(fn, candidate="A")``.

        By default, ``row_transform_fn`` is called once per selected voter: each unit of weight
        becomes its own row of weight 1, so the weights must be integral. ``apply_by_ballot_type``
        groups the selected rows by scores before calling the function. The function is then called
        once per distinct ballot. At probability 1, the weights can be non-integral. With
        ``apply_by_ballot_type=True`` the selected rows are grouped before the function is called.
        ``group_ballots`` groups the result.

        ``per_voter_probability`` selects the voters to map; the others are unchanged. Each unit of
        ballot weight is treated as one voter and is selected independently with probability p, so a
        row of weight w has Binomial(w, p) of its weight selected. A probability of exactly 0
        returns the profile itself, and exactly 1 maps every row, including zero-weight ballots. Any
        other probability, or a probability function, samples voters and requires integral weights.
        Zero-weight ballots are never selected as they have no voters. If a row's voter set is
        non-empty, the selected voters are sampled without replacement from the row's voter set,
        whose size must equal the row's weight.

        Returned scores only need to form a valid profile. A positive score for an undeclared score
        column appends that candidate to the profile's candidates. Candidates are only ever
        appended, never removed.

        Args:
            row_transform_fn (ScoreRowTransformFn): Function applied on each ballot's scores of the
                profile.
            per_voter_probability (float | Callable[[NDArray], float], optional): Probability that
                each voter is mapped. A float applies to all voters. A callable is evaluated once
                per row. Defaults to 1.0.
            apply_by_ballot_type (bool, optional): Applies ``row_transform_fn`` once per unique
                ballot rather than once per voter. Defaults to False.
            group_ballots (bool, optional): Whether to group the output ballots by ballot type.
                Defaults to True.
            rng (int | np.random.Generator, optional): Seed or generator for voter selection,
                voter set sampling, and ``row_transform_fn``. Defaults to None.

        Returns:
            ScoreProfile: The transformed profile, including unselected voters.

        Raises:
            TypeError: A scalar probability is a bool or not a real number, or a probability
                function returns a value NumPy cannot convert to a float.
            ValueError: A scalar probability lies outside [0, 1], or a probability function returns
                a value outside [0, 1], or not one value per ballot.
            ValueError: The result adds a candidate name that is not valid, such as "~", a name
                containing ":", or a negative integer.
            TypeError: The result adds a candidate that is a boolean, or not a string or integer.
            ValueError: Voters are sampled, or ``apply_by_ballot_type`` is False, and the profile
                has non-integral weights.
            ProfileError: Voters are sampled, or ``apply_by_ballot_type`` is False, and a row's
                non-empty voter set does not match its weight.
            TransformContractError: ``row_transform_fn`` is a class, a ProfileTransform, or not
                callable.
            TransformContractError: ``row_transform_fn`` returns scores that cannot be stored: not
                one non-negative number per score column. The error shows the ballot, which
                ``where`` finds.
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
                transformed_matrix.candidates,
                keep_undeclared_columns=True,
            )
        else:
            result_matrix = transformed_matrix

        # a valid profile needs valid candidate names, so names added by the transform are checked
        existing_cands = set(self.candidates)
        new_cands = [cand for cand in result_matrix.candidates if cand not in existing_cands]
        if new_cands:
            _validate_candidate_names(new_cands, "the candidates added by row_transform_fn")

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
        Apply a ProfileTransform to the matrix of some or all voters at once.

        ``profile_transform.transform_matrix(matrix, rng)`` receives the ScoreMatrix of the
        selected ballots, each weighted by its number of selected voters. See ``ProfileTransform``.

        ``per_voter_probability`` selects the voters to transform; the others are unchanged. Each
        unit of ballot weight is treated as one voter and is selected independently with
        probability p, as in ``map``. A probability of exactly 0 returns the profile itself, and
        exactly 1 transforms every row, including zero-weight ballots, so the weights can be
        non-integral. Any other probability, or a probability function, samples voters and
        requires integral weights. Zero-weight ballots are never selected as they have no voters.
        If a row's voter set is non-empty, the selected voters are sampled without replacement from
        the row's voter set, whose size must equal the row's weight.

        The returned matrix only needs to be a valid ScoreMatrix, and any candidate it adds must
        have a valid candidate name. When no rows are left unselected (probability 1, or every voter
        selected and no zero-weight rows), the returned matrix becomes the profile. Otherwise it is
        stacked under the unselected rows where new candidates added by the profile_transform are
        appended, and its weights must convert to the profile's weight kind.

        Args:
            profile_transform (ProfileTransform[ScoreMatrix]): Transform applied to the matrix of
                selected ballots.
            per_voter_probability (float | Callable[[NDArray], float], optional): Probability
                that each voter is transformed. A float applies to all voters and must be a real
                number in [0, 1], not a bool. A callable is evaluated once per row and may return
                any value NumPy converts to a float in [0, 1], one per ballot. Booleans returned by
                a callable act as 0 and 1. Defaults to 1.0.
            group_ballots (bool, optional): Whether to group the output ballots by ballot type.
                Defaults to True.
            rng (int | np.random.Generator, optional): Seed or generator for voter selection,
                voter set sampling, and ``profile_transform``. Defaults to None.

        Returns:
            ScoreProfile: The transformed profile, including unselected voters.

        Raises:
            TypeError: A float probability is a bool or not a real number, or a probability
                function returns a value NumPy cannot convert to a float, such as a dict.
            ValueError: A float probability lies outside [0, 1] or is NaN, or a probability
                function returns a value outside [0, 1], NaN, a string that is not a number, or
                not one value per ballot.
            ValueError: The result adds a candidate name that is not valid, such as "~", a name
                containing ":", or a negative integer.
            TypeError: The result adds a candidate that is a bool, or not a string or integer.
            ValueError: Voters are sampled and the profile has non-integral weights.
            ProfileError: Voters are sampled and a row's non-empty voter set does not match its
                weight.
            ProfileError: Voters are sampled, the profile has Fraction weights, and
                ``profile_transform`` returns non-integral float weights.
            TransformContractError: ``profile_transform`` is a class or not a ProfileTransform,
                or does not return a ScoreMatrix.
        """
        _validate_profile_transform(profile_transform)

        if not callable(per_voter_probability):
            if isinstance(per_voter_probability, bool) or not isinstance(
                per_voter_probability, Real
            ):
                raise TypeError(
                    "per_voter_probability must be a real number, not a bool, received"
                    f" {type(per_voter_probability)}."
                )
            if not 0 <= float(per_voter_probability) <= 1:
                raise ValueError(
                    "per_voter_probability must lie in [0, 1] and not be NaN, received"
                    f" {per_voter_probability}."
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

        # the ScoreMatrix constructor has validated the returned matrix
        transformed_matrix = _apply_profile_transform(profile_transform, selected_matrix, rng)

        if unselected_matrix is not None and len(unselected_matrix):
            # the stacked matrix holds the candidates of both parts
            existing_cands = set(self.candidates)
            candidates = self.candidates + tuple(
                cand for cand in transformed_matrix.candidates if cand not in existing_cands
            )
            result_matrix = _concatenate_score_matrices(
                [unselected_matrix, transformed_matrix], candidates, keep_undeclared_columns=True
            )
        else:
            result_matrix = transformed_matrix

        # a valid profile needs valid candidate names, so the names the result adds are checked
        existing_cands = set(self.candidates)
        new_cands = [cand for cand in result_matrix.candidates if cand not in existing_cands]
        if new_cands:
            _validate_candidate_names(new_cands, "the candidates added by profile_transform")

        if group_ballots:
            result_matrix = result_matrix.group_ballots()
        return ScoreProfile._from_matrix(result_matrix)

    def where(self, row: pd.Series) -> pd.Index:
        """
        Find the ballots with given scores, by their Ballot Index.

        Args:
            row (pd.Series): A row of ``to_df()``, or any mapping from the score columns to
                scores, with NaN for unscored. Other entries, such as Weight and Voter Set, are
                ignored.

        Returns:
            pd.Index: Ballot Index of each ballot with exactly these scores, in profile order.
                NaN matches NaN.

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
        Unscored entries compare equally but remain distinct from explicit zero scores.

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
        Create CSV score cells, leaving missing scores blank and retaining explicit zeros.

        Args:
            score_ballot (ScoreBallot): Ballot to export.

        Returns:
            list[float | str]: Score cells in declared candidate order, with blanks for missing
                scores.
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

        Blank score cells are unscored; numeric zeros are retained as explicit scores. Older
        exports used zeros for missing scores, so their original missing entries cannot be
        recovered from the file.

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
