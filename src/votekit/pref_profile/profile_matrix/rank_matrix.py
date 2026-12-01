from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from copy import copy as shallow_copy
from dataclasses import dataclass, field
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from votekit._df_schema import RANKING_COLUMN_PREFIX
from votekit.constants import (
    EMPTY_CANDIDATE_SET,
    EMPTY_SET_ID,
    END_OF_RANKING_ID,
    END_OF_RANKING_SET,
)
from votekit.exceptions import ProfileError
from votekit.pref_profile.profile_matrix.shared_data import (
    ProfileVoterWeightData,
    _arrays_equal,
    _attach_index_voterset_and_weight_columns,
    _concatenate_voter_weight_data,
)
from votekit.types import Candidate
from votekit.utils import sort_candidates_pseudo_lexicographically


@dataclass(frozen=True, slots=True, eq=False)
class RankMatrix:
    """
    Store ranked ballots as candidate-set IDs with their decoding table.

    Construction copies rankings into a read-only, index-sized integer array, freezes candidate
    sets, and retains column and candidate metadata as tuples. The validated shared-data block is
    reused. Candidate names are not normalized here.

    Args:
        voter_weight_data (_ProfileVoterWeightData): Shared data with one entry per ballot.
        rankings (NDArray): Two-dimensional integer array of candidate-set IDs, with one row per
            ballot and one column per ranking position. Tilde ends a ranking, so only tilde may
            follow it. Empty candidate sets are allowed before that sentinel. Empty dimensions are
            supported.
        cand_sets (tuple[frozenset[Candidate], ...]): Dense decoding table: slot 0 is the empty
            set (ID -2), slot 1 is the tilde set (ID -1), and slot ``cand_set_id + 2`` stores each
            real set. Entries must be unique. Mutable set entries are accepted and frozen during
            construction.
        ranking_columns (tuple[str, ...]): Ranking_i labels with unique, increasing numeric
            suffixes. Their count must match the ranking array's column count.
        candidates (tuple[Candidate, ...]): Profile candidate universe, including declared
            candidates no ballot ranks. Candidates occurring only on zero-weight ballots or in
            unused table entries may be absent from this tuple.

    Attributes:
        is_grouped (bool): Whether every row holds a distinct ranking. Set by ``group_ballots()``,
            so False means the rows may or may not be distinct. #TODO: check in from_df, from_array?
    """

    voter_weight_data: ProfileVoterWeightData
    rankings: NDArray
    cand_sets: tuple[frozenset[Candidate], ...]
    ranking_columns: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    is_grouped: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """
        Validate ranking storage and candidate mappings, then retain independently owned data.

        Raises:
            TypeError: Rankings are not an array or candidate sets contain unsupported types.
            ValueError: The dtype, dimensions, ranking labels, candidate sets, IDs, or sentinel
                placement are invalid.
        """
        self._validate_ranking_array()
        self._validate_ranking_columns()

        if any(not isinstance(cand_set, (set, frozenset)) for cand_set in self.cand_sets):
            raise TypeError("Candidate sets must be sets or frozensets.")
        owned_cand_sets = tuple(frozenset(cand_set) for cand_set in self.cand_sets)
        self._validate_candidate_sets(owned_cand_sets)

        if self.rankings.size:
            min_id = int(self.rankings.min())
            max_id = int(self.rankings.max())
            if min_id < EMPTY_SET_ID or max_id >= len(owned_cand_sets) + EMPTY_SET_ID:
                raise ValueError(
                    f"Ranking candidate-set IDs must be between {EMPTY_SET_ID} and "
                    f"{len(owned_cand_sets) + EMPTY_SET_ID - 1}; found {min_id} to {max_id}."
                )

        # Native index width prevents overflow when offsetting narrow integer IDs by two.
        owned_rankings = np.array(self.rankings, dtype=np.intp, copy=True)
        owned_rankings.setflags(write=False)

        object.__setattr__(self, "rankings", owned_rankings)
        object.__setattr__(self, "cand_sets", owned_cand_sets)
        object.__setattr__(self, "ranking_columns", tuple(self.ranking_columns))
        object.__setattr__(self, "candidates", tuple(self.candidates))

    def _validate_ranking_array(self) -> None:
        """
        Check integer ranking IDs and alignment with weights and ranking columns.

        Raises:
            TypeError: Rankings are not a NumPy array.
            ValueError: Rankings are not two-dimensional integers or row/column counts disagree
                with the shared data or ranking labels, or a nonpadding position follows tilde.
        """
        if not isinstance(self.rankings, np.ndarray):
            raise TypeError(f"rankings must be a numpy array, not {type(self.rankings)}.")
        if self.rankings.ndim != 2:
            raise ValueError(
                f"rankings must be a 2D array, not {self.rankings.ndim}D: {self.rankings.shape}"
            )
        if not np.issubdtype(self.rankings.dtype, np.integer):
            raise ValueError(f"rankings must have an integer dtype, not {self.rankings.dtype}.")

        if self.rankings.shape[0] != len(self.voter_weight_data):
            raise ValueError(
                f"rankings must have the same number of rows as weights: "
                f"{self.rankings.shape[0]} != {len(self.voter_weight_data)}"
            )
        if self.rankings.shape[1] != len(self.ranking_columns):
            raise ValueError(
                f"rankings must have the same number of columns as ranking_columns: "
                f"{self.rankings.shape[1]} != {len(self.ranking_columns)}"
            )

        if np.any(
            (self.rankings[:, :-1] == END_OF_RANKING_ID)
            & (self.rankings[:, 1:] != END_OF_RANKING_ID)
        ):
            raise ValueError("'~' values can only trail on a ranking.")

    def _validate_ranking_columns(self) -> None:
        """
        Check that ranking labels have unique numeric suffixes in increasing order.

        Raises:
            ValueError: A label is malformed or its numeric suffix does not follow the previous
                one.
        """
        ranking_col_re = rf"{re.escape(RANKING_COLUMN_PREFIX)}\d+"
        previous_rank = -1
        for column in self.ranking_columns:
            if not isinstance(column, str) or re.fullmatch(ranking_col_re, column) is None:
                raise ValueError(
                    f"ranking_columns must be of the form '{RANKING_COLUMN_PREFIX}<NUMBER>'. "
                    f"Found: {column!r}"
                )
            rank = int(column.removeprefix(RANKING_COLUMN_PREFIX))
            if rank <= previous_rank:
                raise ValueError("ranking_columns must have unique ranks in increasing order.")
            previous_rank = rank

    def _validate_candidate_sets(self, candidate_sets: tuple[frozenset[Candidate], ...]) -> None:
        """
        Check unique sets, reserved entries, and candidate membership on positive-weight ballots.

        Args:
            candidate_sets (tuple[frozenset[Candidate], ...]): Frozen candidate sets in dense ID
                order, beginning with the empty and tilde sets.

        Raises:
            TypeError: A real set contains a candidate other than a string or non-boolean integer.
            ValueError: Sets are repeated, reserved entries are incorrect, a real set is empty or
                contains tilde, or a positive-weight ballot references a candidate outside the
                profile universe.
        """
        if len(candidate_sets) < 2 or candidate_sets[:2] != (
            EMPTY_CANDIDATE_SET,
            END_OF_RANKING_SET,
        ):
            raise ValueError("Candidate sets must begin with the reserved empty and tilde sets.")

        candidates = set(self.candidates)
        undeclared_set_ids: set[int] = set()
        for cand_set_id, cand_set in enumerate(candidate_sets[2:]):
            if not cand_set or "~" in cand_set:
                raise ValueError("Real candidate sets must be nonempty and cannot contain '~'.")
            if any(
                not isinstance(candidate, (str, int)) or isinstance(candidate, bool)
                for candidate in cand_set
            ):
                raise TypeError("Candidate sets must contain string or integer candidate names.")
            if not cand_set.issubset(candidates):
                undeclared_set_ids.add(cand_set_id)

        if len(set(candidate_sets)) != len(candidate_sets):
            raise ValueError("Candidate sets must be unique.")

        if undeclared_set_ids:
            # Profiles may retain candidates outside their universe on zero-weight ballots.
            active_ids = np.unique(self.rankings[self.voter_weight_data.weights > 0])
            if undeclared_set_ids.intersection(active_ids):
                raise ValueError(
                    "Rankings on positive-weight ballots contain candidates outside "
                    "the declared candidates."
                )

    @classmethod
    def from_candidate_ids(
        cls,
        *,
        rankings: NDArray,
        candidates: Sequence[Candidate],
        voter_weight_data: ProfileVoterWeightData,
    ) -> Self:
        """
        Construct singleton rankings whose candidate IDs follow the supplied candidate order.

        Build the reserved empty and tilde entries followed by one singleton set per candidate.
        Candidate index i is therefore also candidate-set ID i. Ranking columns follow the array
        width, which may differ from the size of the candidate universe. Construction validates
        and copies the rankings while reusing the validated shared-data block.

        Args:
            rankings (NDArray): Two-dimensional integer array of candidate indices. EMPTY_SET_ID
                (-2) denotes an explicit empty position; END_OF_RANKING_ID (-1) ends a ranking and
                may only be followed by that same sentinel. Empty dimensions are supported.
            candidates (Sequence[Candidate]): Unique candidate identities in ID order. Names must
                already be normalized. Tied candidate sets require the general constructor.
            voter_weight_data (ProfileVoterWeightData): Shared data with one entry per ballot.

        Returns:
            Self: Matrix with owned rankings, singleton candidate sets, and Ranking_1 onward
                labels.

        Raises:
            TypeError: Rankings are not a NumPy array or candidate identities have invalid types.
            ValueError: Ranking dimensions, dtype, IDs, row count, sentinel placement, or
                candidate identities are invalid.
        """
        if not isinstance(rankings, np.ndarray):
            raise TypeError(f"rankings must be a numpy array, not {type(rankings)}.")
        if rankings.ndim != 2:
            raise ValueError(f"rankings must be a 2D array, not {rankings.ndim}D: {rankings.shape}")

        candidates = tuple(candidates)
        return cls(
            voter_weight_data=voter_weight_data,
            rankings=rankings,
            cand_sets=(
                EMPTY_CANDIDATE_SET,
                END_OF_RANKING_SET,
                *(frozenset({c}) for c in candidates),
            ),
            ranking_columns=tuple(
                f"{RANKING_COLUMN_PREFIX}{i + 1}" for i in range(rankings.shape[1])
            ),
            candidates=candidates,
        )

    @classmethod
    def from_df(cls, df: pd.DataFrame, candidates: Sequence[Candidate]) -> Self:
        """
        Encode a ranking dataframe as owned ranking IDs and shared ballot data.

        Ranking columns are processed in numeric suffix order. Real IDs are assigned in order of
        first appearance, scanning ballots top to bottom and ranking positions left to right.

        Args:
            df (pd.DataFrame): Profile dataframe with Ranking_i columns of frozenset candidate
                names, plus Weight and Voter Set columns. Names must already be normalized.
            candidates (Sequence[Candidate]): Profile candidate universe in declared order.

        Returns:
            Self: Matrix with an owned ranking array and dense candidate-set lookup table.

        Raises:
            KeyError: A required shared column is missing.
            TypeError: Ranking cells are unhashable or candidate sets contain unsupported types.
            ValueError: Ranking labels, candidate mappings, or shared-data structure are invalid.
            ProfileError: Shared weight validation rejects a value.
        """
        ranking_columns = tuple(
            sorted(
                (col for col in df.columns if col.startswith(RANKING_COLUMN_PREFIX)),
                key=lambda col: int(col.removeprefix(RANKING_COLUMN_PREFIX)),
            )
        )
        return cls.from_array(
            df[list(ranking_columns)].to_numpy(),
            voter_weight_data=ProfileVoterWeightData.from_df(df),
            ranking_columns=ranking_columns,
            candidates=candidates,
        )

    @classmethod
    def from_array(
        cls,
        cand_set_array: NDArray[np.object_],
        *,
        voter_weight_data: ProfileVoterWeightData,
        ranking_columns: Sequence[str],
        candidates: Sequence[Candidate],
    ) -> Self:
        """
        Encode a two-dimensional array of candidate sets as ranking IDs.

        Real IDs are assigned in order of first appearance, scanning ballots top to bottom and
        ranking positions left to right.

        Args:
            cand_set_array (NDArray[np.object_]): Two-dimensional array of frozenset candidate
                names, one row per ballot and one column per ranking position. Tilde sets pad the
                end of a ranking. Names must already be normalized.
            voter_weight_data (ProfileVoterWeightData): Shared data with one entry per ballot.
            ranking_columns (Sequence[str]): Ranking_i labels, one per column of the array.
            candidates (Sequence[Candidate]): Profile candidate universe in declared order.

        Returns:
            Self: Matrix with an owned ranking array and dense candidate-set lookup table.

        Raises:
            TypeError: Array cells are unhashable or candidate sets contain unsupported types.
            ValueError: The array is not two-dimensional, or ranking labels, candidate sets, or
                sentinel placement are invalid, as checked by the constructor.
        """
        cand_set_to_id: dict[frozenset[Candidate], int] = {
            EMPTY_CANDIDATE_SET: EMPTY_SET_ID,
            END_OF_RANKING_SET: END_OF_RANKING_ID,
        }
        for cand_set in cand_set_array.ravel():
            if cand_set not in cand_set_to_id:
                cand_set_to_id[cand_set] = len(cand_set_to_id) + EMPTY_SET_ID

        rankings = np.vectorize(cand_set_to_id.__getitem__, otypes=[int])(cand_set_array).reshape(
            cand_set_array.shape
        )

        return cls(
            voter_weight_data=voter_weight_data,
            rankings=rankings,
            cand_sets=tuple(cand_set_to_id),  # insertion order is ID order
            ranking_columns=tuple(ranking_columns),
            candidates=tuple(candidates),
        )

    def __len__(self) -> int:
        """
        Return the number of ballots, including zero-weight ballots.
        """
        return len(self.voter_weight_data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RankMatrix):
            return NotImplemented
        return (
            self.voter_weight_data == other.voter_weight_data
            and _arrays_equal(self.rankings, other.rankings)
            and self.cand_sets == other.cand_sets
            and self.candidates == other.candidates
        )

    @property
    def num_ranking_positions(self) -> int:
        """
        Return the number of stored ranking columns, including empty and tilde padding.
        """
        return self.rankings.shape[1]

    def get_cand_set_from_id(self, cand_set_id: int) -> frozenset[Candidate]:
        """
        Look up a candidate set by its matrix-local ID, including the two reserved IDs.

        Args:
            cand_set_id (int): Valid ID from EMPTY_SET_ID through ``len(cand_sets) - 3``. IDs must
                come from this matrix; another matrix may assign them differently. This accessor
                assumes a validated ID and does not perform a separate range check.

        Returns:
            frozenset[Candidate]: Stored candidate set; ID -2 returns the empty set and ID -1
                returns the tilde set.
        """
        return self.cand_sets[cand_set_id - EMPTY_SET_ID]

    def iter_candidate_sets(self) -> Iterator[tuple[int, frozenset[Candidate]]]:
        """
        Iterate over (ID, candidate set) pairs in matrix-local ID order, including reserved sets.

        Returns:
            Iterator[tuple[int, frozenset[Candidate]]]: Pairs of candidate-set ID and frozen set,
                beginning with EMPTY_SET_ID (-2) and END_OF_RANKING_ID (-1).
        """
        return enumerate(self.cand_sets, start=EMPTY_SET_ID)

    def has_rankings(self) -> NDArray[np.bool_]:
        """
        Identify rows containing at least one ranking position; includes empty set rankings.

        Example:
            [-2, -1, -1, -1, -1] has rankings, but [-1, -1, -1, -1, -1] does not.
            (-2 means empty set, -1 means tilde padding.)

        Returns:
            NDArray[np.bool_]: One flag per source row, including zero-weight rows. Empty ranking
                sets count as positions; entirely padded rows and rows with no columns are false.
        """
        return np.any(self.rankings != END_OF_RANKING_ID, axis=1)

    def has_ranked_candidates(self) -> NDArray[np.bool_]:
        """
        Identify rows ranking at least one candidate, excluding empty sets and tilde padding.

        Returns:
            NDArray[np.bool_]: One flag per source row, including zero-weight rows. Rows
                containing only empty sets or padding, and rows with no columns, are false.
        """
        return np.any(self.rankings >= 0, axis=1)

    def has_ties(self) -> NDArray[np.bool_]:
        """
        Identify rows containing a candidate set with more than one member.

        Returns:
            NDArray[np.bool_]: One flag per source row, including zero-weight rows. Empty sets,
                padding, and repeated singleton candidates do not count as ties.
        """
        set_sizes = np.fromiter(map(len, self.cand_sets), dtype=np.intp)
        return np.any(set_sizes[self.rankings - EMPTY_SET_ID] > 1, axis=1)

    def get_ranking(self, row: int) -> tuple[frozenset[Candidate], ...]:
        """
        Decode one ranking, removing trailing padding and preserving empty ranking positions.

        Args:
            row (int): Positional row index, with negative indices counted from the end.

        Returns:
            tuple[frozenset[Candidate], ...]: Ranking sets in stored order. An entirely padded row
                returns an empty tuple. The immutable candidate sets may be shared.

        Raises:
            IndexError: The row is outside the matrix.
        """
        return tuple(
            self.get_cand_set_from_id(int(set_id))
            for set_id in self.rankings[row]
            if set_id != END_OF_RANKING_ID
        )

    def get_ranking_array(self, rows: NDArray[np.intp] | None = None) -> NDArray[np.object_]:
        """
        Decode rankings into an array of candidate sets.

        Includes trailing tilde padding and preserves empty ranking positions.

        Args:
            rows (NDArray[np.intp], optional): Rows to decode, repeats allowed. Defaults to None,
                which decodes every row.

        Returns:
            NDArray[np.object_]: One row of frozensets per decoded ballot, one column per ranking
                position.
        """
        lookup = np.empty(len(self.cand_sets), dtype=object)
        lookup[:] = self.cand_sets
        rankings = self.rankings if rows is None else self.rankings[rows]

        return lookup[rankings - EMPTY_SET_ID]

    def max_candidates_ranked(self) -> int:
        """
        Count the largest number of distinct candidates ranked on any stored ballot.

        Tied candidates each count once; repeated candidates count once per ballot. Empty and
        unranked positions contribute nothing. Zero-weight ballots are included.

        Returns:
            int: Largest distinct-candidate count, or zero when there are no rows or columns.
        """
        if self.rankings.size == 0:
            return 0

        return int(self.num_candidates_ranked_per_ballot().max())

    def num_candidates_ranked_per_ballot(self) -> np.ndarray:
        """
        Count the number of distinct candidates ranked per ballot.

        Tied candidates each count once; repeated candidates count once per ballot. Empty and
        unranked positions contribute nothing. Zero-weight ballots are included.

        Returns:
            np.ndarray: Unique candidates ranked count per ballot array. Returns an empty array
                if rankings are empty.
        """
        if self.rankings.size == 0:
            return np.zeros(len(self), dtype=np.intp)

        return np.apply_along_axis(
            lambda row: len(
                frozenset.union(*(self.get_cand_set_from_id(cand_set_id) for cand_set_id in row))
                - END_OF_RANKING_SET
            ),
            axis=1,
            arr=self.rankings,
        )

    def to_df(self, *, rows: NDArray[np.intp] | None = None) -> pd.DataFrame:
        """
        Decode ranking IDs into a new dataframe with public candidate-set cells.

        Args:
            rows (NDArray[np.intp] | None, optional): Positional row indices in output order.
                Repeated and negative indices are supported. Defaults to None for all rows. Source
                ballot labels are preserved, including implicit labels.

        Returns:
            pd.DataFrame: Ranking columns in stored order, followed by Voter Set and Weight.
                Payload arrays are independent; candidate and voter frozensets can be shared. The
                index is named Ballot Index and uses retained labels when present; its label
                storage is independent of the matrix.
        """
        lookup = np.empty(len(self.cand_sets), dtype=object)
        lookup[:] = self.cand_sets
        rankings = self.rankings if rows is None else self.rankings[rows]
        translated_rankings = lookup[rankings - EMPTY_SET_ID]

        df = pd.DataFrame(translated_rankings, columns=list(self.ranking_columns))
        return _attach_index_voterset_and_weight_columns(df, self.voter_weight_data, rows=rows)

    def get_candidates_cast(self) -> frozenset[Candidate]:
        """
        Return the set of candidates that appear on any ballot with nonzero weight.

        Returns:
            frozenset[Candidate]: Candidates ranked on at least one ballot.
        """
        active_candidate_set_ids = np.unique(self.rankings[self.voter_weight_data.weights > 0])

        return EMPTY_CANDIDATE_SET.union(
            *(
                self.get_cand_set_from_id(cand_set_id)
                for cand_set_id in active_candidate_set_ids
                if cand_set_id >= 0
            )
        )

    def copy(self, *, shallow: bool = False) -> RankMatrix:
        """
        Return a copy of the matrix with independent arrays and tuples.

        Args:
            shallow (bool, optional): If True, return a shallow copy with shared arrays and
                tuples. Defaults to False.

        Returns:
            RankMatrix: New matrix with the same data.
        """
        if shallow:
            return shallow_copy(self)

        return RankMatrix(
            voter_weight_data=self.voter_weight_data.copy(),
            rankings=self.rankings,
            cand_sets=self.cand_sets,
            ranking_columns=self.ranking_columns,
            candidates=self.candidates,
        )

    def with_weights(self, weights: NDArray) -> RankMatrix:
        """
        Replace weights while sharing immutable rankings, voters, and source labels.

        Args:
            weights (NDArray): One replacement weight per source row.

        Returns:
            RankMatrix: Matrix with owned, validated weights. A nonempty candidate universe is
                preserved; an empty universe is inferred from the newly active rows.

        Raises:
            ProfileError: Weights are invalid or activate candidates outside a nonempty universe.
        """
        data = self.voter_weight_data.with_weights(weights)
        matrix = shallow_copy(self)

        object.__setattr__(matrix, "voter_weight_data", data)

        active_candidates = matrix.get_candidates_cast()
        if not self.candidates:
            candidates = tuple(sort_candidates_pseudo_lexicographically(active_candidates))
            object.__setattr__(matrix, "candidates", candidates)

        elif not active_candidates.issubset(self.candidates):
            raise ProfileError(
                "Candidates cast are not a subset of candidates list. The following "
                " candidates are in candidates_cast but not candidates: "
                f"{set(active_candidates) - set(self.candidates)}."
            )

        return matrix

    def group_ballots(self) -> RankMatrix:
        """
        Combine equal rankings in first-appearance order without dataframe conversion.

        A matrix that ``is_grouped`` is returned as is.

        Returns:
            RankMatrix: Grouped matrix with owned, read-only arrays and ``is_grouped`` set. An
                empty result uses float64 weights. Immutable candidate and voter sets may be
                shared.

        Raises:
            ProfileError: A grouped floating-point weight overflows to a nonfinite value.
        """
        if self.is_grouped:
            return self

        first_rows_idx, group_ids = _group_ranking_rows(self.rankings)
        grouped_data = self.voter_weight_data.group_rows(first_rows_idx, group_ids)

        grouped_matrix = RankMatrix(
            voter_weight_data=grouped_data,
            rankings=self.rankings[first_rows_idx],
            cand_sets=self.cand_sets,
            ranking_columns=self.ranking_columns,
            candidates=self.candidates,
        )
        object.__setattr__(grouped_matrix, "is_grouped", True)
        return grouped_matrix

    def apply_mask(self, mask: NDArray[np.bool_]) -> RankMatrix:
        """
        Select rows with a boolean mask, retaining source index labels and the candidate sets.

        A selection of validated rows remains valid, so construction is bypassed. Unused
        candidate-set entries are retained.

        Args:
            mask (NDArray[np.bool_]): One flag per ballot; True rows are kept in source order.

        Returns:
            RankMatrix: Selected rows with owned, read-only rankings and explicit ballot index
                labels (i.e. voter_weight_data.ballot_index will not be None).

        Raises:
            TypeError: The mask does not have boolean dtype.
            ValueError: The mask is not one flag per ballot.
        """
        # Validates the mask before the rankings are indexed.
        data = self.voter_weight_data.apply_mask(mask)

        rankings = self.rankings[mask]
        rankings.setflags(write=False)

        matrix = shallow_copy(self)
        object.__setattr__(matrix, "voter_weight_data", data)
        object.__setattr__(matrix, "rankings", rankings)

        return matrix

    def _apply_bin_mask(
        self,
        bin_mask: NDArray[np.intp],
        *,
        split_voters: bool = True,
        rng_func: np.random.Generator | None = None,
    ) -> tuple[RankMatrix, RankMatrix]:
        """
        Masks each row's weight based on the bin mask, returning the selected and unselected rows.

        The selected matrix has a row for each row with a positive weight in the bin_mask. The
        unselected matrix has a row for each row with weight leftover and keeps rows of weight 0.
        Each row repeats its source row's ranking and keeps its source index label. A selection of
        validated rows remains valid, so construction is bypassed, and a selection of a grouped
        matrix stays grouped.

        Args:
            bin_mask (NDArray[np.intp]): Non-negative integer weight to mask out of each row, capped
                at the row's weight.
            split_voters (bool, optional): Whether to split a row's voters between the parts, one
                voter per unit of weight, rather than share them. Defaults to True.
            rng_func (np.random.Generator | None, optional): Generator for choosing the selected
                voters.
                Defaults to None, which selects the first voters in sorted order.

        Returns:
            tuple[RankMatrix, RankMatrix]: The selected rows and the unselected rows.

        Raises:
            TypeError: bin_mask is not an integer array.
            ValueError: bin_mask does not have one entry per row or has a negative entry, or a
                split row's voter set does not have one voter per unit of weight.
        """
        selected_data, selected_rows, unselected_data, unselected_rows = (
            self.voter_weight_data._apply_bin_mask(
                bin_mask, split_voters=split_voters, rng=rng_func
            )
        )

        selected_rankings = self.rankings[selected_rows]
        selected_rankings.setflags(write=False)
        selected_matrix = shallow_copy(self)
        object.__setattr__(selected_matrix, "voter_weight_data", selected_data)
        object.__setattr__(selected_matrix, "rankings", selected_rankings)

        unselected_rankings = self.rankings[unselected_rows]
        unselected_rankings.setflags(write=False)
        unselected_matrix = shallow_copy(self)
        object.__setattr__(unselected_matrix, "voter_weight_data", unselected_data)
        object.__setattr__(unselected_matrix, "rankings", unselected_rankings)

        return selected_matrix, unselected_matrix

    def _split_into_unit_weight_rows(self) -> RankMatrix:
        """
        Split each row into one row per voter, that is, per unit of weight.

        Each voter's row repeats its source row's ranking and has weight 1. A row with a
        non-empty voter set gives each of its rows one voter, in sorted order; a row without voters
        gives its rows an empty voter set. A row of weight 0 has no voters, so it is kept as one
        row of weight 0. Labels are reset. Repeating validated rows keeps them valid, so
        construction is bypassed. The repeated rows are not distinct, so the result is not
        ``is_grouped``. A matrix whose weights are all 0 or 1 is returned as is.

        The weights must be integral, and a non-empty voter set must have one voter per unit of
        weight, as ``_validate_one_voter_per_unit_weight`` checks.

        Returns:
            RankMatrix: Matrix with one row of weight 1 per voter, and one row of weight 0 per
                zero-weight row.
        """
        split_data, repeats = self.voter_weight_data._split_into_unit_weight_rows()
        if split_data is self.voter_weight_data:
            return self

        split_rankings = np.repeat(self.rankings, repeats, axis=0)
        split_rankings.setflags(write=False)
        split_matrix = shallow_copy(self)
        object.__setattr__(split_matrix, "voter_weight_data", split_data)
        object.__setattr__(split_matrix, "rankings", split_rankings)
        object.__setattr__(split_matrix, "is_grouped", False)
        return split_matrix

    def _pad_rankings(self, num_ranking_positions: int) -> RankMatrix:
        """
        Pad every ranking with unranked positions to ``num_ranking_positions``.

        Padding only appends ``END_OF_RANKING_ID`` positions, so the rankings stay valid and
        construction is bypassed. Rows stay distinct, so ``is_grouped`` and labels are kept. A
        matrix already ``num_ranking_positions`` wide is returned as is.

        Args:
            num_ranking_positions (int): Number of ranking positions to pad to, at least
                ``num_ranking_positions`` of the matrix.

        Returns:
            RankMatrix: Matrix with ``num_ranking_positions`` ranking positions and columns.

        Raises:
            ValueError: ``num_ranking_positions`` is fewer than the matrix's ranking positions.
        """
        if num_ranking_positions == self.num_ranking_positions:
            return self
        if num_ranking_positions < self.num_ranking_positions:
            raise ValueError(
                f"Cannot pad rankings of {self.num_ranking_positions} positions to fewer"
                f" positions, {num_ranking_positions}."
            )

        padded_rankings = np.full(
            (len(self), num_ranking_positions), END_OF_RANKING_ID, dtype=np.intp
        )
        padded_rankings[:, : self.num_ranking_positions] = self.rankings
        padded_rankings.setflags(write=False)

        padded_matrix = shallow_copy(self)
        object.__setattr__(padded_matrix, "rankings", padded_rankings)
        object.__setattr__(
            padded_matrix,
            "ranking_columns",
            tuple(f"{RANKING_COLUMN_PREFIX}{i + 1}" for i in range(num_ranking_positions)),
        )
        return padded_matrix

    def where(self, ranking_ids: NDArray[np.intp]) -> NDArray[np.intp]:
        """
        Find the rows holding exactly the given ranking, given as candidate-set IDs.

        Args:
            ranking_ids (NDArray[np.intp]): One candidate-set ID of this matrix per ranking
                position, including trailing ``END_OF_RANKING_ID`` padding, as in a row of
                ``rankings``.

        Returns:
            NDArray[np.intp]: Row index of each matching row, in row order. Empty if no row
                matches.

        Raises:
            TypeError: ``ranking_ids`` is not an integer array.
            ValueError: ``ranking_ids`` does not have one entry per ranking position.
        """
        ranking_ids = np.asarray(ranking_ids)
        if ranking_ids.dtype.kind not in "iu":
            raise TypeError("ranking_ids must be an integer array of candidate-set IDs.")
        if ranking_ids.shape != (self.num_ranking_positions,):
            raise ValueError(
                "ranking_ids must have one entry per ranking position,"
                f" {self.num_ranking_positions}, received shape {ranking_ids.shape}."
            )

        return np.flatnonzero(np.all(self.rankings == ranking_ids, axis=1))


def _group_ranking_rows(rankings: NDArray[np.intp]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """
    Identify equal rankings, ordering groups by their first source row.

    Candidate-set IDs must already be canonical, so equal sets have equal IDs. Empty positions and
    tilde padding remain distinct.

    Args:
        rankings (NDArray[np.intp]): Two-dimensional canonical ranking IDs, left unchanged.

    Returns:
        tuple[NDArray[np.intp], NDArray[np.intp]]: Representative source rows and the group
            assigned to each source row. Both arrays are empty for an empty matrix.
    """
    if not len(rankings):
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    if not rankings.shape[1]:
        return np.array([0], dtype=np.intp), np.zeros(len(rankings), dtype=np.intp)

    rows = np.ascontiguousarray(rankings)  # each row continuous in memory

    row_dtype = np.dtype(
        (np.void, rows.dtype.itemsize * rows.shape[1])
    )  # size of each row in bytes

    # view interprets each row is a single void element (fixed size block of raw bytes) so that we
    # may use it as a key for np.unique.
    row_keys = rows.view(row_dtype).reshape(-1)

    _, first_rows_idx, group_ids = np.unique(
        row_keys,
        return_index=True,
        return_inverse=True,
    )

    group_order = np.argsort(first_rows_idx)
    reordered_ids = np.empty(len(group_order), dtype=np.intp)
    reordered_ids[group_order] = np.arange(len(group_order))

    return first_rows_idx[group_order], reordered_ids[group_ids]


def _concatenate_rank_matrices(
    matrices: Sequence[RankMatrix],
    candidates: tuple[Candidate, ...],
    max_ranking_length: int,
) -> RankMatrix:
    """
    Concatenate rows, remapping candidate-set IDs and padding shorter rankings.

    Args:
        matrices (Sequence[RankMatrix]): Nonempty sequence of matrices in source row order.
        candidates (tuple[Candidate, ...]): Combined candidate universe.
        max_ranking_length (int): Output width, at least the width of each source matrix that
            has rows. A matrix without rows may be wider, since it has no rankings to keep.

    Returns:
        RankMatrix: Owned combined arrays with a canonical candidate-set table and reset labels.

    Raises:
        ValueError: A source matrix with rows is wider than ``max_ranking_length``, so rankings
            would be cut.
    """
    data = _concatenate_voter_weight_data([matrix.voter_weight_data for matrix in matrices])
    rankings = np.full((len(data), max_ranking_length), END_OF_RANKING_ID, dtype=np.intp)
    candidate_set_ids = {EMPTY_CANDIDATE_SET: EMPTY_SET_ID, END_OF_RANKING_SET: END_OF_RANKING_ID}

    offset = 0

    for matrix in matrices:
        remapping = np.empty(len(matrix.cand_sets), dtype=np.intp)
        for slot, candidate_set in enumerate(matrix.cand_sets):
            remapping[slot] = candidate_set_ids.setdefault(
                candidate_set, len(candidate_set_ids) + EMPTY_SET_ID
            )

        if not len(matrix):
            continue
        if matrix.num_ranking_positions > max_ranking_length:
            raise ValueError(
                f"Cannot fit rankings of length {matrix.num_ranking_positions} into"
                f" max_ranking_length {max_ranking_length}; rankings are only padded, never cut."
            )

        end = offset + len(matrix)
        rankings[offset:end, : matrix.num_ranking_positions] = remapping[
            matrix.rankings - EMPTY_SET_ID
        ]
        offset = end

    return RankMatrix(
        voter_weight_data=data,
        rankings=rankings,
        cand_sets=tuple(candidate_set_ids),
        ranking_columns=tuple(f"{RANKING_COLUMN_PREFIX}{i + 1}" for i in range(max_ranking_length)),
        candidates=tuple(candidates),
    )
