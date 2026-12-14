from collections.abc import Mapping
from copy import copy as shallow_copy
from dataclasses import dataclass

import numpy as np

from votekit.constants import (
    EMPTY_SET_ID,
    END_OF_RANKING_ID,
)
from votekit.pref_profile.pref_profile._candidate_names import _normalize_candidate_name
from votekit.pref_profile.profile_matrix import RankMatrix
from votekit.pref_profile.profile_matrix.shared_data import (
    _concatenate_voter_weight_data,
)
from votekit.pref_profile.profile_transform.transform_utils import (
    _int_weights,
    _validate_one_voter_per_unit_weight,
)
from votekit.types import Candidate
from votekit.utils import _validate_candidate_names


@dataclass(frozen=True)
class RelabelCandidates:
    """
    ProfileTransform class to relabel candidates on every ballot by a mapping.

    On every ballot, every occurrence of a candidate in ``mapping`` becomes the candidate it maps
    to, including within ties, so ``{A, C}`` with ``{"A": "D"}`` becomes ``{D, C}``. The mapping is
    applied simultaneously from the original labels, so ``{"A": "B", "B": "C"}`` relabels A > B as
    B > C. Candidates map to candidates, not to or from ties.

    A candidate may map onto an existing candidate or a new candidate. Mapping onto an existing
    candidate can create repeats, since a ballot that ranks both then ranks that candidate twice,
    or collapse ties, since a tie holding both becomes the one candidate. A new candidate is
    appended to the matrix's candidates. Relabeled candidates stay in the matrix's candidates.

    The mapping is copied when the transform is constructed, and its keys and values are
    normalized by stripping surrounding whitespace, so ``{" A ": " D "}`` works like
    ``{"A": "D"}``. Keys that are the same after stripping whitespace collapse into one entry, and
    the later entry's value is used. A key that normalizes to its own value, such as
    ``{" A ": "A"}``, leaves the ballots unchanged.

    Attributes:
        mapping (Mapping[Candidate, Candidate]): Candidate relabeling dictionary.

    Raises:
        TypeError: A key or value of ``mapping`` is not a string or a non-boolean integer.
        ValueError: A key or value of ``mapping`` is a negative integer, is "~", or contains ":".
        ProfileError: A key or value of ``mapping`` is reserved for a ranking column.
        ValueError: A key of ``mapping`` is not one of the profile's candidates, when the
            transform is applied.
    """

    mapping: Mapping[Candidate, Candidate]

    def __post_init__(self) -> None:
        normalized_mapping = {
            _normalize_candidate_name(orig_cand): _normalize_candidate_name(new_cand)
            for orig_cand, new_cand in dict(self.mapping).items()
        }

        _validate_candidate_names(normalized_mapping.keys(), "RelabelCandidates mapping keys")
        _validate_candidate_names(normalized_mapping.values(), "RelabelCandidates mapping values")
        object.__setattr__(self, "mapping", normalized_mapping)

    def transform_matrix(self, matrix: RankMatrix, rng: np.random.Generator) -> RankMatrix:
        undeclared_cands = set(self.mapping) - set(matrix.candidates)
        if undeclared_cands:
            raise ValueError(
                f"RelabelCandidates got candidates {undeclared_cands} not in the profile's"
                f" candidates {matrix.candidates}. Add them to profile prior to transform."
            )

        relabel_cands = {
            orig_cand: new_cand
            for orig_cand, new_cand in self.mapping.items()
            if orig_cand != new_cand
        }

        if not relabel_cands:
            return matrix

        cand_sets = matrix.cand_sets
        id_mapping = np.arange(EMPTY_SET_ID, EMPTY_SET_ID + len(cand_sets), dtype=np.intp)
        cand_set_to_id = {
            cand_set: cand_set_id for cand_set_id, cand_set in matrix.iter_candidate_sets()
        }
        # the reserved empty and unranked sets keep their IDs
        for slot, cand_set in enumerate(cand_sets[2:], start=2):
            if cand_set.isdisjoint(relabel_cands):
                continue
            relabeled_set = frozenset(relabel_cands.get(cand, cand) for cand in cand_set)
            id_mapping[slot] = cand_set_to_id.setdefault(
                relabeled_set, len(cand_set_to_id) + EMPTY_SET_ID
            )

        existing_cands = set(matrix.candidates)
        added_cands = tuple(
            dict.fromkeys(
                new_cand for new_cand in relabel_cands.values() if new_cand not in existing_cands
            )
        )
        relabeled_rankings = id_mapping[matrix.rankings - EMPTY_SET_ID]
        relabeled_rankings.setflags(write=False)

        relabeled_matrix = shallow_copy(matrix)
        object.__setattr__(relabeled_matrix, "rankings", relabeled_rankings)
        object.__setattr__(relabeled_matrix, "cand_sets", tuple(cand_set_to_id))
        object.__setattr__(relabeled_matrix, "candidates", matrix.candidates + added_cands)
        return relabeled_matrix


@dataclass
class SwapCandidates:
    """
    ProfileTransform class to swap two candidates on every ballot.

    On every ballot, ``candidate_a`` and ``candidate_b`` take each other's positions, including
    within ties, so ``{A, C}`` becomes ``{B, C}``. The swap is a ``RelabelCandidates`` of the two
    candidates as each other but swapping positions is ambiguous when a ballot ranks either
    candidate multiple times, so such a ballot raises an error instead.

    Attributes:
        candidate_a (Candidate): Candidate to swap with candidate_b.
        candidate_b (Candidate): Candidate to swap with candidate_a.

    Raises:
        ProfileError: Either candidate name is reserved for a ranking column.
        ValueError: candidate_a or candidate_b is not one of the profile's candidates.
        ValueError: A ballot ranks candidate_a or candidate_b in more than one position, so the
            swap is ambiguous.
    """

    candidate_a: Candidate
    candidate_b: Candidate

    def transform_matrix(self, matrix: RankMatrix, rng: np.random.Generator) -> RankMatrix:
        swap = RelabelCandidates(
            {self.candidate_a: self.candidate_b, self.candidate_b: self.candidate_a}
        )
        candidate_a = _normalize_candidate_name(self.candidate_a)
        candidate_b = _normalize_candidate_name(self.candidate_b)

        undeclared_cands = {candidate_a, candidate_b} - set(matrix.candidates)
        if undeclared_cands:
            raise ValueError(
                f"SwapCandidates got candidates {undeclared_cands} not in the profile's"
                f" candidates {matrix.candidates}. Add them to profile prior to transform."
            )
        if candidate_a == candidate_b:
            return matrix

        cand_sets = matrix.cand_sets
        has_a = np.fromiter((candidate_a in s for s in cand_sets), bool, len(cand_sets))
        has_b = np.fromiter((candidate_b in s for s in cand_sets), bool, len(cand_sets))
        slots = matrix.rankings - EMPTY_SET_ID
        repeated = (np.count_nonzero(has_a[slots], axis=1) > 1) | (
            np.count_nonzero(has_b[slots], axis=1) > 1
        )
        if np.any(repeated):
            row_idx = int(np.flatnonzero(repeated)[0])
            raise ValueError(
                f"Cannot swap {candidate_a} and {candidate_b}: the ballot"
                f" {matrix.get_ranking(row_idx)} ranks one of them in more than one position."
                " Use RelabelCandidates to relabel every occurrence."
            )

        return swap.transform_matrix(matrix, rng)


@dataclass
class SwapAdjacentRankPositions:
    """
    ProfileTransform class to swap one random pair of adjacent ranking positions for each voter.

    For each voter, a position is drawn uniformly from the gaps between the profile's ranking
    positions or no swap. The candidate sets adjacent to that gap are swapped. If the gap is at the
    end of the ranking positions, or either position is unranked padding, the ballot is unchanged.
    An empty ranking position is swapped like any other position.

    Use with ``transform``, whose ``per_voter_probability`` selects the voters to swap. The swaps
    are drawn from the generator ``transform`` passes in, so its ``rng`` reproduces them.

    Attributes:
        normalize_by_ballot_length (bool, optional): Swap probabilities are normalized by either the
            number of ranking positions in the matrix or by the ballot length, i.e. number of rank
            positions before the end of ranking. Either length is capped at ``max_rank`` if given.
            Defaults to False, where the probabilities are normalized by the number of ranking
            positions.
        max_rank (int | None, optional): Number of top ranking positions a swap can touch. With
            ``max_rank=3``, positions 1, 2, and 3 can be swapped with each other, but position 3
            cannot be swapped with position 4. Defaults to None, which allows every position.

    Raises:
        ValueError: ``max_rank`` is not a positive integer.
        ValueError: The matrix has non-integral weights, so its voters cannot be counted.
        ValueError: A row's non-empty voter set does not have one voter per unit of weight.
    """

    normalize_by_ballot_length: bool = False
    max_rank: int | None = None

    def transform_matrix(self, matrix: RankMatrix, rng: np.random.Generator) -> RankMatrix:
        _validate_one_voter_per_unit_weight(matrix)

        if self.max_rank is not None and (
            isinstance(self.max_rank, bool)
            or not isinstance(self.max_rank, int)
            or self.max_rank <= 0
        ):
            raise ValueError(f"max_rank must be a positive integer, received {self.max_rank}.")

        if len(matrix) == 0 or matrix.num_ranking_positions < 2:
            return matrix

        num_positions = matrix.num_ranking_positions
        if self.max_rank is not None:
            num_positions = min(num_positions, self.max_rank)

        rank_positions = matrix.rankings[:, :num_positions] != END_OF_RANKING_ID
        rank_swap_gaps = rank_positions[:, 1:]
        no_op_gap = np.ones(len(matrix))

        if self.normalize_by_ballot_length:
            swap_options = np.column_stack((rank_swap_gaps, no_op_gap))

            swap_probabilities = swap_options / np.maximum(rank_positions.sum(axis=1)[:, None], 1)
        else:
            no_op_gaps = np.column_stack((~rank_swap_gaps, no_op_gap))
            no_op_sum = no_op_gaps.sum(axis=1)
            swap_options = np.column_stack((rank_swap_gaps, no_op_sum))
            swap_probabilities = swap_options / num_positions

        weights = _int_weights(matrix.voter_weight_data)
        gap_swaps = rng.multinomial(weights, swap_probabilities)

        # the last column is the no-op gap, so the rest are swaps of positions i and i + 1
        swap_counts = gap_swaps[:, :-1]
        num_swaps = swap_counts.sum(axis=1)
        if not num_swaps.any():
            return matrix

        matrix_to_swap, unswapped_matrix = matrix._apply_bin_mask(num_swaps, rng_func=rng)
        swap_counts = swap_counts[(num_swaps != 0)]
        swapped_rankings, swapped_matrix_data = [], []
        for swap_idx in range(swap_counts.shape[1]):
            if len(matrix_to_swap) == 0:
                break

            swap_counts_for_gap = swap_counts[:, swap_idx]
            if not swap_counts_for_gap.any():
                continue

            swapped_matrix, matrix_to_swap = matrix_to_swap._apply_bin_mask(
                swap_counts_for_gap, rng_func=rng
            )

            new_rankings = swapped_matrix.rankings.copy()
            new_rankings[:, [swap_idx, swap_idx + 1]] = new_rankings[:, [swap_idx + 1, swap_idx]]
            swapped_rankings.append(new_rankings)
            swapped_matrix_data.append(swapped_matrix.voter_weight_data)

            # _apply_bin_mask drops rows with all weight selected from matrix_to_swap.
            # Remove those rows from swap_counts, so matrix_to_swap and swap_counts stay aligned.
            swap_counts[:, swap_idx] = 0
            swap_counts = swap_counts[(swap_counts.any(axis=1))]

        return RankMatrix(
            voter_weight_data=_concatenate_voter_weight_data(
                [unswapped_matrix.voter_weight_data, *swapped_matrix_data]
            ),
            rankings=np.concatenate([unswapped_matrix.rankings, *swapped_rankings]),
            cand_sets=matrix.cand_sets,
            ranking_columns=matrix.ranking_columns,
            candidates=matrix.candidates,
        )
