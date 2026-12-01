"""
How ``map`` and ``transform`` select voters, change their ballots, and build the result.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from votekit._df_schema import RANKING_COLUMN_PREFIX
from votekit.constants import END_OF_RANKING_SET
from votekit.exceptions import TransformContractError
from votekit.pref_profile.profile_matrix import RankMatrix, ScoreMatrix
from votekit.pref_profile.profile_matrix.shared_data import _concatenate_voter_weight_data
from votekit.pref_profile.profile_transform.protocol import (
    MatrixT,
    ProfileTransform,
)
from votekit.types import Candidate
from votekit.utils import sort_candidates_pseudo_lexicographically


def _validate_row_transform_fn(row_transform_fn: Any) -> None:
    """
    Validate the ``row_transform_fn`` of ``map()``.

    Args:
        row_transform_fn (Any): Function to apply to one ballot at a time.

    Raises:
        TransformContractError: ``row_transform_fn`` is a class, a ProfileTransform, or not
            callable.
    """
    if isinstance(row_transform_fn, type):
        raise TransformContractError(
            f"row_transform_fn was given the class {row_transform_fn.__name__}, not a function."
        )
    if isinstance(row_transform_fn, ProfileTransform) and not callable(row_transform_fn):
        raise TransformContractError(
            "row_transform_fn was given a ProfileTransform. Pass it to transform instead of map."
        )
    if not callable(row_transform_fn):
        raise TransformContractError(
            "row_transform_fn must be a function that receives a ranking and a RNG object, received"
            f" {row_transform_fn}."
        )


def _validate_ranking(
    returned_ranking: Any, matrix: RankMatrix, ranking_idx: int
) -> NDArray[np.object_]:
    """
    Converts one ranking returned by ``row_transform_fn`` to a 1D array and checks it can be stored.

    A sequence, such as a list or tuple, is converted with ``np.asarray``. Entries may be sets or
    frozensets, and sets are converted to frozensets. Errors show the returned ranking and the
    original ballot.

    Args:
        returned_ranking (Any): Ranking returned by ``row_transform_fn``.
        matrix (RankMatrix): Matrix the function's input ranking came from.
        ranking_idx (int): Row index in ``matrix`` of the input ranking.

    Returns:
        NDArray[np.object_]: The ranking as a 1D array of frozensets.

    Raises:
        TransformContractError: The ranking is not a 1D array or sequence, holds entries other than
            sets or frozensets, uses "~" inside a candidate set, or pads before a ranked position.
    """
    if not isinstance(returned_ranking, (np.ndarray, Sequence)):
        raise TransformContractError(
            "row_transform_fn must return a 1D array or a sequence, such as a list or tuple."
            f" Returned {returned_ranking} for the ballot {matrix.get_ranking(ranking_idx)}."
        )
    try:
        ranking = np.asarray(returned_ranking, dtype=object)
    except ValueError as error:
        raise TransformContractError(
            "row_transform_fn must return a 1D array or a sequence, such as a list or tuple."
            f" Returned {returned_ranking} for the ballot {matrix.get_ranking(ranking_idx)}."
        ) from error
    if ranking.ndim != 1:
        raise TransformContractError(
            "row_transform_fn must return a 1D array, one entry per ranking position."
            f" Returned {returned_ranking} for the ballot {matrix.get_ranking(ranking_idx)}."
        )

    seen_padding = False
    for position, cand_set in enumerate(ranking):
        if not isinstance(cand_set, (set, frozenset)):
            raise TransformContractError(
                "row_transform_fn must return an array of sets or frozensets of candidates,"
                " padding the end with frozenset({'~'})."
                f" Returned {returned_ranking} for the ballot {matrix.get_ranking(ranking_idx)}."
            )
        cand_set = frozenset(cand_set)
        ranking[position] = cand_set
        if "~" in cand_set and cand_set != END_OF_RANKING_SET:
            raise TransformContractError(
                "row_transform_fn may only use '~' as the padding frozenset({'~'}), not inside"
                f" a candidate set. Returned {returned_ranking} for the ballot"
                f" {matrix.get_ranking(ranking_idx)}."
            )

        if cand_set == END_OF_RANKING_SET:
            seen_padding = True
        elif seen_padding:
            raise TransformContractError(
                "row_transform_fn must put frozenset({'~'}) only at the end of a ranking."
                f" Returned {returned_ranking} for the ballot {matrix.get_ranking(ranking_idx)}."
            )
    return ranking


def _build_rank_matrix(rankings: list[NDArray[np.object_]], matrix: RankMatrix) -> RankMatrix:
    """
    Encodes rankings as a RankMatrix, one max_ranking_length for all of them.

    The max_ranking_length is length of the longest ranking, trailing ``frozenset({"~"})`` included.
    If a tie ranks more distinct candidates than the ranking has positions, the max_ranking_length
    is increased to fit every unique ranked candidate. Shorter rankings are padded with
    ``frozenset({"~"})``.

    If the rankings rank new candidate(s) not in the matrix, then the candidate(s) are added to the
    resulting matrix.

    Args:
        rankings (list[NDArray[np.object_]]): List of ranking rows from ``matrix``.
        matrix (RankMatrix): Matrix the rankings came from, whose weights and voter sets are kept.

    Returns:
        RankMatrix: Matrix of the rankings.
    """
    longest_ranking_length = max(map(len, rankings), default=0)
    if all(len(ranking) == longest_ranking_length for ranking in rankings):
        cand_set_array = np.array(rankings, dtype=object).reshape(
            len(rankings), longest_ranking_length
        )
    else:
        cand_set_array = np.full(
            (len(rankings), longest_ranking_length), END_OF_RANKING_SET, dtype=object
        )
        for ranking_idx, ranking in enumerate(rankings):
            cand_set_array[ranking_idx, : len(ranking)] = ranking

    cands_ranked = frozenset().union(*set(cand_set_array.ravel())) - END_OF_RANKING_SET
    existing_cands = set(matrix.candidates)
    added_cands = tuple(
        cand
        for cand in sort_candidates_pseudo_lexicographically(cands_ranked)
        if cand not in existing_cands
    )

    transformed_matrix = RankMatrix.from_array(
        cand_set_array,
        voter_weight_data=matrix.voter_weight_data,
        ranking_columns=tuple(
            f"{RANKING_COLUMN_PREFIX}{i + 1}" for i in range(longest_ranking_length)
        ),
        candidates=matrix.candidates + added_cands,
    )

    # a tie can rank more distinct candidates than its ranking has positions
    tied_rows = np.flatnonzero(transformed_matrix.has_ties())
    if len(tied_rows):
        max_candidates_ranked = transformed_matrix.max_candidates_ranked()
        if max_candidates_ranked > transformed_matrix.num_ranking_positions:
            transformed_matrix = transformed_matrix._pad_rankings(max_candidates_ranked)

    return transformed_matrix


def _validate_scores(returned_scores: Any, matrix: ScoreMatrix, scores_idx: int) -> NDArray:
    """
    Converts one ballot's scores returned by ``row_transform_fn`` to a 1D array and checks them.

    A sequence, such as a list or tuple, is converted with ``np.asarray``. Errors show the returned
    scores and the original ballot.

    Args:
        returned_scores (Any): Scores returned by ``row_transform_fn``.
        matrix (ScoreMatrix): Matrix the function's input scores came from.
        scores_idx (int): Row index in ``matrix`` of the input scores.

    Returns:
        NDArray: The scores as a 1D array.

    Raises:
        TransformContractError: The scores are not a 1D array or sequence with one non-negative
            number per score column.
    """
    if not isinstance(returned_scores, (np.ndarray, Sequence)):
        raise TransformContractError(
            "row_transform_fn must return a 1D array or a sequence, such as a list or tuple."
            f" Returned {returned_scores} for the ballot {matrix.get_scores(scores_idx)}."
        )
    try:
        scores = np.asarray(returned_scores)
    except ValueError as error:
        raise TransformContractError(
            "row_transform_fn must return a 1D array or a sequence, such as a list or tuple."
            f" Returned {returned_scores} for the ballot {matrix.get_scores(scores_idx)}."
        ) from error

    width = len(matrix.score_columns)
    if scores.shape != (width,):
        raise TransformContractError(
            f"row_transform_fn must return a 1D array of length {width}, one entry per score"
            f" column. Returned {returned_scores} for the ballot {matrix.get_scores(scores_idx)}."
        )
    if scores.dtype.kind not in "iuf":
        raise TransformContractError(
            "row_transform_fn returned a non-numeric score."
            f" Returned {returned_scores} for the ballot {matrix.get_scores(scores_idx)}."
        )
    if np.any(scores < 0):
        raise TransformContractError(
            "row_transform_fn returned a negative score."
            f" Returned {returned_scores} for the ballot {matrix.get_scores(scores_idx)}."
        )
    return scores


def _build_score_matrix(scores_rows: list[NDArray], matrix: ScoreMatrix) -> ScoreMatrix:
    """
    Stacks validated scores as a ScoreMatrix with the same score columns.

    Each ballot keeps its row's weight, voter set, and label.

    Args:
        scores_rows (list[NDArray]): One validated row of scores per row of ``matrix``.
        matrix (ScoreMatrix): Matrix the scores came from, whose weights and voter sets they keep.

    Returns:
        ScoreMatrix: Matrix of the scores. Candidates are ``matrix``'s, followed by candidates of
            undeclared score columns that a positive-weight ballot now scores above 0, in sorted
            order.
    """
    scores = np.array(scores_rows, dtype=np.float64).reshape(
        len(scores_rows), len(matrix.score_columns)
    )
    scored_columns = np.flatnonzero(
        np.any(scores[matrix.voter_weight_data.weights > 0] > 0, axis=0)
    )
    cands_scored = {matrix.score_columns[column] for column in scored_columns}
    existing_cands = set(matrix.candidates)
    added_cands = tuple(
        cand
        for cand in sort_candidates_pseudo_lexicographically(cands_scored)
        if cand not in existing_cands
    )
    return ScoreMatrix(
        voter_weight_data=matrix.voter_weight_data,
        scores=scores,
        score_columns=matrix.score_columns,
        candidates=matrix.candidates + added_cands,
    )


# transform: applying a ProfileTransform to the selected rows


def _validate_profile_transform(profile_transform: Any) -> None:
    """
    Checks that ``profile_transform`` is a ProfileTransform instance.

    Args:
        profile_transform (Any): Object passed to ``transform()``.

    Raises:
        TransformContractError: ``profile_transform`` is a class, or not a ProfileTransform.
    """
    if isinstance(profile_transform, type):
        raise TransformContractError(
            f"profile_transform was given the class {profile_transform.__name__}, not an"
            f" instance. Did you mean to construct it like {profile_transform.__name__}(...)?"
        )
    if not isinstance(profile_transform, ProfileTransform):
        raise TransformContractError(
            "profile_transform must be a ProfileTransform instance, with a transform_matrix"
            f" method, received {profile_transform}. To apply a function to one ballot at a"
            " time, use map."
        )


def _apply_profile_transform(
    profile_transform: ProfileTransform[MatrixT],
    selected_matrix: MatrixT,
    rng: np.random.Generator,
) -> MatrixT:
    """
    Applies a ProfileTransform to the matrix of selected voters.

    Args:
        profile_transform (ProfileTransform): Transform to apply to matrix.
        selected_matrix (RankMatrix | ScoreMatrix): Matrix of the selected rows, each weighted by
            its number of selected voters.
        rng (np.random.Generator): Generator passed to the transform.

    Returns:
        RankMatrix | ScoreMatrix: Perturbed voters.

    Raises:
        TransformContractError: The transform does not return a matrix of the same type.
    """
    result = profile_transform.transform_matrix(selected_matrix, rng)
    if not isinstance(result, type(selected_matrix)):
        raise TransformContractError(
            f"profile_transform must return a {type(selected_matrix).__name__}, got {type(result)}."
        )
    return result


# Building the result from the transformed and unselected rows


def _stack_score_matrices(
    matrices: Sequence[ScoreMatrix], candidates: tuple[Candidate, ...]
) -> ScoreMatrix:
    """
    Stacks the rows of score matrices, taking the union of their score columns.

    Unlike ``_concatenate_score_matrices``, which aligns columns to the candidates, every score
    column is kept, undeclared ones included, in order of first appearance, with NaN (unscored)
    where a matrix lacks a column.

    Args:
        matrices (Sequence[ScoreMatrix]): Nonempty sequence of matrices in row order.
        candidates (tuple[Candidate, ...]): Candidates of the result.

    Returns:
        ScoreMatrix: The rows of every matrix, in order, with reset labels.
    """
    score_columns = tuple(
        dict.fromkeys(cand for matrix in matrices for cand in matrix.score_columns)
    )
    column_positions = {cand: column for column, cand in enumerate(score_columns)}

    scores = np.full((sum(map(len, matrices)), len(score_columns)), np.nan)
    start = 0
    for matrix in matrices:
        end = start + len(matrix)
        positions = [column_positions[cand] for cand in matrix.score_columns]
        scores[start:end, positions] = matrix.scores
        start = end

    return ScoreMatrix(
        voter_weight_data=_concatenate_voter_weight_data(
            [matrix.voter_weight_data for matrix in matrices]
        ),
        scores=scores,
        score_columns=score_columns,
        candidates=candidates,
    )
