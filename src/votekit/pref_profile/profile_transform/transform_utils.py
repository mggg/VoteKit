"""
Helpers shared by the transform protocol, the transforms, ``map``, and ``transform``.

This module imports only ``protocol`` from the rest of the package, so every other module can
import it.
"""

import numpy as np
from numpy.typing import NDArray

from votekit.exceptions import ProfileError
from votekit.pref_profile.profile_matrix import RankMatrix, ScoreMatrix
from votekit.pref_profile.profile_matrix.shared_data import ProfileVoterWeightData


def _validate_one_voter_per_unit_weight(matrix: RankMatrix | ScoreMatrix) -> None:
    """
    Checks that each unit of weight can be treated as one voter.

    Every weight must be integral, and every non-empty voter set must have one voter per unit of
    weight. Needed before voters are sampled from a row's weight or a row is split per voter.

    Args:
        matrix (RankMatrix | ScoreMatrix): Matrix to check.

    Raises:
        ValueError: The matrix has non-integral weights.
        ProfileError: A row's non-empty voter set does not match its weight.
    """
    matrix_data = matrix.voter_weight_data
    if matrix_data.has_fraction_weights:
        integral = all(weight.denominator == 1 for weight in matrix_data.weights)
    else:
        integral = bool(np.all(matrix_data.weights % 1 == 0))

    if not integral:
        raise ValueError(
            "Each unit of weight is treated as one voter, so non-integral weights are not"
            " supported when mapping per voter or sampling voters with a per_voter_probability"
            " other than 0 or 1. Convert the profile to integer weights."
        )

    if matrix_data.voter_sets is None:
        return

    weights = _int_weights(matrix_data)
    voter_set_sizes = np.fromiter(
        map(len, matrix_data.voter_sets), dtype=np.int64, count=len(matrix_data.voter_sets)
    )
    mismatched = np.flatnonzero((voter_set_sizes > 0) & (voter_set_sizes != weights))
    if len(mismatched):
        row_idx = int(mismatched[0])
        if isinstance(matrix, RankMatrix):
            ballot = matrix.get_ranking(row_idx)
        else:
            ballot = matrix.get_scores(row_idx)
        raise ProfileError(
            "Cannot split the voters of a ballot whose voter set does not match its weight. The"
            f" ballot {ballot} has a voter set of size {voter_set_sizes[row_idx]} but weight"
            f" {weights[row_idx]}."
        )


def _int_weights(data: ProfileVoterWeightData) -> NDArray[np.int64]:
    """
    The weights as integers, one per voter.

    The weights are assumed to be integral, and can be converted to integers without error.

    Args:
        data (ProfileVoterWeightData): Voter Set and Weight data of a matrix.

    Returns:
        NDArray[np.int64]: Integer weight of each row.
    """
    if data.has_fraction_weights:
        return np.array([int(weight) for weight in data.weights], dtype=np.int64)
    return data.weights.astype(np.int64)
