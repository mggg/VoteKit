import math
from copy import copy as shallow_copy
from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np

from votekit.pref_profile.profile_matrix import ScoreMatrix
from votekit.pref_profile.profile_transform.transform_utils import (
    _validate_one_voter_per_unit_weight,
)


@dataclass(frozen=True)
class JitterScores:
    """
    ProfileTransform class to jitter a random candidate's score up or down for each voter.

    Each voter draws one of its candidates uniformly, then its own step from ``jitter_type``. The
    step dicates how much and in what direction the candidate's score moves. The sampled step is
    added to the candidate's score. The jittered score is clamped to be at least 0 and at most
    ``max_score`` if provided.

    Jitter steps are drawn from one of three distributions based on ``jitter_type``. The
    ``max_jitter_step`` determines the range of the distribution. The options are:

    - ``"uniform"``: every step in [-max_jitter_step, max_jitter_step] is equally likely,
        including 0.
    - ``"binomial"``: step is sampled from Binomial(2 * ``max_jitter_step``, 0.5) shifted to center
        at 0; step size of 0 is most likely and large steps are less likely.
    - ``None``: step size is exactly ``max_jitter_step`` up or down, each with the same probability.

    Use with ``transform``. Each voter is jittered independently, so rows are split into one row
    per unit of weight. A zero-weight ballot has no voters, so it is kept unchanged.
    The random noise generator ``transform`` passes in is used to sample the candidates to jitter
    and steps to jitter by.

    Attributes:
        max_score (float | None, optional): Highest score a jittered score can reach. Defaults to
            None.
        max_jitter_step (int, optional): Largest step size a score can be jittered up or down.
            Defaults to 1.
        jitter_type (Literal["uniform", "binomial"] | None, optional): Distribution of the steps.
            Defaults to "uniform".

    Raises:
        ValueError: ``max_jitter_step`` is not a positive integer, ``jitter_type`` is not one of
            the options, or ``max_score`` is not a non-negative finite number.
        ValueError: A ballot already gives a declared candidate a score above ``max_score``.
        ValueError: The matrix has non-integral weights, so its voters cannot be counted.
        ValueError: A row's non-empty voter set does not have one voter per unit of weight.
    """

    max_score: float | None = None
    max_jitter_step: int = 1
    jitter_type: Literal["uniform", "binomial"] | None = "uniform"

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_jitter_step, bool)
            or not isinstance(self.max_jitter_step, int)
            or self.max_jitter_step <= 0
        ):
            raise ValueError(
                f"max_jitter_step must be a positive integer, received {self.max_jitter_step}."
            )
        if self.jitter_type not in ("uniform", "binomial", None):
            raise ValueError(
                "jitter_type must be 'uniform', 'binomial', or None, received"
                f" {self.jitter_type!r}."
            )
        if self.max_score is not None and (
            isinstance(self.max_score, bool)
            or not isinstance(self.max_score, Real)
            or not math.isfinite(self.max_score)
            or self.max_score < 0
        ):
            raise ValueError(
                f"max_score must be a non-negative finite number, received {self.max_score}."
            )

    def transform_matrix(self, matrix: ScoreMatrix, rng: np.random.Generator) -> ScoreMatrix:
        if len(matrix) == 0:
            return matrix

        _validate_one_voter_per_unit_weight(matrix)

        declared_columns = np.array([col for _, col in matrix._declared_score_columns])
        if len(declared_columns) == 0:
            return matrix

        if self.max_score is not None:
            declared_scores = matrix.scores[:, declared_columns]
            if np.any(declared_scores > self.max_score):
                raise ValueError(
                    f"max_score {self.max_score} is below max score given in the matrix,"
                    f" {np.max(declared_scores)}. Set max_score to at least the profile's"
                    " highest score."
                )

        # one row per voter, so each voter gets its own jitter sampled at random.
        voter_matrix = matrix._split_into_unit_weight_rows()
        scores = voter_matrix.scores.copy()
        # only jitter voters with positive weight
        voters = np.flatnonzero(voter_matrix.voter_weight_data.weights > 0)

        # each voter draws a declared candidate, then its own step for that candidate
        jitter_columns = declared_columns[rng.integers(0, len(declared_columns), size=len(voters))]
        max_step = self.max_jitter_step
        if self.jitter_type == "uniform":
            jitter_steps = rng.integers(-max_step, max_step + 1, size=len(voters))
        elif self.jitter_type == "binomial":
            jitter_steps = rng.binomial(2 * max_step, 0.5, size=len(voters)) - max_step
        else:
            directions = 2 * rng.integers(0, 2, size=len(voters)) - 1
            jitter_steps = max_step * directions

        upper_score_limit = np.inf if self.max_score is None else self.max_score
        scores[voters, jitter_columns] = np.clip(
            scores[voters, jitter_columns] + jitter_steps, 0, upper_score_limit
        )
        scores.setflags(write=False)

        jittered_matrix = shallow_copy(voter_matrix)
        object.__setattr__(jittered_matrix, "scores", scores)
        return jittered_matrix


@dataclass(frozen=True)
class ShuffleScores:
    """
    ProfileTransform class to randomly shuffle each voter's scores among the declared candidates.

    Each voter's scores for the declared candidates, including zeros, are permuted at random, so a
    candidate can only receive a score already on that ballot. An unscored candidate has a score
    of 0, so it can receive another candidate's score.

    Use with ``transform``, whose ``per_voter_probability`` selects the voters to shuffle. Each
    voter is shuffled independently, so rows are split into one row per unit of weight. A
    zero-weight ballot has no voters, so it is kept unchanged. The permutations are drawn from
    the generator ``transform`` passes in, so its ``rng`` reproduces them.

    Raises:
        ValueError: The matrix has non-integral weights, so its voters cannot be counted.
        ValueError: A row's non-empty voter set does not have one voter per unit of weight.
    """

    def transform_matrix(self, matrix: ScoreMatrix, rng: np.random.Generator) -> ScoreMatrix:
        if len(matrix) == 0:
            return matrix

        _validate_one_voter_per_unit_weight(matrix)
        voter_matrix = matrix._split_into_unit_weight_rows()

        # only permute voters with positive weight and candidates that are declared
        voters = np.flatnonzero(voter_matrix.voter_weight_data.weights > 0)
        voter_scores = voter_matrix.scores.copy()
        declared_columns = np.array([col for _, col in matrix._declared_score_columns])
        if len(declared_columns) == 0:
            return matrix

        voter_cand_cells = np.ix_(voters, declared_columns)
        voter_scores[voter_cand_cells] = rng.permuted(voter_scores[voter_cand_cells], axis=1)

        voter_scores.setflags(write=False)

        permuted_matrix = shallow_copy(voter_matrix)
        object.__setattr__(permuted_matrix, "scores", voter_scores)
        return permuted_matrix
