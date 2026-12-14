from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from votekit.pref_profile import (
    RankProfile,
    ScoreProfile,
)
from votekit.pref_profile.io import vkp
from votekit.pref_profile.profile_matrix import (
    ProfileVoterWeightData,
    RankMatrix,
    ScoreMatrix,
    WeightKind,
)

FIXTURES = Path(__file__).parent / "data" / "vkp" / "v1"


def _score_profile(scores, weights, candidates=("A",), voters=None) -> ScoreProfile:
    kind = WeightKind.FRACTION if weights.dtype == object else WeightKind.FLOAT
    data = ProfileVoterWeightData(weights, voters, kind)
    matrix = ScoreMatrix(data, np.asarray(scores, dtype=float), candidates, candidates)
    return ScoreProfile._from_matrix(matrix)


def _fixture_profiles():
    yield "empty_rank", RankProfile()
    yield "empty_score", ScoreProfile()
    yield "empty_fraction", _score_profile(np.empty((0, 0)), np.empty(0, object), ())
    matrix = RankMatrix.from_candidate_ids(
        rankings=np.array([[0]]),
        candidates=("A",),
        voter_weight_data=ProfileVoterWeightData(np.ones(1), None, WeightKind.FLOAT),
    )
    yield "single_rank", RankProfile._from_matrix(matrix, max_ranking_length=1)

    tied = RankMatrix(
        voter_weight_data=ProfileVoterWeightData(np.array([1.0, 0.0]), None, WeightKind.FLOAT),
        rankings=np.array([[2, 0, -1], [-2, 1, -1]]),
        cand_sets=tuple(map(frozenset, ("", "~", "A", "B", "AB"))),
        ranking_columns=("Ranking_1", "Ranking_2", "Ranking_3"),
        candidates=("A", "B"),
    )
    yield "tied_rank", RankProfile._from_matrix(tied, max_ranking_length=3)

    yield (
        "fractional_weights",
        _score_profile([[2], [3]], np.array([Fraction(1, 2), Fraction(2, 257)])),
    )
    yield (
        "bigint_weights",
        _score_profile([[2], [3]], np.array([Fraction(0), Fraction(2**64, 2**64 + 1)])),
    )
    yield "mixed_candidates", _score_profile([[1, 2, 3]], np.ones(1), ("1", 1, 2**64))
    yield (
        "voters",
        _score_profile(
            [[1], [0]], np.array([1.0, 2.0]), voters=np.array([frozenset({"", "é"}), frozenset()])
        ),
    )
    yield "infinite_scores", _score_profile([[np.inf, 0.5]], np.array([0.25]), ("A", "B"))


@pytest.mark.parametrize("name,profile", tuple(_fixture_profiles()))
def test_independent_v1_fixtures(name, profile):
    path = FIXTURES / f"{name}.vkp"
    assert vkp.write_vkp(profile._matrix, None, compression="none") == path.read_bytes()
    loaded = vkp.read_vkp(path)
    assert type(loaded) is type(profile)
    assert loaded.candidates == profile.candidates
    assert tuple(map(type, loaded.candidates)) == tuple(map(type, profile.candidates))
    if isinstance(profile, RankProfile):
        assert isinstance(loaded, RankProfile)
        assert loaded.max_ranking_length == profile.max_ranking_length
        assert loaded._matrix.cand_sets == profile._matrix.cand_sets
        np.testing.assert_array_equal(loaded._matrix.rankings, profile._matrix.rankings)
    else:
        assert isinstance(loaded, ScoreProfile)
        np.testing.assert_array_equal(loaded._matrix.scores, profile._matrix.scores)

    expected = profile._matrix.voter_weight_data
    actual = loaded._matrix.voter_weight_data
    assert actual.weight_kind is expected.weight_kind
    np.testing.assert_array_equal(actual.weights, expected.weights)
    np.testing.assert_array_equal(actual.voter_sets, expected.voter_sets)
    assert vkp.write_vkp(loaded._matrix, None, compression="none") == path.read_bytes()
