from fractions import Fraction
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from votekit.exceptions import ProfileError
from votekit.pref_profile import (
    CleanedRankProfile,
    CleanedScoreProfile,
    PreferenceProfile,
    RankProfile,
    ScoreProfile,
)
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
    assert profile.to_vkp(compression="none") == path.read_bytes()
    loaded = PreferenceProfile.from_vkp(path)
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
    assert loaded.to_vkp(compression="none") == path.read_bytes()


@pytest.mark.parametrize("compression", ["none", "zstd"])
@pytest.mark.parametrize("score", [0, 255, 256, 65535, 65536, 2**32 - 1, 2**32, 1.125, np.inf])
def test_score_widths_and_reordered_columns(score, compression, monkeypatch):
    shared = ProfileVoterWeightData(np.ones(256), None, WeightKind.FLOAT)
    matrix = ScoreMatrix(shared, np.tile([float(score), 0.0], (256, 1)), ("B", "A"), ("A", "B"))
    source = ScoreProfile._from_matrix(matrix)

    def unexpected_access(*args):
        pytest.fail("VKP materialized ballots or a dataframe")

    monkeypatch.setattr(ScoreProfile, "ballots", property(unexpected_access))
    monkeypatch.setattr(ScoreMatrix, "to_df", unexpected_access)
    encoded = source.to_vkp(compression=compression)
    assert encoded == source.to_vkp(compression=compression)
    restored = ScoreProfile.from_vkp(encoded)
    assert isinstance(restored, ScoreProfile)
    np.testing.assert_array_equal(restored._matrix.scores, matrix.scores[:, ::-1])


def test_zero_and_uniform_fraction_weights():
    negative = _score_profile([[0], [1]], np.array([-0.0, 0.5]))
    positive = _score_profile([[0], [1]], np.array([0.0, 0.5]))
    assert negative.to_vkp() == positive.to_vkp()

    for value in (Fraction(0), Fraction(1, 3), Fraction(1, 2**80)):
        source = _score_profile(np.zeros((100, 1)), np.full(100, value, object))
        restored = PreferenceProfile.from_vkp(source.to_vkp())
        assert restored.total_ballot_wt == 100 * value
        assert restored._matrix.voter_weight_data.weight_kind is WeightKind.FRACTION


def test_voter_omission_and_empty_identifiers():
    source = _score_profile([[1]], np.ones(1), voters=np.array([frozenset({""})]))
    voters = ScoreProfile.from_vkp(source.to_vkp())._matrix.voter_weight_data.voter_sets
    assert voters is not None and voters[0] == {""}
    empty = _score_profile([[1]], np.ones(1), voters=np.array([frozenset()]))
    assert source.to_vkp(include_voter_set=False) == empty.to_vkp()


def test_extended_precision_and_atomic_output(tmp_path):
    path = tmp_path / "test.vkp"
    path.write_bytes(b"original")
    bad = _score_profile([[1]], np.ones(1), voters=np.array([frozenset({3})]))
    with pytest.raises(TypeError):
        bad.to_vkp(path)
    assert path.read_bytes() == b"original"

    if np.finfo(np.longdouble).nmant > np.finfo(float).nmant:
        scores = np.array([[np.nextafter(np.longdouble(1), np.longdouble(2))]])
        matrix = ScoreMatrix(bad._matrix.voter_weight_data, scores, ("A",), ("A",))
        with pytest.raises(ValueError, match="float64"):
            ScoreProfile._from_matrix(matrix).to_vkp(path, include_voter_set=False)
        assert path.read_bytes() == b"original"


class _SequentialStream(BytesIO):
    def seekable(self):
        return False

    def read(self, size: int | None = -1) -> bytes:
        assert size is not None and 0 < size <= 1024**2
        return super().read(min(size, 3))


def test_paths_streams_and_urls(tmp_path, monkeypatch):
    profile = RankProfile.from_vkp(FIXTURES / "tied_rank.vkp")
    path = tmp_path / "test.vkp"
    profile.to_vkp(path)
    assert RankProfile.from_vkp(path.as_uri()) == profile

    buffer = BytesIO()
    profile.to_vkp(buffer)
    assert buffer.getvalue() == path.read_bytes()
    stream = _SequentialStream(buffer.getvalue())
    assert PreferenceProfile.from_vkp(stream) == profile
    assert not stream.closed
    with pytest.raises(ValueError):
        profile.to_vkp(stream)
    assert stream.getvalue() == buffer.getvalue()

    response = _SequentialStream(buffer.getvalue())
    monkeypatch.setattr("urllib.request.urlopen", lambda url: response)
    assert RankProfile.from_vkp("https://example.org/profile.vkp") == profile
    assert response.closed


@pytest.mark.parametrize(
    "source,expected,wrong",
    [
        (
            CleanedRankProfile(parent_profile=RankProfile(), df_index_column=[]),
            RankProfile,
            ScoreProfile,
        ),
        (
            CleanedScoreProfile(parent_profile=ScoreProfile(), df_index_column=[]),
            ScoreProfile,
            RankProfile,
        ),
    ],
)
def test_strict_kind_and_cleaned_profiles(source, expected, wrong):
    assert type(type(source).from_vkp(source.to_vkp())) is expected
    with pytest.raises(ProfileError):
        wrong.from_vkp(source.to_vkp())


def test_unsupported_write_options():
    with pytest.raises(ValueError):
        PreferenceProfile().to_vkp()
    with pytest.raises(ValueError):
        RankProfile().to_vkp(
            compression="unknown"  # type: ignore[arg-type, ty:invalid-argument-type]
        )


@pytest.mark.parametrize("invalid", [42, object()])
def test_unsupported_io_types(invalid):
    with pytest.raises(TypeError):
        RankProfile.from_vkp(invalid)
    with pytest.raises(TypeError):
        RankProfile().to_vkp(invalid)


@pytest.mark.parametrize("count", [128, 129, 32768, 32769])
def test_ranking_width_includes_unranked_candidates(count):
    shared = ProfileVoterWeightData(np.ones(1), None, WeightKind.FLOAT)
    matrix = RankMatrix.from_candidate_ids(
        rankings=np.array([[count - 1]]), candidates=range(count), voter_weight_data=shared
    )
    source = RankProfile._from_matrix(matrix, max_ranking_length=1)
    restored = RankProfile.from_vkp(source.to_vkp())
    assert isinstance(restored, RankProfile)
    assert restored.candidates == tuple(range(count))
    np.testing.assert_array_equal(restored._matrix.rankings, matrix.rankings)


def test_zero_width_and_unused_ties():
    shared = ProfileVoterWeightData(
        np.ones(2), None, WeightKind.FLOAT, ballot_index=np.array([1, 4])
    )
    rank = RankMatrix.from_candidate_ids(
        rankings=np.empty((2, 0), int), candidates=("Z",), voter_weight_data=shared
    )
    score = ScoreMatrix(shared, np.empty((2, 0)), (), ())
    for source in (
        RankProfile._from_matrix(rank, max_ranking_length=0),
        ScoreProfile._from_matrix(score),
    ):
        loaded = PreferenceProfile.from_vkp(source.to_vkp())
        assert loaded.num_ballots == 2
        assert loaded.candidates == source.candidates
        assert loaded._matrix.voter_weight_data.ballot_index is None

    matrix = RankMatrix(
        voter_weight_data=shared,
        rankings=np.array([[1, 2, -1], [-2, 0, -1]]),
        cand_sets=tuple(map(frozenset, ("", "~", "B", "AB", "A", "AC"))),
        ranking_columns=("Ranking_2", "Ranking_4", "Ranking_5"),
        candidates=("A", "B"),
    )
    profile = RankProfile._from_matrix(matrix, max_ranking_length=3)
    restored = RankProfile.from_vkp(profile.to_vkp())
    assert isinstance(restored, RankProfile)
    assert restored._matrix.ranking_columns == ("Ranking_1", "Ranking_2", "Ranking_3")
    assert restored._matrix.cand_sets == tuple(map(frozenset, ("", "~", "A", "B", "AB")))
    np.testing.assert_array_equal(restored._matrix.rankings, [[2, 0, -1], [-2, 1, -1]])


def test_all_nine_sections_and_mixed_compression():
    weights = np.full(256, Fraction(1, 2**70), object)
    voters = np.array([frozenset({f"voter-{i}"}) for i in range(256)])
    source = _score_profile(np.zeros((256, 1)), weights, voters=voters)
    encoded = source.to_vkp()
    assert encoded[7] == 9
    restored = PreferenceProfile.from_vkp(encoded)
    np.testing.assert_array_equal(restored._matrix.voter_weight_data.voter_sets, voters)
    np.testing.assert_array_equal(restored._matrix.voter_weight_data.weights, weights)
    assert restored.to_vkp() == encoded


def test_repeated_candidates_preserved_in_rankings():
    shared = ProfileVoterWeightData(np.array([1.0, 2.0]), None, WeightKind.FLOAT)
    matrix = RankMatrix(
        voter_weight_data=shared,
        rankings=np.array([[0, 0, 1], [2, 0, -1]]),
        cand_sets=tuple(map(frozenset, ("", "~", "A", "B", "AB"))),
        ranking_columns=("Ranking_1", "Ranking_2", "Ranking_3"),
        candidates=("A", "B"),
    )
    source = RankProfile._from_matrix(matrix, max_ranking_length=3)

    restored = RankProfile.from_vkp(source.to_vkp())
    assert isinstance(restored, RankProfile)
    assert restored.max_ranking_length == 3
    np.testing.assert_array_equal(restored._matrix.rankings, matrix.rankings)


def test_write_to_stream_at_nonzero_offset():
    profile = RankProfile.from_vkp(FIXTURES / "tied_rank.vkp")
    expected_vkp = profile.to_vkp()
    prefix = b"prefix"
    buffer = BytesIO()
    buffer.write(prefix)

    profile.to_vkp(buffer)

    assert not buffer.closed
    assert buffer.tell() == len(prefix) + len(expected_vkp)
    assert buffer.getvalue()[: len(prefix)] == prefix
    assert buffer.getvalue()[len(prefix) :] == expected_vkp
