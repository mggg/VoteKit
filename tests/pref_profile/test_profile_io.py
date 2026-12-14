import pickle

import pytest

from votekit.ballot import RankBallot, ScoreBallot
from votekit.pref_profile import PreferenceProfile, RankProfile, ScoreProfile


@pytest.mark.parametrize("profile_type", [RankProfile, ScoreProfile])
def test_empty_csv_raises_value_error(tmp_path, profile_type):
    path = tmp_path / "empty.csv"
    path.touch()

    with pytest.raises(ValueError):
        profile_type.from_csv(path)


@pytest.mark.parametrize(
    "profile",
    [
        RankProfile(ballots=[RankBallot(ranking=[{"A"}])]),
        ScoreProfile(ballots=[ScoreBallot(scores={"A": 1})]),
    ],
)
def test_csv_rejects_missing_weight_separators(tmp_path, profile):
    path = tmp_path / "profile.csv"
    profile.to_csv(path)

    contents = path.read_text(encoding="utf-8")
    path.write_text(contents.replace("&,Weight,&", "Weight"), encoding="utf-8")

    with pytest.raises(ValueError):
        type(profile).from_csv(path)


def test_pickle_rejects_non_profile(tmp_path):
    path = tmp_path / "other.pkl"
    path.write_bytes(pickle.dumps(42))

    with pytest.raises(ValueError, match="PreferenceProfile"):
        PreferenceProfile.from_pickle(path)


def test_missing_pickle_is_a_local_file_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        PreferenceProfile.from_pickle(str(tmp_path / "missing.pkl"))


def test_csv_encoding_failure_preserves_previous_file(tmp_path):
    path = tmp_path / "profile.csv"
    path.write_bytes(b"previous contents")
    # A lone surrogate fails UTF-8 encoding after the CSV header has been written.
    ballot = RankBallot(ranking=[{"A"}], voter_set={"\ud800"})
    profile = RankProfile(ballots=[ballot])

    with pytest.raises(UnicodeEncodeError):
        profile.to_csv(path, include_voter_set=True)

    assert path.read_bytes() == b"previous contents"
    assert list(tmp_path.iterdir()) == [path]


def test_short_rank_row_cannot_shift_weight_column(tmp_path):
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}])], max_ranking_length=2)
    path = tmp_path / "profile.csv"
    profile.to_csv(path)
    contents = path.read_text(encoding="utf-8")
    path.write_text(contents.replace(",,&", ",&"), encoding="utf-8")

    with pytest.raises(ValueError, match="ranking columns"):
        RankProfile.from_csv(path)


def test_interrupted_pickle_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "profile.pkl"
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}])])
    profile.to_pickle(path)

    def interrupt_dump(profile, file):
        file.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(pickle, "dump", interrupt_dump)
    with pytest.raises(KeyboardInterrupt):
        profile.to_pickle(path)

    assert RankProfile.from_pickle(path) == profile
    assert list(tmp_path.iterdir()) == [path]
