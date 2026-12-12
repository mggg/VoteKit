import numpy as np
import pandas as pd
import pytest

from votekit.ballot import ScoreBallot
from votekit.pref_profile import ScoreProfile
from votekit.pref_profile.profile_transform import JitterScores
from votekit.pref_profile.profile_transform.score_transforms import ShuffleScores


def test_jitter_without_a_type_moves_exactly_one_score_by_the_max_step():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 2, "B": 1}, weight=200)], candidates=["A", "B"]
    )

    transformed = profile.transform(JitterScores(jitter_type=None), rng=0)

    scores = [ballot.scores for ballot in transformed.ballots]
    expected = [{"A": 3, "B": 1}, {"A": 1, "B": 1}, {"A": 2, "B": 2}, {"A": 2, "B": 0}]
    assert len(scores) == len(expected)
    assert all(score in scores for score in expected)


def test_jitter_without_a_type_draws_each_move_with_equal_probability():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 2, "B": 1}, weight=1200)], candidates=["A", "B"]
    )

    transformed = profile.transform(JitterScores(jitter_type=None), rng=0)

    assert len(transformed.ballots) == 4
    for ballot in transformed.ballots:
        assert ballot.weight / 1200 == pytest.approx(1 / 4, abs=0.05)


def a_moves(profile, jitter):
    """Share of voters by how far A moved, for a profile whose only candidate is A at 5."""
    transformed = profile.transform(jitter, rng=0)
    total = float(transformed.total_ballot_wt)
    return {
        int(ballot.scores["A"] - 5): float(ballot.weight) / total for ballot in transformed.ballots
    }


@pytest.fixture
def a_at_five() -> ScoreProfile:
    return ScoreProfile(ballots=[ScoreBallot(scores={"A": 5}, weight=20000)], candidates=["A"])


def test_uniform_jitter_draws_every_step_up_to_the_max_with_equal_probability(a_at_five):
    moves = a_moves(a_at_five, JitterScores(max_jitter_step=2, jitter_type="uniform"))

    assert sorted(moves) == [-2, -1, 0, 1, 2]
    for share in moves.values():
        assert share == pytest.approx(1 / 5, abs=0.02)


def test_binomial_jitter_draws_steps_from_a_centered_binomial(a_at_five):
    moves = a_moves(a_at_five, JitterScores(max_jitter_step=2, jitter_type="binomial"))

    # Binomial(4, 1/2) shifted down by 2
    expected = {-2: 1 / 16, -1: 4 / 16, 0: 6 / 16, 1: 4 / 16, 2: 1 / 16}
    assert sorted(moves) == sorted(expected)
    for step, share in moves.items():
        assert share == pytest.approx(expected[step], abs=0.02)


def test_jitter_without_a_type_always_moves_by_the_max_step(a_at_five):
    moves = a_moves(a_at_five, JitterScores(max_jitter_step=2, jitter_type=None))

    assert sorted(moves) == [-2, 2]
    for share in moves.values():
        assert share == pytest.approx(1 / 2, abs=0.02)


def test_jitter_draws_each_voters_step_independently():
    # if a row's voters shared a step, every draw would give one ballot; with independent steps
    # all 4 voters get the same one of the 5 steps with probability 5 / 5**4 = 1/125
    profile = ScoreProfile(ballots=[ScoreBallot(scores={"A": 5}, weight=4)], candidates=["A"])

    one_ballot = sum(
        len(profile.transform(JitterScores(max_jitter_step=2), rng=seed).ballots) == 1
        for seed in range(500)
    )

    assert one_ballot < 20


def test_jitter_moves_an_unscored_candidate_up_and_stops_at_zero():
    # An unscored candidate has 0, so A and B can each move up but not down
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"B": 0}, weight=200)], candidates=["A", "B"]
    )

    transformed = profile.transform(JitterScores(), rng=0)

    scores = [ballot.scores for ballot in transformed.ballots]
    expected = [{"A": 0, "B": 0}, {"A": 1, "B": 0}, {"A": 0, "B": 1}]
    assert len(scores) == len(expected)
    assert all(score in scores for score in expected)


def test_jitter_stops_at_max_score():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 3, "B": 3}, weight=200)], candidates=["A", "B"]
    )

    transformed = profile.transform(JitterScores(max_score=3.0), rng=0)

    scores = [ballot.scores for ballot in transformed.ballots]
    expected = [{"A": 3, "B": 3}, {"A": 2, "B": 3}, {"A": 3, "B": 2}]
    assert len(scores) == len(expected)
    assert all(score in scores for score in expected)


def test_jitter_rejects_a_score_already_above_max_score():
    profile = ScoreProfile(ballots=[ScoreBallot(scores={"A": 4, "B": 1})], candidates=["A", "B"])

    with pytest.raises(ValueError, match="max_score 3.0 is below max score given in the matrix"):
        profile.transform(JitterScores(max_score=3.0), rng=0)


@pytest.mark.parametrize("max_jitter_step", [0, -1])
def test_jitter_rejects_a_non_positive_max_step(max_jitter_step):
    with pytest.raises(ValueError, match="max_jitter_step must be a positive integer"):
        JitterScores(max_jitter_step=max_jitter_step)


@pytest.mark.parametrize("max_jitter_step", [1.5, 2.0, float("nan"), True])
def test_jitter_rejects_a_max_step_that_is_not_an_integer(max_jitter_step):
    with pytest.raises(ValueError, match="max_jitter_step must be a positive integer"):
        JitterScores(max_jitter_step=max_jitter_step)


def test_jitter_rejects_an_unknown_jitter_type():
    with pytest.raises(ValueError, match="jitter_type must be 'uniform', 'binomial', or None"):
        JitterScores(jitter_type="gaussian")  # type: ignore[arg-type, ty:invalid-argument-type]


def test_jitter_rejects_a_boolean_max_score():
    with pytest.raises(ValueError, match="max_score must be a non-negative finite number"):
        JitterScores(max_score=True)


def test_jitter_rejects_a_negative_max_score():
    with pytest.raises(ValueError, match="max_score must be a non-negative finite number"):
        JitterScores(max_score=-1)


def test_jitter_rejects_a_non_finite_max_score():
    # a NaN cap would otherwise turn every jittered score into NaN
    with pytest.raises(ValueError, match="max_score must be a non-negative finite number"):
        JitterScores(max_score=float("nan"))
    with pytest.raises(ValueError, match="max_score must be a non-negative finite number"):
        JitterScores(max_score=float("inf"))


def test_jitter_is_reproducible_and_a_shared_generator_continues_its_stream():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 2, "B": 1}, weight=50)], candidates=["A", "B"]
    )

    first = set(profile.transform(JitterScores(), rng=1).ballots)
    again = set(profile.transform(JitterScores(), rng=1).ballots)
    assert first == again

    generator = np.random.default_rng(1)
    first_draw = set(profile.transform(JitterScores(), rng=generator).ballots)
    next_draw = set(profile.transform(JitterScores(), rng=generator).ballots)
    assert first_draw == first
    assert next_draw != first_draw


def test_jitter_keeps_a_zero_weight_row_unchanged():
    profile = ScoreProfile(
        ballots=[
            ScoreBallot(scores={"A": 2, "B": 1}, weight=3),
            ScoreBallot(scores={"A": 1, "B": 1}, weight=0),
        ],
        candidates=["A", "B"],
    )

    for seed in range(20):
        jittered = JitterScores().transform_matrix(profile._matrix, np.random.default_rng(seed))
        weights = jittered.voter_weight_data.weights

        assert weights.sum() == 3
        zero_weight_rows = np.flatnonzero(weights == 0)
        assert len(zero_weight_rows) == 1
        assert jittered.scores[zero_weight_rows[0]].tolist() == [1.0, 1.0]


def test_shuffle_moves_single_score_of_one_to_each_candidate_with_equal_probability():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 1, "B": 0, "C": 0}, weight=1200)],
        candidates=["A", "B", "C"],
    )

    shuffled = profile.transform(ShuffleScores(), rng=0).to_df()

    assert shuffled["Weight"].sum() == 1200
    for cand in "ABC":
        pick_share = shuffled.loc[shuffled[cand] == 1, "Weight"].sum() / 1200
        assert pick_share == pytest.approx(1 / 3, abs=0.05)


def test_shuffle_keeps_each_voter_scores_and_draws_every_order():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 3, "B": 1, "C": 0}, weight=1200)],
        candidates=["A", "B", "C"],
    )

    shuffled = profile.transform(ShuffleScores(), rng=0).to_df()

    orders = shuffled[["A", "B", "C"]].to_numpy()
    assert all(sorted(order) == [0.0, 1.0, 3.0] for order in orders.tolist())
    assert len(orders) == 6
    for weight in shuffled["Weight"]:
        assert weight / 1200 == pytest.approx(1 / 6, abs=0.04)


def test_shuffle_moves_scores_to_unscored_candidates():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 2}, weight=600)], candidates=["A", "B"]
    )

    shuffled = profile.transform(ShuffleScores(), rng=0).to_df()

    b_scored = shuffled.loc[shuffled["B"] == 2, "Weight"].sum()
    assert b_scored / 600 == pytest.approx(1 / 2, abs=0.06)
    assert ((shuffled["A"] == 0) == (shuffled["B"] == 2)).all()


def test_shuffle_makes_a_candidate_with_only_zero_scores_cast():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 1, "B": 0}, weight=300)], candidates=["A", "B"]
    )

    shuffled = profile.transform(ShuffleScores(), rng=0)

    assert set(profile.candidates_cast) == {"A"}
    assert set(shuffled.candidates_cast) == {"A", "B"}
    assert shuffled.candidates == ("A", "B")


def test_shuffle_with_one_candidate_leaves_every_ballot_unchanged():
    profile = ScoreProfile(ballots=[ScoreBallot(scores={"A": 2}, weight=50)], candidates=["A"])

    shuffled = profile.transform(ShuffleScores(), rng=0)

    assert set(shuffled.ballots) == set(profile.ballots)


def test_shuffle_is_reproducible_and_a_shared_generator_continues_its_stream():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 2, "B": 1}, weight=50)], candidates=["A", "B"]
    )

    first = set(profile.transform(ShuffleScores(), rng=1).ballots)
    again = set(profile.transform(ShuffleScores(), rng=1).ballots)
    assert first == again

    generator = np.random.default_rng(1)
    first_draw = set(profile.transform(ShuffleScores(), rng=generator).ballots)
    next_draw = set(profile.transform(ShuffleScores(), rng=generator).ballots)
    assert first_draw == first
    assert next_draw != first_draw


def test_shuffle_keeps_a_zero_weight_row_unchanged():
    profile = ScoreProfile(
        ballots=[
            ScoreBallot(scores={"A": 2, "B": 1}, weight=3),
            ScoreBallot(scores={"A": 1, "B": 0}, weight=0),
        ],
        candidates=["A", "B"],
    )

    for seed in range(20):
        shuffled = ShuffleScores().transform_matrix(profile._matrix, np.random.default_rng(seed))
        weights = shuffled.voter_weight_data.weights

        assert weights.sum() == 3
        assert shuffled.scores[weights == 0].tolist() == [[1.0, 0.0]]


def test_shuffle_permutes_in_score_column_order_not_candidate_order():
    df = pd.DataFrame(
        {
            "C": [3.0, 0.0, 4.0, 1.0],
            "A": [1.0, 2.0, 0.0, 5.0],
            "B": [0.0, 5.0, 2.0, 3.0],
            "Weight": [1.0] * 4,
            "Voter Set": [frozenset()] * 4,
        }
    )
    df.index.name = "Ballot Index"
    column_order = ScoreProfile(df=df, candidates=["C", "A", "B"])._matrix
    other_candidate_order = ScoreProfile(df=df, candidates=["A", "B", "C"])._matrix
    assert column_order.score_columns == other_candidate_order.score_columns == ("C", "A", "B")

    for seed in range(5):
        shuffled = ShuffleScores().transform_matrix(column_order, np.random.default_rng(seed))
        other_shuffled = ShuffleScores().transform_matrix(
            other_candidate_order, np.random.default_rng(seed)
        )
        assert other_shuffled.score_columns == ("C", "A", "B")
        np.testing.assert_array_equal(other_shuffled.scores, shuffled.scores)


def test_shuffle_rejects_non_integral_weights():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 2, "B": 1}, weight=1.5)], candidates=["A", "B"]
    )

    with pytest.raises(ValueError, match="non-integral weights"):
        profile.transform(ShuffleScores())
