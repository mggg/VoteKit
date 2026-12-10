from fractions import Fraction

import pytest

from votekit.ballot import Ballot, ScoreBallot


@pytest.mark.parametrize("ballot_type", [Ballot, ScoreBallot])
@pytest.mark.parametrize("include_zero_score", [False, True])
def test_include_zero_score_controls_retention(ballot_type, include_zero_score):
    scores = {" A ": 3, " B ": 0, 2: -0.0}
    ballot = ballot_type(
        scores=scores,
        include_zero_score=include_zero_score,
        weight=Fraction(1, 3),
        voter_set={"v"},
    )

    assert isinstance(ballot, ScoreBallot)
    assert ballot.scores == ({"A": 3.0, "B": 0.0, 2: 0.0} if include_zero_score else {"A": 3.0})
    assert ballot.weight == Fraction(1, 3)
    assert ballot.voter_set == frozenset({"v"})
    assert scores == {" A ": 3, " B ": 0, 2: -0.0}


@pytest.mark.parametrize("include_zero_score", [False, True])
def test_nan_score_is_read_as_zero(include_zero_score):
    ballot = ScoreBallot(scores={"A": 1, "B": float("nan")}, include_zero_score=include_zero_score)

    assert ballot.scores == ({"A": 1.0, "B": 0.0} if include_zero_score else {"A": 1.0})


@pytest.mark.parametrize("include_zero_score", [False, True])
@pytest.mark.parametrize("scores", [None, {}])
def test_empty_scores_are_none(scores, include_zero_score):
    ballot = ScoreBallot(scores=scores, include_zero_score=include_zero_score)

    assert ballot.scores is None
    assert ballot == ScoreBallot()


def test_all_zero_scores_are_none_by_default():
    ballot = ScoreBallot(scores={"A": 0})

    assert ballot.scores is None
    assert ballot == ScoreBallot()
    assert ScoreBallot(scores={"A": 0}, include_zero_score=True).scores == {"A": 0.0}


def test_default_zero_score_is_omitted_and_matches_unscored_candidate():
    zeroed = ScoreBallot(scores={"A": 1, "B": 0})
    unscored = ScoreBallot(scores={"A": 1})

    assert zeroed.scores == {"A": 1.0}
    assert zeroed == unscored
    assert len({zeroed, unscored}) == 1


def test_kept_zero_score_is_distinct_from_unscored_candidate():
    kept = ScoreBallot(scores={"A": 1, "B": 0}, include_zero_score=True)
    unscored = ScoreBallot(scores={"A": 1})

    assert kept != unscored
    assert len({kept, unscored}) == 2


def test_ballot_init():
    b = ScoreBallot()
    assert isinstance(b, ScoreBallot)
    assert b.scores is None
    assert b.weight == 1
    assert b.voter_set == frozenset()


def test_init_from_parent_class():
    b = Ballot(scores={"A": 3, "B": 0}, voter_set={"Chris"}, weight=2)
    assert isinstance(b, ScoreBallot)

    assert isinstance(b.scores, dict)
    assert isinstance(b.scores["A"], float)
    assert b.scores == {"A": 3.0}

    assert isinstance(b.weight, float)
    assert b.weight == 2.0

    assert isinstance(b.voter_set, frozenset)
    assert b.voter_set == frozenset({"Chris"})

    assert b == ScoreBallot(scores={"A": 3, "B": 0}, voter_set={"Chris"}, weight=2)


def test_ballot_is_frozen():
    b = ScoreBallot()
    with pytest.raises(AttributeError, match="is frozen"):
        setattr(b, "scores", {"A": 2})
    with pytest.raises(AttributeError, match="is frozen"):
        b.weight = 2
    with pytest.raises(AttributeError, match="is frozen"):
        b.voter_set = frozenset({"A"})
    with pytest.raises(AttributeError, match="is frozen"):
        b._frozen = False


def test_ballot_is_frozen_del():
    b = Ballot(weight=2, voter_set={"A"})
    with pytest.raises(AttributeError, match="is frozen"):
        del b.weight
    with pytest.raises(AttributeError, match="is frozen"):
        del b.voter_set
    with pytest.raises(AttributeError, match="is frozen"):
        del b._frozen


def test_ballot_hash():
    b1 = ScoreBallot(scores={"A": 1, "B": 2}, weight=2, voter_set={"A"})
    b2 = ScoreBallot(scores={"B": 2, "A": 1}, weight=2, voter_set={"A"})
    b3 = ScoreBallot(scores={"A": 2, "B": 2}, weight=2, voter_set={"B"})

    assert b1 == b2 and hash(b1) == hash(b2)
    assert b1 != b3 and hash(b1) != hash(b3)

    assert b2 in {b1}


def test_ballot_coerce_wt_to_float():
    assert isinstance(ScoreBallot(weight=3).weight, float)
    assert isinstance(ScoreBallot(weight=3.2).weight, float)


def test_score_ballot_factory_preserves_fraction_weight():
    ballot = Ballot(scores={"A": 1}, weight=Fraction(1, 3))

    assert isinstance(ballot, ScoreBallot)
    assert isinstance(ballot.weight, Fraction)
    assert ballot.weight == Fraction(1, 3)


def test_ballot_strip_whitespace():
    b = ScoreBallot(
        scores={"A ": 2, "C": 1, " B ": 2},
    )

    assert b.scores == {"A": 2, "B": 2, "C": 1}


def test_score_names_are_stripped_and_validated_before_zero_scores_are_omitted():
    with pytest.raises(ValueError, match="reserved character"):
        ScoreBallot(scores={" ~ ": 0}, include_zero_score=False)


def test_ballot_tilde_errors():
    with pytest.raises(
        ValueError,
        match="'~' is a reserved character and cannot be used for candidate names.",
    ):
        ScoreBallot(scores={"~": 1})
    b = ScoreBallot(scores={"A~": 1})
    assert b.scores == {"A~": 1}


def test_ballot_negative_weight():
    with pytest.raises(ValueError, match="Ballot weight cannot be negative."):
        ScoreBallot(weight=-1.5)


def test_ballot_eq():
    b = ScoreBallot(
        scores={"A": 2, "C": 1},
        weight=3,
        voter_set={"Chris", "peter"},
    )

    assert b == ScoreBallot(
        scores={"A": 2, "C": 1},
        weight=3.0,
        voter_set={"peter", "Chris"},
    )

    assert b != "Hello"

    assert b != ScoreBallot(
        weight=3,
        voter_set={"Chris", "peter"},
    )

    assert b != ScoreBallot(
        scores={"A": 2, "C": 1},
        voter_set={"Chris", "peter"},
    )

    assert b != ScoreBallot(
        scores={"A": 2, "C": 1},
        weight=3,
    )

    assert b != ScoreBallot(
        scores={"A": 2, "C": 2, "B": 4},
        weight=3,
        voter_set={"Chris", "peter"},
    )


def test_ballot_str():
    b = ScoreBallot(
        scores={"A": 2, "C": 1},
        weight=3,
        voter_set={"Chris"},
    )

    assert str(b) == "ScoreBallot\nA: 2.00\nC: 1.00\nWeight: 3.0\nVoter set: {'Chris'}"


def test_rank_sub_ballot():
    assert isinstance(ScoreBallot(), Ballot)
    assert isinstance(ScoreBallot(), ScoreBallot)


def test_rank_and_score():
    with pytest.raises(TypeError, match="Only one of ranking or scores can be provided."):
        ScoreBallot(ranking=[{"A"}], scores={"A": 1})


def test_mixed_str_int_candidates_ballot():
    b = ScoreBallot(
        scores={"A": 2, 1: 1},
        weight=3,
        voter_set={"Chris"},
    )

    assert b.scores == {"A": 2, 1: 1}


def test_equivalent_str_int_candidates_gives_warning():
    with pytest.warns(UserWarning, match="will be treated as separate candidates"):
        b = ScoreBallot(scores={"1": 2, 1: 1})
    assert b.scores == {"1": 2, 1: 1}


def test_invalid_candidate_type_ballot():
    with pytest.raises(
        TypeError, match=r"Non-string/integer candidate\(s\) found in ScoreBallot.scores"
    ):
        ScoreBallot(scores={"A": 2, 1: 1, 1.5: 2})  # type: ignore[arg-type, ty:no-matching-overload]


def test_negative_integer_candidate_ballot():
    with pytest.raises(
        ValueError, match=r"Negative integer candidate\(s\) found in ScoreBallot.scores"
    ):
        ScoreBallot(scores={"A": 2, 1: 1, -1: 2})


def test_non_mapping_scores_ballot_raises_error():
    with pytest.raises(TypeError, match="Scores must be a mapping of candidates to score values."):
        ScoreBallot(scores=[("A", 1)])  # type: ignore[arg-type, ty:no-matching-overload]


def test_colon_in_cand_name_ballot_raises_error():
    with pytest.raises(ValueError, match="':' found in ScoreBallot.scores"):
        ScoreBallot(scores={"A:B": 1})


def test_bool_candidate_in_ballot_raises_error():
    with pytest.raises(TypeError, match=r"Boolean candidate\(s\) found in ScoreBallot.scores"):
        ScoreBallot(scores={True: 1, "1": 1, 0: 1})
