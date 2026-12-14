from __future__ import annotations

import math
import random
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from typing import Literal, cast

import pandas as pd
import pytest

from votekit.ballot import RankBallot, ScoreBallot
from votekit.pref_profile import RankProfile, ScoreProfile
from votekit.pref_profile.profile_matrix import RankMatrix
from votekit.types import Candidate
from votekit.utils import (
    _validate_candidate_names,
    add_missing_cands,
    ballot_lengths,
    ballots_by_first_cand,
    borda_scores,
    elect_cands_from_set_ranking,
    expand_tied_ballot,
    first_place_votes,
    index_to_lexicographic_ballot,
    mentions,
    resolve_profile_ties,
    score_dict_from_score_vector,
    score_dict_to_ranking,
    score_profile_from_ballot_scores,
    sort_candidates_pseudo_lexicographically,
    tiebreak_set,
    tiebroken_ranking,
    validate_score_vector,
)
from votekit.utils.common_utils import _score_dict_from_rankings_df_no_ties

CSV_DIR = Path(__file__).resolve().parents[1] / "data" / "csv"

profile_no_ties = RankProfile(
    ballots=(
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}])), weight=1),
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"C"}])), weight=1 / 2),
        RankBallot(ranking=tuple(map(frozenset, [{"C"}, {"B"}, {"A"}])), weight=3),
    )
)

profile_with_ties = RankProfile(
    ballots=(
        RankBallot(ranking=tuple(map(frozenset, [{"A", "B"}])), weight=1),
        RankBallot(ranking=tuple(map(frozenset, [{"A", "B", "C"}])), weight=1 / 2),
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"C"}, {"B"}])), weight=3),
    )
)

profile_with_duplicates = RankProfile(
    ballots=(
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"B"}])), weight=1),
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"C"}])), weight=1 / 2),
        RankBallot(ranking=tuple(map(frozenset, [{"B"}, {"B"}, {"B"}])), weight=3),
    )
)

profile_with_missing = RankProfile(
    ballots=(
        RankBallot(ranking=tuple(map(frozenset, [{"A", "B"}, {"D"}])), weight=1),
        RankBallot(ranking=tuple(map(frozenset, [{"A", "B", "C", "D"}])), weight=1 / 2),
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"C"}, {"B"}])), weight=3),
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"C"}, {"B"}, {"D"}, {"E"}]))),
    ),
    candidates=("A", "B", "C", "D", "E"),
)


def _expected_lexicographic_ballots(n_candidates: int, max_length: int) -> list[list[int]]:
    return [
        list(ballot)
        for ballot in sorted(
            ballot
            for length in range(1, max_length + 1)
            for ballot in permutations(range(n_candidates), length)
        )
    ]


class TestShortBallot:
    # this profile has max_ranking_length = 1 but max_candidates_ranked = 2
    # A and B are tied for first on the sole ballot
    def test_illegal_short_profile(self):
        with pytest.raises(
            ValueError,
            match="number of candidates exceeds the length of the longest ranking.",
        ):
            _ = RankProfile(ballots=(RankBallot(ranking=({"A", "B"},), weight=5),))

    def test_legal_short_profile(self):
        profile = RankProfile(
            ballots=(
                RankBallot(
                    ranking=({"A", "B"},),
                    weight=5,
                ),
            ),
            max_ranking_length=2,
        )
        assert profile.max_candidates_ranked == profile.max_ranking_length


def _reject_profile_materialization(*args: object, **kwargs: object) -> None:
    raise AssertionError("Use matrix storage without calling to_df() or constructing all ballots")


@pytest.fixture
def forbid_dataframe_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RankProfile, "to_df", _reject_profile_materialization)
    monkeypatch.setattr(RankMatrix, "to_df", _reject_profile_materialization)


def test_ballots_by_first_cand():
    profile = RankProfile(
        ballots=(
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}])), weight=1),
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"C"}])), weight=1 / 2),
            RankBallot(ranking=tuple(map(frozenset, [{"C"}, {"B"}, {"A"}])), weight=3),
        )
    )
    cand_dict = ballots_by_first_cand(profile)
    partition = {
        "A": [
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}])), weight=1),
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"C"}])), weight=1 / 2),
        ],
        "B": [],
        "C": [RankBallot(ranking=tuple(map(frozenset, [{"C"}, {"B"}, {"A"}])), weight=3)],
    }

    assert cand_dict == partition


def test_ballots_by_first_cand_error():
    with pytest.raises(ValueError, match="has a tie for first."):
        ballots_by_first_cand(profile_with_ties)

    with pytest.raises(TypeError, match="Ballots must have rankings."):
        ballots_by_first_cand(
            cast(RankProfile, ScoreProfile(ballots=(ScoreBallot(scores={"A": 3}),)))
        )


def test_partition_preserves_empty_positions_before_end_sentinel() -> None:
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, set(), {"B"}])],
        max_ranking_length=4,
    )
    expected = (frozenset({"A"}), frozenset(), frozenset({"B"}))

    assert ballots_by_first_cand(profile)["A"][0].ranking == expected


def test_partition_preserves_row_order_voters_and_fraction_weights(
    forbid_dataframe_conversion: None,
) -> None:
    ballots = [
        RankBallot(ranking=[{"A"}, {1}], weight=Fraction(1, 3), voter_set={"one"}),
        RankBallot(ranking=[{1}], weight=Fraction(2, 3)),
        RankBallot(ranking=[{"A"}], weight=Fraction(0), voter_set={"zero"}),
        RankBallot(weight=Fraction(1)),
    ]
    profile = RankProfile(ballots=ballots, candidates=(1, "A", "unused"))

    assert ballots_by_first_cand(profile) == {
        1: [ballots[1]],
        "A": [ballots[0], ballots[2]],
        "unused": [],
    }


def test_add_missing_cands():
    true_add = RankProfile(
        ballots=(
            RankBallot(ranking=tuple(map(frozenset, [{"A", "B"}, {"D"}, {"C", "E"}])), weight=1),
            RankBallot(
                ranking=tuple(map(frozenset, [{"A", "B", "C", "D"}, {"E"}])),
                weight=1 / 2,
            ),
            RankBallot(
                ranking=tuple(map(frozenset, [{"A"}, {"C"}, {"B"}, {"D", "E"}])),
                weight=3,
            ),
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"C"}, {"B"}, {"D"}, {"E"}]))),
        )
    )

    assert add_missing_cands(profile_with_missing) == true_add


def test_add_missing_cands_errors():
    with pytest.raises(TypeError, match="Profile must be of type RankProfile"):
        add_missing_cands(
            cast(
                RankProfile,
                ScoreProfile(ballots=(ScoreBallot(scores={"A": 3}),), candidates=("A", "B")),
            )
        )


def test_validate_score_vector():
    with pytest.raises(ValueError, match="Score vector must be non-negative."):
        validate_score_vector([3, 2, -1])

    with pytest.raises(ValueError, match="Score vector must be non-increasing."):
        validate_score_vector([3, 2, 3])

    validate_score_vector([3, 2, 1, 0])
    validate_score_vector([3, 3, 3, 3])


def test_score_profile_from_rankings_low():
    true_scores = {
        "A": 25,
        "B": 17,
        "C": 17,
        "D": 6,
        "E": 1,
    }

    comp_scores = score_dict_from_score_vector(profile_with_missing, [5, 4, 3, 2, 1])
    assert comp_scores == true_scores
    assert isinstance(comp_scores["A"], float)


def test_score_profile_from_rankings_high():
    true_scores = {
        "A": 27.5,
        "B": 19.5,
        "C": 18.5,
        "D": 7.5,
        "E": 1,
    }

    comp_scores = score_dict_from_score_vector(
        profile_with_missing, [5, 4, 3, 2, 1], tie_convention="high"
    )
    assert comp_scores == true_scores
    assert isinstance(comp_scores["A"], float)


def test_score_profile_from_rankings_avg():
    true_scores = {
        "A": 26.25,
        "B": 18.25,
        "C": 17.75,
        "D": 6.75,
        "E": 1,
    }

    comp_scores = score_dict_from_score_vector(
        profile_with_missing, [5, 4, 3, 2, 1], tie_convention="average"
    )
    assert comp_scores == true_scores
    assert isinstance(comp_scores["A"], float)


@pytest.mark.parametrize("tie_convention, expected", [("high", 6), ("average", 5), ("low", 4)])
def test_positional_scoring_ignores_zero_weight_candidates(
    tie_convention: Literal["high", "average", "low"], expected: float
) -> None:
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"X"}], weight=0),
            RankBallot(ranking=[{"A", "B"}], weight=2),
        ],
        max_ranking_length=3,
    )
    scores = {"A": expected, "B": expected}
    assert score_dict_from_score_vector(profile, [3, 2, 1], tie_convention) == scores
    assert borda_scores(profile, tie_convention=tie_convention) == scores


def test_positional_scoring_rejects_empty_positions_on_zero_weight_ballots() -> None:
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}]), RankBallot(ranking=[set()], weight=0)]
    )
    with pytest.raises(TypeError, match="has an empty ranking position"):
        score_dict_from_score_vector(profile, [1])


def test_score_profile_from_rankings_errors():
    with pytest.raises(ValueError, match="Score vector must be non-negative."):
        score_dict_from_score_vector(RankProfile(), [3, 2, -1])

    with pytest.raises(ValueError, match="Score vector must be non-increasing."):
        score_dict_from_score_vector(RankProfile(), [3, 2, 3])

    with pytest.raises(TypeError, match="Profile must only contain ranked ballots."):
        score_dict_from_score_vector(
            cast(RankProfile, ScoreProfile(ballots=(ScoreBallot(scores={"A": 3}),))),
            [3, 2, 1],
        )

    with pytest.raises(TypeError, match="has an empty ranking position."):
        score_dict_from_score_vector(
            RankProfile(ballots=(RankBallot(ranking=({"A"}, frozenset(), {"B"})),)),
            [3, 2, 1],
        )
    with pytest.raises(
        ValueError,
        match=("tie_convention must be one of 'high', 'low', 'average', not highlo"),
    ):
        score_dict_from_score_vector(
            profile_no_ties,
            [5, 4, 3, 2, 1],
            tie_convention=cast(Literal["high", "average", "low"], "highlo"),
        )


@pytest.mark.parametrize("tie_convention,expected", [("low", 1.0), ("average", 1.5), ("high", 2.0)])
def test_scoring_uses_matrix_with_ties_and_repeated_candidates(
    tie_convention: Literal["low", "average", "high"],
    expected: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A", 1}, {"A"}], weight=Fraction(1, 2))],
        candidates=(1, "A", "unused"),
        max_ranking_length=3,
    )
    source = profile.to_df()
    source.index = pd.Index([37], name="Ballot Index")
    profile = RankProfile(df=source, candidates=profile.candidates, max_ranking_length=3)

    monkeypatch.setattr(RankProfile, "to_df", _reject_profile_materialization)
    monkeypatch.setattr(RankProfile, "ballots", property(_reject_profile_materialization))

    assert score_dict_from_score_vector(profile, [4, 2, 1], tie_convention) == {
        1: expected,
        "A": expected + 0.5,
    }


@pytest.mark.parametrize(
    "max_ranking_length,tie_convention,expected",
    [
        (2, "low", 1.0),
        (2, "high", 2.0),
        (2, "average", 1.5),
        (3, "low", 2.0),
        (3, "high", 4.0),
        (3, "average", 3.0),
    ],
)
def test_scoring_pads_exhausted_tie_slices_with_zeros(
    max_ranking_length: int,
    tie_convention: Literal["low", "high", "average"],
    expected: float,
) -> None:
    profile = RankProfile(
        ballots=[RankBallot(ranking=({"A", "B"}, {"A", "B"}))],
        max_ranking_length=max_ranking_length,
    )
    score_vector = tuple(range(max_ranking_length, 0, -1))

    assert score_dict_from_score_vector(profile, score_vector, tie_convention) == {
        "A": expected,
        "B": expected,
    }


def test_scorers_retain_their_distinct_rounding_rules(forbid_dataframe_conversion: None) -> None:
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}], weight=4e-11)] * 2)

    assert score_dict_from_score_vector(profile, [1]) == {"A": 0.0}
    assert _score_dict_from_rankings_df_no_ties(profile, [1]) == {"A": 1e-10}


@pytest.mark.parametrize("tie_convention", ["low", "average", "high"])
def test_positional_scoring_preserves_small_contributions(
    tie_convention: Literal["low", "average", "high"],
) -> None:
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A", "B"}, {"A"}], weight=weight) for weight in (1e8, 5e-9, 5e-9)
        ],
        max_ranking_length=3,
    )

    assert score_dict_from_score_vector(profile, [1, 1, 1], tie_convention) == {
        "A": 200000000.00000003,
        "B": 100000000.00000001,
    }


@pytest.mark.parametrize("exact", [False, True])
def test_no_ties_scorer_skips_reserved_ids_and_zero_weight_candidates(
    exact: bool,
    forbid_dataframe_conversion: None,
) -> None:
    weight = Fraction(1, 3) if exact else 0.5
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[set(), {"A"}], weight=weight),
            RankBallot(ranking=[{"A"}], weight=weight),
            RankBallot(ranking=[{"zero"}], weight=0),
        ]
    )

    assert _score_dict_from_rankings_df_no_ties(profile, [1, 0]) == {"A": round(float(weight), 10)}


def test_no_ties_scoring_preserves_numpy_rounding(forbid_dataframe_conversion: None) -> None:
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}], weight=1.00000000005)])

    assert _score_dict_from_rankings_df_no_ties(profile, [1]) == {"A": 1.0}
    assert score_dict_from_score_vector(profile, [1]) == {"A": 1.0}


def test_first_place_votes():
    votes = first_place_votes(profile_no_ties)
    true_votes = {"A": 3 / 2, "B": 0, "C": 3}

    assert votes == true_votes
    assert isinstance(votes["A"], float)


def test_fpv_errors():
    with pytest.raises(TypeError, match="Profile must be of type RankProfile."):
        first_place_votes(cast(RankProfile, ScoreProfile(ballots=(ScoreBallot(scores={"A": 3}),))))


def test_mentions():
    correct = {"A": 9 / 2, "B": 9 / 2, "C": 7 / 2}
    test = mentions(profile_no_ties)

    assert correct == test
    assert isinstance(test["A"], float)


def test_mentions_with_ties():
    correct = {"A": 9 / 2, "B": 9 / 2, "C": 7 / 2}
    test = mentions(profile_with_ties)

    assert correct == test
    assert isinstance(test["A"], float)


def test_mentions_with_duplicates():
    correct = {"A": 3 / 2, "B": 23 / 2, "C": 1 / 2}
    test = mentions(profile_with_duplicates)

    assert correct == test
    assert isinstance(test["A"], float)


def _sum_mentions_from_ballots(profile: RankProfile) -> dict[Candidate, float]:
    totals = {candidate: Fraction(0) for candidate in profile.candidates}

    for ballot in profile.ballots:
        if ballot.weight == 0:
            continue

        assert ballot.ranking is not None

        for candidate_set in ballot.ranking:
            for candidate in candidate_set:
                totals[candidate] += Fraction(ballot.weight)

    return {candidate: float(total) for candidate, total in totals.items()}


@pytest.mark.slow
def test_mentions_large_profile_matches_ballot_reference():
    profile = RankProfile.from_csv(CSV_DIR / "albany_profile.csv")

    assert mentions(profile) == _sum_mentions_from_ballots(profile)


def test_mentions_zero_weight_ballots():
    # A is only on a zero-weight ballot, so it is a candidate with no mentions
    profile = RankProfile(
        ballots=(
            RankBallot(ranking=tuple(map(frozenset, [{"A"}])), weight=0),
            RankBallot(ranking=tuple(map(frozenset, [{"B"}])), weight=2),
        )
    )
    correct = {"B": 2.0, "A": 0.0}

    assert mentions(profile) == correct


def test_mentions_returns_python_floats():
    assert all(type(v) is float for v in mentions(profile_no_ties).values())


def test_mentions_no_ranking_ballot_raises():
    profile = RankProfile(ballots=(RankBallot(weight=2), RankBallot(ranking=({"A"},), weight=1)))

    with pytest.raises(TypeError, match="Ballots must have rankings."):
        mentions(profile)


def test_mentions_all_unranked_profile_raises():
    # every ballot has ranking=None, so the profile has no ranking columns at all
    profile = RankProfile(ballots=(RankBallot(weight=2),))

    with pytest.raises(TypeError, match="Ballots must have rankings."):
        mentions(profile)


def test_mentions_empty_frozenset_ranking_consistent():
    profile = RankProfile(ballots=(RankBallot(ranking=(frozenset(),), weight=1),))

    assert mentions(profile) == {}


def test_mentions_duplicate_ballot_index():
    df = RankProfile(ballots=(RankBallot(ranking=({"A"}, {"B"}), weight=1),)).to_df()
    profile = RankProfile(df=pd.concat([df, df]), candidates=("A", "B"), max_ranking_length=2)
    correct = {"A": 2.0, "B": 2.0}

    assert mentions(profile) == correct


def _random_mentions_profile(rng: random.Random) -> RankProfile:
    # samples every dimension that has produced a path divergence: ties, duplicate candidates,
    # short ballots, zero and Fraction weights, mixed str/int candidates
    cands = ["A", "B", 1, 2, "C"][: rng.randint(2, 5)]
    ballots = []
    for _ in range(rng.randint(1, 8)):
        pool = [rng.choice(cands) for _ in range(rng.randint(1, len(cands)))]
        ranking = []
        while pool:
            n = rng.randint(1, min(2, len(pool)))
            ranking.append(frozenset(pool[:n]))
            pool = pool[n:]
        weight = rng.choice([0, 1, 3, Fraction(1, 2), Fraction(1, 3)])
        ballots.append(RankBallot(ranking=tuple(ranking), weight=weight))
    # sometimes omit the explicit candidate list so profile.candidates can exclude candidates
    # that appear only on zero-weight ballots
    if rng.random() < 0.5:
        return RankProfile(ballots=tuple(ballots), max_ranking_length=len(cands))
    return RankProfile(ballots=tuple(ballots), candidates=cands, max_ranking_length=len(cands))


@pytest.mark.parametrize("seed", range(25))
def test_mentions_agree_with_ballot_reference(seed):
    profile = _random_mentions_profile(random.Random(seed))

    assert mentions(profile) == _sum_mentions_from_ballots(profile)


def test_mentions_errors():
    with pytest.raises(TypeError, match="Profile must be of type RankProfile"):
        mentions(cast(RankProfile, ScoreProfile(ballots=(ScoreBallot(scores={"A": 3}),))))


def test_mentions_ignore_empty_positions_before_end_sentinel() -> None:
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, set(), {"B"}])],
        max_ranking_length=4,
    )

    assert mentions(profile) == {"A": 1.0, "B": 1.0}


def test_mentions_handle_ties_repeats_and_unused_candidates_without_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A", 1}, {"A"}], weight=Fraction(1, 2))],
        candidates=(1, "A", "unused"),
        max_ranking_length=3,
    )
    source = profile.to_df()
    source.index = pd.Index([37], name="Ballot Index")
    profile = RankProfile(df=source, candidates=profile.candidates, max_ranking_length=3)

    monkeypatch.setattr(RankProfile, "to_df", _reject_profile_materialization)
    monkeypatch.setattr(RankProfile, "ballots", property(_reject_profile_materialization))

    assert mentions(profile) == {1: 0.5, "A": 1.0, "unused": 0.0}


def test_mentions_preserve_fraction_arithmetic_and_count_every_position(
    forbid_dataframe_conversion: None,
) -> None:
    weight = Fraction(1_000_000_001, 3)
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"A", 1}], weight=weight),
            RankBallot(ranking=[{1}], weight=Fraction(1, 7)),
            RankBallot(ranking=[{"zero"}], weight=0),
        ],
        max_ranking_length=3,
    )
    expected = {"A": float(2 * weight), 1: float(weight + Fraction(1, 7)), "zero": 0.0}

    assert mentions(profile) == expected

    _ = profile.ballots

    assert mentions(profile) == expected


def test_float_mentions_do_not_depend_on_ballot_cache(forbid_dataframe_conversion: None) -> None:
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}], weight=w) for w in [0.1, 0.2, 0.3]])

    assert mentions(profile) == {"A": 0.6}

    _ = profile.ballots

    assert mentions(profile) == {"A": 0.6}


def test_borda_no_ties():
    true_borda = {"A": 15 / 2, "B": 9, "C": 19 / 2}

    borda = borda_scores(profile_no_ties)

    assert borda == true_borda
    assert isinstance(borda["A"], float)


def test_borda_with_ties():
    true_borda = {"A": 25 / 2, "B": 13 / 2, "C": 7}

    borda = borda_scores(profile_with_ties, tie_convention="average")

    assert borda == true_borda
    assert isinstance(borda["A"], float)


def test_borda_short_ballot():
    true_borda = {
        "A": 2,
        "B": 2,
        "C": 2,
    }

    borda = borda_scores(
        RankProfile(
            ballots=(
                RankBallot(ranking=(frozenset({"A"}), frozenset({"B"}))),
                RankBallot(ranking=(frozenset({"C"}), frozenset({"B"}))),
            ),
            candidates=("A", "B", "C", "D"),
        )
    )

    assert borda == true_borda

    true_borda = {
        "A": 1,
        "B": 0,
        "C": 1,
    }

    borda = borda_scores(
        RankProfile(
            ballots=(RankBallot(ranking=({"A"}, {"B"})), RankBallot(ranking=({"C"}, {"B"}))),
            candidates=["A", "B", "C", "D"],
        ),
        borda_max=1,
    )

    assert borda == true_borda


def test_borda_mismatched_length():
    true_borda = {
        "A": 50,
        "B": 98,
        "C": 50,
    }

    borda = borda_scores(
        RankProfile(
            ballots=(RankBallot(ranking=({"A"}, {"B"})), RankBallot(ranking=({"C"}, {"B"}))),
            candidates=["A", "B", "C", "D"],
        ),
        borda_max=50,
    )

    assert borda == true_borda

    true_borda = {
        "A": 1,
        "B": 0,
        "C": 1,
    }

    borda = borda_scores(
        RankProfile(
            ballots=(
                RankBallot(ranking=({"A"}, {"B"}, {"C"})),
                RankBallot(ranking=({"C"}, {"B"})),
            ),
            candidates=["A", "B", "C", "D"],
        ),
        borda_max=1,
    )

    assert borda == true_borda


def test_borda_errors():
    with pytest.raises(TypeError, match="Profile must be of type RankProfile"):
        borda_scores(cast(RankProfile, ScoreProfile(ballots=(ScoreBallot(scores={"A": 3}),))))


def test_tiebreak_set():
    fpv_ranking = (frozenset({"A"}), frozenset({"B"}), frozenset({"C"}))
    borda_ranking = (frozenset({"A"}), frozenset({"B"}), frozenset({"C"}))
    lex_ranking = (frozenset({"A"}), frozenset({"B"}), frozenset({"C"}))
    tied_set = frozenset({"A", "C", "B"})

    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"B"}], weight=1.5),
            RankBallot(ranking=[{"A", "B", "C"}], weight=1 / 2),
            RankBallot(ranking=[{"A"}, {"C"}, {"B"}], weight=3),
        ]
    )

    assert tiebreak_set(tied_set, profile, "first_place") == fpv_ranking
    assert tiebreak_set(tied_set, profile, "borda") == borda_ranking
    assert tiebreak_set(tied_set, profile, "lex") == lex_ranking
    assert tiebreak_set(tied_set, profile, "lexicographic") == lex_ranking
    assert tiebreak_set(tied_set, profile, "alph") == lex_ranking
    assert tiebreak_set(tied_set, profile, "alphabetical") == lex_ranking
    assert len(tiebreak_set(tied_set)) == 3


def test_tiebreak_set_longer_names():
    fpv_ranking = (frozenset({"Abby"}), frozenset({"Bob"}), frozenset({"Cynthia"}))
    borda_ranking = (frozenset({"Abby"}), frozenset({"Cynthia"}), frozenset({"Bob"}))
    lex_ranking = (frozenset({"Abby"}), frozenset({"Bob"}), frozenset({"Cynthia"}))
    tied_set = frozenset({"Abby", "Cynthia", "Bob"})

    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"Bob"}], weight=2),
            RankBallot(ranking=[{"Abby", "Bob", "Cynthia"}], weight=1),
            RankBallot(ranking=[{"Abby"}, {"Cynthia"}, {"Bob"}], weight=7),
        ]
    )

    assert tiebreak_set(tied_set, profile, "first_place") == fpv_ranking
    assert tiebreak_set(tied_set, profile, "borda") == borda_ranking
    assert tiebreak_set(tied_set, profile, "lex") == lex_ranking
    assert tiebreak_set(tied_set, profile, "lexicographic") == lex_ranking
    assert tiebreak_set(tied_set, profile, "alph") == lex_ranking
    assert tiebreak_set(tied_set, profile, "alphabetical") == lex_ranking
    assert len(tiebreak_set(tied_set)) == 3


def test_tiebreak_set_errors():
    tied_set = frozenset({"A", "C", "B"})
    with pytest.raises(ValueError, match="Method of tiebreak requires profile."):
        tiebreak_set(tied_set, tiebreak="first_place")
    with pytest.raises(ValueError, match="Method of tiebreak requires profile."):
        tiebreak_set(tied_set, tiebreak="borda")
    with pytest.raises(ValueError, match="Invalid tiebreak code was provided"):
        tiebreak_set(tied_set, profile_no_ties, tiebreak="mine")


def test_tiebreak_no_res():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=({"A"},), weight=2),
            RankBallot(ranking=({"B"},), weight=2),
            RankBallot(ranking=({"C"},)),
        ]
    )

    assert tiebreak_set(
        frozenset({"A", "B", "C"}),
        profile,
        "first_place",
        backup_tiebreak_convention="random",
    ) in {
        (frozenset({"A"}), frozenset({"B"}), frozenset({"C"})),
        (frozenset({"B"}), frozenset({"A"}), frozenset({"C"})),
    }
    assert tiebreak_set(
        frozenset({"A", "B", "C"}),
        profile,
        "first_place",
        backup_tiebreak_convention="lex",
    ) == (frozenset({"A"}), frozenset({"B"}), frozenset({"C"}))


def test_tiebroken_ranking():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"B"}], weight=1.5),
            RankBallot(ranking=[{"A", "B", "C"}], weight=1 / 2),
            RankBallot(ranking=[{"A"}, {"C"}, {"B"}], weight=3),
        ],
        candidates=["A", "B", "C", "D"],
    )

    fpv_ranking = (
        frozenset({"A"}),
        frozenset({"B"}),
        frozenset({"C"}),
        frozenset({"D"}),
    )
    borda_ranking = (
        frozenset({"A"}),
        frozenset({"B"}),
        frozenset({"C"}),
        frozenset({"D"}),
    )
    tied_ranking = (frozenset({"A", "C", "B"}), frozenset({"D"}))
    assert tiebroken_ranking(tied_ranking, profile, "first_place")[0] == fpv_ranking
    assert tiebroken_ranking(tied_ranking, profile, "borda")[0] == borda_ranking
    assert len(tiebroken_ranking(tied_ranking)[0]) == 4

    assert tiebroken_ranking(tied_ranking, profile, "first_place")[1] == {
        frozenset({"A", "C", "B"}): (
            frozenset({"A"}),
            frozenset({"B"}),
            frozenset({"C"}),
        )
    }


def test_tiebroken_ranking_errors():
    tied_ranking = (frozenset({"A", "C", "B"}),)
    with pytest.raises(ValueError, match="Method of tiebreak requires profile."):
        tiebroken_ranking(tied_ranking, tiebreak="first_place")
    with pytest.raises(ValueError, match="Method of tiebreak requires profile."):
        tiebroken_ranking(tied_ranking, tiebreak="borda")
    with pytest.raises(ValueError, match="Invalid tiebreak code was provided"):
        tiebroken_ranking(tied_ranking, profile_no_ties, tiebreak="mine")


def test_score_dict_to_ranking():
    score_dict = {"A": 3, "B": 2, "C": 3, "D": 2, "E": -1, "F": 2.5}
    high_low = score_dict_to_ranking(score_dict)
    low_high = score_dict_to_ranking(score_dict, sort_high_low=False)
    target_order = (
        frozenset({"A", "C"}),
        frozenset({"F"}),
        frozenset({"B", "D"}),
        frozenset({"E"}),
    )
    assert high_low == target_order
    assert low_high == tuple(list(target_order)[::-1])


def test_elect_cands_from_set_ranking():
    elected, remaining, tiebroken_ranking = elect_cands_from_set_ranking(
        ({"A", "B"}, {"C"}, {"D", "E"}, {"F"}), 3
    )
    assert elected == ({"A", "B"}, {"C"})
    assert remaining == ({"D", "E"}, {"F"})
    assert not tiebroken_ranking


def test_elect_cands_from_set_ranking_tiebreaks():
    ranking = ({"D", "E"}, {"A"}, {"B", "C"}, {"F"})

    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"B"}], weight=1.5),
            RankBallot(ranking=[{"A", "B", "C"}], weight=1 / 2),
            RankBallot(ranking=[{"A"}, {"C"}, {"B"}], weight=3),
        ],
        candidates=["A", "B", "C", "D", "E", "F"],
    )

    fpv_elected, fpv_remaining, fpv_tiebroken_ranking = elect_cands_from_set_ranking(
        ranking, 4, profile, tiebreak="first_place"
    )
    (
        borda_elected,
        borda_remaining,
        borda_tiebroken_ranking,
    ) = elect_cands_from_set_ranking(ranking, 4, profile, tiebreak="borda")
    (
        random_elected,
        _,
        _,
    ) = elect_cands_from_set_ranking(ranking, 4, tiebreak="random")

    assert fpv_elected == (frozenset({"D", "E"}), frozenset({"A"}), frozenset({"B"}))
    assert fpv_remaining == (frozenset({"C"}), frozenset({"F"}))
    assert fpv_tiebroken_ranking == (
        frozenset({"B", "C"}),
        (frozenset({"B"}), frozenset({"C"})),
    )

    assert borda_elected == (frozenset({"D", "E"}), frozenset({"A"}), frozenset({"B"}))
    assert borda_remaining == (frozenset({"C"}), frozenset({"F"}))
    assert borda_tiebroken_ranking == (
        frozenset({"B", "C"}),
        (frozenset({"B"}), frozenset({"C"})),
    )

    assert len([c for s in random_elected for c in s]) == 4


@pytest.mark.parametrize(
    ("n_candidates", "max_length"),
    [(1, 1), (3, 1), (3, 2), (4, 2), (4, 4)],
)
def test_index_to_lexicographic_ballot_matches_lexicographic_order(
    n_candidates: int, max_length: int
):
    expected = _expected_lexicographic_ballots(n_candidates, max_length)
    actual = [
        index_to_lexicographic_ballot(i, n_candidates, max_length) for i in range(len(expected))
    ]

    assert actual == expected


def test_index_to_lexicographic_ballot_truncates_to_max_length():
    expected = _expected_lexicographic_ballots(5, 3)

    assert index_to_lexicographic_ballot(0, 5, 3) == [0]
    assert index_to_lexicographic_ballot(1, 5, 3) == [0, 1]
    assert index_to_lexicographic_ballot(2, 5, 3) == [0, 1, 2]
    assert index_to_lexicographic_ballot(len(expected) - 1, 5, 3) == expected[-1]
    assert all(len(ballot) <= 3 for ballot in expected)


@pytest.mark.parametrize("n_candidates", [1, 2, 3, 5])
def test_index_to_lexicographic_ballot_matches_full_length_lexicographic_order(
    n_candidates: int,
):
    expected = _expected_lexicographic_ballots(n_candidates, n_candidates)
    actual = [
        index_to_lexicographic_ballot(i, n_candidates, n_candidates) for i in range(len(expected))
    ]

    assert actual == expected


@pytest.mark.parametrize(
    ("index", "n_candidates", "max_length", "message"),
    [
        (-1, 3, 2, r"index out of range \[0, 8\]"),
        (9, 3, 2, r"index out of range \[0, 8\]"),
        (0, 3, 0, "invalid max_length"),
        (0, 3, 4, "invalid max_length"),
    ],
)
def test_index_to_lexicographic_ballot_errors(
    index: int, n_candidates: int, max_length: int, message: str
):
    with pytest.raises(ValueError, match=message):
        index_to_lexicographic_ballot(index, n_candidates, max_length)


def test_elect_cands_from_set_ranking_errors():
    with pytest.raises(ValueError, match="n_seats must be strictly positive"):
        elect_cands_from_set_ranking(({"A", "B"},), 0)

    with pytest.raises(ValueError, match="n_seats must be no more than the number of candidates."):
        elect_cands_from_set_ranking(({"A", "B"},), 3)

    with pytest.raises(
        ValueError,
        match="Cannot elect correct number of candidates without breaking ties.",
    ):
        elect_cands_from_set_ranking(({"A", "B"},), 1)

    with pytest.raises(ValueError, match="Method of tiebreak requires profile."):
        elect_cands_from_set_ranking(({"A", "B"},), 1, tiebreak="first_place")
    with pytest.raises(ValueError, match="Method of tiebreak requires profile."):
        elect_cands_from_set_ranking(({"A", "B"},), 1, tiebreak="borda")


def test_expand_tied_ballot():
    ballot = RankBallot(ranking=tuple(map(frozenset, [{"A", "B"}, {"C", "D"}])), weight=4)
    no_ties = [
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"C"}, {"D"}]))),
        RankBallot(ranking=tuple(map(frozenset, [{"B"}, {"A"}, {"C"}, {"D"}]))),
        RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"D"}, {"C"}]))),
        RankBallot(ranking=tuple(map(frozenset, [{"B"}, {"A"}, {"D"}, {"C"}]))),
    ]

    assert set(expand_tied_ballot(ballot)) == set(no_ties)


def test_expand_tied_ballot_errors():
    with pytest.raises(TypeError, match="Ballot must be of type RankBallot."):
        expand_tied_ballot(cast(RankBallot, ScoreBallot(scores={"A": 3})))


def test_resolve_profile_ties():
    no_ties = RankProfile(
        ballots=[
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}])), weight=1 / 2),
            RankBallot(ranking=tuple(map(frozenset, [{"B"}, {"A"}])), weight=1 / 2),
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"C"}])), weight=1 / 12),
            RankBallot(ranking=tuple(map(frozenset, [{"B"}, {"C"}, {"A"}])), weight=1 / 12),
            RankBallot(ranking=tuple(map(frozenset, [{"B"}, {"A"}, {"C"}])), weight=1 / 12),
            RankBallot(ranking=tuple(map(frozenset, [{"C"}, {"B"}, {"A"}])), weight=1 / 12),
            RankBallot(ranking=tuple(map(frozenset, [{"C"}, {"A"}, {"B"}])), weight=1 / 12),
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"C"}, {"B"}])), weight=37 / 12),
        ]
    )

    assert resolve_profile_ties(profile_with_ties) == no_ties


@pytest.mark.parametrize("score", [3.0, 1.00000000005])
def test_score_profile_from_ballot_scores_float(score: float):
    profile = ScoreProfile(
        ballots=[
            ScoreBallot(
                scores={"A": score},
            ),
        ]
    )
    scores = score_profile_from_ballot_scores(profile)
    assert scores == {"A": score}
    assert isinstance(scores["A"], float)


@pytest.mark.parametrize("exact", [False, True])
def test_score_profile_tally_preserves_small_contributions(exact: bool) -> None:
    weights = (Fraction(100_000_000), Fraction(1, 200_000_000), Fraction(1, 200_000_000))
    profile = ScoreProfile(
        ballots=[
            ScoreBallot(scores={"A": 1, "B": 0}, weight=weight if exact else float(weight))
            for weight in weights
        ],
        candidates=("A", "B", "unused"),
    )

    assert score_profile_from_ballot_scores(profile) == {
        "A": 100000000.00000001,
        "B": 0.0,
        "unused": 0.0,
    }


@pytest.mark.parametrize(
    "scores, weights, expected",
    [
        ([1e308, 1e308], [1.0, 1.0], math.inf),
        ([math.inf, math.inf], [1.0, 0.0], math.nan),
        ([1e308, 1e308, math.inf], [1.0, 1.0, 0.0], math.nan),
    ],
    ids=["overflow", "zero-times-infinity", "overflow-before-nan"],
)
def test_score_profile_tally_preserves_nonfinite_results(
    scores: list[float], weights: list[float], expected: float
) -> None:
    profile = ScoreProfile(
        ballots=[
            ScoreBallot(scores={"A": score}, weight=weight)
            for score, weight in zip(scores, weights, strict=True)
        ]
    )

    result = score_profile_from_ballot_scores(profile)["A"]
    if math.isnan(expected):
        assert math.isnan(result)
    else:
        assert result == expected


def test_score_profile_from_ballot_scores_error():
    profile = RankProfile(ballots=(RankBallot(ranking=(frozenset({"A"}),), weight=2),))
    with pytest.raises(TypeError, match="Profile must be of type ScoreProfile."):
        score_profile_from_ballot_scores(cast(ScoreProfile, profile))


def test_ballot_lengths():
    profile = RankProfile(
        ballots=(
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"B"}, {"C"}, {"D"}]))),
            RankBallot(ranking=tuple(map(frozenset, [{"B", "A"}, {"C"}, {"D"}]))),
            RankBallot(ranking=tuple(map(frozenset, [{"B", "A"}, {"C"}, {"D"}]))),
            RankBallot(ranking=tuple(map(frozenset, [{"A"}, {"C"}])), weight=3 / 2),
            RankBallot(ranking=tuple(map(frozenset, [{"B"}])), weight=2),
        ),
        max_ranking_length=5,
    )

    assert ballot_lengths(profile) == {1: 2, 2: 3 / 2, 3: 2, 4: 1, 5: 0}


def test_ballot_lengths_ranking_error():
    profile = ScoreProfile(ballots=(ScoreBallot(scores={"A": 3}),))
    with pytest.raises(TypeError, match="Profile must be of type RankProfile."):
        ballot_lengths(cast(RankProfile, profile))


def test_sort_mixed_cands_lexicographically():
    cands = ["1", "01", 1, 2, "2.0", "3", "A"]
    expected_sorted_cands = [1, "01", "1", 2, "2.0", "3", "A"]
    assert expected_sorted_cands == sort_candidates_pseudo_lexicographically(cands)


def test_sort_non_valid_type_cand_raises_error():
    cands = ["1", 1, 1.0]
    with pytest.raises(TypeError, match="Candidates can only be strings or integers."):
        sort_candidates_pseudo_lexicographically(cands)  # type: ignore[arg-type, ty:invalid-argument-type]


def test_sort_nan_cand_at_end_of_list():
    cands = ["1", 1, "nan", "NaN", "nan "]
    assert sort_candidates_pseudo_lexicographically(cands) == [1, "1", "NaN", "nan", "nan "]


def test_surrounding_whitespace_is_allowed_unless_stripped_names_are_required():
    _validate_candidate_names([" A "], "candidates")

    with pytest.raises(ValueError, match="surrounding whitespace"):
        _validate_candidate_names([" A "], "candidates", require_stripped_names=True)


def test_validate_candidate_names_errors_on_tilde_candidate():
    invalid_candidates_list = ["~", "A"]
    with pytest.raises(ValueError, match="Candidate '~' found in"):
        _validate_candidate_names(invalid_candidates_list, "candidates")


def test_validate_candidate_names_errors_on_colon_in_candidate():
    invalid_candidates_list = ["A:B", "C"]
    with pytest.raises(ValueError, match="':' found in"):
        _validate_candidate_names(invalid_candidates_list, "candidates")


def test_validate_candidate_names_errors_non_str_int_candidate():
    invalid_candidates_list = ["A", 1.0]
    with pytest.raises(TypeError, match=r"Non-string/integer candidate\(s\) found in"):
        _validate_candidate_names(invalid_candidates_list, "candidates")  # type: ignore[arg-type, ty:invalid-argument-type]


def test_validate_candidate_names_errors_on_negative_int_candidate():
    invalid_candidates_list = ["A", -1]
    with pytest.raises(ValueError, match=r"Negative integer candidate\(s\) found in"):
        _validate_candidate_names(invalid_candidates_list, "candidates")


def test_validate_candidate_name_raises_error_on_boolean_candidate():
    invalid_candidates_list = ["A", True]
    with pytest.raises(TypeError, match=r"Boolean candidate\(s\) found in"):
        _validate_candidate_names(invalid_candidates_list, "candidates")


def test_validate_candidate_names_warns_on_collision_only():
    collided_candidates_list = [1, "1"]
    with pytest.warns(UserWarning, match="will be treated as separate candidates"):
        _validate_candidate_names(collided_candidates_list, "test.candidates")
