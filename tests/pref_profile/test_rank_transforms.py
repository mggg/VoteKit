import re
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from votekit.ballot import RankBallot
from votekit.pref_profile import RankProfile
from votekit.pref_profile.profile_transform import (
    RelabelCandidates,
    SwapAdjacentRankPositions,
    SwapCandidates,
)
from votekit.types import Candidate


def test_swap_candidates_swaps_their_positions():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"C"}, {"B"}])])

    transformed = profile.transform(SwapCandidates("A", "B"))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"C"}, {"A"}], weight=1.0)}


def test_swap_candidates_moves_a_tie_and_frees_a_singleton():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A", "C"}, {"B"}])], max_ranking_length=3)

    transformed = profile.transform(SwapCandidates("A", "B"))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B", "C"}, {"A"}], weight=1.0)}


def test_swap_candidates_leaves_the_two_tied_together_unchanged():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A", "B"}, {"C"}])], max_ranking_length=3)

    transformed = profile.transform(SwapCandidates("A", "B"))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"A", "B"}, {"C"}], weight=1.0)}


def test_swap_candidates_with_only_one_of_them_on_the_ballot():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"C"}])], candidates=["A", "B", "C"])

    transformed = profile.transform(SwapCandidates("A", "B"))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"C"}], weight=1.0)}


def test_swap_candidates_keeps_empty_positions():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, set(), {"B"}])])

    transformed = profile.transform(SwapCandidates("A", "B"))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, set(), {"A"}], weight=1.0)}


def test_swap_candidates_on_a_mix_of_short_ballots():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}]),
            RankBallot(ranking=[{"C"}, {"B"}]),
            RankBallot(ranking=[{"A"}, {"B"}, {"C"}]),
        ]
    )

    transformed = profile.transform(SwapCandidates("A", "B"))

    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"B"}], weight=1.0),
        RankBallot(ranking=[{"C"}, {"A"}], weight=1.0),
        RankBallot(ranking=[{"B"}, {"A"}, {"C"}], weight=1.0),
    }


def test_swap_candidates_rejects_a_ballot_ranking_one_of_them_twice():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"C"}]), RankBallot(ranking=[{"B"}, {"C"}, {"B"}])],
        candidates=["A", "B", "C"],
    )

    ballot = re.escape("the ballot (frozenset({'B'}), frozenset({'C'}), frozenset({'B'}))")
    with pytest.raises(ValueError, match=f"{ballot} ranks one of them in more than one"):
        profile.transform(SwapCandidates("A", "B"))


def test_swap_candidates_rejects_an_undeclared_candidate():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match=r"\{'Z'\} not in the profile's candidates"):
        profile.transform(SwapCandidates("A", "Z"))


def test_swap_candidates_rejects_two_misspelled_candidates_instead_of_changing_nothing():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match="not in the profile's candidates") as error:
        profile.transform(SwapCandidates("X", "Y"))
    assert "'X'" in str(error.value) and "'Y'" in str(error.value)


def test_swap_candidates_with_the_same_candidate_twice_changes_nothing():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"A"}])])

    transformed = profile.transform(SwapCandidates("A", "A"))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"A"}, {"B"}, {"A"}], weight=1.0)}


@pytest.mark.parametrize(
    "before, after",
    [
        (("A", "B", "A"), ("B", "A", "B")),
        (("B", "B"), ("A", "A")),
        (("C", "A", "C"), ("C", "B", "C")),
    ],
)
def test_relabel_candidates_relabels_every_occurrence_of_a_repeated_candidate(before, after):
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{cand} for cand in before])], candidates=["A", "B", "C"]
    )

    transformed = profile.transform(RelabelCandidates({"A": "B", "B": "A"}))

    assert transformed.ballots == (RankBallot(ranking=[{cand} for cand in after], weight=1),)


def test_relabel_candidates_applies_the_mapping_at_once_from_the_original_labels():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])], candidates=["A", "B", "C"])

    transformed = profile.transform(RelabelCandidates({"A": "B", "B": "C"}))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"C"}], weight=1.0)}


def test_relabel_candidates_rotates_candidates():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}])])

    transformed = profile.transform(RelabelCandidates({"A": "B", "B": "C", "C": "A"}))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"C"}, {"A"}], weight=1.0)}


def test_relabel_candidates_relabels_inside_a_tie():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A", "C"}, {"B"}])], max_ranking_length=3)

    transformed = profile.transform(RelabelCandidates({"A": "D"}))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"D", "C"}, {"B"}], weight=1.0)}


def test_relabel_candidates_adds_a_new_candidate_and_keeps_the_relabeled_one():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])], candidates=["A", "B"])

    transformed = profile.transform(RelabelCandidates({"A": "E", "B": "D"}))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"E"}, {"D"}], weight=1.0)}
    assert transformed.candidates == ("A", "B", "E", "D")


def test_relabel_candidates_onto_an_existing_candidate_repeats_it():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}])])

    transformed = profile.transform(RelabelCandidates({"A": "B"}))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"B"}, {"C"}], weight=1.0)}
    assert transformed.candidates == ("A", "B", "C")


def test_relabel_candidates_onto_an_existing_candidate_collapses_a_tie_holding_both():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A", "B"}, {"C"}])], max_ranking_length=3)

    transformed = profile.transform(RelabelCandidates({"A": "B"}))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"C"}], weight=1.0)}


def test_relabel_candidates_mapping_a_candidate_to_itself_returns_the_matrix_unchanged():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"A"}])], candidates=["A", "B", "C"]
    )
    relabel = RelabelCandidates({"A": "A"})

    assert relabel.transform_matrix(profile._matrix, np.random.default_rng(0)) is profile._matrix
    assert set(profile.transform(relabel).ballots) == {
        RankBallot(ranking=[{"A"}, {"B"}, {"A"}], weight=1.0)
    }


def test_relabel_candidates_with_a_repeated_candidate_conserves_weight_for_any_selection():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=99),
            RankBallot(ranking=[{"C"}, {"A"}, {"A"}], weight=1),
        ],
        candidates=["A", "B", "C"],
    )

    for seed in range(20):
        transformed = profile.transform(RelabelCandidates({"A": "B", "B": "A"}), 0.1, rng=seed)

        assert transformed.total_ballot_wt == 100


def test_relabel_candidates_rejects_an_undeclared_candidate():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match=r"\{'Z'\} not in the profile's candidates"):
        profile.transform(RelabelCandidates({"Z": "A"}))


def test_relabel_candidates_rejects_mapping_to_the_padding_symbol():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match="'~' found in RelabelCandidates mapping values"):
        profile.transform(RelabelCandidates({"A": "~"}))


@pytest.mark.parametrize(
    "new_cand, error",
    [(True, "Boolean"), (frozenset({"B", "C"}), "Non-string/integer"), (1.5, "Non-string/integer")],
)
def test_relabel_candidates_rejects_mapping_to_a_non_candidate(new_cand, error):
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(TypeError, match=f"{error} candidate.* in RelabelCandidates mapping values"):
        profile.transform(RelabelCandidates({"A": new_cand}))


@pytest.mark.parametrize(
    "orig_cand, error",
    [
        (True, "Boolean"),
        (1.0, "Non-string/integer"),
        (frozenset({"B", "C"}), "Non-string/integer"),
        (None, "Non-string/integer"),
    ],
)
def test_relabel_candidates_rejects_mapping_from_a_non_candidate(orig_cand, error):
    with pytest.raises(TypeError, match=f"{error} candidate.* in RelabelCandidates mapping keys"):
        RelabelCandidates({orig_cand: "D"})


def test_relabel_candidates_does_not_mistake_a_boolean_key_for_an_integer_candidate():
    # True == 1, so an unchecked True key would relabel the candidate 1
    profile = RankProfile(ballots=[RankBallot(ranking=[{1}, {"B"}])])

    with pytest.raises(TypeError, match="Boolean candidate.* in RelabelCandidates mapping keys"):
        profile.transform(RelabelCandidates({True: "D"}))


@pytest.mark.parametrize("orig_cand, error", [("~", "'~'"), ("a:b", "':' found"), (-1, "Negative")])
def test_relabel_candidates_rejects_an_invalid_key_at_construction(orig_cand, error):
    with pytest.raises(ValueError, match=error):
        RelabelCandidates({orig_cand: "D"})


def test_adjacent_swap_only_swaps_neighbors():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=300)])

    transformed = profile.transform(SwapAdjacentRankPositions(), rng=0)

    assert {ballot.ranking for ballot in transformed.ballots} == {
        (frozenset({"A"}), frozenset({"B"}), frozenset({"C"})),
        (frozenset({"B"}), frozenset({"A"}), frozenset({"C"})),
        (frozenset({"A"}), frozenset({"C"}), frozenset({"B"})),
    }
    assert transformed.total_ballot_wt == 300


def test_adjacent_swap_never_swaps_into_padding():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=300)],
        candidates=["A", "B", "C", "D"],
        max_ranking_length=4,
    )

    transformed = profile.transform(SwapAdjacentRankPositions(), rng=0)

    assert {ballot.ranking for ballot in transformed.ballots} == {
        (frozenset({"A"}), frozenset({"B"})),
        (frozenset({"B"}), frozenset({"A"})),
    }


def test_adjacent_swap_swaps_an_empty_position_like_any_other():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, set(), {"B"}], weight=300)])

    transformed = profile.transform(SwapAdjacentRankPositions(), rng=0)

    assert {ballot.ranking for ballot in transformed.ballots} == {
        (frozenset({"A"}), frozenset(), frozenset({"B"})),
        (frozenset(), frozenset({"A"}), frozenset({"B"})),
        (frozenset({"A"}), frozenset({"B"}), frozenset()),
    }


def test_adjacent_swap_leaves_a_one_position_ranking_unchanged():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}], weight=20)], max_ranking_length=1)

    transformed = profile.transform(SwapAdjacentRankPositions(), rng=0)

    assert set(transformed.ballots) == {RankBallot(ranking=[{"A"}], weight=20.0)}


def test_adjacent_swap_draws_each_swap_with_equal_probability():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=1200)])

    transformed = profile.transform(SwapAdjacentRankPositions(), rng=0)

    # position 0 only swaps right, position 2 only swaps left, position 1 swaps either way,
    # so each adjacent pair and no swap each occur with probability 1/3
    weights = {ballot.ranking: ballot.weight for ballot in transformed.ballots}
    for ranked in [
        (frozenset({"A"}), frozenset({"B"}), frozenset({"C"})),
        (frozenset({"B"}), frozenset({"A"}), frozenset({"C"})),
        (frozenset({"A"}), frozenset({"C"}), frozenset({"B"})),
    ]:
        assert weights[ranked] / 1200 == pytest.approx(1 / 3, abs=0.05)


def test_adjacent_swap_is_reproducible_and_a_shared_generator_continues_its_stream():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=50)])

    first = set(profile.transform(SwapAdjacentRankPositions(), rng=1).ballots)
    again = set(profile.transform(SwapAdjacentRankPositions(), rng=1).ballots)
    assert first == again

    generator = np.random.default_rng(1)
    first_draw = set(profile.transform(SwapAdjacentRankPositions(), rng=generator).ballots)
    next_draw = set(profile.transform(SwapAdjacentRankPositions(), rng=generator).ballots)
    assert first_draw == first
    assert next_draw != first_draw


def test_adjacent_swap_gives_each_outcome_one_row():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=300)])

    df = profile.transform(SwapAdjacentRankPositions(), rng=0, group_ballots=False).to_df()

    assert len(df) == 3
    assert df["Weight"].sum() == 300


def test_adjacent_swap_splits_voters_between_outcomes():
    voters = {f"v{i}" for i in range(30)}
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=30, voter_set=voters)])

    df = profile.transform(SwapAdjacentRankPositions(), rng=0).to_df()

    assert set().union(*df["Voter Set"]) == voters
    assert sum(len(voter_set) for voter_set in df["Voter Set"]) == 30
    assert [len(voter_set) for voter_set in df["Voter Set"]] == df["Weight"].tolist()


def test_adjacent_swap_gives_each_voter_their_ballot_or_one_adjacent_swap():
    # many small rows, so some rows run out of voters partway through the pairs
    rng = np.random.default_rng(5)
    original_ballots = {}
    ballots = []
    for row_idx in range(200):
        num_ranked = int(rng.integers(1, 6))
        ranked = tuple(frozenset({cand}) for cand in rng.permutation(list("ABCDE"))[:num_ranked])
        voters = {f"v{row_idx}_{unit}" for unit in range(int(rng.integers(0, 4)))}
        original_ballots |= dict.fromkeys(voters, ranked)
        ballots.append(RankBallot(ranking=list(ranked), weight=len(voters), voter_set=voters))
    profile = RankProfile(ballots=ballots, candidates=list("ABCDE"), max_ranking_length=5)

    transformed = profile.transform(SwapAdjacentRankPositions(), rng=1, group_ballots=False)

    transformed_ballots = {
        voter: transformed._matrix.get_ranking(row_idx)
        for row_idx, voter_set in enumerate(transformed.to_df()["Voter Set"])
        for voter in voter_set
    }
    assert transformed_ballots.keys() == original_ballots.keys()
    for voter, ballot in transformed_ballots.items():
        before = original_ballots[voter]
        changed = [pos for pos in range(len(before)) if before[pos] != ballot[pos]]
        assert changed == [] or (
            len(changed) == 2
            and changed[1] == changed[0] + 1
            and before[changed[0]] == ballot[changed[1]]
        )


@pytest.mark.parametrize("normalize_by_ballot_length", [False, True])
def test_adjacent_swap_with_max_rank_only_swaps_positions_up_to_max_rank(
    normalize_by_ballot_length,
):
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}, {"D"}, {"E"}], weight=1200)]
    )
    swap = SwapAdjacentRankPositions(
        normalize_by_ballot_length=normalize_by_ballot_length, max_rank=3
    )

    transformed = profile.transform(swap, rng=0)

    weights = {ballot.ranking: ballot.weight for ballot in transformed.ballots}
    assert set(weights) == {
        (frozenset({"A"}), frozenset({"B"}), frozenset({"C"}), frozenset({"D"}), frozenset({"E"})),
        (frozenset({"B"}), frozenset({"A"}), frozenset({"C"}), frozenset({"D"}), frozenset({"E"})),
        (frozenset({"A"}), frozenset({"C"}), frozenset({"B"}), frozenset({"D"}), frozenset({"E"})),
    }
    for ranked in weights:
        assert weights[ranked] / 1200 == pytest.approx(1 / 3, abs=0.05)


def test_adjacent_swap_normalized_by_ballot_length_uses_a_ballot_shorter_than_max_rank():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=1200)],
        candidates=["A", "B", "C", "D"],
        max_ranking_length=4,
    )
    swap = SwapAdjacentRankPositions(normalize_by_ballot_length=True, max_rank=3)

    transformed = profile.transform(swap, rng=0)

    weights = {ballot.ranking: ballot.weight for ballot in transformed.ballots}
    for ranked in [(frozenset({"A"}), frozenset({"B"})), (frozenset({"B"}), frozenset({"A"}))]:
        assert weights[ranked] / 1200 == pytest.approx(1 / 2, abs=0.05)


@pytest.mark.parametrize("max_rank", [4, 10])
def test_adjacent_swap_with_max_rank_at_least_the_ranking_length_matches_no_max_rank(max_rank):
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}, {"D"}], weight=300)])

    capped = profile.transform(SwapAdjacentRankPositions(max_rank=max_rank), rng=0)
    uncapped = profile.transform(SwapAdjacentRankPositions(), rng=0)

    assert set(capped.ballots) == set(uncapped.ballots)


def test_adjacent_swap_with_max_rank_one_leaves_every_ballot_unchanged():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}, {"D"}], weight=300)])

    transformed = profile.transform(SwapAdjacentRankPositions(max_rank=1), rng=0)

    assert set(transformed.ballots) == set(profile.ballots)


@pytest.mark.parametrize("max_rank", [0, -1, True, 2.5])
def test_adjacent_swap_rejects_a_max_rank_that_is_not_a_positive_integer(max_rank):
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match="max_rank must be a positive integer"):
        profile.transform(SwapAdjacentRankPositions(max_rank=max_rank))


def test_relabel_candidates_onto_an_existing_candidate_merges_the_rows_when_grouped():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"C"}], weight=2),
            RankBallot(ranking=[{"B"}, {"C"}], weight=3),
        ]
    ).group_ballots()

    transformed = profile.transform(RelabelCandidates({"A": "B"}), group_ballots=True)

    assert len(transformed.to_df()) == 1
    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"C"}], weight=5.0)}


def test_relabel_candidates_strips_whitespace_from_the_mapping():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])], candidates=["A", "B"])

    stripped = profile.transform(RelabelCandidates({" A ": " D "}))
    plain = profile.transform(RelabelCandidates({"A": "D"}))

    assert (
        set(stripped.ballots)
        == set(plain.ballots)
        == {RankBallot(ranking=[{"D"}, {"B"}], weight=1.0)}
    )
    assert stripped.candidates == plain.candidates == ("A", "B", "D")


def test_relabel_candidates_rejects_mapping_to_the_padding_symbol_at_construction():
    with pytest.raises(ValueError, match="'~' found in RelabelCandidates mapping values"):
        RelabelCandidates({"A": "~"})


def test_relabel_candidates_copies_the_mapping_it_is_given():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])], candidates=["A", "B"])
    mapping: dict[Candidate, Candidate] = {"A": "D"}
    relabel = RelabelCandidates(mapping)

    mapping["A"] = "E"
    mapping["B"] = "F"

    assert set(profile.transform(relabel).ballots) == {
        RankBallot(ranking=[{"D"}, {"B"}], weight=1.0)
    }


def test_swap_candidates_with_the_same_undeclared_candidate_twice_raises():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match=r"\{'Z'\} not in the profile's candidates"):
        profile.transform(SwapCandidates("Z", "Z"))


def test_swap_candidates_reports_an_undeclared_candidate_before_a_repeated_one():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"A"}])], candidates=["A", "B"]
    )

    with pytest.raises(ValueError, match=r"\{'Z'\} not in the profile's candidates"):
        profile.transform(SwapCandidates("Z", "A"))


def test_swap_candidates_strips_whitespace_from_its_candidates():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"C"}, {"B"}])])

    transformed = profile.transform(SwapCandidates(" A ", "B"))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"C"}, {"A"}], weight=1.0)}


def test_relabel_candidates_is_frozen():
    relabel = RelabelCandidates({"A": "B"})

    with pytest.raises(FrozenInstanceError):
        setattr(relabel, "mapping", {"A": "C"})


def test_relabel_candidates_with_a_key_that_normalizes_to_its_value_returns_the_matrix_unchanged():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])
    relabel = RelabelCandidates({" A ": "A"})

    assert relabel.transform_matrix(profile._matrix, np.random.default_rng(0)) is profile._matrix


def test_relabel_candidates_merges_keys_that_normalize_to_the_same_candidate():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])], candidates=["A", "B"])

    merged = profile.transform(RelabelCandidates({" A ": "D", "A": "D"}))
    plain = profile.transform(RelabelCandidates({"A": "D"}))

    assert (
        set(merged.ballots)
        == set(plain.ballots)
        == {RankBallot(ranking=[{"D"}, {"B"}], weight=1.0)}
    )
