import re
import warnings
from copy import copy as shallow_copy
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from votekit.ballot import RankBallot, ScoreBallot
from votekit.constants import END_OF_RANKING_SET
from votekit.exceptions import TransformContractError
from votekit.pref_profile import ProfileError, RankProfile, ScoreProfile
from votekit.pref_profile.profile_matrix import (
    ProfileVoterWeightData,
    RankMatrix,
    ScoreMatrix,
    WeightKind,
)
from votekit.pref_profile.profile_matrix.rank_matrix import _concatenate_rank_matrices
from votekit.pref_profile.profile_transform import (
    RelabelCandidates,
    SwapAdjacentRankPositions,
    SwapCandidates,
)


@pytest.fixture
def rank_profile() -> RankProfile:
    return RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=2),
            RankBallot(ranking=[{"B"}, {"A"}], weight=1),
        ],
        candidates=["A", "B", "C"],
        max_ranking_length=3,
    )


@pytest.fixture
def index_labeled_profile() -> RankProfile:
    df = pd.DataFrame(
        {
            "Ranking_1": [frozenset({"A"}), frozenset({"B"})],
            "Ranking_2": [frozenset({"B"}), frozenset({"A"})],
            "Voter Set": [frozenset(), frozenset()],
            "Weight": [2.0, 1.0],
        },
        index=pd.Index([10, 20], name="Ballot Index"),
    )
    return RankProfile(df=df, candidates=["A", "B"], max_ranking_length=2)


@pytest.fixture
def score_profile() -> ScoreProfile:
    return ScoreProfile(ballots=[ScoreBallot(scores={"A": 1, "B": 2})], candidates=["A", "B"])


@pytest.fixture
def unscored_column_profile() -> ScoreProfile:
    df = pd.DataFrame(
        {"A": [1.0], "B": [2.0], "Z": [np.nan], "Voter Set": [set()], "Weight": [1.0]}
    )
    df.index.name = "Ballot Index"
    return ScoreProfile(df=df, candidates=["A", "B", "Z"])


@pytest.fixture
def nonempty_voter_set_profile() -> RankProfile:
    return RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=2, voter_set={"v1", "v2"}),
            RankBallot(ranking=[{"B"}, {"A"}], weight=1, voter_set={"v3"}),
        ]
    )


@pytest.fixture
def non_integral_weight_profile() -> RankProfile:
    return RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=1.5)])


class ReplacesWeightsAndVoterSets:
    """A ProfileTransform that replaces the weights and voter sets of the selected rows."""

    def __init__(self, weights: list[float], voter_sets: list[frozenset[str]] | None = None):
        self.weights = weights
        self.voter_sets = voter_sets

    def transform_matrix(self, matrix, rng):
        voter_sets = None
        if self.voter_sets is not None:
            voter_sets = np.empty(len(self.voter_sets), dtype=object)
            voter_sets[:] = self.voter_sets
        data = ProfileVoterWeightData(
            weights=np.array(self.weights, dtype=np.float64),
            voter_sets=voter_sets,
            weight_kind=WeightKind.FLOAT,
        )
        return replace(matrix, voter_weight_data=data)


def reverse(row, rng):
    """A row transform function that reverses the ranked positions, leaving padding at the end."""
    num_ranked = sum(cand_set != END_OF_RANKING_SET for cand_set in row)
    row[:num_ranked] = row[:num_ranked][::-1]
    return row


def test_transform_rejects_return_of_diff_matrix_type(rank_profile):
    score_matrix = ScoreProfile(ballots=[ScoreBallot(scores={"A": 1})], candidates=["A"])._matrix

    class ReturnsScoreMatrix:
        def transform_matrix(self, matrix, rng):
            return score_matrix

    with pytest.raises(TransformContractError, match="profile_transform must return a RankMatrix"):
        rank_profile.transform(ReturnsScoreMatrix())


def test_transform_accepts_a_change_in_total_weight(rank_profile):
    class DropsSecondRow:
        def transform_matrix(self, matrix, rng):
            return matrix.apply_mask(np.array([True, False]))

    transformed = rank_profile.transform(DropsSecondRow())

    assert set(transformed.ballots) == {RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=2.0)}


def test_transform_accepts_non_integral_weights(rank_profile):
    transformed = rank_profile.transform(ReplacesWeightsAndVoterSets([1.5, 0.25]))

    assert transformed.to_df()["Weight"].tolist() == [1.5, 0.25]


def test_transform_accepts_changed_voter_sets(nonempty_voter_set_profile):
    voter_sets = [frozenset({"v1", "v9"}), frozenset({"v1"})]

    transformed = nonempty_voter_set_profile.transform(
        ReplacesWeightsAndVoterSets([2, 1], voter_sets)
    )

    assert transformed.to_df()["Voter Set"].tolist() == voter_sets


class DropsLastColumn:
    """A ProfileTransform that drops the last ranking position."""

    def transform_matrix(self, matrix, rng):
        return replace(
            matrix,
            rankings=matrix.rankings[:, :-1],
            ranking_columns=matrix.ranking_columns[:-1],
        )


def only_ballots_starting_with_b(row):
    """A probability function that selects only the voters whose ballot starts with B."""
    return 1.0 if row[0] == {"B"} else 0.0


def test_transform_at_probability_one_follows_the_returned_ranking_length(rank_profile):
    transformed = rank_profile.transform(DropsLastColumn())

    assert transformed.max_ranking_length == 2
    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"A"}, {"B"}], weight=2.0),
        RankBallot(ranking=[{"B"}, {"A"}], weight=1.0),
    }


def test_transform_keeps_the_ranking_length_of_unselected_voters(rank_profile):
    transformed = rank_profile.transform(DropsLastColumn(), only_ballots_starting_with_b)

    assert transformed.max_ranking_length == 3
    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=2.0),
        RankBallot(ranking=[{"B"}, {"A"}], weight=1.0),
    }


def test_transform_widens_for_more_ranking_columns_and_adds_their_candidates(rank_profile):
    class AppendsD:
        def transform_matrix(self, matrix, rng):
            rows = np.column_stack(
                [matrix.get_ranking_array(), np.full(len(matrix), frozenset({"D"}))]
            )
            return RankMatrix.from_array(
                rows,
                voter_weight_data=matrix.voter_weight_data,
                ranking_columns=[*matrix.ranking_columns, "Ranking_4"],
                candidates=[*matrix.candidates, "D"],
            )

    transformed = rank_profile.transform(AppendsD(), 0.5, rng=0)

    assert transformed.max_ranking_length == 4
    assert transformed.candidates == ("A", "B", "C", "D")
    assert set(transformed.to_df()["Ranking_4"]) == {END_OF_RANKING_SET, frozenset({"D"})}


def test_transform_at_probability_one_uses_the_returned_matrix_candidates(rank_profile):
    class DropsCandidateC:
        def transform_matrix(self, matrix, rng):
            return replace(
                matrix.apply_mask(np.array([False, True])),
                candidates=("A", "B"),
            )

    transformed = rank_profile.transform(DropsCandidateC())

    assert transformed.candidates == ("A", "B")


def test_transform_rejects_a_ranked_candidate_outside_the_returned_matrix_candidates():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"C"}]), RankBallot(ranking=[{"B"}])])

    class DropsRankedCandidateC:
        def transform_matrix(self, matrix, rng):
            dropped = shallow_copy(matrix)
            object.__setattr__(dropped, "candidates", ("A", "B"))
            return dropped

    with pytest.raises(
        ValueError, match="Rankings contain candidates outside the declared candidates"
    ):
        profile.transform(DropsRankedCandidateC(), group_ballots=False)


def test_transform_below_probability_one_keeps_the_profile_candidates():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=10)], candidates=["A", "B", "C"]
    )

    class DropsUnrankedCandidateC:
        def transform_matrix(self, matrix, rng):
            return replace(matrix, candidates=("A", "B"))

    transformed = profile.transform(DropsUnrankedCandidateC(), 0.5, rng=0)

    assert transformed.candidates == ("A", "B", "C")


def test_transform_aligns_reordered_score_columns_by_candidate(score_profile):
    class ReversesColumns:
        def transform_matrix(self, matrix, rng):
            return ScoreMatrix(
                voter_weight_data=matrix.voter_weight_data,
                scores=matrix.scores[:, ::-1],
                score_columns=matrix.score_columns[::-1],
                candidates=matrix.candidates,
            )

    transformed = score_profile.transform(ReversesColumns())

    assert set(transformed.ballots) == {ScoreBallot(scores={"A": 1.0, "B": 2.0}, weight=1.0)}


def test_transform_adds_a_new_score_column_and_its_candidate():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 1, "B": 2}, weight=4)], candidates=["A", "B"]
    )

    class ScoresC:
        def transform_matrix(self, matrix, rng):
            return ScoreMatrix(
                voter_weight_data=matrix.voter_weight_data,
                scores=np.column_stack([matrix.scores, np.full(len(matrix), 3.0)]),
                score_columns=(*matrix.score_columns, "C"),
                candidates=(*matrix.candidates, "C"),
            )

    df = profile.transform(ScoresC(), 0.5, rng=0).to_df()

    assert list(df.columns[:3]) == ["A", "B", "C"]
    assert df["C"].tolist() == [0.0, 3.0]
    assert profile.transform(ScoresC()).candidates == ("A", "B", "C")


@pytest.fixture
def column_cands_order_diff_profile() -> ScoreProfile:
    df = pd.DataFrame({"B": [2.0], "A": [1.0], "Voter Set": [set()], "Weight": [10.0]})
    df.index.name = "Ballot Index"
    return ScoreProfile(df=df, candidates=["A", "B"])


@pytest.mark.parametrize("probability", [1, 0.5])
def test_map_keeps_the_profile_score_column_order(column_cands_order_diff_profile, probability):
    mapped = column_cands_order_diff_profile.map(lambda scores, rng: scores, probability, rng=0)

    assert mapped.candidates == ("A", "B")
    assert list(mapped.to_df().columns) == ["B", "A", "Voter Set", "Weight"]
    assert set(mapped.ballots) == {ScoreBallot(scores={"A": 1.0, "B": 2.0}, weight=10.0)}


def test_transform_on_some_voters_keeps_the_profile_score_column_order(
    column_cands_order_diff_profile,
):
    class ReversesColumns:
        def transform_matrix(self, matrix, rng):
            return ScoreMatrix(
                voter_weight_data=matrix.voter_weight_data,
                scores=matrix.scores[:, ::-1],
                score_columns=matrix.score_columns[::-1],
                candidates=matrix.candidates,
            )

    transformed = column_cands_order_diff_profile.transform(ReversesColumns(), 0.5, rng=0)

    assert transformed.candidates == ("A", "B")
    assert list(transformed.to_df().columns) == ["B", "A", "Voter Set", "Weight"]
    assert set(transformed.ballots) == {ScoreBallot(scores={"A": 1.0, "B": 2.0}, weight=10.0)}


def test_transform_on_every_voter_takes_the_profile_transform_score_column_order(
    column_cands_order_diff_profile,
):
    class ReversesColumns:
        def transform_matrix(self, matrix, rng):
            return ScoreMatrix(
                voter_weight_data=matrix.voter_weight_data,
                scores=matrix.scores[:, ::-1],
                score_columns=matrix.score_columns[::-1],
                candidates=matrix.candidates,
            )

    transformed = column_cands_order_diff_profile.transform(ReversesColumns())

    assert transformed.candidates == ("A", "B")
    assert list(transformed.to_df().columns) == ["A", "B", "Voter Set", "Weight"]
    assert set(transformed.ballots) == {ScoreBallot(scores={"A": 1.0, "B": 2.0}, weight=10.0)}


def test_transform_on_some_voters_appends_a_new_score_column_after_the_profile_columns(
    column_cands_order_diff_profile,
):
    class ScoresC:
        def transform_matrix(self, matrix, rng):
            return ScoreMatrix(
                voter_weight_data=matrix.voter_weight_data,
                scores=np.column_stack([matrix.scores, np.full(len(matrix), 3.0)]),
                score_columns=(*matrix.score_columns, "C"),
                candidates=(*matrix.candidates, "C"),
            )

    transformed = column_cands_order_diff_profile.transform(ScoresC(), 0.5, rng=0)

    assert transformed.candidates == ("A", "B", "C")
    assert list(transformed.to_df().columns) == ["B", "A", "C", "Voter Set", "Weight"]


@pytest.mark.parametrize("probability", [1, 0.5])
def test_transform_rejects_a_new_candidate_without_a_score_column(probability):
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 1, "B": 2}, weight=4)], candidates=["A", "B"]
    )

    class DeclaresC:
        def transform_matrix(self, matrix, rng):
            return replace(matrix, candidates=(*matrix.candidates, "C"))

    with pytest.raises(ValueError, match=r"Missing columns: \['C'\]"):
        profile.transform(DeclaresC(), probability, rng=0)


def test_transform_rejects_transform_class_instead_of_an_instance(rank_profile):
    with pytest.raises(TransformContractError, match="profile_transform was given the class"):
        rank_profile.transform(RelabelCandidates)


def test_transform_rejects_a_function(rank_profile):
    with pytest.raises(TransformContractError, match="use map"):
        rank_profile.transform(reverse)


def test_map_rejects_a_profile_transform(rank_profile):
    with pytest.raises(TransformContractError, match="Pass it to transform"):
        rank_profile.map(SwapCandidates("A", "B"))


def test_map_rejects_non_callable_row_transform_fn(rank_profile):
    with pytest.raises(
        TransformContractError, match="row_transform_fn must be a function that receives"
    ):
        rank_profile.map("reverse")


def test_ranking_function_rejects_return_of_non_set_entries(rank_profile):
    with pytest.raises(
        TransformContractError,
        match="row_transform_fn must return an array of sets or frozensets of candidates",
    ):
        rank_profile.map(lambda row, rng: ["A", "B", "C"])


@pytest.mark.parametrize("cell_type", [set, frozenset])
def test_map_accepts_read_only_ranking_arrays(cell_type):
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}])])
    ranking = np.array([cell_type({"B"})], dtype=object)
    ranking.setflags(write=False)

    mapped = profile.map(lambda row, rng: ranking)

    assert mapped.ballots[0].ranking == (frozenset({"B"}),)
    assert type(ranking[0]) is cell_type


@pytest.mark.parametrize("candidates", [(1, 2), (2, 1)])
@pytest.mark.parametrize("invalid_candidate", [True, 1.0])
@pytest.mark.parametrize("cell_type", [set, frozenset])
def test_map_rejects_candidates_equal_to_an_integer_in_either_order(
    candidates, invalid_candidate, cell_type
):
    profile = RankProfile(ballots=[RankBallot(ranking=[{c}]) for c in candidates])

    def map_ranking(row, rng):
        return [cell_type([invalid_candidate])] if row[0] == {2} else row

    with pytest.raises(TypeError, match="non-boolean integer candidate"):
        profile.map(map_ranking)


def test_ranking_function_rejects_return_of_a_2d_array(rank_profile):
    with pytest.raises(TransformContractError, match="row_transform_fn must return a 1D array"):
        rank_profile.map(lambda row, rng: np.stack([row, row]))


def test_ranking_function_rejects_padding_before_a_ranked_position(rank_profile):
    with pytest.raises(ValueError, match="'~' values can only trail on a ranking"):
        rank_profile.map(lambda row, rng: [END_OF_RANKING_SET, frozenset({"A"}), frozenset({"B"})])


def test_ranking_function_rejects_an_empty_position_after_padding(rank_profile):
    with pytest.raises(ValueError, match="'~' values can only trail on a ranking"):
        rank_profile.map(lambda row, rng: [frozenset({"A"}), END_OF_RANKING_SET, frozenset()])


def test_ranking_function_rejects_tilde_inside_a_candidate_set(rank_profile):
    with pytest.raises(ValueError, match="cannot contain '~'"):
        rank_profile.map(
            lambda row, rng: [frozenset({"A", "~"}), END_OF_RANKING_SET, END_OF_RANKING_SET]
        )


def test_ranking_function_errors_show_the_ballot(index_labeled_profile):
    def unwrap_first_place_cand_B(row, rng):
        if row[0] == {"B"}:
            row[0] = "B"
        return row

    ballot = "(frozenset({'B'}), frozenset({'A'}))"
    with pytest.raises(TransformContractError, match=re.escape(f"for the ballot {ballot}")):
        index_labeled_profile.map(unwrap_first_place_cand_B)


def test_ranking_function_at_probability_one_may_shorten_the_rankings(rank_profile):
    transformed = rank_profile.map(lambda row, rng: row[:1])

    assert transformed.max_ranking_length == 1
    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"A"}], weight=2.0),
        RankBallot(ranking=[{"B"}], weight=1.0),
    }


def test_ranking_function_pads_a_shorter_ranking_to_fit_unselected_voters(rank_profile):
    transformed = rank_profile.map(lambda row, rng: row[:1], only_ballots_starting_with_b)

    assert transformed.max_ranking_length == 3
    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=2.0),
        RankBallot(ranking=[{"B"}], weight=1.0),
    }


def test_ranking_function_widens_for_a_longer_ranking(rank_profile):
    transformed = rank_profile.map(lambda row, rng: [*row, frozenset({"D"})], 0.5, rng=0)

    assert transformed.max_ranking_length == 4
    assert (frozenset({"A"}), frozenset({"B"}), frozenset({"C"}), frozenset({"D"})) in {
        ballot.ranking for ballot in transformed.ballots
    }


def test_ranking_function_widens_for_a_tie_longer_than_max_ranking_length():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}])],
        candidates=["A", "B", "C"],
        max_ranking_length=2,
    )

    transformed = profile.map(lambda row, rng: [frozenset({"A", "B", "C"}), END_OF_RANKING_SET])

    assert transformed.max_ranking_length == 3
    assert set(transformed.ballots) == {RankBallot(ranking=[{"A", "B", "C"}], weight=1.0)}


def test_ranking_function_adds_a_new_candidate_after_the_profile_candidates(rank_profile):
    def add_z(row, rng):
        row[2] = frozenset({"Z"})
        return row

    transformed = rank_profile.map(add_z)

    assert transformed.candidates == ("A", "B", "C", "Z")


def test_ranking_function_can_rank_a_non_cast_candidate():
    def add_cand_to_cast(row, rng):
        row[2] = frozenset({"new_cand"})
        return row

    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=2)],
        candidates=["A", "B", "new_cand"],
        max_ranking_length=3,
    )
    transformed = profile.map(add_cand_to_cast)

    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"A"}, {"B"}, {"new_cand"}], weight=2.0)
    }
    assert transformed.candidates == ("A", "B", "new_cand")


def test_by_ballot_type_calls_once_per_ballot_type(rank_profile):
    calls = []

    def record(row, rng):
        calls.append(row)
        return row

    rank_profile.map(record, apply_by_ballot_type=True)

    assert len(calls) == 2


def test_per_voter_calls_once_per_voter(rank_profile):
    calls = []

    def record(row, rng):
        calls.append(row)
        return row

    rank_profile.map(record)

    assert len(calls) == 3


def test_by_ballot_type_keeps_each_row_with_its_weight_and_voters(nonempty_voter_set_profile):
    df = nonempty_voter_set_profile.map(reverse, apply_by_ballot_type=True).to_df()

    assert df["Weight"].tolist() == [2.0, 1.0]
    assert df["Voter Set"].tolist() == [frozenset({"v1", "v2"}), frozenset({"v3"})]


def test_per_voter_gives_each_voter_its_own_row_with_voters_in_str_order():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=3, voter_set={"v2", "v10", "v1"})]
    )
    df = profile.map(lambda row, rng: row, group_ballots=False).to_df()

    assert df["Weight"].tolist() == [1.0, 1.0, 1.0]
    assert df["Voter Set"].tolist() == [frozenset({"v1"}), frozenset({"v10"}), frozenset({"v2"})]


def test_row_function_receives_a_writeable_copy(score_profile):
    def double(scores, rng):
        assert isinstance(scores, np.ndarray)
        scores *= 2
        return scores

    transformed = score_profile.map(double)

    assert set(transformed.ballots) == {ScoreBallot(scores={"A": 2.0, "B": 4.0}, weight=1.0)}
    assert set(score_profile.ballots) == {ScoreBallot(scores={"A": 1.0, "B": 2.0}, weight=1.0)}


def test_score_function_rejects_non_numeric_scores(score_profile):
    with pytest.raises(
        TransformContractError, match="row_transform_fn returned a non-numeric score"
    ):
        score_profile.map(lambda scores, rng: ("high", 1.0))


def test_score_function_rejects_a_negative_score(score_profile):
    with pytest.raises(TransformContractError, match="negative score"):
        score_profile.map(lambda scores, rng: (-1.0, 1.0))


def test_score_function_rejects_the_wrong_number_of_scores(score_profile):
    with pytest.raises(TransformContractError, match="1D array of length 2, one entry per score"):
        score_profile.map(lambda scores, rng: (1.0, 2.0, 3.0))


def test_score_function_casts_an_unscored_candidate(unscored_column_profile):
    def score_z(scores, rng):
        scores[2] = 5.0
        return scores

    transformed = unscored_column_profile.map(score_z)

    assert transformed.candidates == ("A", "B", "Z")
    assert "Z" in transformed.candidates_cast
    assert transformed.to_df()["Z"].tolist() == [5.0]


def test_score_function_may_leave_a_column_at_zero(unscored_column_profile):
    def set_z_to_zero(scores, rng):
        scores[2] = 0.0
        return scores

    zeroed = unscored_column_profile.map(set_z_to_zero)

    assert zeroed.to_df()["Z"].tolist() == [0.0]
    assert zeroed.candidates == ("A", "B", "Z")
    assert "Z" not in zeroed.candidates_cast


def test_score_function_rejects_a_nan_score(unscored_column_profile):
    def set_z_to_nan(scores, rng):
        scores[2] = np.nan
        return scores

    with pytest.raises(TransformContractError, match="returned a NaN score"):
        unscored_column_profile.map(set_z_to_nan)


def test_default_probability_maps_every_voter(rank_profile):
    transformed = rank_profile.map(reverse)

    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"C"}, {"B"}, {"A"}], weight=2.0),
        RankBallot(ranking=[{"A"}, {"B"}], weight=1.0),
    }


def test_zero_probability_leaves_every_ballot_unchanged(rank_profile):
    transformed = rank_profile.transform(SwapCandidates("A", "B"), 0.0, rng=0)

    pd.testing.assert_frame_equal(transformed.to_df(), rank_profile.to_df())


def test_zero_probability_leaves_a_score_profile_unchanged(score_profile):
    class DoublesScores:
        def transform_matrix(self, matrix, rng):
            return replace(matrix, scores=matrix.scores * 2)

    transformed = score_profile.transform(DoublesScores(), 0.0, rng=0)

    pd.testing.assert_frame_equal(transformed.to_df(), score_profile.to_df())


def test_probability_function_chooses_which_rows_to_map(rank_profile):
    transformed = rank_profile.map(reverse, only_ballots_starting_with_b)

    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=2.0),
        RankBallot(ranking=[{"A"}, {"B"}], weight=1.0),
    }


def test_probability_rejects_a_non_real_number(rank_profile):
    with pytest.raises(TypeError, match="real number"):
        rank_profile.map(reverse, "high")


@pytest.mark.parametrize(
    "returned, error", [("high", ValueError), ({}, TypeError), (None, ValueError)]
)
def test_probability_function_rejects_return_of_a_non_real_number(rank_profile, returned, error):
    with pytest.raises(error, match="real number"):
        rank_profile.map(reverse, lambda row: returned)


@pytest.mark.parametrize("probability", [False, np.False_])
def test_probability_rejects_false(rank_profile, probability):
    with pytest.raises(TypeError, match="real number"):
        rank_profile.map(reverse, probability)


@pytest.mark.parametrize("probability", ["0.5", Decimal("0.5")])
def test_probability_rejects_a_value_numpy_would_cast_to_a_float(rank_profile, probability):
    with pytest.raises(TypeError, match="real number"):
        rank_profile.map(reverse, probability)


def test_probability_function_returning_a_boolean_selects_the_matching_ballots():
    ranked = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=2),
            RankBallot(ranking=[{"B"}, {"A"}], weight=3),
        ]
    )
    scored = ScoreProfile(
        ballots=[
            ScoreBallot(scores={"A": 1, "B": 1}, weight=2),
            ScoreBallot(scores={"A": 4, "B": 1}, weight=3),
        ],
        candidates=["A", "B"],
    )

    reversed_a_first = ranked.map(reverse, lambda row: row[0] == frozenset({"A"}), rng=0)
    doubled_above_3 = scored.map(double, lambda row: row[0] > 3, rng=0)

    assert set(reversed_a_first.ballots) == {RankBallot(ranking=[{"B"}, {"A"}], weight=5.0)}
    assert set(doubled_above_3.ballots) == {
        ScoreBallot(scores={"A": 1.0, "B": 1.0}, weight=2.0),
        ScoreBallot(scores={"A": 8.0, "B": 2.0}, weight=3.0),
    }


def test_probability_outside_the_range_is_reported_before_non_integral_weights(
    non_integral_weight_profile,
):
    with pytest.raises(ValueError, match="must lie in"):
        non_integral_weight_profile.map(reverse, 1.5, apply_by_ballot_type=True)
    with pytest.raises(TypeError, match="real number"):
        non_integral_weight_profile.transform(SwapCandidates("A", "B"), "0.5")


def test_probability_rejects_a_value_above_one(rank_profile):
    with pytest.raises(ValueError, match="must lie in"):
        rank_profile.map(reverse, 1.5)


def test_probability_rejects_a_value_below_zero(rank_profile):
    with pytest.raises(ValueError, match="must lie in"):
        rank_profile.transform(SwapCandidates("A", "B"), -0.1)


def test_by_ballot_type_accepts_non_integral_weights_at_probability_zero_or_one(
    non_integral_weight_profile,
):
    mapped = non_integral_weight_profile.map(reverse, apply_by_ballot_type=True)
    unchanged = non_integral_weight_profile.map(reverse, 0.0, apply_by_ballot_type=True)

    assert set(mapped.ballots) == {RankBallot(ranking=[{"B"}, {"A"}], weight=1.5)}
    assert set(unchanged.ballots) == {RankBallot(ranking=[{"A"}, {"B"}], weight=1.5)}


def test_transform_accepts_non_integral_weights_at_probability_one(non_integral_weight_profile):
    transformed = non_integral_weight_profile.transform(SwapCandidates("A", "B"))

    assert set(transformed.ballots) == {RankBallot(ranking=[{"B"}, {"A"}], weight=1.5)}


def test_per_voter_rejects_non_integral_weights_at_probability_one(non_integral_weight_profile):
    with pytest.raises(ValueError, match="non-integral weights"):
        non_integral_weight_profile.map(reverse)


def test_per_voter_at_probability_zero_maps_no_voter_so_accepts_non_integral_weights(
    non_integral_weight_profile,
):
    unchanged = non_integral_weight_profile.map(reverse, 0.0)

    assert set(unchanged.ballots) == {RankBallot(ranking=[{"A"}, {"B"}], weight=1.5)}


def test_sampling_voters_rejects_non_integral_weights(non_integral_weight_profile):
    with pytest.raises(ValueError, match="non-integral weights"):
        non_integral_weight_profile.map(reverse, 0.5)
    with pytest.raises(ValueError, match="non-integral weights"):
        non_integral_weight_profile.transform(SwapCandidates("A", "B"), lambda row: 1.0)


def test_adjacent_swap_rejects_non_integral_weights_at_probability_one(non_integral_weight_profile):
    with pytest.raises(ValueError, match="non-integral weights"):
        non_integral_weight_profile.transform(SwapAdjacentRankPositions())


def test_sampling_rejects_voter_sets_not_matching_weights_even_when_none_are_selected():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=3, voter_set={"v1", "v2"})]
    )

    with pytest.raises(ValueError, match="voter set of size 2 but weight 3"):
        profile.map(reverse, lambda row: 0.0)


def test_per_voter_rejects_voter_sets_not_matching_weights_at_probability_one():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=3, voter_set={"v1", "v2"})]
    )

    with pytest.raises(ValueError, match="voter set of size 2 but weight 3"):
        profile.map(reverse)


def test_by_ballot_type_at_probability_one_keeps_voter_sets_not_matching_weights():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=3, voter_set={"v1", "v2"})]
    )

    df = profile.map(reverse, apply_by_ballot_type=True).to_df()

    assert df["Voter Set"].tolist() == [frozenset({"v1", "v2"})]
    assert df["Weight"].tolist() == [3.0]


def test_voter_set_mismatch_shows_the_ballot():
    df = pd.DataFrame(
        {
            "Ranking_1": [frozenset({"A"}), frozenset({"B"})],
            "Voter Set": [frozenset({"v1"}), frozenset({"v2", "v3"})],
            "Weight": [1.0, 1.0],
        },
        index=pd.Index([10, 20], name="Ballot Index"),
    )
    profile = RankProfile(df=df, candidates=["A", "B"], max_ranking_length=1)

    with pytest.raises(
        ValueError, match=re.escape("ballot (frozenset({'B'}),) has a voter set of size 2")
    ):
        profile.map(reverse, 0.5)


def test_sampling_splits_a_voter_set_into_disjoint_shares():
    voters = {"a", "b", "c", "d", "e", "f"}
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=6, voter_set=voters)])

    df = profile.map(reverse, 0.5, rng=0).to_df()

    assert len(df) == 2
    assert df["Ranking_1"].tolist() == [frozenset({"A"}), frozenset({"B"})]
    unperturbed_voters, perturbed_voters = df["Voter Set"]
    assert unperturbed_voters | perturbed_voters == voters
    assert not unperturbed_voters & perturbed_voters
    assert [len(voter_set) for voter_set in df["Voter Set"]] == df["Weight"].tolist()


def test_selecting_no_voters_keeps_the_row_and_its_voters():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=2, voter_set={"v1", "v2"})]
    )
    df = profile.map(reverse, 0.0).to_df()

    assert df["Weight"].tolist() == [2.0]
    assert df["Voter Set"].tolist() == [frozenset({"v1", "v2"})]


def test_selecting_every_voter_leaves_no_unperturbed_row():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=2, voter_set={"v1", "v2"})]
    )
    df = profile.map(reverse, 1.0, group_ballots=False).to_df()

    assert df["Weight"].tolist() == [1.0, 1.0]
    assert df["Voter Set"].tolist() == [frozenset({"v1"}), frozenset({"v2"})]


def test_partial_selection_splits_a_row_into_kept_and_perturbed_rows():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=4)])
    df = profile.transform(SwapCandidates("A", "B"), 0.5, rng=0).to_df()

    assert df["Weight"].tolist() == [2.0, 2.0]
    assert df["Ranking_1"].tolist() == [frozenset({"A"}), frozenset({"B"})]


def test_sampling_keeps_zero_weight_rows_unselected():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=2),
            RankBallot(ranking=[{"B"}, {"A"}], weight=0),
        ]
    )
    df = profile.map(
        reverse, lambda row: 1.0, apply_by_ballot_type=True, group_ballots=False
    ).to_df()

    assert df["Weight"].tolist() == [0.0, 2.0]
    assert df["Ranking_1"].tolist() == [frozenset({"B"}), frozenset({"B"})]


def test_probability_one_maps_every_row_including_zero_weight_rows():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=1),
            RankBallot(ranking=[{"B"}, {"A"}], weight=0),
        ]
    )
    df = profile.map(reverse, group_ballots=False).to_df()

    assert df["Weight"].tolist() == [1.0, 0.0]
    assert df["Ranking_1"].tolist() == [frozenset({"B"}), frozenset({"A"})]


def test_transformed_profile_can_be_transformed_again(nonempty_voter_set_profile):
    once = nonempty_voter_set_profile.transform(SwapAdjacentRankPositions(), 0.5, rng=0)
    twice = once.map(reverse, 0.5, rng=1)

    assert twice.total_ballot_wt == 3
    assert set().union(*twice.to_df()["Voter Set"]) == {"v1", "v2", "v3"}


def test_output_is_grouped_by_ranking_by_default():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=1),
            RankBallot(ranking=[{"B"}, {"A"}], weight=1),
        ]
    )

    def a_over_b(row, rng):
        return [frozenset({"A"}), frozenset({"B"})]

    grouped = profile.map(a_over_b).to_df()
    ungrouped = profile.map(a_over_b, group_ballots=False).to_df()

    assert grouped["Weight"].tolist() == [2.0]
    assert ungrouped["Weight"].tolist() == [1.0, 1.0]


def test_fraction_weights_stay_fractions():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=Fraction(4))])

    for transformed in (profile.map(reverse), profile.map(reverse, 0.5, rng=0)):
        assert transformed._matrix.voter_weight_data.has_fraction_weights
        assert sum(transformed.to_df()["Weight"]) == Fraction(4)


def test_same_seed_gives_the_same_result(rank_profile):
    first = rank_profile.map(reverse, 0.5, rng=7)
    second = rank_profile.map(reverse, 0.5, rng=7)

    pd.testing.assert_frame_equal(first.to_df(), second.to_df())


def test_empty_profiles_are_returned_as_is():
    empty_rank, empty_score = RankProfile(), ScoreProfile()

    assert empty_rank.map(reverse) is empty_rank
    assert empty_rank.transform(SwapCandidates("A", "B")) is empty_rank
    assert empty_score.map(lambda row, rng: row) is empty_score


def test_zero_probability_still_checks_the_function_and_the_transform(rank_profile):
    with pytest.raises(TransformContractError):
        rank_profile.map("not a function", 0.0)
    with pytest.raises(TransformContractError):
        rank_profile.transform("not a transform", 0)


def test_row_transform_fn_receives_the_generator_passed_as_rng(rank_profile):
    generator = np.random.default_rng(0)
    received = []

    def record_rng(row, rng):
        received.append(rng)
        return row

    rank_profile.map(record_rng, rng=generator)

    assert received == [generator] * 3


def test_profile_transform_receives_the_generator_passed_as_rng(rank_profile):
    generator = np.random.default_rng(0)
    received = []

    class RecordsRng:
        def transform_matrix(self, matrix, rng):
            received.append(rng)
            return matrix

    rank_profile.transform(RecordsRng(), rng=generator)

    assert received == [generator]


def test_one_seed_reproduces_a_random_row_transform_fn():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 1, "B": 1}, weight=20)], candidates=["A", "B"]
    )

    def add_noise(scores, rng):
        return scores + rng.integers(0, 3, size=len(scores))

    first = profile.map(add_noise, 0.5, rng=3)
    again = profile.map(add_noise, 0.5, rng=3)

    pd.testing.assert_frame_equal(first.to_df(), again.to_df())


def test_per_voter_gives_each_voter_its_own_draw():
    profile = ScoreProfile(
        ballots=[ScoreBallot(scores={"A": 1, "B": 1}, weight=20)], candidates=["A", "B"]
    )

    def add_noise(scores, rng):
        return scores + rng.integers(0, 3, size=len(scores))

    transformed = profile.map(add_noise, rng=0)

    assert len(transformed.ballots) > 1


def test_row_transform_fn_rejects_return_of_a_non_sequence(rank_profile):
    with pytest.raises(TransformContractError, match="must return a 1D array or a sequence"):
        rank_profile.map(lambda row, rng: set(row))


def identity(row, rng):
    return row


def test_by_ballot_type_groups_equal_rankings_before_calling_the_function():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=1, voter_set={"v1"}),
            RankBallot(ranking=[{"A"}, {"B"}], weight=2, voter_set={"v2", "v3"}),
        ]
    )
    calls = []

    def record(row, rng):
        calls.append(row)
        return reverse(row, rng)

    df = profile.map(record, apply_by_ballot_type=True, group_ballots=False).to_df()

    assert len(calls) == 1
    assert df["Weight"].tolist() == [3.0]
    assert df["Voter Set"].tolist() == [frozenset({"v1", "v2", "v3"})]


def test_by_ballot_type_below_one_calls_once_per_selected_ballot_type():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=10),
            RankBallot(ranking=[{"A"}, {"B"}], weight=10),
        ]
    )
    calls = []

    def record(row, rng):
        calls.append(row)
        return row

    profile.map(record, 0.5, apply_by_ballot_type=True, rng=0)

    assert len(calls) == 1


def test_per_voter_is_the_default_and_calls_once_per_selected_voter(rank_profile):
    calls = []

    def record(row, rng):
        calls.append(row)
        return row

    rank_profile.map(record, lambda row: 1.0)

    assert len(calls) == 3


@pytest.fixture
def rank_profile_with_zero_weight() -> RankProfile:
    return RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=2),
            RankBallot(ranking=[{"B"}, {"A"}], weight=0),
        ],
        candidates=["A", "B", "C"],
        max_ranking_length=3,
    )


@pytest.fixture
def score_profile_with_zero_weight() -> ScoreProfile:
    return ScoreProfile(
        ballots=[
            ScoreBallot(scores={"A": 1}, weight=2),
            ScoreBallot(scores={"B": 2}, weight=0),
        ],
        candidates=["A", "B"],
    )


def double(scores, rng):
    return scores * 2


@pytest.mark.parametrize("apply_by_ballot_type", [False, True])
def test_probability_one_transforms_and_keeps_a_zero_weight_rank_row(
    rank_profile_with_zero_weight, apply_by_ballot_type
):
    transformed = rank_profile_with_zero_weight.map(
        reverse, apply_by_ballot_type=apply_by_ballot_type
    )

    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"C"}, {"B"}, {"A"}], weight=2.0),
        RankBallot(ranking=[{"A"}, {"B"}], weight=0.0),
    }


@pytest.mark.parametrize("apply_by_ballot_type", [False, True])
def test_probability_one_transforms_and_keeps_a_zero_weight_score_row(
    score_profile_with_zero_weight, apply_by_ballot_type
):
    transformed = score_profile_with_zero_weight.map(
        double, apply_by_ballot_type=apply_by_ballot_type
    )

    assert set(transformed.ballots) == {
        ScoreBallot(scores={"A": 2.0, "B": 0.0}, weight=2.0),
        ScoreBallot(scores={"A": 0.0, "B": 4.0}, weight=0.0),
    }


def test_transform_at_probability_one_transforms_and_keeps_a_zero_weight_row(
    rank_profile_with_zero_weight,
):
    transformed = rank_profile_with_zero_weight.transform(SwapCandidates("A", "B"))

    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"B"}, {"A"}, {"C"}], weight=2.0),
        RankBallot(ranking=[{"A"}, {"B"}], weight=0.0),
    }


@pytest.mark.parametrize("apply_by_ballot_type", [False, True])
def test_sampling_keeps_a_zero_weight_row_unchanged(
    rank_profile_with_zero_weight, score_profile_with_zero_weight, apply_by_ballot_type
):
    ranked = rank_profile_with_zero_weight.map(
        reverse, 0.5, apply_by_ballot_type=apply_by_ballot_type, rng=0
    )
    scored = score_profile_with_zero_weight.map(
        double, 0.5, apply_by_ballot_type=apply_by_ballot_type, rng=0
    )

    assert RankBallot(ranking=[{"B"}, {"A"}], weight=0) in ranked.ballots
    assert (frozenset({"A"}), frozenset({"B"})) not in {ballot.ranking for ballot in ranked.ballots}
    assert ScoreBallot(scores={"A": 0, "B": 2}, weight=0) in scored.ballots
    assert {"A": 0.0, "B": 4.0} not in [ballot.scores for ballot in scored.ballots]


def test_per_voter_identity_map_keeps_a_zero_weight_row():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}], weight=2), RankBallot(ranking=[{"B"}], weight=0)]
    )

    df = profile.map(identity, group_ballots=False).to_df()

    assert df["Ranking_1"].tolist() == [frozenset({"A"}), frozenset({"A"}), frozenset({"B"})]
    assert df["Weight"].tolist() == [1.0, 1.0, 0.0]


@pytest.mark.parametrize("probability", [1.0, 0.5])
def test_a_profile_of_only_zero_weights_keeps_every_row(probability):
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=0),
            RankBallot(ranking=[{"B"}], weight=0),
        ]
    )

    transformed = profile.map(identity, probability, rng=0)

    assert set(transformed.ballots) == {
        RankBallot(ranking=[{"A"}, {"B"}], weight=0.0),
        RankBallot(ranking=[{"B"}], weight=0.0),
    }


def drop_last(row, rng):
    return row[:2]


@pytest.fixture
def fifty_a_b_c() -> RankProfile:
    return RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=50)])


@pytest.mark.parametrize("probability", [1.0, 0.99999])
def test_shortening_every_selected_ballot_shortens_the_profile(fifty_a_b_c, probability):
    transformed = fifty_a_b_c.map(drop_last, probability, rng=0)

    # rng=0 selects every voter at 0.99999, so no unselected row keeps length 3
    assert set(transformed.ballots) == {RankBallot(ranking=[{"A"}, {"B"}], weight=50.0)}
    assert transformed.max_ranking_length == 2


def test_unselected_voters_keep_their_ranking_length(fifty_a_b_c):
    transformed = fifty_a_b_c.map(drop_last, 0.5, rng=0)

    assert (frozenset({"A"}), frozenset({"B"}), frozenset({"C"})) in {
        ballot.ranking for ballot in transformed.ballots
    }
    assert transformed.max_ranking_length == 3


def test_returned_trailing_padding_widens_the_profile(fifty_a_b_c):
    transformed = fifty_a_b_c.map(lambda row, rng: [*row, END_OF_RANKING_SET, END_OF_RANKING_SET])

    assert transformed.max_ranking_length == 5


@pytest.mark.parametrize("probability", [1.0, 0.5])
def test_declared_ranking_length_longer_than_the_ballots_is_kept_by_an_identity_map(probability):
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=4)],
        candidates=list("ABCDEF"),
        max_ranking_length=6,
    )

    assert profile.map(identity, probability, rng=0).max_ranking_length == 6


def test_mapping_every_ballot_to_an_empty_ranking_gives_length_zero(fifty_a_b_c):
    transformed = fifty_a_b_c.map(lambda row, rng: [])

    assert transformed.max_ranking_length == 0
    assert transformed.total_ballot_wt == 50


@pytest.mark.parametrize("probability, expected_length", [(1.0, 2), (0.99999, 3)])
def test_an_unselected_zero_weight_row_keeps_its_ranking_length(probability, expected_length):
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}, {"C"}], weight=50),
            RankBallot(ranking=[{"C"}, {"B"}, {"A"}], weight=0),
        ]
    )

    transformed = profile.map(drop_last, probability, rng=0)

    # rng=0 selects every voter at 0.99999, so only the zero-weight row is unselected
    assert RankBallot(ranking=[{"A"}, {"B"}], weight=50) in transformed.ballots
    assert transformed.max_ranking_length == expected_length


def test_combining_parts_only_pads_and_never_cuts_a_ranking():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}, {"C"}])], candidates=["A", "B", "C"]
    )

    with pytest.raises(ValueError, match="only padded, never cut"):
        _concatenate_rank_matrices([profile._matrix], profile.candidates, 2)


@pytest.mark.parametrize("probability", [1.0, 0.5])
def test_fraction_weights_stay_fractions_per_voter(probability):
    ranked = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=Fraction(3)),
            RankBallot(ranking=[{"B"}, {"A"}], weight=Fraction(2)),
        ]
    )
    scored = ScoreProfile(
        ballots=[
            ScoreBallot(scores={"A": 1}, weight=Fraction(3)),
            ScoreBallot(scores={"B": 1}, weight=Fraction(2)),
        ],
        candidates=["A", "B"],
    )

    for transformed in (
        ranked.map(identity, probability, rng=0),
        scored.map(identity, probability, rng=0),
    ):
        weights = transformed.to_df()["Weight"].tolist()
        assert all(isinstance(weight, Fraction) for weight in weights)
        assert sum(weights) == Fraction(5)


def test_sampled_voter_sets_are_random():
    voters = [f"v{i}" for i in range(12)]
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=12, voter_set=set(voters))]
    )

    def relabeled_voters(seed):
        df = profile.transform(SwapCandidates("A", "B"), 0.5, rng=seed).to_df()
        is_b_first = df["Ranking_1"] == frozenset({"B"})
        return frozenset().union(*df.loc[is_b_first, "Voter Set"])

    selected_sets = [relabeled_voters(seed) for seed in range(200)]

    assert len(set(selected_sets)) > 1
    for voter in voters:
        frequency = sum(voter in selected for selected in selected_sets) / 200
        assert frequency == pytest.approx(0.5, abs=0.15)
    assert relabeled_voters(3) == selected_sets[3]


class IdentityTransform:
    def transform_matrix(self, matrix, rng):
        return matrix


@pytest.mark.parametrize(
    "profile, one_row_profile",
    [
        (
            RankProfile(
                ballots=[
                    RankBallot(ranking=[{"A"}, {"B"}], weight=2),
                    RankBallot(ranking=[{"B"}, {"A"}], weight=1),
                ]
            ),
            RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=2)]),
        ),
        (
            ScoreProfile(
                ballots=[
                    ScoreBallot(scores={"A": 1}, weight=2),
                    ScoreBallot(scores={"B": 2}, weight=1),
                ],
                candidates=["A", "B"],
            ),
            ScoreProfile(ballots=[ScoreBallot(scores={"A": 1}, weight=2)], candidates=["A", "B"]),
        ),
    ],
    ids=["rank", "score"],
)
@pytest.mark.parametrize("method", ["map", "transform"])
def test_per_voter_probability_validation(profile, one_row_profile, method):
    valid = identity if method == "map" else IdentityTransform()

    def run(probability, on=profile):
        return getattr(on, method)(valid, probability, rng=0)

    for probability in (0.5, 1, np.float32(0.5), Fraction(1, 2)):
        assert isinstance(run(probability), type(profile))

    for probability in (True, False, np.True_, np.False_, "0.5", Decimal("0.5"), None, [0.5], {}):
        with pytest.raises(TypeError, match="real number"):
            run(probability)

    for probability in (float("nan"), 1.5, -0.1):
        with pytest.raises(ValueError, match="must lie in"):
            run(probability)

    for returned in (0.5, True, np.True_, "0.5", Decimal("0.5")):
        assert isinstance(run(lambda row, returned=returned: returned), type(profile))

    invalid_returns: list[tuple[RankProfile | ScoreProfile, object]] = [
        (on, returned) for on in (one_row_profile, profile) for returned in ([0.5], [])
    ]
    invalid_returns += [(profile, returned) for returned in (float("nan"), 1.5, -0.1, "high", None)]
    for on, returned in invalid_returns:
        with pytest.raises(ValueError, match="real number") as error:
            run(lambda row, returned=returned: returned, on)
        assert "bin_mask" not in str(error.value)

    invalid_fn = "not callable" if method == "map" else object()
    with pytest.raises(TransformContractError):
        getattr(profile, method)(invalid_fn, 0)

    assert getattr(profile, method)(valid, 0) is profile


class DropCand:
    def transform_matrix(self, matrix, rng):
        return replace(matrix, candidates=("A", "B"))


def test_transform_selecting_every_voter_without_zero_weight_rows_uses_the_returned_candidates():
    profile = RankProfile(
        ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=50)], candidates=["A", "B", "C"]
    )

    transformed = profile.transform(DropCand(), 0.99999, rng=0)

    assert transformed.candidates == ("A", "B")


def test_transform_with_an_unselected_zero_weight_row_keeps_the_profile_candidates():
    profile = RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=50),
            RankBallot(ranking=[{"B"}, {"A"}], weight=0),
        ],
        candidates=["A", "B", "C"],
    )

    transformed = profile.transform(DropCand(), 0.99999, rng=0)

    assert transformed.candidates == ("A", "B", "C")


@pytest.fixture
def fraction_profile() -> RankProfile:
    return RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}], weight=Fraction(10))])


def test_transform_selecting_every_row_keeps_the_returned_float_weights(fraction_profile):
    transformed = fraction_profile.transform(ReplacesWeightsAndVoterSets([10.5]))

    weights = transformed.to_df()["Weight"].tolist()
    assert weights == [10.5]
    assert not any(isinstance(weight, Fraction) for weight in weights)


def test_transform_stacking_float_weights_under_fraction_weights_raises(fraction_profile):
    with pytest.raises(ProfileError):
        fraction_profile.transform(ReplacesWeightsAndVoterSets([2.5]), 0.5, rng=0)


def test_partial_transform_promotes_integral_float_weights_to_fractions():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}]), RankBallot(ranking=[{"B"}])])

    class ThirdWeight:
        def transform_matrix(self, matrix, rng):
            return matrix.with_weights(np.full(len(matrix), Fraction(1, 3), dtype=object))

    mapped = profile.transform(ThirdWeight(), lambda row: row[0] == {"A"})
    weights = mapped.to_df().set_index("Ranking_1")["Weight"].to_dict()

    assert all(isinstance(weight, Fraction) for weight in weights.values())
    assert weights == {frozenset({"A"}): Fraction(1, 3), frozenset({"B"}): Fraction(1)}
    assert mapped.total_ballot_wt == Fraction(4, 3)


def test_map_rejects_a_new_candidate_with_surrounding_whitespace():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match="' Z ' has surrounding whitespace.*row_transform_fn"):
        profile.map(lambda row, rng: [frozenset({" Z "})])


def test_map_rejects_a_name_with_whitespace_around_an_existing_candidate():
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match="' A ' has surrounding whitespace.*row_transform_fn"):
        profile.map(lambda row, rng: [frozenset({" A "})])


@pytest.mark.parametrize("new_cand", ["a:b", -1])
def test_map_rejects_an_invalid_new_candidate(new_cand):
    profile = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])

    with pytest.raises(ValueError, match="candidates added by row_transform_fn"):
        profile.map(lambda row, rng: [frozenset({new_cand})])


class AddsRankCandidate:
    def __init__(self, new_cand):
        self.new_cand = new_cand

    def transform_matrix(self, matrix: RankMatrix, rng: np.random.Generator) -> RankMatrix:
        return replace(matrix, candidates=(*matrix.candidates, self.new_cand))


class AddsScoreCandidate:
    def __init__(self, new_cand):
        self.new_cand = new_cand

    def transform_matrix(self, matrix: ScoreMatrix, rng: np.random.Generator) -> ScoreMatrix:
        # every score candidate needs a score column
        return ScoreMatrix(
            voter_weight_data=matrix.voter_weight_data,
            scores=np.column_stack([matrix.scores, np.zeros(len(matrix))]),
            score_columns=(*matrix.score_columns, self.new_cand),
            candidates=(*matrix.candidates, self.new_cand),
        )


@pytest.mark.parametrize("new_cand", ["~", "a:b", -1])
def test_transform_rejects_an_invalid_new_candidate(new_cand):
    ranked = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])
    scored = ScoreProfile(ballots=[ScoreBallot(scores={"A": 1})], candidates=["A"])

    with pytest.raises(ValueError, match="candidates added by profile_transform"):
        ranked.transform(AddsRankCandidate(new_cand))
    with pytest.raises(ValueError, match="candidates added by profile_transform"):
        scored.transform(AddsScoreCandidate(new_cand))


def test_map_rejects_reserved_ranking_column_names(rank_profile):
    with pytest.raises(ProfileError, match="name reserved for ranking columns"):
        rank_profile.map(lambda row, rng: [{"Ranking_0"}])


def test_transform_rejects_reserved_ranking_column_names(rank_profile, score_profile):
    with pytest.raises(ProfileError, match="name reserved for ranking columns"):
        rank_profile.transform(AddsRankCandidate("Ranking_100"))
    with pytest.raises(ProfileError, match="name reserved for ranking columns"):
        score_profile.transform(AddsScoreCandidate("Ranking_100"))


def test_map_does_not_warn_again_about_existing_str_and_int_candidates():
    with pytest.warns(UserWarning, match="both str and int"):
        profile = RankProfile(ballots=[RankBallot(ranking=[{"1"}, {1}])])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        profile.map(identity)


def test_transform_warns_again_about_str_and_int_candidates_in_the_transformed_matrix():
    with pytest.warns(UserWarning, match="both str and int"):
        profile = RankProfile(ballots=[RankBallot(ranking=[{"1"}, {1}])])

    with pytest.warns(UserWarning, match="both str and int"):
        profile.transform(IdentityTransform())


def ranks_z_first(row, rng):
    return [frozenset({"Z"}), *row[1:]]


def test_map_adds_a_candidate_ranked_by_every_voter_once(rank_profile):
    mapped = rank_profile.map(ranks_z_first)

    assert mapped.candidates == ("A", "B", "C", "Z")


def test_map_adds_a_candidate_ranked_by_some_voters_once(rank_profile):
    mapped = rank_profile.map(ranks_z_first, lambda row: row[0] == {"A"})

    assert mapped.candidates == ("A", "B", "C", "Z")


class ReplacesCandidates:
    def __init__(self, candidates):
        self.candidates = candidates

    def transform_matrix(self, matrix, rng):
        return replace(matrix, candidates=self.candidates)


@pytest.mark.parametrize("probability", [1.0, lambda row: row[0] == {"A"}])
@pytest.mark.parametrize("candidates", [("A", "B", "C", "Z", "Z"), ("A", "B", "C", np.str_("A"))])
def test_transform_rejects_duplicate_candidates(rank_profile, probability, candidates):
    with pytest.raises(ValueError, match="unique"):
        rank_profile.transform(ReplacesCandidates(candidates), probability)


def test_transform_rejects_duplicate_candidates_in_a_score_profile(score_profile):
    with pytest.raises(ValueError, match="unique"):
        score_profile.transform(ReplacesCandidates(("A", "B", "A")))


@pytest.mark.parametrize(
    "impostor, error",
    [(True, "Boolean"), (1.0, "Non-string/integer"), (np.int64(1), "Non-string/integer")],
)
def test_transform_rejects_a_candidate_equal_in_value_to_an_existing_one(impostor, error):
    profile = RankProfile(ballots=[RankBallot(ranking=[{1}, {2}])], candidates=[1, 2])

    with pytest.raises(TypeError, match=error):
        profile.transform(ReplacesCandidates((impostor, 2)))


class RenamesCandidateSet:
    def __init__(self, old, new):
        self.old = frozenset(old)
        self.new = frozenset(new)

    def transform_matrix(self, matrix, rng):
        cand_sets = tuple(self.new if s == self.old else s for s in matrix.cand_sets)
        candidates = tuple(c for c in matrix.candidates if c not in self.old) + tuple(self.new)
        return replace(matrix, cand_sets=cand_sets, candidates=candidates)


@pytest.fixture
def zero_weight_c_profile() -> RankProfile:
    return RankProfile(
        ballots=[
            RankBallot(ranking=[{"A"}, {"B"}], weight=1),
            RankBallot(ranking=[{"C"}], weight=0),
        ],
        candidates=["A", "B", "C"],
    )


@pytest.mark.parametrize(
    "new_name, error", [("a:b", "':' found"), (-1, "Negative"), (" Q ", "surrounding whitespace")]
)
def test_transform_rejects_an_invalid_name_ranked_only_on_a_zero_weight_ballot(
    zero_weight_c_profile, new_name, error
):
    with pytest.raises(ValueError, match=error):
        zero_weight_c_profile.transform(RenamesCandidateSet({"C"}, {new_name}))


class RenamesScoreColumn:
    def __init__(self, old, new):
        self.old = old
        self.new = new

    def transform_matrix(self, matrix, rng):
        # renames the candidate too, since every score column must be a declared candidate
        score_columns = tuple(self.new if c == self.old else c for c in matrix.score_columns)
        candidates = tuple(self.new if c == self.old else c for c in matrix.candidates)
        return replace(matrix, score_columns=score_columns, candidates=candidates)


@pytest.mark.parametrize(
    "new_name, error", [("a:b", "':' found"), (-1, "Negative"), (" Q ", "surrounding whitespace")]
)
def test_transform_rejects_an_invalid_name_on_an_unscored_score_column(
    unscored_column_profile, new_name, error
):
    with pytest.raises(ValueError, match=error):
        unscored_column_profile.transform(RenamesScoreColumn("Z", new_name))


def test_transform_rejects_a_new_candidate_with_surrounding_whitespace():
    ranked = RankProfile(ballots=[RankBallot(ranking=[{"A"}, {"B"}])])
    scored = ScoreProfile(ballots=[ScoreBallot(scores={"A": 1})], candidates=["A"])

    match = "' Q ' has surrounding whitespace.*profile_transform"
    with pytest.raises(ValueError, match=match):
        ranked.transform(AddsRankCandidate(" Q "))
    with pytest.raises(ValueError, match=match):
        scored.transform(AddsScoreCandidate(" Q "))


def edits_its_row_in_place(row, rng):
    row[0], row[1] = row[1], row[0]
    return row


@pytest.mark.parametrize("probability", [1.0, 0.5])
def test_map_editing_its_row_in_place_leaves_the_original_profile_unchanged(
    rank_profile, score_profile, probability
):
    for profile in (rank_profile, score_profile):
        before = profile.to_df()

        profile.map(edits_its_row_in_place, probability, rng=0)

        pd.testing.assert_frame_equal(profile.to_df(), before)


@pytest.fixture
def zero_weight_only_score_profile() -> ScoreProfile:
    return ScoreProfile(
        ballots=[
            ScoreBallot(scores={"B": 1, "A": 0}, weight=4),
            ScoreBallot(scores={"Z": 2}, weight=0),
        ],
        candidates=["A", "B", "C", "Z"],
    )


@pytest.mark.parametrize("method", ["map", "transform"])
def test_score_profile_below_probability_one_keeps_a_candidate_only_on_a_zero_weight_ballot(
    zero_weight_only_score_profile, method
):
    valid = identity if method == "map" else IdentityTransform()

    transformed = getattr(zero_weight_only_score_profile, method)(
        valid, 0.5, group_ballots=False, rng=0
    )

    matrix = transformed._matrix
    zero_weight_rows = matrix.scores[matrix.voter_weight_data.weights == 0]
    assert "Z" in matrix.score_columns
    assert transformed.candidates == ("A", "B", "C", "Z")
    assert "Z" not in transformed.candidates_cast
    assert zero_weight_rows[:, matrix.score_columns.index("Z")].tolist() == [2.0]


def test_probability_errors_are_identical_across_map_and_transform(rank_profile, score_profile):
    calls = [
        lambda probability: rank_profile.map(identity, probability),
        lambda probability: rank_profile.transform(IdentityTransform(), probability),
        lambda probability: score_profile.map(identity, probability),
        lambda probability: score_profile.transform(IdentityTransform(), probability),
    ]

    for probability in ("0.5", 1.5, lambda row: 2.0):
        messages = set()
        for call in calls:
            with pytest.raises((TypeError, ValueError)) as error:
                call(probability)
            messages.add(str(error.value))
        assert len(messages) == 1
