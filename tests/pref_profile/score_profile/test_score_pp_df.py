import numpy as np
import pandas as pd

from votekit.ballot import ScoreBallot
from votekit.pref_profile import ScoreProfile

ballots_scores = [
    ScoreBallot(
        weight=2,
        scores={
            "A": 1,
            "B": 2,
        },
    ),
    ScoreBallot(scores={"D": 2, "E": 1}, voter_set={"Chris"}),
    ScoreBallot(),
    ScoreBallot(weight=0),
]

mixed_ballots_scores = [
    ScoreBallot(
        weight=2,
        scores={
            "A": 1,
            1: 2,
        },
    ),
    ScoreBallot(scores={"A": 2, "B": 1}, voter_set={"Chris"}),
    ScoreBallot(scores={1: 2, 2: 1}),
    ScoreBallot(),
    ScoreBallot(weight=0),
]


def test_pp_df_scores():
    pp = ScoreProfile(ballots=ballots_scores)
    data = {
        "A": [
            1,
            0.0,
            0.0,
            0.0,
        ],
        "B": [
            2,
            0.0,
            0.0,
            0.0,
        ],
        "D": [0.0, 2, 0.0, 0.0],
        "E": [0.0, 1, 0.0, 0.0],
        "Voter Set": [set(), {"Chris"}, set(), set()],
        "Weight": [2.0, 1.0, 1.0, 0.0],
    }
    true_df = pd.DataFrame(data)
    true_df.index.name = "Ballot Index"
    assert pp.to_df().equals(true_df)


def test_pp_df_scores_args():
    pp = ScoreProfile(
        ballots=ballots_scores,
        candidates=["A", "B", "C", "D", "E"],
    )
    data = {
        "A": [
            1,
            0.0,
            0.0,
            0.0,
        ],
        "B": [
            2,
            0.0,
            0.0,
            0.0,
        ],
        "C": [
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        "D": [0.0, 2, 0.0, 0.0],
        "E": [0.0, 1, 0.0, 0.0],
        "Voter Set": [set(), {"Chris"}, set(), set()],
        "Weight": [2.0, 1.0, 1.0, 0.0],
    }
    true_df = pd.DataFrame(data)
    true_df.index.name = "Ballot Index"
    assert pp.to_df().equals(true_df)


def test_df_with_mixed_cand_types_as_score_cols():
    score_profile = ScoreProfile(ballots=mixed_ballots_scores, candidates=["A", "B", "C", 1, 2, 3])

    data = {
        "A": [
            1,
            2,
            0.0,
            0.0,
            0.0,
        ],
        "B": [
            0.0,
            1,
            0.0,
            0.0,
            0.0,
        ],
        "C": [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        1: [2, 0.0, 2, 0.0, 0.0],
        2: [0.0, 0.0, 1, 0.0, 0.0],
        3: [0.0, 0.0, 0.0, 0.0, 0.0],
        "Voter Set": [set(), {"Chris"}, set(), set(), set()],
        "Weight": [2.0, 1.0, 1.0, 1.0, 0.0],
    }
    true_df = pd.DataFrame(data)
    true_df.index.name = "Ballot Index"
    assert score_profile.to_df().equals(true_df)


def test_internal_matrix_with_cand_ids_as_score_cols():
    score_profile = ScoreProfile(
        ballots=ballots_scores,
        candidates=["A", "B", "C", "D", "E"],
    )
    matrix = score_profile._matrix
    candidate_ids = set([i for i in range(len(score_profile.candidates))])
    candidate_id_map = dict(zip(score_profile.candidates, candidate_ids))

    id_A = candidate_id_map["A"]
    id_B = candidate_id_map["B"]
    id_C = candidate_id_map["C"]
    id_D = candidate_id_map["D"]
    id_E = candidate_id_map["E"]

    true_scores = np.array(
        [
            [1.0, 2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert matrix.score_columns == ("A", "B", "C", "D", "E")
    assert [matrix.score_columns[i] for i in (id_A, id_B, id_C, id_D, id_E)] == [
        "A",
        "B",
        "C",
        "D",
        "E",
    ]
    assert matrix.scores.dtype == np.float64
    assert np.array_equal(matrix.scores, true_scores)

    assert np.array_equal(matrix.voter_weight_data.weights, np.array([2.0, 1.0, 1.0, 0.0]))
    assert not matrix.voter_weight_data.has_fraction_weights

    assert matrix.voter_weight_data.voter_sets is not None
    assert list(matrix.voter_weight_data.voter_sets) == [set(), {"Chris"}, set(), set()]

    assert {cand: cid for cid, cand in enumerate(matrix.score_columns)} == candidate_id_map


def test_nan_df_scores_are_read_as_zero():
    df = pd.DataFrame(
        {
            "A": [1.0, np.nan],
            "B": [np.nan, np.nan],
            "Voter Set": [set(), set()],
            "Weight": [1.0, 1.0],
        }
    )
    df.index.name = "Ballot Index"
    profile = ScoreProfile(df=df, candidates=["A", "B"])

    np.testing.assert_array_equal(profile._matrix.scores, [[1.0, 0.0], [0.0, 0.0]])
    assert profile.get_ballot(0).scores == {"A": 1.0, "B": 0.0}
    assert profile.get_ballot(1).scores == {"A": 0.0, "B": 0.0}
