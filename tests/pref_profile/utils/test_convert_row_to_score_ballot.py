import pandas as pd

from votekit.ballot import ScoreBallot
from votekit.pref_profile.utils import convert_row_to_score_ballot


def test_convert_row_to_score_ballot():
    b = convert_row_to_score_ballot(
        pd.Series(
            {
                "Weight": 2,
                "Voter Set": {"Chris"},
                "A": 1,
                "B": 2.1,
                "zero": 0.0,
                "CD": 0.0,
            }
        ),
        candidates=("A", "B", "CD", "zero"),
    )

    assert isinstance(b, ScoreBallot)
    assert b.weight == 2
    assert b.scores == {"A": 1, "B": 2.1, "CD": 0.0, "zero": 0.0}
    assert b.voter_set == {"Chris"}

    b = convert_row_to_score_ballot(
        pd.Series(
            {
                "Weight": 2,
                "Voter Set": {"Chris"},
                "A": 0.0,
                "B": 0.0,
                "CD": 0.0,
            }
        ),
        candidates=("A", "B", "CD"),
    )

    assert isinstance(b, ScoreBallot)
    assert b.weight == 2
    assert b.scores == {"A": 0.0, "B": 0.0, "CD": 0.0}
    assert b.voter_set == {"Chris"}
