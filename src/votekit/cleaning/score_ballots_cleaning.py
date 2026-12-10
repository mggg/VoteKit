from votekit.ballot import ScoreBallot


def remove_cand_score_ballot(
    removed: str | list,
    ballot: ScoreBallot,
) -> ScoreBallot:
    """
    Removes specified candidate(s) from ballot.

    Args:
        removed (str | list): Candidate or list of candidates to be removed.
        ballot (ScoreBallot): Ballot to remove candidates from.

    Returns:
        ScoreBallot: Ballot with candidate(s) removed.
    """
    if isinstance(removed, str):
        removed = [removed]

    scores = (
        {c: s for c, s in ballot.scores.items() if c not in removed}
        if ballot.scores is not None
        else None
    )
    # Zero scores are retained if previously kept in the original ballot.
    new_ballot = ScoreBallot(
        scores=scores if scores != dict() else None,
        weight=float(ballot.weight),
        voter_set=ballot.voter_set,
        include_zero_score=True,
    )

    return new_ballot
