from __future__ import annotations

import inspect
import math
import random
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import permutations
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from votekit.ballot import RankBallot
    from votekit.pref_profile import RankProfile, ScoreProfile

from votekit._df_schema import RANKING_COLUMN_PREFIX, VOTER_SET_COLUMN, WEIGHT_COLUMN
from votekit.constants import (
    EMPTY_CANDIDATE_SET,
    EMPTY_SET_ID,
    EMPTY_VOTER_SET,
    END_OF_RANKING_ID,
    END_OF_RANKING_SET,
    FLOAT_DECIMAL_PLACES,
)
from votekit.exceptions import ProfileError
from votekit.types import Candidate, CandidateNumericDict, Numeric

COLOR_LIST = [
    "#0099cd",
    "#ffca5d",
    "#00cd99",
    "#99cd00",
    "#cd0099",
    "#9900cd",
    "#8dd3c7",
    "#bebada",
    "#fb8072",
    "#80b1d3",
    "#fdb462",
    "#b3de69",
    "#fccde5",
    "#bc80bd",
    "#ccebc5",
    "#ffed6f",
    "#ffffb3",
    "#a6cee3",
    "#1f78b4",
    "#b2df8a",
    "#33a02c",
    "#fb9a99",
    "#e31a1c",
    "#fdbf6f",
    "#ff7f00",
    "#cab2d6",
    "#6a3d9a",
    "#b15928",
    "#64ffda",
    "#00B8D4",
    "#A1887F",
    "#76FF03",
    "#DCE775",
    "#B388FF",
    "#FF80AB",
    "#D81B60",
    "#26A69A",
    "#FFEA00",
    "#6200EA",
]


def ballots_by_first_cand(profile: RankProfile) -> dict[Candidate, list[RankBallot]]:
    """
    Partitions the profile by first place candidate. Assumes there are no ties within first place
    positions of ballots.

    Args:
        profile (RankProfile): Profile to partititon.

    Returns:
        dict[Candidate, list[RankBallot]]:
            A dictionary whose keys are candidates and values are lists of ballots that have that
            candidate first. Candidates can be strings, integers, or mix of both.
    """
    from votekit.ballot import RankBallot
    from votekit.pref_profile import RankProfile

    if not isinstance(profile, RankProfile):
        raise TypeError("Ballots must have rankings.")

    matrix = profile._matrix
    ballot_data = matrix.voter_weight_data

    cand_dict: dict[Candidate, list[RankBallot]] = {c: [] for c in profile.candidates}

    for row_index, ranking_ids in enumerate(matrix.rankings):
        first = matrix.get_cand_set_from_id(int(ranking_ids[0]))
        ranking = matrix.get_ranking(row_index)
        weight = ballot_data.weights[row_index]
        voter_set = (
            ballot_data.voter_sets[row_index]
            if ballot_data.voter_sets is not None
            else EMPTY_VOTER_SET
        )

        if len(first) > 1:
            ballot_str = str(
                RankBallot(
                    ranking=ranking,
                    weight=weight,
                )
            )
            raise ValueError(f"Ballot {ballot_str} has a tie for first.")

        cand = next(iter(first))

        if cand == "~":
            continue

        cand_dict[cand].append(RankBallot(ranking=ranking, weight=weight, voter_set=voter_set))

    return cand_dict


def add_missing_cands(profile: RankProfile) -> RankProfile:
    """
    Add any candidates from `profile.candidates` that are not listed on a ballot
    as tied in last place.

    Args:
        profile (RankProfile): Input profile.

    Returns:
        RankProfile
    """
    from votekit.ballot import RankBallot
    from votekit.pref_profile import RankProfile

    if not isinstance(profile, RankProfile):
        raise TypeError("Profile must be of type RankProfile.")
    new_ballots = [RankBallot()] * len(profile.ballots)
    candidates = set(profile.candidates)

    for i, ballot in enumerate(profile.ballots):
        if ballot.ranking is None:
            raise TypeError("Ballots must have rankings.")
        else:
            b_cands = [c for s in ballot.ranking for c in s]
            missing_cands = candidates.difference(b_cands)

            new_ranking = (
                list(ballot.ranking) + [missing_cands] if len(missing_cands) > 0 else ballot.ranking
            )

            new_ballots[i] = RankBallot(
                weight=ballot.weight,
                voter_set=ballot.voter_set,
                ranking=tuple([frozenset(s) for s in new_ranking]),
            )

    return RankProfile(ballots=tuple(new_ballots), candidates=tuple(candidates))


def validate_score_vector(score_vector: Sequence[float]):
    """
    Validator function for score vectors. Vectors should be non-increasing and non-negative.

    Args:
        score_vector (Sequence[float]): Score vector.

    Raises:
        ValueError: If any score is negative.
        ValueError: If score vector is increasing at any point.

    """

    for i, score in enumerate(score_vector):
        # if score is negative
        if score < 0:
            raise ValueError("Score vector must be non-negative.")

        if i > 0:
            # if the current score is bigger than prev
            if score > score_vector[i - 1]:
                raise ValueError("Score vector must be non-increasing.")


def _score_dict_from_rankings_df_no_ties(
    profile: RankProfile,
    score_vector: Sequence[float],
) -> dict[Candidate, float]:
    """
    Score the candidates based on a score vector. For example, the vector (1,0,...) would
    return the first place votes for each candidate. Vectors should be non-increasing and
    non-negative. Vector should be as long as ``max_ranking_length`` in the profile.
    If it is shorter, we add 0s. Candidates who are not mentioned in any ranking do not appear
    in the dictionary.

    This function does not handle ties in ballots. We round to 10 decimal places to avoid
    floating point precision issues.


    Args:
        profile (RankProfile): Profile to score.
        score_vector (Sequence[float]): Score vector. Should be
            non-increasing and non-negative. Vector should be as long as ``max_ranking_length`` in
            the profile. If it is shorter, we add 0s.

    Returns:
        dict[Candidate, float]:
            Dictionary mapping candidates to scores.
            Candidates can be strings, integers, or mix of both.
    """
    from votekit.pref_profile import RankProfile

    validate_score_vector(score_vector)

    if not isinstance(profile, RankProfile):
        raise TypeError("Profile must only contain ranked ballots.")

    assert profile.max_ranking_length is not None
    max_len = profile.max_ranking_length
    if len(score_vector) < max_len:
        score_vector = list(score_vector) + [0] * (max_len - len(score_vector))

    matrix = profile._matrix
    weights = matrix.voter_weight_data.weights.astype(float, copy=False)
    weighted_scores = weights[:, None] * np.asarray(score_vector, dtype=float)
    set_totals = np.bincount(
        (matrix.rankings - EMPTY_SET_ID).ravel(),
        weights=weighted_scores.ravel(),
        minlength=len(matrix.cand_sets),
    )
    scores = {candidate: 0.0 for candidate in profile.candidates_cast}
    for set_id, candidate_set in matrix.iter_candidate_sets():
        if set_id < 0 or len(candidate_set) != 1:
            continue
        candidate = next(iter(candidate_set))
        if candidate in scores:
            scores[candidate] = float(
                round(set_totals[set_id - EMPTY_SET_ID], FLOAT_DECIMAL_PLACES)
            )
    return scores


def _sum_candidate_score_contributions(
    contributions: dict[Candidate, list[float]],
) -> dict[Candidate, float]:
    """
    Accurately sum nonnegative score contributions for each candidate.

    Args:
        contributions (dict[Candidate, list[float]]): Weighted contributions after any
            operation-specific rounding. Positive infinity and NaN are permitted.

    Returns:
        dict[Candidate, float]: Candidate totals, with zero for empty lists. Overflow produces
            positive infinity unless a contribution is NaN, in which case the total is NaN.
    """
    totals: dict[Candidate, float] = {}
    for candidate, values in contributions.items():
        try:
            totals[candidate] = math.fsum(values)
        except OverflowError:
            totals[candidate] = math.nan if any(math.isnan(value) for value in values) else math.inf

    return totals


def score_dict_from_score_vector(
    profile: RankProfile,
    score_vector: Sequence[float],
    tie_convention: Literal["high", "average", "low"] = "low",
) -> dict[Candidate, float]:
    """
    Score the candidates based on a score vector. For example, the vector (1,0,...) would
    return the first place votes for each candidate. Vectors should be non-increasing and
    non-negative. Vector should be as long as ``max_ranking_length`` in the profile.
    If it is shorter, we add 0s. Candidates who are not mentioned in any ranking do not appear
    in the dictionary.

    Each candidate appearance consumes one score-vector entry, including repeated appearances
    on the same ballot. A tied position consumes one entry per candidate before applying the tie
    convention. Entries beyond the vector contribute zero, so repeated appearances can earn
    additional points only while score-vector entries remain.

    Zero-weight ballots contribute nothing and do not add candidates to the score dictionary.
    Their rankings remain subject to the same structural checks as positive-weight ballots.

    Each weighted allocation is rounded to ten decimal places using NumPy's float64 rounding
    before math.fsum accumulates the contributions for each candidate. Totals are not rounded again.


    Args:
        profile (RankProfile): Profile to score.
        score_vector (Sequence[float]): Score vector. Should be
            non-increasing and non-negative. Vector should be as long as ``max_ranking_length`` in
            the profile. If it is shorter, we add 0s.
        tie_convention (Literal["high", "average", "low"], optional): How to award points for
            tied rankings. Defaults to "low", where any candidates tied receive the lowest possible
            points for their position, eg three people tied for 3rd would each receive the points
            for 5th. "high" awards the highest possible points, so in the previous example, they
            would each receive the points for 3rd. "average" averages the points, so they would each
            receive the points for 4th place.

    Returns:
        dict[Candidate, float]:
            Dictionary mapping candidates to scores.
            Candidates can be strings, integers, or mix of both.
    """
    from votekit.pref_profile import RankProfile

    validate_score_vector(score_vector)

    if not isinstance(profile, RankProfile):
        raise TypeError("Profile must only contain ranked ballots.")
    assert profile.max_ranking_length is not None
    max_length = profile.max_ranking_length
    if len(score_vector) < max_length:
        score_vector = list(score_vector) + [0] * (max_length - len(score_vector))

    contributions: dict[Candidate, list[float]] = {c: [] for c in profile.candidates_cast}

    matrix = profile._matrix
    weights = matrix.voter_weight_data.weights.astype(float, copy=False)

    if tie_convention not in ["high", "average", "low"]:
        raise ValueError(
            (f"tie_convention must be one of 'high', 'low', 'average', not {tie_convention}")
        )

    for row_index, ranking_ids in enumerate(matrix.rankings):
        score_offset = 0
        weight = weights[row_index]
        for set_id in ranking_ids:
            candidate_set = matrix.get_cand_set_from_id(int(set_id))
            position_size = len(candidate_set)
            if position_size == 0:
                raise TypeError(
                    f"Ballot at row {row_index} has an empty ranking position. "
                    f"Ranking: {[matrix.get_cand_set_from_id(int(i)) for i in ranking_ids]}"
                )
            if set_id == END_OF_RANKING_ID or weight == 0:
                continue

            local_score_vector: Sequence[float | int] = score_vector[
                score_offset : score_offset + position_size
            ]
            # Make sure to pad the local score vector if the position size is larger than the
            # remaining score vector so that "low" allocations are handled correctly.
            if len(local_score_vector) < position_size:
                local_score_vector = list(local_score_vector) + [0] * (
                    position_size - len(local_score_vector)
                )

            if tie_convention == "high":
                allocation = max(local_score_vector)
            elif tie_convention == "low":
                allocation = min(local_score_vector)
            else:
                allocation = sum(local_score_vector) / position_size

            contribution = float(round(allocation * weight, FLOAT_DECIMAL_PLACES))
            for candidate in candidate_set:
                contributions[candidate].append(contribution)
            score_offset += position_size

    return _sum_candidate_score_contributions(contributions)


def _first_place_votes_from_df_no_ties(
    profile: RankProfile,
) -> dict[Candidate, float]:
    """
    Computes first place votes for all candidates_cast in a ``RankProfile``.
    Intended to be much faster than first_place_votes, but does not handle ties in ballots.

    Args:
        profile (RankProfile): The profile to compute first place votes for.

    Returns:
        dict[Candidate, float]:
            Dictionary mapping candidates to number of first place votes.
            Candidates can be strings, integers, or mix of both.
    """
    # equiv to score vector of (1,0,0,...)
    assert profile.max_ranking_length is not None
    return _score_dict_from_rankings_df_no_ties(
        profile, [1] + [0] * (profile.max_ranking_length - 1)
    )


def first_place_votes(
    profile: RankProfile,
    tie_convention: Literal["high", "average", "low"] = "average",
) -> dict[Candidate, float]:
    """
    Computes first place votes for all candidates_cast in a ``RankProfile``.

    Args:
        profile (RankProfile): The profile to compute first place votes for.
        tie_convention (Literal["high", "average", "low"], optional): How to award points
            for tied first place votes. Defaults to "average", where if n candidates are tied for
            first, each receives 1/n points. "high" would award them each one point, and "low" 0.

    Returns:
        dict[Candidate, float]: Dictionary mapping candidates to number of first place votes.
            Candidates can be strings, integers, or mix of both.
    """
    from votekit.pref_profile import RankProfile

    # equiv to score vector of (1,0,0,...)
    if not isinstance(profile, RankProfile):
        raise TypeError("Profile must be of type RankProfile.")
    assert profile.max_ranking_length is not None
    return score_dict_from_score_vector(
        profile, [1] + [0] * (profile.max_ranking_length - 1), tie_convention
    )


def _mentions_from_matrix(profile: RankProfile) -> dict[Candidate, float]:
    """
    Calculate total mentions from matrix IDs without materializing ballots.

    Fraction weights remain exact until the completed totals are converted to floats. Floating
    weights use math.fsum, counting each occurrence of a candidate in a ballot.

    Args:
        profile (RankProfile): RankProfile of ballots.

    Returns:
        dict[Candidate, float]:
            Dictionary mapping candidates to mention totals (values).
            Candidates can be strings, integers, or mix of both.

    Raises:
        TypeError: If profile is not a RankProfile.
        TypeError: If any ballot has no ranking, i.e. all its ranking positions are padding.
    """
    from votekit.pref_profile import RankProfile

    if not isinstance(profile, RankProfile):
        raise TypeError("Profile must be of type RankProfile.")

    matrix = profile._matrix
    if not matrix.has_rankings().all():
        raise TypeError("Ballots must have rankings.")

    weights = matrix.voter_weight_data.weights
    candidate_set_slots = matrix.rankings - EMPTY_SET_ID
    totals: dict[Candidate, float] = {}
    for candidate in profile.candidates:
        sets_with_candidate = np.fromiter(
            (candidate in candidate_set for candidate_set in matrix.cand_sets),
            dtype=bool,
            count=len(matrix.cand_sets),
        )
        occurrences_per_ballot = np.count_nonzero(sets_with_candidate[candidate_set_slots], axis=1)
        contributions = np.repeat(weights, occurrences_per_ballot)
        total = (
            sum(contributions)
            if matrix.voter_weight_data.has_fraction_weights
            else math.fsum(contributions)
        )
        totals[candidate] = float(total)
    return totals


def mentions(profile: RankProfile) -> dict[Candidate, float]:
    """
    Calculates total mentions for all candidates in a ``RankProfile``.

    Every position that lists a candidate contributes the full ballot weight, so each member of
    a tied position receives the full weight, and a candidate ranked in multiple positions of
    one ballot is counted once per position.

    Computes from the authoritative matrix regardless of whether ballots have been materialized.
    Fraction totals remain exact until conversion to floats.

    Args:
        profile (RankProfile): RankProfile of ballots.

    Returns:
        dict[Candidate, float]:
            Dictionary mapping candidates to mention totals (values).
            Candidates can be strings, integers, or mix of both.

    Raises:
        TypeError: If profile is not a RankProfile.
        TypeError: If any ballot has no ranking.
    """
    from votekit.pref_profile import RankProfile

    if not isinstance(profile, RankProfile):
        raise TypeError("Profile must be of type RankProfile.")

    return _mentions_from_matrix(profile)


def borda_scores(
    profile: RankProfile,
    borda_max: int | None = None,
    tie_convention: Literal["high", "average", "low"] = "low",
) -> dict[Candidate, float]:
    r"""
    Calculates Borda scores for candidates_cast in a ``RankProfile``. The Borda vector is
    :math:`(n,n-1,\dots,1)` where :math:`n` is the ``borda_max`.

    Each candidate appearance consumes one score-vector entry, including repeated appearances
    on the same ballot. A tied position consumes one entry per candidate before applying the tie
    convention. Entries beyond the vector contribute zero, so repeated appearances can earn
    additional points only while score-vector entries remain.

    Zero-weight ballots contribute nothing and do not add candidates to the score dictionary.
    Their rankings remain subject to the same structural checks as positive-weight ballots.

    Args:
        profile (RankProfile): ``RankProfile`` of ballots.
        borda_max (int, optional): The maximum value of the Borda vector. Defaults to
            the length of the longest allowable ballot in the profile.
        tie_convention (Literal["high", "average", "low"], optional): How to award points for
            tied rankings. Defaults to "low", where any candidates tied receive the lowest possible
            points for their position, eg three people tied for 3rd would each receive the points
            for 5th. "high" awards the highest possible points, so in the previous example, they
            would each receive the points for 3rd. "average" averages the points, so they would each
            receive the points for 4th place.

    Returns:
        dict[Candidate, float]:
            Dictionary mapping candidates to Borda scores.
            Candidates can be strings, integers, or mix of both.
    """
    from votekit.pref_profile import RankProfile

    if not isinstance(profile, RankProfile):
        raise TypeError("Profile must be of type RankProfile.")
    if borda_max is None:
        assert profile.max_ranking_length is not None
        borda_max = profile.max_ranking_length

    score_vector = list(range(borda_max, 0, -1))

    return score_dict_from_score_vector(profile, score_vector, tie_convention)


def tiebreak_set(
    set_to_tiebreak: frozenset[Candidate],
    profile: RankProfile | None = None,
    tiebreak: str = "random",
    scoring_tie_convention: Literal["high", "average", "low"] = "low",
    backup_tiebreak_convention: str | None = None,
    *,
    rng: random.Random | None = None,
) -> tuple[frozenset[Candidate], ...]:
    """
    Break a single set of candidates into multiple sets each with a single candidate according
    to a tiebreak rule. Rule 1: random. Rule 2: first-place votes; break the tie based on
    first-place votes in the profile. Rule 3: borda; break the tie based on Borda points in the
    profile. Rule 4: lex/lexicographic/alph/alphabetical; break the tie alphabetically.

    Args:
        set_to_tiebreak (frozenset[Candidate]): Set of candidates on which to break tie.
            Candidates can be strings, integers, or mix of both.
        profile (RankProfile, optional): Profile used to break ties in first-place votes or
            Borda setting. Defaults to None, which implies a random tiebreak.
        tiebreak (str): Tiebreak method to use. Options are "random", "first_place", and
            "borda". Defaults to "random".
        scoring_tie_convention (Literal["high", "average", "low"]): How to award points
            for tied rankings. Defaults to "low", where any candidates tied receive the lowest
            possible points for their position, eg three people tied for 3rd would each receive the
            points for 5th. "high" awards the highest possible points, so in the previous example,
            they would each receive the points for 3rd. "average" averages the points, so they would
            each receive the points for 4th place.
        backup_tiebreak_convention (str, optional): If the initial tiebreak does not resolve all
            ties,
            this convention is used to break any remaining ties. Options are "random" and
            "lex/lexicographic/alph/alphabetical". Defaults to None which sets the backup to
            "lex" if the initial tiebreak is alphabetical, and "random" otherwise.
        rng (random.Random, optional): Standard library random number generator. Pass a seeded
            instance for reproducible results. Defaults to None for non-deterministic results.

    Returns:
        tuple[frozenset[Candidate],...]: tiebroken ranking
        Candidates can be strings, integers, or mix of both.
    """
    rng = random.Random() if rng is None else rng
    if tiebreak in ["alphabetical", "lexicographic", "alph", "lex"]:
        sorted_cands = sort_candidates_pseudo_lexicographically([c for c in set_to_tiebreak])
        new_ranking = tuple(map(lambda c: frozenset({c}), sorted_cands))

    elif tiebreak == "random":
        new_ranking = tuple(
            frozenset({c})
            for c in rng.sample(
                sort_candidates_pseudo_lexicographically(list(set_to_tiebreak)),
                k=len(set_to_tiebreak),
            )
        )
    elif (tiebreak == "first_place" or tiebreak == "borda") and profile:
        if tiebreak == "borda":
            tiebreak_scores = borda_scores(profile, tie_convention=scoring_tie_convention)
        else:
            tiebreak_scores = first_place_votes(profile, tie_convention=scoring_tie_convention)
        tiebreak_scores = {c: score for c, score in tiebreak_scores.items() if c in set_to_tiebreak}
        new_ranking = score_dict_to_ranking(tiebreak_scores)

    elif profile is None:
        raise ValueError("Method of tiebreak requires profile.")
    else:
        raise ValueError("Invalid tiebreak code was provided")

    if any(len(s) > 1 for s in new_ranking):
        if backup_tiebreak_convention is None:
            if tiebreak in [
                "alphabetical",
                "lexicographic",
                "alph",
                "lex",
            ]:
                backup_tiebreak_convention = "lex"
            else:
                backup_tiebreak_convention = "random"

        if backup_tiebreak_convention in [
            "alphabetical",
            "lexicographic",
            "alph",
            "lex",
        ]:
            print("Initial tiebreak was unsuccessful, performing alphabetic tiebreak")
            new_ranking, _ = tiebroken_ranking(
                new_ranking, profile=profile, tiebreak="lex", rng=rng
            )
        elif backup_tiebreak_convention == "random":
            print("Initial tiebreak was unsuccessful, performing random tiebreak")
            new_ranking, _ = tiebroken_ranking(
                new_ranking, profile=profile, tiebreak="random", rng=rng
            )
        else:
            raise ValueError("Invalid backup tiebreak code was provided")

    return new_ranking


def tiebroken_ranking(
    ranking: tuple[frozenset[Candidate], ...],
    profile: RankProfile | None = None,
    tiebreak: str = "random",
    *,
    rng: random.Random | None = None,
) -> tuple[
    tuple[frozenset[Candidate], ...], dict[frozenset[Candidate], tuple[frozenset[Candidate], ...]]
]:
    """
    Breaks ties in a list-of-sets ranking according to a given scheme.

    Args:
        ranking (tuple[frozenset[Candidate]]): A list-of-set ranking of candidates.
            Candidates can be strings, integers, or mix of both.
        profile (RankProfile, optional): Profile used to break ties in first-place votes or
            Borda setting. Defaults to None, which implies a random tiebreak.
        tiebreak (str, optional): Method of tiebreak, currently supports 'random', 'borda',
            'first_place'. Defaults to random.
        rng (random.Random, optional): Standard library random number generator. Pass a seeded
            instance for reproducible results. Defaults to None for non-deterministic results.

    Returns:
        tuple[tuple[frozenset[Candidate], ...], dict[frozenset[Candidate]
            tuple[frozenset[Candidate],...]]]:
            The first entry of the tuple is a list-of-set ranking of candidates (broken down to one
            candidate sets). The second entry is a dictionary that maps tied sets to their
            resolution. Candidates can be strings, integers, or mix of both.
    """
    new_ranking: list[frozenset[Candidate]] = [EMPTY_CANDIDATE_SET] * len(
        [c for s in ranking for c in s]
    )

    i = 0
    tied_dict = {}
    for s in ranking:
        if len(s) > 1:
            tiebroken = tiebreak_set(s, profile, tiebreak, rng=rng)
            tied_dict[s] = tiebroken
        else:
            tiebroken = (s,)
        new_ranking[i : (i + len(tiebroken))] = tiebroken
        i += len(tiebroken)

    return (tuple(new_ranking), tied_dict)


def score_dict_to_ranking(
    score_dict: CandidateNumericDict,
    sort_high_low: bool = True,
) -> tuple[frozenset[Candidate], ...]:
    """
    Sorts candidates into a tuple of frozensets ranking based on a scoring dictionary.

    Args:
        score_dict (CandidateNumericDict):
            Dictionary between candidates and their score.
            Candidates can be strings, integers, or mix of both.
        sort_high_low (bool, optional): How to sort candidates based on scores. True sorts
            from high to low. Defaults to True.


    Returns:
        tuple[frozenset[Candidate],...]: Candidate rankings in a list-of-sets form.
            Candidates can be strings, integers, or mix of both.
    """

    score_to_cand: dict[Numeric, list[Candidate]] = {s: [] for s in score_dict.values()}
    for c, score in score_dict.items():
        score_to_cand[score].append(c)

    if len(score_to_cand) > 0:
        return tuple(
            [
                frozenset(c_list)
                for _, c_list in sorted(
                    score_to_cand.items(), key=lambda x: x[0], reverse=sort_high_low
                )
            ]
        )
    else:
        return (EMPTY_CANDIDATE_SET,)


def elect_cands_from_set_ranking(
    ranking: Sequence[frozenset[Candidate] | set[Candidate] | set[str] | set[int]],
    n_seats: int,
    profile: RankProfile | None = None,
    tiebreak: str | None = None,
    *,
    rng: random.Random | None = None,
) -> tuple[
    tuple[frozenset[Candidate], ...],
    tuple[frozenset[Candidate], ...],
    tuple[frozenset[Candidate], tuple[frozenset[Candidate], ...]] | None,
]:
    """
    Given a ranking, elect the top n_seats candidates in the ranking.
    If a tie set overlaps the desired number of seats, it breaks the tie with the provided
    method or raises a ValueError if tiebreak is set to None.
    Returns a tuple of elected candidates, remaining candidates, and a tuple whose first entry
    is a tie set and whose second entry is the resolution of the tie.

    Args:
        ranking (Sequence[frozenset[Candidate] | set[Candidate] | set[str] | set[int]]):
            A list-of-set ranking of candidates.
            Candidates can be strings, integers, or mix of both.
        n_seats (int): Number of seats to elect.
        profile (RankProfile, optional): Profile used to break ties in first-place votes or
            Borda setting. Defaults to None, which implies a random tiebreak.
        tiebreak (str, optional): Method of tiebreak, currently supports 'random', 'borda',
            'first_place'. Defaults to None, which does not break ties.
        rng (random.Random, optional): Standard library random number generator. Pass a seeded
            instance for reproducible results. Defaults to None for non-deterministic results.

    Returns:
        tuple[tuple[frozenset[Candidate]]], list[tuple[frozenset[Candidate]],
            tuple[frozenset[Candidate], tuple[frozenset[Candidate], ...]] | None:
            A list-of-sets of elected candidates, a list-of-sets of remaining candidates,
            and a tuple whose first entry is a tie set and whose second entry is the resolution of
            the tie. If no ties were broken, the tuple returns None.
            Candidates can be strings, integers, or mix of both.
    """
    if n_seats < 1:
        raise ValueError("n_seats must be strictly positive")
    if n_seats > len([c for s in ranking for c in s]):
        raise ValueError("n_seats must be no more than the number of candidates.")

    ranking_fs: tuple[frozenset[Candidate], ...] = tuple(
        s if isinstance(s, frozenset) else frozenset(s) for s in ranking
    )

    num_elected = 0
    elected: list[frozenset[Candidate]] = []
    i = 0
    tiebreak_ranking: tuple[frozenset[Candidate], tuple[frozenset[Candidate], ...]] | None = None

    while num_elected < n_seats:
        elected.append(ranking_fs[i])
        num_elected += len(ranking_fs[i])
        if num_elected > n_seats:
            if tiebreak is None:
                raise ValueError("Cannot elect correct number of candidates without breaking ties.")
            # back out the overfill
            elected.pop()
            num_elected -= len(ranking_fs[i])

            tiebroken = tiebreak_set(frozenset(ranking_fs[i]), profile, tiebreak, rng=rng)
            elected += tiebroken[: (n_seats - num_elected)]

            remaining: list[frozenset[Candidate]] = list(tiebroken[(n_seats - num_elected) :])
            if i < len(ranking_fs):
                remaining += list(ranking_fs[(i + 1) :])

            return (
                tuple(elected),
                tuple(remaining),
                (ranking_fs[i], tiebroken),
            )
        i += 1

    return (tuple(elected), ranking_fs[i:], tiebreak_ranking)


def expand_tied_ballot(ballot: RankBallot) -> list[RankBallot]:
    """
    Fix tie(s) in a ballot by returning all possible permutations of the tie(s), and divide the
    weight of the original ballot equally among the new ballots.

    Args:
        ballot (RankBallot): Ballot to expand tie sets on.

    Returns:
        list[v]: All possible permutations of the tie(s).

    """
    from votekit.ballot import RankBallot

    if not isinstance(ballot, RankBallot):
        raise TypeError("Ballot must be of type RankBallot.")
    if ballot.ranking is None:
        raise TypeError("Ballot must have ranking.")
    if all(len(s) == 1 for s in ballot.ranking):
        return [ballot]

    else:
        for i, s in enumerate(ballot.ranking):
            if len(s) > 1:
                new_ballots = [
                    RankBallot(
                        weight=float(ballot.weight) / math.factorial(len(s)),
                        voter_set=ballot.voter_set,
                        ranking=tuple(ballot.ranking[:i])
                        + tuple([frozenset({c}) for c in order])
                        + tuple(ballot.ranking[(i + 1) :]),
                    )
                    for order in permutations(s)
                ]

                return [b for new_b in new_ballots for b in expand_tied_ballot(new_b)]

        assert False  # mypy


def resolve_profile_ties(profile: RankProfile) -> RankProfile:
    """
    Takes in a PeferenceProfile with potential ties in ballots. Replaces
    ballots with ties with fractionally weighted ballots corresponding to
    all permutations of the tied ranking.

    Args:
        profile (RankProfile): Input profile with potentially tied rankings.

    Returns:
        RankProfile: A RankProfile with resolved ties.
    """
    from votekit.pref_profile import RankProfile

    new_ballots = tuple([b for ballot in profile.ballots for b in expand_tied_ballot(ballot)])
    return RankProfile(ballots=new_ballots)


def score_profile_from_ballot_scores(
    profile: ScoreProfile,
) -> dict[Candidate, float]:
    """
    Score the candidates based on the ``scores`` parameter of the ballots.

    Explicit zero scores remain distinct from missing scores and contribute zero to the totals.
    A ballot with no scores raises TypeError. Passing ``include_zero_score=False`` when
    constructing a ScoreBallot omits its zero scores, so a zero-only ballot then has no scores.

    Each score is multiplied by its ballot weight and converted to float before math.fsum
    accumulates the contributions for each candidate. No decimal rounding is applied.

    Args:
        profile (ScoreProfile): Profile to score.

    Returns:
        dict[Candidate, float]:
            Dictionary mapping candidates to scores.
            Candidates can be strings, integers, or mix of both.
    """
    from votekit.pref_profile import ScoreProfile

    contributions: dict[Candidate, list[float]] = {c: [] for c in profile.candidates}
    if not isinstance(profile, ScoreProfile):
        raise TypeError("Profile must be of type ScoreProfile.")
    for ballot in profile.ballots:
        if ballot.scores is None:
            raise TypeError(f"Ballot {ballot} has no scores.")
        else:
            for c, score in ballot.scores.items():
                contributions[c].append(float(score * ballot.weight))

    return _sum_candidate_score_contributions(contributions)


def ballot_lengths(profile: RankProfile) -> dict[int, float]:
    """
    Compute the frequency of ballot lengths in the profile.
    Includes all lengths from 1 to ``max_ranking_length`` as keys.
    Ballots must have rankings.

    Args:
        profile (RankProfile): Profile to compute ballot lengths.

    Returns:
        dict[int, float]: Dictionary of ballot length frequency.

    Raises:
        TypeError: All ballots must have rankings.
    """
    from votekit.pref_profile import RankProfile

    if not isinstance(profile, RankProfile):
        raise TypeError("Profile must be of type RankProfile.")
    assert profile.max_ranking_length is not None

    ballot_lengths = {i: 0.0 for i in range(1, profile.max_ranking_length + 1)}

    for ballot in profile.ballots:
        if ballot.ranking is None:
            raise TypeError("All ballots must have rankings.")

        length = len(ballot.ranking)
        ballot_lengths[length] += float(ballot.weight)

    return ballot_lengths


def fixed_zero_index_lex_block_size(n_candidates: int, max_length: int) -> int:
    """
    Calculate the number of ballots in a single top-level branch of the
    lexicographic ballot tree.

    That is, the number of ballots beginning with any fixed first candidate,
    with ballot lengths at most max_length.

    Args:
        n_candidates (int): The number of candidates.
        max_length (int): The maximum ballot length.

    Returns:
        int: The number of ballots in a single top-level branch of the lexicographic ballot tree.
    """
    if max_length < 1 or max_length > n_candidates:
        raise ValueError("invalid max_length")

    # Let B(r, d) be the number of ballots in one branch when there are:
    #   - r candidates available total at this level, and
    #   - room for at most d positions in the ballot.
    #
    # "One branch" means we have fixed the next candidate already.
    #
    # After fixing that next candidate, there are two possibilities:
    #
    #   1. Stop immediately.
    #      This contributes 1 ballot: the current prefix itself.
    #
    #   2. Continue.
    #      Then we choose one of the remaining (r - 1) candidates next, and
    #      for each such choice we get another full branch of size B(r - 1, d - 1).
    #
    # Therefore:
    #
    #   B(r, d) = 1 + (r - 1) * B(r - 1, d - 1)
    #
    # with base case:
    #
    #   B(r, 1) = 1
    #
    # because if only one more position is allowed, then after choosing the
    # fixed candidate the only ballot in that branch is the ballot that stops there.
    #
    # We compute this recurrence iteratively rather than recursively.
    # Starting from B(*, 1) = 1, each loop step increases both r and d by 1.

    block_size = 1

    # The loop reconstructs:
    #
    #   B(n_candidates, max_length)
    #
    # from the base case B(n_candidates - max_length + 1, 1) = 1.
    #
    # Each step applies:
    #
    #   B(r, d) = 1 + (r - 1) * B(r - 1, d - 1)
    #
    # where `r` is the current value in the loop.
    for r in range(n_candidates - max_length + 2, n_candidates + 1):
        block_size = 1 + (r - 1) * block_size
    return block_size


def index_to_lexicographic_ballot(
    index: int,
    n_candidates: int,
    max_length: int,
) -> list[int]:
    """
    Return the ballot at the given index in true lexicographic order, with ballot
    lengths at most max_length.

    This matches the order produced by a depth-first lexicographic generator:
        [0]
        [0, 1]
        [0, 1, 2]
        ...
        [0, 2]
        ...
        [1]
        ...

    Args:
        index (int): The index to convert.
        n_candidates (int): The number of candidates.
        max_length (int): The maximum ballot length.

    Returns:
        list[int]: A list representing the ballot corresponding to the index.
    """
    if max_length < 1 or max_length > n_candidates:
        raise ValueError("invalid max_length")

    block_size = fixed_zero_index_lex_block_size(n_candidates, max_length)
    total = n_candidates * block_size

    if index < 0 or index >= total:
        raise ValueError(f"index out of range [0, {total - 1}]")

    remaining_candidates = list(range(n_candidates))
    out = []

    n_remaining = n_candidates
    depth_remaining = max_length

    while True:
        branch, offset = divmod(index, block_size)

        out.append(remaining_candidates.pop(branch))

        if offset == 0 or depth_remaining == 1:
            return out

        index = offset - 1
        n_remaining -= 1
        depth_remaining -= 1

        # From:
        #   C(r, d) = 1 + (r - 1) * C(r - 1, d - 1)
        # so:
        #   C(r - 1, d - 1) = (C(r, d) - 1) // (r - 1)
        block_size = (block_size - 1) // n_remaining


def build_df_from_ballot_samples(
    ballots_freq_dict: dict[tuple[int, ...], int], candidates: Sequence[Candidate]
):
    """
    Helper function which creates a pandas df to instantiate a
    RankProfile
    args:
        ballots_freq_dict: dictionary mapping ballots to
            sampled frequency. The keys should be in candidate id
            form
        candidates (Candidate): list of candidates in the profile.
            Candidates can be strings, integers, or mix of both.
    returns:
        pandas df
    """
    df_data = []
    n_cands = len(candidates)
    for ballot in ballots_freq_dict.keys():
        ballot_as_frozenset_entries = tuple([frozenset([candidates[i]]) for i in ballot])
        completed_ballot = (
            ballot_as_frozenset_entries
            + tuple(
                [END_OF_RANKING_SET for _ in range(n_cands - len(ballot))]
            )  # padding short ballots
            + tuple([ballots_freq_dict[ballot], set()])
        )  # weight, voter set
        df_data.append(completed_ballot)
    return pd.DataFrame(
        df_data,
        columns=[f"{RANKING_COLUMN_PREFIX}{i}" for i in range(1, n_cands + 1)]
        + [WEIGHT_COLUMN, VOTER_SET_COLUMN],
    )


def sort_candidates_pseudo_lexicographically(candidates: Iterable[Candidate]) -> list[Candidate]:
    """
    Sort candidates in pseudo lexicographical order if candidates are mixed types.

    Candidates will be sorted lexicographically if all are strings and numerically if all integers.
    If candidates are of mixed type (i.e. strings and integers), integer candidates will be ordered
    before string candidates with the exception of string candidates that can be cast to an integer
    or float. String candidates that can be cast to an integer or float will be ordered amongst the
    integer candidates in numerical order. If there is a corresponding integer candidate to a casted
    string candidate, then those string candidates will follow the integer candidate.
    String candidates that are equivalent to nan will be sorted at the end of the list in
    lexographical order.

    Example:
        candidates = ["A", 1, "1", "1.1", "01", "2", 3]
        returns [1, "01", "1", "1.1", "2", 3, "A"]

    Args:
        candidates (Iterable[Candidate]): Candidates to sort.

    Returns:
        list[Candidate]: Sorted candidates.

    """
    candidates = list(candidates)
    try:
        return sorted(candidates)
    except TypeError:
        if any(not isinstance(cand, Candidate) for cand in candidates):
            raise TypeError(
                "Candidates can only be strings or integers. Candidates"
                f" {[cand for cand in candidates if not isinstance(cand, Candidate)]}"
                " are invalid."
            )

        def is_float(cand):
            try:
                float(cand)
                return True
            except ValueError:
                return False

        def sort_mixed_cands(cand: Candidate) -> tuple[int, int | float, str]:
            if isinstance(cand, str) and cand.strip().lower() == "nan":
                return (2, 0, cand)
            elif isinstance(cand, int):
                return (0, cand, "")
            else:
                if cand.isdecimal():
                    str_as_int_cand = int(cand)
                    return (0, str_as_int_cand, cand)
                elif is_float(cand):
                    str_as_fl_cand = float(cand)
                    return (0, str_as_fl_cand, cand)
                else:
                    return (1, 0, cand)  # pure strings

        return sorted(candidates, key=sort_mixed_cands)


sort_candidates_pseudo_lex = sort_candidates_pseudo_lexicographically


def check_for_equivalent_str_int_labels(candidates: Iterable[Candidate]):
    """
    Check for equivalent string and integer candidates where the candidates are the same if strings.

    A warning will be thrown to alert that collided candidates will be treated as separate
    candidates and will be indistinguishable as plot labels. Only thrown when the string cast of an
    integer candidate exactly equals an existing string candidate. A string candidate that evaluates
    to the same integer candidate when parsed (e.g. '01' vs. 1) is left alone, since it renders as
    distinguishable text on a plot. Warning fires once per colliding candidate.

    Args:
        candidates (Sequence[Candidate]): list of candidates.

    Raises:
        UserWarning: Candidate collision has occurred between a str and int candidate where
                when casted to to other candidate's type, they are equivalent. Those candidates
                will be treated as separate candidates.
    """
    int_candidates = [cand for cand in candidates if isinstance(cand, int)]
    str_candidates = [cand for cand in candidates if isinstance(cand, str)]
    for int_cand in int_candidates:
        if str(int_cand) in str_candidates:
            warnings.warn(
                f"Candidates {int_cand} appear as both str and int within"
                f" candidates {candidates}. These will be treated as separate"
                " candidates, and will be indistinguishable when plotted on an axis.",
                UserWarning,
            )


@dataclass(frozen=True, slots=True)
class SourceWithAttribute:
    source: object
    attribute: str

    def __post_init__(self):
        if not isinstance(self.attribute, str):
            raise TypeError("Attribute must be a string.")
        if not hasattr(self.source, self.attribute):
            try:
                inspect.getattr_static(self.source, self.attribute)
            except AttributeError:
                raise AttributeError(
                    f"Source object of type {self.source.__class__.__name__} does not"
                    f" have attribute '{self.attribute}'."
                )

    def __repr__(self) -> str:
        return f"{self.source.__class__.__name__}.{self.attribute}"

    def __str__(self) -> str:
        return self.__repr__()


VariableName: TypeAlias = str


def _validate_candidate_names(
    candidates: Iterable[Candidate],
    context: SourceWithAttribute | VariableName,
    *,
    require_stripped_names: bool = False,
) -> None:
    """
    Validate candidate names and warn when a decimal string and an integer name coincide.

    Args:
        candidates (Iterable[Candidate]): Names to check, with whitespace preserved as supplied.
        context (SourceWithAttribute | VariableName): Source of the names for error messages.
        require_stripped_names (bool, optional): Reject surrounding whitespace. Transforms
            require this because decoding a ballot strips its names while the matrix retains
            them as supplied. Defaults to False.

    Raises:
        TypeError: The collection is a bare string or a candidate is a boolean or a type
            other than a string or integer.
        ValueError: A candidate is a negative integer, is "~", or contains ":".
        ValueError: A name has surrounding whitespace and ``require_stripped_names`` is True.
        ProfileError: A candidate name is reserved for a ranking column.
        UserWarning: A decimal string represents an integer candidate in the collection.
            The two names identify distinct candidates.
    """
    if isinstance(candidates, str):
        raise TypeError("Candidates cannot be a string. Wrap string in list.")

    candidates = list(candidates)

    if "~" in candidates:
        raise ValueError(
            f"Candidate '~' found in {context} {candidates}."
            " '~' is a reserved character and cannot be used for"
            " candidate names."
        )

    str_cands: set[str] = set()
    int_cands: set[int] = set()
    for cand in candidates:
        if isinstance(cand, str):
            if ":" in cand:
                raise ValueError(
                    f"':' found in {context} {candidates}. ':' is a reserved character"
                    " and cannot be used in candidate names."
                )

            if (
                cand.startswith(RANKING_COLUMN_PREFIX)
                and cand[len(RANKING_COLUMN_PREFIX) :].isdecimal()
            ):
                raise ProfileError(
                    f"{cand} is a name reserved for ranking columns, it cannot be used as a "
                    "candidate name."
                )

            if require_stripped_names and cand.strip() != cand:
                raise ValueError(
                    f"Candidate {cand!r} has surrounding whitespace in {context}."
                    " Strip candidate names before adding them."
                )

            str_cands.add(cand)
            continue

        if not isinstance(cand, int):
            raise TypeError(
                f"Non-string/integer candidate(s) found in {context} {candidates}."
                " Candidates can only be strings or integers."
            )

        if cand < 0:
            raise ValueError(
                f"Negative integer candidate(s) found in {context} {candidates}."
                " Must be non-negative."
            )

        if isinstance(cand, bool):
            raise TypeError(
                f"Boolean candidate(s) found in {context} {candidates}. Could"
                " collide with other integer candidates. Change to 0 or 1."
            )

        int_cands.add(cand)

    collisions = {
        str_cand for str_cand in str_cands if str_cand.isdecimal() and int(str_cand) in int_cands
    }
    if collisions:
        warnings.warn(
            UserWarning(
                f"Candidates {collisions} appear as both str and int within"
                f" {context} {candidates}. These will be treated as separate"
                " candidates.",
            )
        )
