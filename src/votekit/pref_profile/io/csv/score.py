from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from typing import TYPE_CHECKING

from votekit._df_schema import VOTER_SET_COLUMN, WEIGHT_COLUMN
from votekit.ballot import ScoreBallot
from votekit.types import Candidate

from .common import (
    VALID_TYPE_MAP,
    _ballot_suffix,
    _candidate_cells,
    _column_names,
    _read_rows,
    _validate_csv_ballot_row_break_idxs,
    _validate_csv_ballot_voter_set,
    _validate_csv_ballot_weight,
    _validate_export,
    _write_rows,
)

if TYPE_CHECKING:
    from votekit.pref_profile.pref_profile import ScoreProfile

CANDIDATES_HEADER_ROW = 1
CANDIDATES_MAPPING_ROW = CANDIDATES_HEADER_ROW + 1
VOTER_SET_HEADER_ROW = 3
VOTER_SET_VALUE_ROW = VOTER_SET_HEADER_ROW + 1
EQ_SIGN_ROW = 5
COLUMN_NAMES_ROW = 6
DATA_START_ROW = COLUMN_NAMES_ROW + 1


def write_score_csv(
    profile: ScoreProfile,
    fpath: str | PathLike | None,
    include_voter_set: bool,
    weight_precision: int,
) -> str | None:
    """
    Serialize a score profile in VoteKit's v2 CSV format.

    Args:
        profile (ScoreProfile): Profile to export.
        fpath (str | PathLike | None): Destination file or None for string output.
        include_voter_set (bool): Include sorted voter names after each weight.
        weight_precision (int): Decimal places for floating-point weights.

    Returns:
        str | None: CSV text if no path was supplied, otherwise None.

    Raises:
        ProfileError: The profile has no ballots.
        ValueError: The path is empty or the profile contains rational weights.
    """
    _validate_export(profile, fpath, "ScoreProfile")
    candidate_mapping = {c: str(i) for i, c in enumerate(profile.candidates)}
    rows: list[Sequence[object]] = [
        ["VoteKit ScoreProfile", "v2"],
        ["Candidates"],
        _candidate_cells(candidate_mapping),
        ["Includes Voter Set"],
        [str(include_voter_set)],
        ["="] * 10,
        _column_names(list(candidate_mapping.values()), include_voter_set),
    ]

    for ballot in profile.ballots:
        scores = ballot.scores or {}
        cells: list[object] = [scores.get(c, "") for c in profile.candidates]
        cells.extend(_ballot_suffix(ballot, include_voter_set, weight_precision))
        rows.append(cells)

    return _write_rows(rows, fpath)


def read_score_csv(
    fpath: str | PathLike,
) -> tuple[tuple[ScoreBallot, ...], tuple[Candidate, ...]]:
    """
    Read and validate the constructor inputs for a score profile.

    Args:
        fpath (str | PathLike): VoteKit CSV file.

    Returns:
        tuple: Ballots and declared candidates in file order.

    Raises:
        ValueError: The file does not follow the VoteKit score CSV format.
    """
    csv_data = _read_rows(fpath)
    _validate_score_csv_format(csv_data)

    (
        inv_candidate_mapping,
        includes_voter_set,
        break_indices,
    ) = _parse_profile_data_from_score_csv(csv_data)

    ballots = tuple(
        _parse_ballot_from_score_csv(
            row,
            includes_voter_set,
            break_indices,
            inv_candidate_mapping,
        )
        for row in csv_data[DATA_START_ROW:]
    )

    return ballots, tuple(inv_candidate_mapping.values())


def _parse_profile_data_from_score_csv(
    csv_data: list[list[str]],
) -> tuple[dict[str, str] | dict[str, Candidate], bool, list[int]]:
    """
    Parse the profile data from a ScoreProfile csv.

    Args:
        csv_data (list[list[str]]): Data from csv.

    Returns:
        tuple[dict[str, str] | dict[str, Candidate], bool, list[int]]:
            inv_candidate_mapping, max_ranking_length,
            includes_voter_set, break_indices
            Candidates can be strings, integers, or mix of both.
    """
    candidate_row = [c_tuple[1:-1].split(":") for c_tuple in csv_data[2]]
    csv_version = csv_data[0][1] if len(csv_data[0]) > 1 else None
    if csv_version == "v2":
        inv_candidate_mapping = {
            prefix: VALID_TYPE_MAP[cand_type](cand) for cand, cand_type, prefix in candidate_row
        }
    else:
        inv_candidate_mapping = {prefix: cand for cand, prefix in candidate_row}

    includes_voter_set = csv_data[VOTER_SET_VALUE_ROW][0] == "True"

    ballot_data_column_names = csv_data[COLUMN_NAMES_ROW]
    break_indices = [i for i, col_name in enumerate(ballot_data_column_names) if col_name == "&"]

    return (
        inv_candidate_mapping,
        includes_voter_set,
        break_indices,
    )


def _parse_ballot_from_score_csv(
    ballot_row: list[str],
    includes_voter_set: bool,
    break_indices: list[int],
    inv_candidate_mapping: dict[str, str] | dict[str, Candidate],
) -> ScoreBallot:
    """
    Parse a ballot from a ScoreProfile csv row.

    Args:
        ballot_row (list[str]): Row from the csv file containing ballot data.
        includes_voter_set (bool): Whether or not the csv contains voter sets.
        break_indices (list[int]): Where the columns of the csv change from one data type to
            another.
        inv_candidate_mapping (dict[str, str] | dict[str, Candidate]): The inverted candidate
            mapping of prefix to the cand. Candidates can be strings, integers, or mix of both.

    Returns:
        ScoreBallot: Ballot formatted from row of csv.
    """
    candidates = list(inv_candidate_mapping.values())
    voter_set = set()

    try:
        weight = float(ballot_row[break_indices[0] + 1])
    except Exception:
        raise RuntimeError(
            f"Invalid weight format in ballot row: {ballot_row[break_indices[0] + 1]}. Weight "
            "must be float."
        )

    scores: dict[Candidate, int | float] = {
        c: float(ballot_row[i]) for i, c in enumerate(candidates) if ballot_row[i]
    }

    if includes_voter_set:
        voter_set = set(v.strip() for v in ballot_row[break_indices[-1] + 1 :])

    return ScoreBallot(scores=scores, voter_set=voter_set, weight=weight)


def _validate_score_csv_header_values(header_data: list[list[str]]):
    """
    Validate that the values of the header rows are correct.

    Args:
        header_data (list[list[str]]): The rows of the csv file.

    Raises:
        ValueError: If csv header rows are improperly formatted for VoteKit.
    """
    boiler_plate = (
        "This usually indicates that you are loading a csv that was not made with "
        "PreferenceProfile.to_csv()."
    )

    if any(
        char not in c_tuple for c_tuple in header_data[CANDIDATES_MAPPING_ROW] for char in "(:)"
    ):
        raise ValueError(
            (
                f"csv file is improperly formatted. Row {CANDIDATES_MAPPING_ROW} should contain "
                "tuples mapping candidates "
                "to their unique prefixes. For example, (Chris:0), (Colleen: 1) or (1:int:0),"
                " (A:str:1) "
                f"Not {header_data[2]}. " + boiler_plate
            )
        )

    candidate_tuples = [c_tuple[1:-1].split(":") for c_tuple in header_data[2]]
    csv_version = header_data[0][1] if len(header_data[0]) > 1 else None
    if not csv_version and any(len(candidate_tuple) != 2 for candidate_tuple in candidate_tuples):
        raise ValueError(
            (
                f"csv file is improperly formatted. If not using v2 format, Row 2 should contain"
                " tuples mapping candidates to their unique prefixes. For example, (Chris:0),"
                f" (Colleen: 1). Not {header_data[2]}. " + boiler_plate
            )
        )

    if csv_version == "v2" and any(
        len(candidate_tuple) != 3 for candidate_tuple in candidate_tuples
    ):
        raise ValueError(
            (
                f"csv file v2 is improperly formatted. Row {CANDIDATES_MAPPING_ROW}"
                " should contain tuples mapping candidates to their types and unique prefixes."
                f" For example, (1:int:0), (A:str:1). Not {header_data[2]}. " + boiler_plate
            )
        )

    if csv_version == "v2":
        _, candidate_types, _ = zip(*candidate_tuples)
        if any(cand_type not in VALID_TYPE_MAP.keys() for cand_type in candidate_types):
            raise ValueError(
                "csv file v2 is improperly formatted. Row 2 should contain candidate types of str"
                f" or int, not {set(VALID_TYPE_MAP.keys()) ^ set(candidate_types)}"
                f" within {header_data[2]}. " + boiler_plate
            )

    if len(header_data[VOTER_SET_VALUE_ROW]) != 1 or header_data[VOTER_SET_VALUE_ROW][0] not in [
        "True",
        "False",
    ]:
        raise ValueError(
            (
                f"csv file is improperly formatted. Row {VOTER_SET_VALUE_ROW} should be 'True' or "
                f"'False', not {header_data[VOTER_SET_VALUE_ROW]}. " + boiler_plate
            )
        )


def _validate_score_csv_header_rows(header_data: list[list[str]]):
    """
    Validate that the names of the header rows are correct.

    Args:
        header_data (list[list[str]]): The rows of the csv file.

    Raises:
        ValueError: If csv headers rows are improperly formatted for VoteKit.
    """
    boiler_plate = (
        "This usually indicates that you are loading a csv that was not made with "
        "PreferenceProfile.to_csv()."
    )

    if header_data[0] != ["VoteKit ScoreProfile"] and header_data[0] != [
        "VoteKit ScoreProfile",
        "v2",
    ]:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 0 should be 'VoteKit ScoreProfile' or "
                f"'VoteKit ScoreProfile,v2', not {header_data[0]}. " + boiler_plate
            )
        )

    if header_data[CANDIDATES_HEADER_ROW] != ["Candidates"]:
        raise ValueError(
            (
                f"csv file is improperly formatted. Row {CANDIDATES_HEADER_ROW} should be "
                f"'Candidates', not {header_data[CANDIDATES_HEADER_ROW]}. " + boiler_plate
            )
        )

    if header_data[VOTER_SET_HEADER_ROW] != ["Includes Voter Set"]:
        raise ValueError(
            (
                f"csv file is improperly formatted. Row {VOTER_SET_HEADER_ROW} should be"
                f" 'Includes Voter Set', not {header_data[VOTER_SET_HEADER_ROW]}. " + boiler_plate
            )
        )

    if header_data[EQ_SIGN_ROW] != ["="] * 10:
        raise ValueError(
            (
                f"csv file is improperly formatted. Row {EQ_SIGN_ROW} should be "
                "'=,=,=,=,=,=,=,=,=,=', "
                f"not {header_data[EQ_SIGN_ROW]}. " + boiler_plate
            )
        )


def _validate_score_csv_header(header_data: list[list[str]]):
    """
    Validate that the values of the header rows are correct.

    Args:
        header_data (list[list[str]]): The rows of the header of the csv file.

    Raises:
        ValueError: If csv header is improperly formatted for VoteKit.
    """

    _validate_score_csv_header_rows(header_data)
    _validate_score_csv_header_values(header_data)


def _validate_score_csv_ballot_header_row(
    ballot_rows: list[list[str]],
    candidate_prefixes: tuple[str],
    include_voter_set: bool,
):
    """
    Validate that the ballot header row is formatted correctly.

    Args:
        ballot_rows (list[list[str]]): All ballot rows.
        candidate_prefixes (tuple[str]): The tuple of candidate prefixes.
        max_ranking_length (int): The max ranking length.
        include_voter_set (bool): Whether or not there is a voter set.

    Raises:
        ValueError: If the ballot header is improperly formatted for VoteKit.
    """
    boiler_plate = (
        "This usually indicates that you are loading a csv that was not made with "
        "PreferenceProfile.to_csv()."
    )

    header_row = ballot_rows[0]

    break_indices = [i for i, col_name in enumerate(header_row) if col_name == "&"]

    # TODO what is this if condition?
    if len(header_row[: break_indices[0]]) > 0 and any(
        c not in header_row for c in candidate_prefixes
    ):
        raise ValueError(
            (
                f"csv file is improperly formatted. Row {COLUMN_NAMES_ROW} should include all "
                "candidates before the first &. " + boiler_plate
            )
        )

    if WEIGHT_COLUMN not in header_row:
        raise ValueError(
            (
                f"csv file is improperly formatted. Row {COLUMN_NAMES_ROW} should include"
                " 'Weight' column. " + boiler_plate
            )
        )

    if (include_voter_set and VOTER_SET_COLUMN not in header_row) or (
        not include_voter_set and VOTER_SET_COLUMN in header_row
    ):
        raise ValueError(
            (
                "csv file is improperly formatted. Includes Voter Set is not set to the correct"
                f" value given the columns in row {COLUMN_NAMES_ROW}: {header_row}. " + boiler_plate
            )
        )


def _validate_score_csv_ballot_score(
    ballot_row: list[str],
    row_index: int,
    candidates: tuple[str],
):
    """
    Validate that the ballot scores are formatted correctly.

    Args:
        ballot_row (list[str]): A ballot row.
        row_index (int): The index of the row in the csv, 0-indexed.
        candidates (tuple[str]): The tuple of candidates.

    Raises:
        ValueError: If the ballot scores are improperly formatted for VoteKit.
    """
    boiler_plate = (
        "This usually indicates that you are loading a csv that was not made with "
        "PreferenceProfile.to_csv()."
    )

    break_idx = ballot_row.index("&")

    if len(ballot_row[:break_idx]) != len(candidates):
        raise ValueError(
            (
                f"csv file is improperly formatted. Ballot in row {row_index} is missing "
                f"some scores: {ballot_row[:break_idx]} ." + boiler_plate
            )
        )

    for score in ballot_row[:break_idx]:
        if score == "":
            continue

        try:
            float(score)
        except ValueError:
            raise ValueError(
                (
                    f"csv file is improperly formatted. Ballot in row {row_index} has "
                    f"non-float score value: {score}. " + boiler_plate
                )
            )


def _validate_score_csv_ballot_rows(csv_data: list[list[str]]):
    """
    Validate that each ballot row is formatted correctly.

    Args:
        csv_data (list[list[str]]): The full csv.

    Raises:
        ValueError: If a row of the csv is improperly formatted for VoteKit.
    """
    candidate_row = csv_data[CANDIDATES_MAPPING_ROW]
    include_voter_set_row = csv_data[VOTER_SET_VALUE_ROW]

    candidate_tuples = [c_tuple[1:-1].split(":") for c_tuple in candidate_row]
    csv_version = csv_data[0][1] if len(csv_data[0]) > 1 else None
    if csv_version == "v2":
        candidates, candidate_types, candidate_prefixes = zip(*candidate_tuples)
    else:
        candidates, candidate_prefixes = zip(*candidate_tuples)

    include_voter_set = include_voter_set_row[0] == "True"

    _validate_score_csv_ballot_header_row(
        csv_data[COLUMN_NAMES_ROW:], candidate_prefixes, include_voter_set
    )

    error_rows = []

    for i, ballot_row in enumerate(csv_data[DATA_START_ROW:]):
        try:
            _validate_csv_ballot_row_break_idxs(ballot_row, i + DATA_START_ROW)
            _validate_score_csv_ballot_score(
                ballot_row,
                i + DATA_START_ROW,
                candidates,
            )
            _validate_csv_ballot_weight(ballot_row, i + DATA_START_ROW)
            _validate_csv_ballot_voter_set(ballot_row, i + DATA_START_ROW, include_voter_set)
        except ValueError as e:
            error_rows.append((i + DATA_START_ROW, e))

        if len(error_rows) == 10:
            raise ValueError(
                (
                    f"There are errors on at least ten lines of this csv: {error_rows}."
                    " Did you try to load a csv that was edited by hand and not "
                    "created with the PreferenceProfile.to_csv() method?"
                )
            )
    if len(error_rows) > 0:
        raise ValueError(
            (
                f"There are errors on {len(error_rows)} lines of this csv: {error_rows}."
                " Did you try to load a csv that was edited by hand and not "
                "created with the PreferenceProfile.to_csv() method?"
            )
        )


def _validate_score_csv_format(csv_data: list[list[str]]):
    """
    Validate that the csv is properly formatted for VoteKit.

    Args:
        csv_data (list[list[str]]): The rows of the csv file.

    Raises:
        ValueError: If csv is improperly formatted for VoteKit.
    """
    _validate_score_csv_header(csv_data[:COLUMN_NAMES_ROW])
    _validate_score_csv_ballot_rows(csv_data)
