from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from typing import TYPE_CHECKING

from votekit._df_schema import RANKING_COLUMN_PREFIX, VOTER_SET_COLUMN, WEIGHT_COLUMN
from votekit.ballot import RankBallot
from votekit.constants import EMPTY_CANDIDATE_SET
from votekit.types import Candidate

from .common import (
    VALID_TYPE_MAP,
    CsvCell,
    _candidate_cells,
    _column_names,
    _read_rows,
    _validate_csv_ballot_row_break_idxs,
    _validate_csv_ballot_voter_set,
    _validate_csv_ballot_weight,
    _validate_export,
    _weight_and_voter_cells,
    _write_rows,
)

if TYPE_CHECKING:
    from votekit.pref_profile.pref_profile import RankProfile

DATA_START_ROW = 9


def write_rank_csv(
    profile: RankProfile,
    fpath: str | PathLike | None,
    include_voter_set: bool,
    weight_precision: int,
) -> str | None:
    """
    Encode a ranked profile in VoteKit's version 2 CSV format.

    Candidate labels identify members of each tied set. An empty set marks a skipped position,
    while blank cells pad the row to the declared maximum ranking length.

    Args:
        profile (RankProfile): Profile whose ballots determine the row order.
        fpath (str | PathLike | None): Destination for UTF-8 output or None for CSV text.
        include_voter_set (bool): Append sorted voter names after the weight separators.
        weight_precision (int): Decimal places used to round each ballot weight.

    Returns:
        str | None: CSV text when ``fpath`` is None, otherwise None.

    Raises:
        ProfileError: The profile has no ballots.
        ValueError: The path is empty, the destination exists but is not a regular file, or the
            profile stores weights as ``Fraction`` values.
    """
    _validate_export(profile, fpath)

    candidate_mapping = {candidate: str(i) for i, candidate in enumerate(profile.candidates)}

    rows: list[Sequence[CsvCell]] = [
        ["VoteKit RankProfile", "v2"],
        ["Candidates"],
        _candidate_cells(candidate_mapping),
        ["Max Ranking Length"],
        [str(profile.max_ranking_length)],
        ["Includes Voter Set"],
        [str(include_voter_set)],
        ["="] * 10,
        _column_names(list(profile._matrix.ranking_columns), include_voter_set),
    ]

    for ballot in profile.ballots:
        cells: list[CsvCell] = [
            {candidate_mapping[candidate] for candidate in position}
            if position != EMPTY_CANDIDATE_SET
            else "{}"
            for position in ballot.ranking or ()
        ]
        cells.extend([""] * (profile.max_ranking_length - len(cells)))
        cells.extend(_weight_and_voter_cells(ballot, include_voter_set, weight_precision))

        rows.append(cells)

    return _write_rows(rows, fpath)


def read_rank_csv(
    fpath: str | PathLike,
) -> tuple[tuple[RankBallot, ...], tuple[Candidate, ...], int]:
    """
    Decode a legacy or version 2 VoteKit CSV file for RankProfile construction.

    The reader checks the file layout and builds ballots in row order. The profile constructor
    checks constraints that depend on the collection of ballots.

    Args:
        fpath (str | PathLike): Path to a UTF-8 VoteKit CSV file.

    Returns:
        tuple: Ballots, declared candidates, and maximum ranking length. Candidate order follows
            the header, including candidates absent from all ballots.

    Raises:
        ValueError: The file does not follow the VoteKit ranked CSV format.
    """
    csv_data = _read_rows(fpath)

    _validate_rank_csv_format(csv_data)

    (
        inv_candidate_mapping,
        max_ranking_length,
        includes_voter_set,
        break_indices,
    ) = _parse_profile_data_from_rank_csv(csv_data)

    ballots = tuple(
        _parse_ballot_from_rank_csv(
            row,
            includes_voter_set,
            break_indices,
            inv_candidate_mapping,
        )
        for row in csv_data[DATA_START_ROW:]
    )

    return ballots, tuple(inv_candidate_mapping.values()), max_ranking_length


def _parse_profile_data_from_rank_csv(
    csv_data: list[list[str]],
) -> tuple[dict[str, str] | dict[str, Candidate], int, bool, list[int]]:
    """
    Decode the candidate labels and ballot layout from a validated ranked CSV header.

    Args:
        csv_data (list[list[str]]): CSV rows including the ballot column names.

    Returns:
        tuple[dict[str, str] | dict[str, Candidate], int, bool, list[int]]: The candidate label
            mapping, maximum ranking length, voter-set flag, and positions of the two separators
            surrounding the weight column. Legacy labels map to strings. Version 2 preserves
            integer and string names.
    """
    candidate_row = [c_tuple[1:-1].split(":") for c_tuple in csv_data[2]]
    csv_version = csv_data[0][1] if len(csv_data[0]) > 1 else None
    if csv_version == "v2":
        inv_candidate_mapping = {
            prefix: VALID_TYPE_MAP[cand_type](cand) for cand, cand_type, prefix in candidate_row
        }
    else:
        inv_candidate_mapping = {prefix: cand for cand, prefix in candidate_row}

    max_ranking_length = int(csv_data[4][0])

    includes_voter_set = csv_data[6][0] == "True"

    ballot_data_column_names = csv_data[8]
    break_indices = [i for i, col_name in enumerate(ballot_data_column_names) if col_name == "&"]

    return (
        inv_candidate_mapping,
        max_ranking_length,
        includes_voter_set,
        break_indices,
    )


def _parse_ballot_from_rank_csv(
    ballot_row: list[str],
    includes_voter_set: bool,
    break_indices: list[int],
    inv_candidate_mapping: dict[str, str] | dict[str, Candidate],
) -> RankBallot:
    """
    Decode one validated ranked ballot row.

    Args:
        ballot_row (list[str]): Cells in the order declared by the ballot header.
        includes_voter_set (bool): Whether cells after the second separator name voters.
        break_indices (list[int]): Column indices of the two ``&`` separators around the weight.
        inv_candidate_mapping (dict[str, str] | dict[str, Candidate]): Candidate names keyed by
            their CSV labels, in declaration order.

    Returns:
        RankBallot: Ranking with empty positions preserved and trailing padding removed.
    """
    ranking_start = 0
    ranking_end = break_indices[0]

    formatted_ranking = None
    voter_set = set()

    weight = float(ballot_row[break_indices[0] + 1])

    ranking = ballot_row[ranking_start:ranking_end]
    temp_ranking = [cand_set.strip("{}").split(", ") for cand_set in ranking if cand_set != ""]
    formatted_ranking = tuple(
        [
            (
                frozenset(inv_candidate_mapping[c.strip("'")] for c in cand_set)
                if cand_set != [""]
                else EMPTY_CANDIDATE_SET
            )
            for cand_set in temp_ranking
        ]
    )

    if includes_voter_set:
        voter_set = set(v.strip() for v in ballot_row[break_indices[-1] + 1 :])

    return RankBallot(ranking=formatted_ranking, voter_set=voter_set, weight=weight)


def _validate_rank_csv_header_values(header_data: list[list[str]]):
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

    if len(header_data[4]) != 1:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 4 should be a single non-negative integer"
                " denoting the max ranking length, "
                f"not {header_data[4]}. " + boiler_plate
            )
        )

    try:
        max_ranking_length = int(header_data[4][0])

        if max_ranking_length < 0:
            raise ValueError(
                (
                    "csv file is improperly formatted. Row 4 should be a single"
                    " non-negative integer denoting the max ranking length, not "
                    f"{max_ranking_length}. " + boiler_plate
                )
            )
    except ValueError:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 4 should be a single"
                " non-negative integer denoting the max ranking length, not "
                f"{header_data[4][0]}. " + boiler_plate
            )
        )

    if any(char not in c_tuple for c_tuple in header_data[2] for char in "(:)"):
        raise ValueError(
            (
                "csv file is improperly formatted. Row 2 should contain tuples mapping candidates "
                "to their unique prefixes. For example, (Chris:0), (Colleen: 1) or (1:int:0),"
                f" (A:str:1). Not {header_data[2]}. " + boiler_plate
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
                f"csv file v2 is improperly formatted. Row 2 should contain tuples mapping"
                " candidates to their types and unique prefixes. For example, (1:int:0), (A:str:1)."
                f" Not {header_data[2]}. " + boiler_plate
            )
        )

    if csv_version == "v2":
        _, candidate_types, _ = zip(*candidate_tuples)
        if any(cand_type not in VALID_TYPE_MAP.keys() for cand_type in candidate_types):
            raise ValueError(
                "csv file v2 is improperly formatted. Row 2 should contain candidate types of str"
                f" or int, not {set(VALID_TYPE_MAP.keys()) ^ set(candidate_types)} within"
                f" {header_data[2]}. " + boiler_plate
            )

    if len(header_data[4]) != 1:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 4 should be a single non-negative integer, "
                f"not {header_data[4]}. " + boiler_plate
            )
        )

    if len(header_data[6]) != 1 or header_data[6][0] not in ["True", "False"]:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 6 should be 'True' or 'False'"
                " denoting the inclusion of a voter set,"
                f" not {header_data[6]}. " + boiler_plate
            )
        )


def _validate_rank_csv_header_rows(header_data: list[list[str]]):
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

    if header_data[0] != ["VoteKit RankProfile"] and header_data[0] != [
        "VoteKit RankProfile",
        "v2",
    ]:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 0 should be 'VoteKit RankProfile' or "
                f"'VoteKit RankProfile,v2', not {header_data[0]}. " + boiler_plate
            )
        )

    if header_data[1] != ["Candidates"]:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 1 should be 'Candidates', "
                f"not {header_data[1]}. " + boiler_plate
            )
        )

    if header_data[3] != ["Max Ranking Length"]:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 3 should be 'Max Ranking Length', "
                f"not {header_data[3]}. " + boiler_plate
            )
        )

    if header_data[5] != ["Includes Voter Set"]:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 5 should be 'Includes Voter Set', "
                f"not {header_data[5]}. " + boiler_plate
            )
        )

    if header_data[-1] != ["="] * 10:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 7 should be '=,=,=,=,=,=,=,=,=,=', "
                f"not {header_data[-1]}. " + boiler_plate
            )
        )


def _validate_rank_csv_header(header_data: list[list[str]]):
    """
    Validate that the values of the header rows are correct.

    Args:
        header_data (list[list[str]]): The rows of the header of the csv file.

    Raises:
        ValueError: If csv header is improperly formatted for VoteKit.
    """

    _validate_rank_csv_header_rows(header_data)
    _validate_rank_csv_header_values(header_data)


def _validate_rank_csv_ballot_header_row(
    ballot_rows: list[list[str]],
    max_ranking_length: int,
    include_voter_set: bool,
):
    """
    Validate that the ballot header row is formatted correctly.

    Args:
        ballot_rows (list[list[str]]): All ballot rows.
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
    if header_row.count("&") != 2:
        raise ValueError("The ballot column header must contain two & separators.")

    ranking_cols = [f"{RANKING_COLUMN_PREFIX}{i + 1}" for i in range(max_ranking_length)]

    if max_ranking_length > 0 and any(r_col not in header_row for r_col in ranking_cols):
        raise ValueError(
            (
                "csv file is improperly formatted. Row 8 should include 'Ranking_i' for "
                f"i going from 1 to max ranking length, not {header_row}. " + boiler_plate
            )
        )
    elif max_ranking_length == 0 and any(RANKING_COLUMN_PREFIX in col for col in header_row):
        raise ValueError(
            (
                "csv file is improperly formatted. Row 8 should not include 'Ranking_', "
                f"not {header_row}. " + boiler_plate
            )
        )

    if header_row[max_ranking_length : max_ranking_length + 3] != ["&", WEIGHT_COLUMN, "&"]:
        raise ValueError(
            (
                "csv file is improperly formatted. Row 8 should include 'Weight' column. "
                + boiler_plate
            )
        )

    if (include_voter_set and VOTER_SET_COLUMN not in header_row) or (
        not include_voter_set and VOTER_SET_COLUMN in header_row
    ):
        raise ValueError(
            (
                "csv file is improperly formatted. Includes Voter Set is not set to the correct"
                f" value given the columns in row 8: {header_row}. " + boiler_plate
            )
        )


def _validate_rank_csv_ballot_ranking(
    ballot_row: list[str],
    row_index: int,
    candidate_prefixes: tuple[str],
    max_ranking_length: int,
):
    """
    Validate that the ballot ranking is formatted correctly.

    Args:
        ballot_row (list[str]): A ballot row.
        row_index (int): The index of the row in the csv, 0-indexed.
        candidate_prefixes (tuple[str]): The tuple of candidate prefixes.
        max_ranking_length (int): The max ranking length.

    Raises:
        ValueError: If the ballot ranking is improperly formatted for VoteKit.
    """

    boiler_plate = (
        "This usually indicates that you are loading a csv that was not made with "
        "PreferenceProfile.to_csv()."
    )

    ranking_end = ballot_row.index("&")
    if ranking_end != max_ranking_length:
        raise ValueError(
            f"Ballot in row {row_index} has {ranking_end} ranking columns, "
            f"expected {max_ranking_length}."
        )

    for ranking_set in ballot_row[:ranking_end]:
        if ranking_set == "":
            continue

        if ranking_set[0] != "{" or ranking_set[-1] != "}":
            raise ValueError(
                (
                    f"csv file is improperly formatted. Ballot in row {row_index} has "
                    f"improperly formatted ranking set: {ranking_set}. " + boiler_plate
                )
            )

        if ranking_set in ["", "{}"]:
            continue

        cand_set = ranking_set.strip("{}").split(", ")
        for c in cand_set:
            if c.strip("'") not in candidate_prefixes:
                raise ValueError(
                    (
                        f"csv file is improperly formatted. Ballot in row {row_index} has "
                        f"undefined candidate prefix: {c}. " + boiler_plate
                    )
                )


def _validate_rank_csv_ballot_rows(csv_data: list[list[str]]):
    """
    Check the ranked ballot columns and collect errors across ballot rows.

    A malformed column header prevents interpretation of the rows that follow. Once the header
    passes, validation reports the first error in each of up to ten invalid ballot rows. Row
    numbers include the metadata and start at zero.

    Args:
        csv_data (list[list[str]]): All CSV rows, including the validated profile metadata.

    Raises:
        ValueError: The ballot column header or one or more ballot rows are malformed.
    """
    candidate_row = csv_data[2]
    max_ranking_row = csv_data[4]
    include_voter_set_row = csv_data[6]

    candidate_tuples = [c_tuple[1:-1].split(":") for c_tuple in candidate_row]
    csv_version = csv_data[0][1] if len(csv_data[0]) > 1 else None
    if csv_version == "v2":
        candidates, candidate_types, candidate_prefixes = zip(*candidate_tuples)
    else:
        candidates, candidate_prefixes = zip(*candidate_tuples)

    max_ranking_length = int(max_ranking_row[0])
    include_voter_set = include_voter_set_row[0] == "True"

    _validate_rank_csv_ballot_header_row(csv_data[8:], max_ranking_length, include_voter_set)
    error_rows = []
    for i, ballot_row in enumerate(csv_data[DATA_START_ROW:]):
        try:
            _validate_csv_ballot_row_break_idxs(ballot_row, i + DATA_START_ROW)
            _validate_rank_csv_ballot_ranking(
                ballot_row, i + DATA_START_ROW, candidate_prefixes, max_ranking_length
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


def _validate_rank_csv_format(csv_data: list[list[str]]):
    """
    Validate that the csv is properly formatted for VoteKit.

    Args:
        csv_data (list[list[str]]): The rows of the csv file.

    Raises:
        ValueError: If csv is improperly formatted for VoteKit.
    """
    if len(csv_data) < DATA_START_ROW:
        raise ValueError(
            f"Incomplete RankProfile CSV header. Need {DATA_START_ROW} rows, got {len(csv_data)}."
        )

    _validate_rank_csv_header(csv_data[:8])
    _validate_rank_csv_ballot_rows(csv_data)
