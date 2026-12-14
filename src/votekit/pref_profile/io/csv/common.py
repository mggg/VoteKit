from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from os import PathLike
from typing import TYPE_CHECKING, TypeAlias

from votekit._df_schema import VOTER_SET_COLUMN, WEIGHT_COLUMN
from votekit.ballot import Ballot
from votekit.exceptions import ProfileError
from votekit.pref_profile.io._output import _prepare_profile_output
from votekit.types import Candidate, Numeric

if TYPE_CHECKING:
    from votekit.pref_profile.pref_profile import RankProfile, ScoreProfile


VALID_TYPE_MAP = {"str": str, "int": int}
CsvCell: TypeAlias = str | Numeric | set[str]


def _validate_export(profile: RankProfile | ScoreProfile, fpath: str | PathLike | None) -> None:
    if fpath is not None and str(fpath) == "":
        raise ValueError("File path must be provided.")

    if not profile.ballots:
        raise ProfileError("Cannot write a profile with no ballots to a csv.")

    if profile._matrix.voter_weight_data.has_fraction_weights:
        raise ValueError(
            f"{type(profile).__name__} CSV does not support rational weights. Convert a copied "
            "profile to float first if a lossy export is acceptable."
        )


def _candidate_cells(candidate_mapping: dict[Candidate, str]) -> list[str]:
    return [
        f"({candidate}:{type(candidate).__name__}:{label})"
        for candidate, label in candidate_mapping.items()
    ]


def _column_names(columns: list[str], include_voter_set: bool) -> list[str]:
    # CSV readers locate Weight by position, before Voter Set in contrast to the dataframe.
    names = [*columns, "&", WEIGHT_COLUMN, "&"]
    if include_voter_set:
        names.append(VOTER_SET_COLUMN)

    return names


def _weight_and_voter_cells(
    ballot: Ballot, include_voter_set: bool, weight_precision: int
) -> list[CsvCell]:
    cells: list[CsvCell] = ["&", round(ballot.weight, weight_precision), "&"]
    if include_voter_set:
        cells.extend(sorted(ballot.voter_set))

    return cells


def _write_rows(rows: Sequence[Sequence[CsvCell]], fpath: str | PathLike | None) -> str | None:
    if fpath is None:
        buffer = io.StringIO(newline="")
        csv.writer(buffer).writerows(rows)
        return buffer.getvalue()

    with _prepare_profile_output(fpath) as (temporary, destination):
        with temporary.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows(rows)

        temporary.replace(destination)

    return None


def _read_rows(fpath: str | PathLike) -> list[list[str]]:
    with open(fpath, newline="", encoding="utf-8") as file:
        try:
            return list(csv.reader(file))
        except csv.Error as error:
            raise ValueError(f"Malformed CSV in {fpath}: {error}") from error


def _validate_csv_ballot_weight(
    ballot_row: list[str],
    row_index: int,
):
    """
    Check that the two separators enclose a single numeric weight.

    This check accepts any value that converts to a float. Ballot construction enforces the
    constraints on the weight itself.

    Args:
        ballot_row (list[str]): Ballot cells with exactly two ``&`` separators.
        row_index (int): Zero-based row number in the CSV file.

    Raises:
        ValueError: The weight is missing, spans multiple cells, or cannot be parsed as a float.
    """
    boiler_plate = (
        "This usually indicates that you are loading a csv that was not made with "
        "PreferenceProfile.to_csv()."
    )

    break_idxs = [i for i, string in enumerate(ballot_row) if string == "&"]
    if break_idxs[1] - break_idxs[0] != 2:
        raise ValueError(
            (
                f"csv file is improperly formatted. Ballot in row {row_index} has a weight"
                " entry that is too long or short. " + boiler_plate
            )
        )

    else:
        try:
            float(ballot_row[break_idxs[0] + 1])

        except ValueError:
            raise ValueError(
                (
                    f"csv file is improperly formatted. Ballot in row {row_index} has a "
                    "weight entry that can't be converted to float "
                    f"{ballot_row[break_idxs[0] + 1]}. " + boiler_plate
                )
            )


def _validate_csv_ballot_voter_set(ballot_row: list[str], row_index: int, include_voter_set: bool):
    """
    Reject trailing cells when the header excludes voter sets.

    When the header permits voter sets, a ballot may still have no named voters.

    Args:
        ballot_row (list[str]): Ballot cells with exactly two ``&`` separators.
        row_index (int): Zero-based row number in the CSV file.
        include_voter_set (bool): Whether the header permits voter names.

    Raises:
        ValueError: Cells follow the second separator even though voter sets are excluded.
    """

    boiler_plate = (
        "This usually indicates that you are loading a csv that was not made with "
        "PreferenceProfile.to_csv()."
    )

    break_idxs = [i for i, string in enumerate(ballot_row) if string == "&"]

    if not include_voter_set and len(ballot_row[break_idxs[-1] + 1 :]) > 0:
        raise ValueError(
            (
                f"csv file is improperly formatted. Ballot in row {row_index} has a "
                f"voter set but it should not: {ballot_row[break_idxs[-1] + 1 :]} " + boiler_plate
            )
        )


def _validate_csv_ballot_row_break_idxs(ballot_row: list[str], row_index: int):
    """
    Check the separator count before interpreting the weight and voter columns.

    Args:
        ballot_row (list[str]): All cells in one ballot row.
        row_index (int): Zero-based row number in the CSV file.

    Raises:
        ValueError: The row contains fewer or more than two ``&`` separators.
    """
    boiler_plate = (
        "This usually indicates that you are loading a csv that was not made with "
        "PreferenceProfile.to_csv()."
    )
    break_idxs = [i for i, string in enumerate(ballot_row) if string == "&"]

    if len(break_idxs) != 2:
        raise ValueError(
            (
                f"csv file is improperly formatted. Ballot in row {row_index} does not have 2 &"
                f"symbols, it has {len(break_idxs)}." + boiler_plate
            )
        )
