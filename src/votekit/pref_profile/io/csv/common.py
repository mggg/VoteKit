from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from os import PathLike
from typing import TYPE_CHECKING

from votekit._df_schema import VOTER_SET_COLUMN, WEIGHT_COLUMN
from votekit.ballot import Ballot
from votekit.exceptions import ProfileError
from votekit.types import Candidate

if TYPE_CHECKING:
    from votekit.pref_profile.pref_profile import RankProfile, ScoreProfile


def _validate_export(
    profile: RankProfile | ScoreProfile, fpath: str | PathLike | None, profile_type: str
) -> None:
    if fpath is not None and str(fpath) == "":
        raise ValueError("File path must be provided.")

    if not profile.ballots:
        raise ProfileError("Cannot write a profile with no ballots to a csv.")

    if profile._matrix.voter_weight_data.has_fraction_weights:
        raise ValueError(
            f"{profile_type} CSV does not support rational weights. Convert a copied profile "
            "to float first if a lossy export is acceptable."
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


def _ballot_suffix(ballot: Ballot, include_voter_set: bool, weight_precision: int) -> list[object]:
    cells: list[object] = ["&", round(ballot.weight, weight_precision), "&"]
    if include_voter_set:
        cells.extend(sorted(ballot.voter_set))

    return cells


def _write_rows(rows: Sequence[Sequence[object]], fpath: str | PathLike | None) -> str | None:
    if fpath is None:
        buffer = io.StringIO(newline="")
        csv.writer(buffer).writerows(rows)
        return buffer.getvalue()

    with open(str(fpath), "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)

    return None


def _read_rows(fpath: str | PathLike) -> list[list[str]]:
    with open(str(fpath), "r") as file:
        return list(csv.reader(file))


VALID_TYPE_MAP = {"str": str, "int": int}


def _validate_csv_ballot_weight(
    ballot_row: list[str],
    row_index: int,
):
    """
    Validate that the ballot weight is formatted correctly.

    Args:
        ballot_row (list[str]): A ballot row.
        row_index (int): The index of the row in the csv, 0-indexed.

    Raises:
        ValueError: If the ballot weight is improperly formatted for VoteKit.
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
    Validate that the ballot voter set is formatted correctly.

    Args:
        ballot_row (list[str]): A ballot row.
        row_index (int): The index of the row in the csv, 0-indexed.
        include_voter_set (bool): Whether or not there is a voter set.

    Raises:
        ValueError: If the ballot voter set is improperly formatted for VoteKit.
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
    Validate that the ballot number of & symbols in each row is correct.

    Args:
        ballot_row (list[str]): A ballot row.
        row_index (int): The index of the row in the csv, 0-indexed.

    Raises:
        ValueError: If the ballot row is improperly formatted for VoteKit.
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
