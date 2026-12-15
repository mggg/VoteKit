from __future__ import annotations

import shutil
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from votekit.pref_profile import RankProfile, ScoreProfile

ProfileFormat = Literal["csv", "pickle"]
_PROFILE_FILENAMES: dict[str, str] = {"csv": "profile.csv", "pickle": "profile.pkl"}


@dataclass(frozen=True)
class SaveSettings:
    """
    Where and how a sweep saves its run folder.

    Args:
        experiment_name (str): Name of the run folder.
        path (str | PathLike): Parent folder for the run.
        profile_format (ProfileFormat): ``"csv"`` or ``"pickle"``. Defaults to ``"csv"``.
        zip_profiles (bool): Zip ``profiles/`` into ``profiles.zip`` when the sweep finishes.
            Defaults to False.
        overwrite (bool): Replace an existing run folder. Defaults to False, which raises if the
            folder exists.

    Raises:
        ValueError: If ``experiment_name`` is empty or a path, or ``profile_format`` isn't
            supported.
    """

    experiment_name: str
    path: str | PathLike
    profile_format: ProfileFormat = "csv"
    zip_profiles: bool = False
    overwrite: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_name, str) or not self.experiment_name.strip():
            raise ValueError("experiment_name must be a non-empty string.")
        if Path(self.experiment_name).name != self.experiment_name:
            raise ValueError(
                f"experiment_name ({self.experiment_name!r}) must be a folder name, not a path. "
                "Put parent folders in path."
            )
        if self.profile_format not in _PROFILE_FILENAMES:
            raise ValueError(
                f"profile_format ({self.profile_format!r}) must be one of "
                f"{list(_PROFILE_FILENAMES)}."
            )

    @property
    def run_dir(self) -> Path:
        """The run folder, ``path / experiment_name``."""
        return Path(self.path) / self.experiment_name


def convert_to_json_format(value: object) -> object:
    """
    Replace value with a  JSON-friendly stand-in to be saved to json.

    Function callables will be replaced with their name, DataFrames as nested dicts, NumPy values
    as Python values. Used as ``json.dumps(..., default=convert_to_json_format)``.

    Args:
        value (object): Variable to get JSON representation of.

    Returns:
        object: JSON-friendly representation of the input value.
    """
    if isinstance(value, pd.DataFrame):
        return {
            str(row): {str(col): v for col, v in values.items()}
            for row, values in value.to_dict(orient="index").items()
        }
    if isinstance(value, pd.Series):
        return {str(key): v for key, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if callable(value):
        return getattr(value, "__name__", repr(value))
    return repr(value)


def write_profile(
    profile_dir: Path,
    profile: RankProfile | ScoreProfile,
    preference_df: pd.DataFrame,
    profile_format: ProfileFormat,
) -> None:
    """
    Write one profile folder: the profile and the config's preference intervals.

    Args:
        profile_dir (Path): Where to save the profile.
        profile (RankProfile | ScoreProfile): Profile to save.
        preference_df (pd.DataFrame): Preference interval dataframe to save as this can be
            resampled.
        profile_format (ProfileFormat): How to save the profile, either as a csv or pickle file.
    """
    profile_dir.mkdir()
    profile_path = profile_dir / _PROFILE_FILENAMES[profile_format]
    if profile_format == "csv":
        profile.to_csv(profile_path)
    else:
        profile.to_pickle(profile_path)

    preference_df.to_csv(profile_dir / "preference_df.csv")


def append_results_to_csv(run_dir: Path, results_df: pd.DataFrame) -> None:
    """
    Append rows to ``results.csv``, so finished work survives a crash.

    Args:
        run_dir (Path): Where to save the results.csv of the sweep.
        results_df (pd.DataFrame): results to append to the results.csv.
    """
    results_path = run_dir / "results.csv"
    write_header = not results_path.exists()
    results_df.to_csv(results_path, mode="a", header=write_header, index=False)


def zip_profiles(run_dir: Path) -> None:
    """
    Zip ``profiles/`` into ``profiles.zip`` and remove the folder.
    """
    shutil.make_archive(str(run_dir / "profiles"), "zip", root_dir=run_dir, base_dir="profiles")
    shutil.rmtree(run_dir / "profiles")
