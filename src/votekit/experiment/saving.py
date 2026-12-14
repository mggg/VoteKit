"""
Where and how a sweep saves its run folder.

The run folder is flat. Every profile gets its own folder in ``profiles/``, named by its
config, iteration, and generator::

    <path>/<experiment_name>/
    ├── settings.json          Readable record of the sweep: seed, settings, generators, methods
    ├── sweep.pkl              The sweep's inputs, used by reproduce_profile()
    ├── results.csv            One row per election run, with its config's swept settings
    └── profiles/              profiles.zip when zip_profiles=True
        ├── config_0000_iter_0000_gen_00_slate_pl/
        │   ├── profile.csv            profile.pkl when profile_format="pickle"
        │   └── preference_df.csv      The config's preference intervals for this iteration
        └── config_0000_iter_0000_gen_01_spacial/
            ├── profile.csv
            ├── preference_df.csv
            ├── candidate_positions.json   Spatial generators that return positions
            └── voter_positions.npy

A profile's ID is its folder name, so ``profiles/config_0003_*`` finds every profile of config 3
and ``profiles/*_gen_01_*`` every profile of generator 1.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Literal, cast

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


def table_cell(value: object) -> object:
    """
    A value for a CSV cell: scalars as they are, functions by name, DataFrames and Series as
    JSON of their dicts, and anything else as JSON.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, pd.DataFrame):
        return json.dumps(value.to_dict(orient="index"))
    if isinstance(value, pd.Series):
        return json.dumps(value.to_dict())
    if callable(value):
        return getattr(value, "__name__", repr(value))
    return json.dumps(value, default=str)


def write_json(path: Path, payload: object) -> None:
    """Write JSON. Anything JSON can't encode is written as its ``str``."""
    path.write_text(json.dumps(payload, indent=2, default=str))


def write_profile(
    profile_dir: Path,
    profile: RankProfile | ScoreProfile,
    positions: tuple[object, ...],
    preference_df: pd.DataFrame,
    profile_format: ProfileFormat,
) -> None:
    """
    Write one profile folder: the profile, the config's intervals, and any positions.

    ``positions`` is ``(candidate_positions, voter_positions)`` for spatial generators that
    return them, and ``()`` otherwise.
    """
    profile_dir.mkdir()
    profile_path = profile_dir / _PROFILE_FILENAMES[profile_format]
    if profile_format == "csv":
        profile.to_csv(profile_path)
    else:
        profile.to_pickle(profile_path)

    preference_df.to_csv(profile_dir / "preference_df.csv")
    if positions:
        candidate_positions, voter_positions = positions
        positions_by_candidate = cast(Mapping[object, object], candidate_positions)
        write_json(
            profile_dir / "candidate_positions.json",
            {
                str(candidate): np.asarray(position).tolist()
                for candidate, position in positions_by_candidate.items()
            },
        )
        np.save(profile_dir / "voter_positions.npy", np.asarray(voter_positions))


def append_results(run_dir: Path, results_df: pd.DataFrame) -> None:
    """Append rows to ``results.csv``, so finished work survives a crash."""
    results_path = run_dir / "results.csv"
    write_header = not results_path.exists()
    results_df.to_csv(results_path, mode="a", header=write_header, index=False)


def zip_profiles(run_dir: Path) -> None:
    """Zip ``profiles/`` into ``profiles.zip`` and remove the folder."""
    shutil.make_archive(str(run_dir / "profiles"), "zip", root_dir=run_dir, base_dir="profiles")
    shutil.rmtree(run_dir / "profiles")
