from __future__ import annotations

import pickle
import urllib.request
from os import PathLike
from typing import TYPE_CHECKING

from ._output import _prepare_profile_output

if TYPE_CHECKING:
    from votekit.pref_profile.pref_profile import PreferenceProfile


def write_pickle(profile: PreferenceProfile, fpath: str | PathLike) -> None:
    """
    Save a profile and its subclass state to a pickle file.

    Args:
        profile (PreferenceProfile): Profile to serialize.
        fpath (str | PathLike): Destination file.

    Raises:
        ValueError: The path is empty or points to a nonregular file.
    """
    if fpath == "":
        raise ValueError("File path must be provided.")

    with _prepare_profile_output(fpath) as (temporary, destination):
        with temporary.open("wb") as file:
            pickle.dump(profile, file)

        temporary.replace(destination)


def read_pickle_from_path_or_url(fpath: str | PathLike) -> PreferenceProfile:
    """
    Deserialize a trusted local or remote pickle and check the resulting object type.

    Unpickling can execute code before the type check. The check only establishes that the decoded
    object is a preference profile.

    Args:
        fpath (str | PathLike): Strings beginning with ``http://``, ``https://``, ``ftp://``, or
            ``file:`` are URLs. Other strings and all path objects denote local files.

    Returns:
        PreferenceProfile: The stored profile, including its concrete class and subclass state.

    Raises:
        FileNotFoundError: The local file does not exist.
        ValueError: The decoded object is not a preference profile.
    """
    from votekit.pref_profile.pref_profile import PreferenceProfile

    if isinstance(fpath, str) and fpath.lower().startswith(
        ("http://", "https://", "ftp://", "file:")
    ):
        with urllib.request.urlopen(fpath) as response:
            profile = pickle.loads(response.read())
    else:
        with open(fpath, "rb") as file:
            profile = pickle.load(file)

    if not isinstance(profile, PreferenceProfile):
        raise ValueError(
            f"Expected a PreferenceProfile in the pickle, got {type(profile).__name__}."
        )

    return profile
