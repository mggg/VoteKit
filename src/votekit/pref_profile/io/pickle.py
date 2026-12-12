from __future__ import annotations

import os
import pickle
import urllib.request
from os import PathLike
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from votekit.pref_profile.pref_profile import PreferenceProfile


def write_pickle(profile: PreferenceProfile, fpath: str | PathLike) -> None:
    """
    Save a profile and its subclass state to a pickle file.

    Args:
        profile (PreferenceProfile): Profile to serialize.
        fpath (str | PathLike): Destination file.

    Raises:
        ValueError: The path is empty.
    """
    if fpath == "":
        raise ValueError("File path must be provided.")

    with open(str(fpath), "wb") as file:
        pickle.dump(profile, file)


def read_pickle(fpath: str | PathLike) -> PreferenceProfile:
    """
    Load a profile from a trusted pickle file or URL.

    Args:
        fpath (str | PathLike): Local file or URL.

    Returns:
        PreferenceProfile: Profile of the type stored in the pickle.

    Raises:
        AssertionError: The stored object is not a profile.
    """
    from votekit.pref_profile.pref_profile import PreferenceProfile

    path = str(fpath)
    if os.path.isfile(path):
        with open(path, "rb") as file:
            data = pickle.load(file)
    else:
        with urllib.request.urlopen(path) as response:
            data = pickle.loads(response.read())

    assert isinstance(data, PreferenceProfile)
    return data
