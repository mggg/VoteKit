"""
``VoterAttributes``: one voter and what's known about them.

A ballot's voters are a ``frozenset[VoterAttributes]``, which replaces the ``frozenset[str]`` of
voter IDs. ``VoterAttributes`` is a frozen dataclass, so it's hashable and can be a set member.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, init=False)
class VoterAttributes:
    """
    One voter: their ID and any attributes, such as their precinct,
    demographics or party affliation.
    """

    voter_id: str
    attributes: dict[str, str]
