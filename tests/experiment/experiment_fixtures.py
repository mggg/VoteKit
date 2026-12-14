"""Configs and mappings shared by the experiment harness tests."""

from typing import Any

from votekit.ballot_generator import BlocSlateConfig

SLATES = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2"]}
BLOCS = {"X": 0.7, "Y": 0.3}
HIGH_COHESION = {"X": {"A": 0.9, "B": 0.1}, "Y": {"A": 0.1, "B": 0.9}}
LOW_COHESION = {"X": {"A": 0.6, "B": 0.4}, "Y": {"A": 0.4, "B": 0.6}}
STRONG_ALPHAS = {"X": {"A": 0.5, "B": 0.5}, "Y": {"A": 0.5, "B": 0.5}}
UNIFORM_ALPHAS = {"X": {"A": 5.0, "B": 5.0}, "Y": {"A": 5.0, "B": 5.0}}
FIXED_PREFERENCES = {
    "X": {"A": {"A1": 0.5, "A2": 0.3, "A3": 0.2}, "B": {"B1": 0.6, "B2": 0.4}},
    "Y": {"A": {"A1": 0.2, "A2": 0.3, "A3": 0.5}, "B": {"B1": 0.4, "B2": 0.6}},
}


def make_config(**overrides) -> BlocSlateConfig:
    settings: dict[str, Any] = {
        "n_voters": 60,
        "slate_to_candidates": SLATES,
        "bloc_proportions": BLOCS,
        "cohesion_mapping": HIGH_COHESION,
    }
    settings.update(overrides)
    return BlocSlateConfig(**settings)
