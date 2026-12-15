from functools import partial
from typing import Any, cast

import pytest
from experiment_fixtures import FIXED_PREFERENCES, HIGH_COHESION, make_config

from votekit.ballot_generator import (
    BlocSlateConfig,
    clustered_spacial_profile_and_positions_generator,
    iac_profile_generator,
    ic_profile_generator,
    slate_pl_profile_generator,
    spacial_profile_and_positions_generator,
)
from votekit.experiment import BLOC_SLATE_GENERATORS, STD_GENERATORS
from votekit.experiment.generators import run_profile_generator
from votekit.pref_profile import RankProfile


@pytest.fixture
def config():
    return make_config(n_voters=100, preference_mapping=FIXED_PREFERENCES)


def test_lookup_tables_do_not_overlap():
    assert not set(BLOC_SLATE_GENERATORS) & set(STD_GENERATORS)


def test_nested_partials_are_called_with_every_argument(config):
    nested = partial(partial(ic_profile_generator, number_of_ballots=7), max_ballot_length=1)
    profile = run_profile_generator(nested, config, rng_seed=3)
    assert isinstance(profile, RankProfile)
    assert profile.total_ballot_wt == 7
    assert all(len(ballot.ranking or ()) == 1 for ballot in profile.ballots)


def test_bloc_slate_generator_gets_the_config(config):
    profile = run_profile_generator(slate_pl_profile_generator, config, rng_seed=0)
    assert isinstance(profile, RankProfile)
    assert profile.total_ballot_wt == 100


def test_adapter_supplies_candidates_and_n_voters(config):
    profile = run_profile_generator(ic_profile_generator, config, rng_seed=3)
    assert isinstance(profile, RankProfile)
    assert profile.total_ballot_wt == 100
    assert set(profile.candidates) == {"A1", "A2", "A3", "B1", "B2"}


def test_partial_arguments_replace_adapter_values(config):
    profile = run_profile_generator(
        partial(ic_profile_generator, number_of_ballots=7), config, rng_seed=3
    )
    assert isinstance(profile, RankProfile)
    assert profile.total_ballot_wt == 7


def test_positional_partial_arguments_replace_adapter_values(config):
    profile = run_profile_generator(partial(ic_profile_generator, ["A", "B"]), config, rng_seed=3)
    assert isinstance(profile, RankProfile)
    assert set(profile.candidates) == {"A", "B"}
    assert profile.total_ballot_wt == 100


def test_clustered_adapter_splits_voters_by_first_choice_share(config):
    counts = STD_GENERATORS[clustered_spacial_profile_and_positions_generator](config)[
        "number_of_ballots"
    ]
    # A1: 0.7 * 0.9 * 0.5 + 0.3 * 0.1 * 0.2 = 0.321 of voters, and so on.
    assert counts == {"A1": 32, "A2": 20, "A3": 14, "B1": 15, "B2": 19}

    profile, _, voter_positions = cast(
        Any,
        run_profile_generator(
            clustered_spacial_profile_and_positions_generator, config, rng_seed=0
        ),
    )
    assert profile.total_ballot_wt == 100
    assert len(voter_positions) == 100


def test_clustered_adapter_checks_the_config_is_valid():
    no_preferences = make_config(n_voters=100)
    with pytest.raises(ValueError, match="Preference mapping must be non-empty"):
        STD_GENERATORS[clustered_spacial_profile_and_positions_generator](no_preferences)


def test_clustered_rejects_cohesion_that_does_not_sum_to_one(config):
    config.cohesion_df = {"X": {"A": 0.9, "B": 0.9}, "Y": HIGH_COHESION["Y"]}
    with pytest.raises(ValueError, match="must sum to 1"):
        run_profile_generator(clustered_spacial_profile_and_positions_generator, config, rng_seed=0)


@pytest.mark.parametrize("generator", [ic_profile_generator, iac_profile_generator])
def test_ic_and_iac_run_on_an_incomplete_config_with_necessary_attributes(generator):
    incomplete = BlocSlateConfig(n_voters=50, slate_to_candidates={"A": ["A1", "A2"], "B": ["B1"]})
    assert not incomplete.is_valid(raise_warnings=False)

    profile = run_profile_generator(generator, incomplete, rng_seed=0)
    assert isinstance(profile, RankProfile)
    assert set(profile.candidates) == {"A1", "A2", "B1"}
    assert profile.total_ballot_wt == 50


def test_clustered_uses_partial_number_of_ballots(config):
    counts = {"A1": 5, "A2": 0, "A3": 0, "B1": 5, "B2": 0}
    generator = partial(clustered_spacial_profile_and_positions_generator, number_of_ballots=counts)
    profile, _, _ = cast(Any, run_profile_generator(generator, config, rng_seed=0))
    assert profile.total_ballot_wt == 10


def test_spatial_generator_is_reproducible_with_default_distributions(config):
    first = cast(
        Any, run_profile_generator(spacial_profile_and_positions_generator, config, rng_seed=11)
    )
    second = cast(
        Any, run_profile_generator(spacial_profile_and_positions_generator, config, rng_seed=11)
    )
    assert first[0] == second[0]
