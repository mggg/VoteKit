from functools import partial
from typing import Any, cast

import pytest
from experiment_fixtures import FIXED_PREFERENCES, make_config

from votekit.ballot_generator import (
    clustered_spacial_profile_and_positions_generator,
    ic_profile_generator,
    name_cumulative_profile_generator,
    slate_pl_profile_generator,
    spacial_profile_and_positions_generator,
)
from votekit.experiment import BLOC_SLATE_GENERATORS, STD_GENERATORS
from votekit.experiment.generators import (
    base_function,
    check_arguments,
    generate,
    profile_type,
)
from votekit.pref_profile import RankProfile, ScoreProfile


@pytest.fixture
def config():
    return make_config(n_voters=100, preference_mapping=FIXED_PREFERENCES)


def test_lookup_tables_do_not_overlap():
    assert not set(BLOC_SLATE_GENERATORS) & set(STD_GENERATORS)


def test_base_function_and_profile_type_see_through_partials():
    nested = partial(partial(ic_profile_generator, max_ballot_length=2), allow_short_ballots=True)
    assert base_function(nested) is ic_profile_generator
    assert profile_type(nested) is RankProfile
    assert profile_type(slate_pl_profile_generator) is RankProfile
    assert profile_type(name_cumulative_profile_generator) is ScoreProfile


def test_bloc_slate_generator_gets_the_config(config):
    profile = generate(slate_pl_profile_generator, config, rng_seed=0)
    assert isinstance(profile, RankProfile)
    assert profile.total_ballot_wt == 100


def test_adapter_supplies_candidates_and_n_voters(config):
    profile = generate(ic_profile_generator, config, rng_seed=3)
    assert isinstance(profile, RankProfile)
    assert profile.total_ballot_wt == 100
    assert set(profile.candidates) == {"A1", "A2", "A3", "B1", "B2"}


def test_partial_arguments_replace_adapter_values(config):
    profile = generate(partial(ic_profile_generator, number_of_ballots=7), config, rng_seed=3)
    assert isinstance(profile, RankProfile)
    assert profile.total_ballot_wt == 7


def test_positional_partial_arguments_replace_adapter_values(config):
    profile = generate(partial(ic_profile_generator, ["A", "B"]), config, rng_seed=3)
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
        Any, generate(clustered_spacial_profile_and_positions_generator, config, rng_seed=0)
    )
    assert profile.total_ballot_wt == 100
    assert len(voter_positions) == 100


def test_clustered_uses_partial_number_of_ballots(config):
    counts = {"A1": 5, "A2": 0, "A3": 0, "B1": 5, "B2": 0}
    generator = partial(clustered_spacial_profile_and_positions_generator, number_of_ballots=counts)
    profile, _, _ = cast(Any, generate(generator, config, rng_seed=0))
    assert profile.total_ballot_wt == 10


def test_spatial_generator_is_reproducible_with_default_distributions(config):
    first = cast(Any, generate(spacial_profile_and_positions_generator, config, rng_seed=11))
    second = cast(Any, generate(spacial_profile_and_positions_generator, config, rng_seed=11))
    assert first[0] == second[0]


@pytest.mark.parametrize(
    "generator, match",
    [
        (partial(ic_profile_generator, max_length=2), "unexpected keyword argument 'max_length'"),  # type: ignore[call-arg, ty:unknown-argument]
        (partial(slate_pl_profile_generator, "x"), "multiple values for argument 'config'"),  # type: ignore[arg-type, ty:invalid-argument-type]
        (partial(ic_profile_generator, ["A"], 10, 2, False, 9), "too many positional arguments"),  # type: ignore[call-arg, ty:too-many-positional-arguments]
    ],
)
def test_check_arguments_catches_signature_mistakes(config, generator, match):
    with pytest.raises(TypeError, match=match):
        check_arguments(generator, config)


def test_check_arguments_accepts_good_partials(config):
    check_arguments(partial(ic_profile_generator, ["A", "B"], max_ballot_length=1), config)
    check_arguments(partial(slate_pl_profile_generator, group_ballots=True), config)
    # The harness always supplies rng_seed, so a fixed one is replaced rather than rejected.
    check_arguments(partial(ic_profile_generator, rng_seed=5), config)
