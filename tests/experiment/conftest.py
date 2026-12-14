import pytest
from experiment_fixtures import FIXED_PREFERENCES, STRONG_ALPHAS, make_config

from votekit.ballot_generator import BlocSlateConfig


@pytest.fixture
def alpha_config() -> BlocSlateConfig:
    config = make_config()
    config.set_dirichlet_alphas(STRONG_ALPHAS, rng_seed=0)
    return config


@pytest.fixture
def fixed_config() -> BlocSlateConfig:
    return make_config(preference_mapping=FIXED_PREFERENCES)


@pytest.fixture
def unset_config() -> BlocSlateConfig:
    return make_config()
