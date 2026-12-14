import pickle

import pytest
from experiment_fixtures import (
    FIXED_PREFERENCES,
    HIGH_COHESION,
    LOW_COHESION,
    STRONG_ALPHAS,
)

from votekit.elections import fractional_transfer, random_transfer
from votekit.experiment import ConfigParameters, ElectionParameters, apply_settings
from votekit.experiment.parameters import config_from_settings, config_settings


def test_config_params_list_settings_with_first_attribute_slowest():
    params = ConfigParameters(n_voters=[10, 20], allow_zero_support_candidates=[False, True])

    assert len(params.settings) == 4
    assert params.settings == [
        {"n_voters": 10, "allow_zero_support_candidates": False},
        {"n_voters": 10, "allow_zero_support_candidates": True},
        {"n_voters": 20, "allow_zero_support_candidates": False},
        {"n_voters": 20, "allow_zero_support_candidates": True},
    ]
    assert params.keys == ["n_voters", "allow_zero_support_candidates"]


def test_make_configs_applies_each_settings_in_order(alpha_config):
    configs = ConfigParameters(
        n_voters=[10, 20], allow_zero_support_candidates=[False, True]
    ).make_configs(alpha_config)
    assert [c.n_voters for c in configs] == [10, 10, 20, 20]
    assert configs[3].allow_zero_support_candidates


def test_nesting_follows_attribute_order_not_argument_order():
    params = ConfigParameters(cohesion_mapping=[HIGH_COHESION, LOW_COHESION], n_voters=[10, 20])
    assert params.keys == ["n_voters", "cohesion_mapping"]
    assert params.settings[1] == {"n_voters": 10, "cohesion_mapping": LOW_COHESION}
    assert params.param_grid == {
        "n_voters": [10, 20],
        "cohesion_mapping": [HIGH_COHESION, LOW_COHESION],
    }


def test_no_settings_is_the_base_config(alpha_config):
    params = ConfigParameters()
    assert params.settings == [{}]
    assert params.make_configs(alpha_config) == [alpha_config]


def test_base_config_is_not_modified(alpha_config):
    before = alpha_config.copy()
    apply_settings(alpha_config, {"n_voters": 10, "cohesion_mapping": LOW_COHESION})
    assert alpha_config == before


def test_base_config_must_be_a_config():
    with pytest.raises(TypeError, match="must be a BlocSlateConfig"):
        ConfigParameters(n_voters=[10]).make_configs({"n_voters": 10})  # type: ignore[arg-type, ty:invalid-argument-type]


@pytest.mark.parametrize("key", ["cohesion_mapin", "cohesion_df"])
def test_rejects_unknown_attribute(key):
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{key}'"):
        ConfigParameters(**{key: [{}]})  # type: ignore[arg-type, ty:invalid-argument-type]


def test_attributes_are_keyword_only():
    with pytest.raises(TypeError):
        ConfigParameters([10, 20])  # type: ignore[misc, ty:too-many-positional-arguments]


@pytest.mark.parametrize(
    "values, error, match",
    [
        ([], ValueError, "is empty"),
        (10, TypeError, "must be a list of values"),
        ("10", TypeError, "must be a list of values"),
    ],
)
def test_rejects_bad_value_lists(values, error, match):
    with pytest.raises(error, match=match):
        ConfigParameters(n_voters=values)


def test_rejects_both_preference_sources():
    with pytest.raises(ValueError, match="both 'preference_mapping' and 'dirichlet_alphas'"):
        ConfigParameters(preference_mapping=[FIXED_PREFERENCES], dirichlet_alphas=[STRONG_ALPHAS])


def test_preference_sources(alpha_config, fixed_config, unset_config):
    def uses_alphas(base, settings):
        return apply_settings(base, settings).read_dirichlet_alphas() is not None

    # Base alphas carry over to every config that doesn't set its own source.
    assert uses_alphas(alpha_config, {"n_voters": 10})
    # Fixed base preferences stay fixed.
    assert not uses_alphas(fixed_config, {"n_voters": 10})
    # The settings' own source wins over the base config's.
    assert uses_alphas(unset_config, {"dirichlet_alphas": STRONG_ALPHAS})
    assert not uses_alphas(unset_config, {"preference_mapping": FIXED_PREFERENCES})
    assert not uses_alphas(alpha_config, {"preference_mapping": FIXED_PREFERENCES})


def test_unset_base_without_source_raises(unset_config):
    with pytest.raises(ValueError, match="has no preferences"):
        ConfigParameters(n_voters=[10]).make_configs(unset_config)


def test_slate_change_keeps_base_alphas(alpha_config):
    new_slates = {"A": ["A1", "A2", "A3", "A4"], "B": ["B1", "B2"]}
    config = apply_settings(alpha_config, {"slate_to_candidates": new_slates})
    assert config.read_dirichlet_alphas() is not None
    assert list(config.preference_df.columns) == ["A1", "A2", "A3", "A4", "B1", "B2"]


def test_dropping_a_bloc_keeps_remaining_alphas(alpha_config):
    config = apply_settings(
        alpha_config,
        {"bloc_proportions": {"X": 1.0}, "cohesion_mapping": {"X": {"A": 0.8, "B": 0.2}}},
    )
    alphas = config.read_dirichlet_alphas()
    assert alphas is not None
    assert list(alphas.index) == ["X"]


def test_new_slate_without_alphas_raises(alpha_config):
    new_slates = {"A": ["A1", "A2", "A3"], "C": ["B1", "B2"]}
    new_cohesion = {"X": {"A": 0.8, "C": 0.2}, "Y": {"A": 0.3, "C": 0.7}}
    with pytest.raises(ValueError, match="Sweep 'dirichlet_alphas'"):
        apply_settings(
            alpha_config, {"slate_to_candidates": new_slates, "cohesion_mapping": new_cohesion}
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"bloc_proportions": [{"X": 0.5, "Y": 0.3, "Z": 0.2}]},
        {"cohesion_mapping": [{"X": {"A": 0.8, "B": 0.2}}]},
        {"cohesion_mapping": [{"X": {"A": 1.0}, "Y": {"A": 0.3, "B": 0.7}}]},
    ],
)
def test_incomplete_settings_raise_with_config_id(alpha_config, settings):
    params = ConfigParameters(n_voters=[10], **settings)
    with pytest.raises(ValueError, match="Config 0 .* is not a valid config"):
        params.make_configs(alpha_config)


def test_incomplete_preference_mapping_raises(fixed_config):
    incomplete = {"X": {"A": {"A1": 1.0}, "B": {"B1": 0.6, "B2": 0.4}}, "Y": FIXED_PREFERENCES["Y"]}
    with pytest.raises(ValueError, match="Config 0"):
        ConfigParameters(preference_mapping=[incomplete]).make_configs(fixed_config)


def test_config_settings_round_trip_through_pickle(alpha_config, fixed_config):
    for base in (alpha_config, fixed_config):
        rebuilt = config_from_settings(pickle.loads(pickle.dumps(config_settings(base))))
        assert (rebuilt.read_dirichlet_alphas() is None) == (base.read_dirichlet_alphas() is None)
        if base.read_dirichlet_alphas() is None:
            assert rebuilt == base
    params = ConfigParameters(cohesion_mapping=[HIGH_COHESION, LOW_COHESION])
    assert pickle.loads(pickle.dumps(params)).settings == params.settings


def test_election_settings_are_every_combination():
    params = ElectionParameters(
        {"n_seats": [2, 3], "transfer": [fractional_transfer, random_transfer]}
    )
    assert params.settings == [
        {"n_seats": 2, "transfer": fractional_transfer},
        {"n_seats": 2, "transfer": random_transfer},
        {"n_seats": 3, "transfer": fractional_transfer},
        {"n_seats": 3, "transfer": random_transfer},
    ]
    assert params.keys == ["n_seats", "transfer"]
    assert ElectionParameters().settings == [{}]


def test_election_list_of_dicts_concatenates():
    params = ElectionParameters([{"n_seats": [2]}, {"n_seats": [3], "tiebreak": ["random"]}])
    assert params.settings == [{"n_seats": 2}, {"n_seats": 3, "tiebreak": "random"}]


def test_rejects_reserved_keys():
    with pytest.raises(ValueError, match="rng_seed"):
        ElectionParameters({"rng_seed": [1]})
