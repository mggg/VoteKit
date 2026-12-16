import inspect
import pickle
from dataclasses import fields

import pytest
from experiment_fixtures import (
    FIXED_PREFERENCES,
    HIGH_COHESION,
    LOW_COHESION,
    STRONG_ALPHAS,
)

import votekit.elections as elections
from votekit.ballot_generator import BlocSlateConfig
from votekit.elections import fractional_transfer, random_transfer
from votekit.elections.election_types.ranking.stv.numpy_stv_base import NumpySTVBase
from votekit.experiment import ConfigParameterGrid, ElectionParameterGrid, apply_settings
from votekit.models import Election


def test_config_grid_yields_every_combination_with_sorted_keys():
    grid = ConfigParameterGrid(n_voters=[10, 20], allow_zero_support_candidates=[False, True])

    assert len(grid) == 4
    # allow_zero_support_candidates sorts first, so it varies slowest.
    assert list(grid) == [
        {"allow_zero_support_candidates": False, "n_voters": 10},
        {"allow_zero_support_candidates": False, "n_voters": 20},
        {"allow_zero_support_candidates": True, "n_voters": 10},
        {"allow_zero_support_candidates": True, "n_voters": 20},
    ]
    assert grid.keys == ["allow_zero_support_candidates", "n_voters"]


def test_nesting_follows_sorted_names_not_argument_order():
    grid = ConfigParameterGrid(n_voters=[10, 20], cohesion_mapping=[HIGH_COHESION, LOW_COHESION])
    assert grid.keys == ["cohesion_mapping", "n_voters"]
    assert list(grid)[1] == {"cohesion_mapping": HIGH_COHESION, "n_voters": 20}
    assert grid.params_grid == {
        "n_voters": [10, 20],
        "cohesion_mapping": [HIGH_COHESION, LOW_COHESION],
    }


def test_grid_can_be_iterated_more_than_once():
    grid = ConfigParameterGrid(n_voters=[10, 20])
    assert list(grid) == list(grid)


def test_make_configs_applies_each_settings_in_order(alpha_config):
    configs = ConfigParameterGrid(
        n_voters=[10, 20], allow_zero_support_candidates=[False, True]
    ).make_configs(alpha_config, rng_seed=0)
    assert [c.n_voters for c in configs] == [10, 20, 10, 20]
    assert configs[3].allow_zero_support_candidates


def test_no_settings_is_the_base_config(fixed_config):
    grid = ConfigParameterGrid()
    assert list(grid) == [{}]
    assert len(grid) == 1
    assert grid.make_configs(fixed_config) == [fixed_config]


def test_base_config_is_not_modified(alpha_config):
    before = alpha_config.copy()
    apply_settings(alpha_config, {"n_voters": 10, "cohesion_mapping": LOW_COHESION}, rng_seed=0)
    assert alpha_config == before


@pytest.mark.parametrize("key", ["cohesion_mapin", "cohesion_df"])
def test_rejects_unknown_attribute(key):
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{key}'"):
        ConfigParameterGrid(**{key: [{}]})  # type: ignore[arg-type, ty:invalid-argument-type]


def test_attributes_are_keyword_only():
    with pytest.raises(TypeError):
        ConfigParameterGrid([10, 20])  # type: ignore[misc, ty:too-many-positional-arguments]


@pytest.mark.parametrize(
    "values, error, match",
    [
        ([], ValueError, "received an empty list"),
        (10, TypeError, "must be a sequence"),
        ("10", TypeError, "must be a sequence"),
    ],
)
def test_rejects_bad_value_lists(values, error, match):
    with pytest.raises(error, match=match):
        ConfigParameterGrid(n_voters=values)


def test_rejects_both_preference_sources():
    with pytest.raises(ValueError, match="both 'preference_mapping' and 'dirichlet_alphas'"):
        ConfigParameterGrid(
            preference_mapping=[FIXED_PREFERENCES], dirichlet_alphas=[STRONG_ALPHAS]
        )


def test_preference_sources(alpha_config, fixed_config, unset_config):
    def uses_alphas(base, settings):
        return apply_settings(base, settings, rng_seed=0).read_dirichlet_alphas() is not None

    # Base alphas carry over to every config that doesn't set its own source.
    assert uses_alphas(alpha_config, {"n_voters": 10})
    # Fixed base preferences stay fixed.
    assert not uses_alphas(fixed_config, {"n_voters": 10})
    # The settings' own source wins over the base config's.
    assert uses_alphas(unset_config, {"dirichlet_alphas": STRONG_ALPHAS})
    assert not uses_alphas(unset_config, {"preference_mapping": FIXED_PREFERENCES})
    assert not uses_alphas(alpha_config, {"preference_mapping": FIXED_PREFERENCES})


def test_intervals_are_drawn_from_the_seed(alpha_config):
    def intervals(rng_seed):
        return apply_settings(alpha_config, {}, rng_seed=rng_seed).preference_df

    assert intervals(1).equals(intervals(1))
    assert not intervals(1).equals(intervals(2))


def test_fixed_preferences_ignore_the_seed(fixed_config):
    assert apply_settings(fixed_config, {}, rng_seed=1) == apply_settings(
        fixed_config, {}, rng_seed=2
    )


def test_slate_change_keeps_base_alphas(alpha_config):
    new_slates = {"A": ["A1", "A2", "A3", "A4"], "B": ["B1", "B2"]}
    config = apply_settings(alpha_config, {"slate_to_candidates": new_slates}, rng_seed=0)
    assert config.read_dirichlet_alphas() is not None
    assert list(config.preference_df.columns) == ["A1", "A2", "A3", "A4", "B1", "B2"]


@pytest.mark.parametrize(
    "settings, match",
    [
        (
            {"bloc_proportions": {"X": 1.0}, "cohesion_mapping": {"X": {"A": 0.8, "B": 0.2}}},
            "exactly the blocs",
        ),
        (
            {
                "slate_to_candidates": {"A": ["A1", "A2", "A3"], "C": ["B1", "B2"]},
                "cohesion_mapping": {"X": {"A": 0.8, "C": 0.2}, "Y": {"A": 0.3, "C": 0.7}},
            },
            "exactly the slates",
        ),
    ],
)
def test_base_alphas_must_match_new_blocs_and_slates(alpha_config, settings, match):
    with pytest.raises(ValueError, match=match):
        apply_settings(alpha_config, settings)


@pytest.mark.parametrize(
    "settings, error",
    [
        ({"n_voters": -1}, ValueError),
        ({"bloc_proportions": {"X": "a", "Y": 0.3}}, TypeError),
        # BlocSlateConfig can't add a bloc to a filled preference table.
        ({"bloc_proportions": {"X": 0.5, "Y": 0.3, "Z": 0.2}}, KeyError),
    ],
)
def test_errors_keep_their_type_and_note_the_settings(alpha_config, settings, error):
    with pytest.raises(error) as excinfo:
        apply_settings(alpha_config, settings)
    assert "Raised while applying config settings" in excinfo.value.__notes__[0]


def test_invalid_configs_are_left_to_the_generator(alpha_config, fixed_config, unset_config):
    incomplete_preferences = {
        "X": {"A": {"A1": 1.0}, "B": {"B1": 0.6, "B2": 0.4}},
        "Y": FIXED_PREFERENCES["Y"],
    }
    configs = [
        apply_settings(unset_config, {"n_voters": 10}),
        apply_settings(fixed_config, {"preference_mapping": incomplete_preferences}),
        apply_settings(
            alpha_config, {"cohesion_mapping": {"X": {"A": 1.0}, "Y": HIGH_COHESION["Y"]}}
        ),
    ]
    assert not any(config.is_valid(raise_warnings=False) for config in configs)


def test_config_to_dict_round_trips_through_pickle(alpha_config, fixed_config):
    for base in (alpha_config, fixed_config):
        rebuilt = BlocSlateConfig.from_dict(pickle.loads(pickle.dumps(base.to_dict())))
        assert rebuilt == base
    grid = ConfigParameterGrid(cohesion_mapping=[HIGH_COHESION, LOW_COHESION])
    assert list(pickle.loads(pickle.dumps(grid))) == list(grid)


def test_election_grid_yields_every_combination():
    grid = ElectionParameterGrid(n_seats=[2, 3], transfer=[fractional_transfer, random_transfer])
    assert list(grid) == [
        {"n_seats": 2, "transfer": fractional_transfer},
        {"n_seats": 2, "transfer": random_transfer},
        {"n_seats": 3, "transfer": fractional_transfer},
        {"n_seats": 3, "transfer": random_transfer},
    ]
    assert grid.keys == ["n_seats", "transfer"]
    assert list(ElectionParameterGrid()) == [{}]


@pytest.mark.parametrize("key", ["n_seat", "rng_seed", "profile"])
def test_election_grid_rejects_misspelled_and_supplied_names(key):
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{key}'"):
        ElectionParameterGrid(**{key: [1]})  # type: ignore[arg-type, ty:invalid-argument-type]


def test_election_grid_has_every_election_argument():
    # A new election argument needs a field, so it can be swept.
    arguments = set()
    for obj in vars(elections).values():
        if isinstance(obj, type) and issubclass(obj, (Election, NumpySTVBase)):
            arguments |= {
                name
                for name, parameter in inspect.signature(obj).parameters.items()
                if parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
            }
    grid_fields = {f.name for f in fields(ElectionParameterGrid) if f.init}
    assert grid_fields == arguments - {"profile", "rng_seed"}
