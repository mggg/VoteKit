import json
import re
import zipfile
from functools import partial
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from experiment_fixtures import HIGH_COHESION, LOW_COHESION, STRONG_ALPHAS, UNIFORM_ALPHAS

from votekit.ballot_generator import (
    clustered_spacial_profile_and_positions_generator,
    ic_profile_generator,
    name_bt_profile_generator_using_mcmc,
    name_cumulative_profile_generator,
    slate_bt_profile_generator,
    slate_pl_profile_generator,
    spacial_profile_and_positions_generator,
)
from votekit.elections import (
    STV,
    Borda,
    Cumulative,
    DominatingSets,
    FastSTV,
    Plurality,
    fractional_transfer,
    random_transfer,
)
from votekit.experiment import (
    ConfigParameters,
    ElectionParameters,
    SaveSettings,
    reproduce_profile,
    sweep,
)
from votekit.experiment.sweep_utils import PROFILE_KEY, next_seed, run_elections
from votekit.pref_profile import RankProfile

CONFIG_GRID = {
    "cohesion_mapping": [HIGH_COHESION, LOW_COHESION],
    "dirichlet_alphas": [STRONG_ALPHAS, UNIFORM_ALPHAS],
}
ELECTION_GRID = {"n_seats": [1, 2], "transfer": [fractional_transfer, random_transfer]}


def small_sweep(
    base,
    save_settings=None,
    rng_seed: Any = 42,
    config_grid: Any = CONFIG_GRID,
    election_grid: Any = ELECTION_GRID,
    **overrides,
) -> pd.DataFrame:
    settings: dict[str, Any] = {
        "generators": [slate_pl_profile_generator, slate_bt_profile_generator],
        "election_methods": [STV, Borda],
        "n_iterations": 2,
    }
    settings.update(overrides)
    return sweep(
        base,
        config_params=ConfigParameters(**config_grid),
        election_params=ElectionParameters(election_grid),
        save_settings=save_settings,
        rng_seed=rng_seed,
        **settings,
    )


def saved_profile(run_dir, profile_id) -> RankProfile:
    return RankProfile.from_csv(run_dir / "profiles" / profile_id / "profile.csv")


def test_end_to_end_row_counts_and_columns(alpha_config):
    results_df = small_sweep(alpha_config)

    # 4 configs x 2 iterations x 2 generators x 2 methods x 4 election settings
    assert len(results_df) == 4 * 2 * 2 * 2 * 4
    assert list(results_df.columns) == [
        "profile_id",
        "config_id",
        "dirichlet_alphas",
        "cohesion_mapping",
        "iteration",
        "generator",
        "election_method",
        "n_seats",
        "transfer",
        "error",
        "winners",
    ]
    last = results_df.iloc[-1]
    assert last["profile_id"] == "config_0003_iter_0001_gen_01_slate_bt"
    assert (last["config_id"], last["iteration"], last["generator"]) == (3, 1, "gen_01_slate_bt")
    assert json.loads(last["cohesion_mapping"]) == LOW_COHESION
    assert json.loads(last["dirichlet_alphas"]) == UNIFORM_ALPHAS
    # Borda doesn't take transfer, but accepts **kwargs and ignores it.
    borda = results_df[results_df["election_method"] == "Borda"]
    assert (borda["error"] == "").all()
    assert set(borda["transfer"]) == {"fractional_transfer", "random_transfer"}


def test_runs_in_config_iteration_generator_method_order(alpha_config):
    results_df = small_sweep(alpha_config, election_grid={"n_seats": [1]})
    order = results_df[["config_id", "iteration", "generator", "election_method"]]
    expected = [
        (config_id, iteration, generator, method)
        for config_id in range(4)
        for iteration in range(2)
        for generator in ["gen_00_slate_pl", "gen_01_slate_bt"]
        for method in ["STV", "Borda"]
    ]
    assert list(order.itertuples(index=False, name=None)) == expected


def test_no_config_params_runs_the_base_config(alpha_config):
    results_df = sweep(
        alpha_config, generators=[slate_pl_profile_generator], election_methods=[Borda]
    )
    assert list(results_df["config_id"].unique()) == [0]
    assert list(results_df.columns) == [
        "profile_id",
        "config_id",
        "iteration",
        "generator",
        "election_method",
        "error",
        "winners",
    ]


def test_same_seed_gives_same_results(alpha_config):
    first = small_sweep(alpha_config, rng_seed=3)
    second = small_sweep(alpha_config, rng_seed=np.int64(3))
    different = small_sweep(alpha_config, rng_seed=4)

    pd.testing.assert_frame_equal(first, second)
    assert not first["winners"].equals(different["winners"])


def test_elections_are_paired_on_one_profile(alpha_config):
    results_df = small_sweep(alpha_config, generators=[slate_pl_profile_generator])
    rows_per_profile = results_df.groupby("profile_id")["election_method"].agg(list)
    assert all(methods == ["STV"] * 4 + ["Borda"] * 4 for methods in rows_per_profile)


@pytest.mark.parametrize("resample_alphas", [False, True])
def test_intervals_depend_on_iteration_not_config(alpha_config, tmp_path, resample_alphas):
    small_sweep(
        alpha_config,
        SaveSettings("run", tmp_path),
        config_grid={"n_voters": [30, 60], "bloc_proportions": [{"X": 0.5, "Y": 0.5}]},
        resample_alphas=resample_alphas,
        generators=[slate_pl_profile_generator],
    )
    intervals = {
        (c, i): pd.read_csv(
            tmp_path
            / "run"
            / "profiles"
            / f"config_000{c}_iter_000{i}_gen_00_slate_pl"
            / "preference_df.csv",
            index_col=0,
        )
        for c in range(2)
        for i in range(2)
    }
    # Every config at an iteration gets the same intervals.
    pd.testing.assert_frame_equal(intervals[0, 1], intervals[1, 1])
    # Iterations differ only when resampling.
    assert intervals[0, 0].equals(intervals[0, 1]) is not resample_alphas


def test_generator_seeds_are_shared_across_configs(fixed_config, tmp_path):
    # allow_zero_support_candidates doesn't change generation, so both configs make the same
    # ballots at each iteration, and different ballots at different iterations.
    small_sweep(
        fixed_config,
        SaveSettings("run", tmp_path),
        config_grid={"allow_zero_support_candidates": [False, True]},
        generators=[slate_pl_profile_generator],
    )
    run_dir = tmp_path / "run"
    first_config = saved_profile(run_dir, "config_0000_iter_0001_gen_00_slate_pl")
    assert first_config == saved_profile(run_dir, "config_0001_iter_0001_gen_00_slate_pl")
    assert first_config != saved_profile(run_dir, "config_0000_iter_0000_gen_00_slate_pl")


def test_std_generators_run_from_the_config(alpha_config):
    results_df = small_sweep(
        alpha_config,
        generators=[ic_profile_generator, clustered_spacial_profile_and_positions_generator],
        election_methods=[Plurality],
        election_grid={"tiebreak": ["random"]},
        n_iterations=1,
    )
    assert (results_df["error"] == "").all()
    assert list(results_df["generator"].unique()) == [
        "gen_00_ic",
        "gen_01_clustered_spacial",
    ]


def test_election_errors_are_recorded_not_raised(alpha_config):
    results_df = small_sweep(
        alpha_config,
        election_methods=[Plurality],
        election_grid={"n_seats": [1, 99], "tiebreak": ["random"]},
    )
    failed = results_df["error"] != ""
    assert not failed[results_df["n_seats"] == 1].any()
    assert failed[results_df["n_seats"] == 99].all()


def test_method_without_kwargs_fails_on_parameters_it_does_not_take(alpha_config):
    results_df = small_sweep(
        alpha_config,
        election_methods=[Plurality, DominatingSets],
        election_grid={"n_seats": [1], "tiebreak": ["random"]},
        n_iterations=1,
    )
    errors = results_df.set_index("election_method")["error"]
    assert (errors["Plurality"] == "").all()
    assert errors["DominatingSets"].str.contains("unexpected keyword argument").all()


def test_profile_type_mismatch_is_an_error(alpha_config):
    results_df = small_sweep(
        alpha_config,
        config_grid={},
        election_grid={},
        generators=[slate_pl_profile_generator, name_cumulative_profile_generator],
        election_methods=[Plurality, Cumulative],
        n_iterations=1,
    )
    by_pair = results_df.set_index(["generator", "election_method"])["error"]
    assert by_pair["gen_00_slate_pl", "Cumulative"] == (
        "Cumulative takes ScoreProfile; this generator makes RankProfile."
    )
    assert by_pair["gen_01_name_cumulative", "Plurality"].startswith("Plurality takes RankProfile")
    assert by_pair["gen_00_slate_pl", "Plurality"] == ""


def test_generator_matching_no_method_raises(alpha_config):
    with pytest.raises(ValueError, match="none of the election methods"):
        small_sweep(alpha_config, generators=[name_cumulative_profile_generator])


def test_value_a_method_cannot_use_fails_its_run(alpha_config):
    # STV takes transfer functions and FastSTV takes strings.
    results_df = small_sweep(
        alpha_config,
        config_grid={},
        election_methods=[STV, FastSTV],
        election_grid={"n_seats": [2], "transfer": ["fractional"]},
        n_iterations=1,
    )
    errors = results_df.set_index("election_method")["error"]
    assert (errors["STV"] != "").all()
    assert (errors["FastSTV"] == "").all()


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"n_iterations": 0}, ValueError),
        ({"election_methods": ["STV"]}, TypeError),
        ({"election_methods": [dict]}, TypeError),
        ({"resample_alphas": "yes"}, TypeError),
        ({"rng_seed": -1}, ValueError),
        ({"rng_seed": "1"}, TypeError),
        ({"rng_seed": True}, TypeError),
    ],
)
def test_bad_arguments_raise(alpha_config, overrides, error):
    with pytest.raises(error):
        small_sweep(alpha_config, **overrides)


def test_base_config_must_be_a_config():
    with pytest.raises(TypeError, match="must be a BlocSlateConfig"):
        sweep({"n_voters": 10}, generators=[slate_pl_profile_generator], election_methods=[STV])  # type: ignore[arg-type, ty:invalid-argument-type]


def test_parameters_must_be_parameter_objects(alpha_config):
    with pytest.raises(TypeError, match="config_params must be a ConfigParameters"):
        sweep(alpha_config, {"n_voters": [10]}, generators=[slate_pl_profile_generator])  # type: ignore[arg-type, ty:invalid-argument-type]
    with pytest.raises(TypeError, match="election_params must be an ElectionParameters"):
        sweep(
            alpha_config,
            generators=[slate_pl_profile_generator],
            election_params={"n_seats": [1]},  # type: ignore[arg-type, ty:invalid-argument-type]
        )


def test_failed_generator_fails_only_its_rows(alpha_config, tmp_path):
    results_df = small_sweep(
        alpha_config,
        SaveSettings("run", tmp_path),
        # chain_length can only be checked by running the generator.
        generators=[
            partial(name_bt_profile_generator_using_mcmc, chain_length=1),
            slate_pl_profile_generator,
        ],
        n_iterations=1,
    )
    errors = results_df.set_index("generator")["error"]
    assert errors["gen_00_name_bt_using_mcmc"].str.startswith("Generator failed.").all()
    assert (errors["gen_01_slate_pl"] == "").any()

    profile_folders = [p.name for p in (tmp_path / "run" / "profiles").iterdir()]
    assert len(profile_folders) == 4
    assert all("gen_01_slate_pl" in name for name in profile_folders)


def test_bad_generator_arguments_raise_before_running(alpha_config, tmp_path):
    with pytest.raises(TypeError, match="gen_01_ic can't be called from a config"):
        small_sweep(
            alpha_config,
            SaveSettings("run", tmp_path),
            generators=[slate_pl_profile_generator, partial(ic_profile_generator, max_length=2)],  # type: ignore[call-arg, ty:unknown-argument]
        )
    assert not (tmp_path / "run").exists()


def test_unsupported_generator_raises(alpha_config):
    with pytest.raises(ValueError, match="is not a supported generator"):
        small_sweep(alpha_config, generators=[lambda config, rng_seed=None: None])


def test_resample_without_alphas_raises(fixed_config):
    with pytest.raises(ValueError, match="no config draws its intervals"):
        sweep(
            fixed_config,
            resample_alphas=True,
            generators=[slate_pl_profile_generator],
            election_methods=[STV],
        )


def test_saved_layout_is_flat(alpha_config, tmp_path):
    save_settings = SaveSettings("run", tmp_path)
    results_df = small_sweep(alpha_config, save_settings)
    run_dir = tmp_path / "run"

    assert save_settings.run_dir == run_dir
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "profiles",
        "results.csv",
        "settings.json",
        "sweep.pkl",
    ]
    profile_ids = sorted(p.name for p in (run_dir / "profiles").iterdir())
    assert profile_ids == sorted(results_df["profile_id"].unique())
    assert len(profile_ids) == 4 * 2 * 2
    for name in ("profile.csv", "preference_df.csv"):
        assert (run_dir / "profiles" / profile_ids[0] / name).is_file()

    settings = json.loads((run_dir / "settings.json").read_text())
    assert settings["root_seed"] == 42
    assert settings["generators"][1] == {
        "name": "gen_01_slate_bt",
        "function": "slate_bt_profile_generator",
        "args": [],
        "keywords": {},
    }
    assert settings["config_params"]["cohesion_mapping"] == [HIGH_COHESION, LOW_COHESION]
    assert settings["election_params"]["transfer"] == [
        "fractional_transfer",
        "random_transfer",
    ]


def test_saved_results_match_memory(alpha_config, tmp_path):
    save_settings = SaveSettings("run", tmp_path)
    results_df = small_sweep(alpha_config, save_settings)
    loaded = pd.read_csv(save_settings.run_dir / "results.csv")

    pd.testing.assert_frame_equal(loaded.fillna(""), results_df.fillna(""), check_dtype=False)


def test_existing_run_folder_raises_before_work(alpha_config, tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        small_sweep(alpha_config, SaveSettings("run", tmp_path))
    assert list((tmp_path / "run").iterdir()) == []


def test_overwrite_replaces_run_folder(alpha_config, tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "stale.txt").write_text("old")
    small_sweep(alpha_config, SaveSettings("run", tmp_path, overwrite=True), n_iterations=1)
    assert not (tmp_path / "run" / "stale.txt").exists()


def test_unpicklable_inputs_raise_before_writing(alpha_config, tmp_path):
    with pytest.raises(TypeError, match="must be picklable"):
        small_sweep(
            alpha_config,
            SaveSettings("run", tmp_path),
            election_grid={"transfer": [lambda *args: None]},
        )
    assert not (tmp_path / "run").exists()


def test_zip_profiles(alpha_config, tmp_path):
    small_sweep(alpha_config, SaveSettings("run", tmp_path, zip_profiles=True))
    run_dir = tmp_path / "run"

    assert not (run_dir / "profiles").exists()
    with zipfile.ZipFile(run_dir / "profiles.zip") as archive:
        assert "profiles/config_0001_iter_0000_gen_00_slate_pl/profile.csv" in archive.namelist()


PROFILE_IDS = ["config_0000_iter_0000_gen_00_slate_pl", "config_0003_iter_0001_gen_01_slate_bt"]


@pytest.mark.parametrize("resample_alphas", [False, True])
def test_reproduce_profile_matches_saved(alpha_config, tmp_path, resample_alphas):
    small_sweep(alpha_config, SaveSettings("run", tmp_path), resample_alphas=resample_alphas)
    for profile_id in PROFILE_IDS:
        reproduced = reproduce_profile(tmp_path / "run", profile_id)
        assert reproduced == saved_profile(tmp_path / "run", profile_id)


@pytest.mark.parametrize("resample_alphas", [False, True])
def test_reproduced_profile_gives_saved_election_results(alpha_config, tmp_path, resample_alphas):
    results_df = small_sweep(
        alpha_config,
        SaveSettings("run", tmp_path, zip_profiles=True),
        election_methods=[STV, Borda],
        election_grid={"n_seats": [1, 2], "transfer": [fractional_transfer, random_transfer]},
        resample_alphas=resample_alphas,
    )
    runs = [
        (method, settings)
        for method in [STV, Borda]
        for settings in ElectionParameters(ELECTION_GRID).settings
    ]
    for profile_id in PROFILE_IDS:
        profile = reproduce_profile(tmp_path / "run", profile_id)
        match = re.search(r"_iter_(\d+)_gen_(\d+)_", profile_id)
        assert match is not None
        iteration, generator_idx = (int(group) for group in match.groups())
        profile_rng = np.random.default_rng(
            np.random.SeedSequence(
                results_root_seed(tmp_path / "run"),
                spawn_key=(PROFILE_KEY, iteration, generator_idx),
            )
        )
        next_seed(profile_rng)  # the generator's seed
        outcomes = run_elections(profile, runs, profile_rng)

        saved = results_df[results_df["profile_id"] == profile_id]
        assert [winners for _, winners in outcomes] == saved["winners"].to_list()


def results_root_seed(run_dir) -> int:
    return json.loads((run_dir / "settings.json").read_text())["root_seed"]


def test_reproduce_with_fixed_preferences(fixed_config, tmp_path):
    sweep(
        fixed_config,
        ConfigParameters(n_voters=[30, 60]),
        generators=[slate_pl_profile_generator],
        election_methods=[STV],
        save_settings=SaveSettings("run", tmp_path),
    )
    profile_id = "config_0001_iter_0000_gen_00_slate_pl"
    reproduced = reproduce_profile(tmp_path / "run", profile_id)
    assert reproduced == saved_profile(tmp_path / "run", profile_id)
    assert reproduced.total_ballot_wt == 60


@pytest.mark.parametrize("profile_id", ["config_0000/iter_0000", "config_0009_iter_0000_gen_00_x"])
def test_reproduce_rejects_bad_profile_ids(alpha_config, tmp_path, profile_id):
    small_sweep(alpha_config, SaveSettings("run", tmp_path), n_iterations=1)
    with pytest.raises(ValueError, match="profile"):
        reproduce_profile(tmp_path / "run", profile_id)


def test_spatial_positions_saved_and_reproduced(alpha_config, tmp_path):
    small_sweep(
        alpha_config,
        SaveSettings("run", tmp_path),
        generators=[spacial_profile_and_positions_generator],
        n_iterations=1,
    )

    profile_id = "config_0002_iter_0000_gen_00_spacial"
    profile_dir = tmp_path / "run" / "profiles" / profile_id
    saved_voters = np.load(profile_dir / "voter_positions.npy")
    saved_candidates = json.loads((profile_dir / "candidate_positions.json").read_text())

    profile, candidate_positions, voter_positions = reproduce_profile(tmp_path / "run", profile_id)
    assert profile == saved_profile(tmp_path / "run", profile_id)
    np.testing.assert_array_equal(np.asarray(voter_positions), saved_voters)
    assert set(saved_candidates) == set(cast(dict, candidate_positions))
