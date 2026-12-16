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
    ConfigParameterGrid,
    ElectionParameterGrid,
    SaveSettings,
    reproduce_profile,
    sweep,
)
from votekit.experiment.sweep_job import make_sweep_jobs, run_sweep_job
from votekit.experiment.sweep_utils import (
    create_election_seed,
    pair_election_methods_with_params,
    run_election,
)
from votekit.pref_profile import RankProfile

CONFIG_GRID: dict[str, Any] = {
    "cohesion_mapping": [HIGH_COHESION, LOW_COHESION],
    "dirichlet_alphas": [STRONG_ALPHAS, UNIFORM_ALPHAS],
}
RESULT_COLUMNS = [
    "profile_id",
    "config_id",
    "iteration",
    "generator",
    "election_id",
    "election_method",
    "error",
    "winners",
]
ELECTION_GRID: dict[str, Any] = {
    "n_seats": [1, 2],
    "transfer": [fractional_transfer, random_transfer],
}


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
        "progress_bar": False,
    }
    settings.update(overrides)
    return sweep(
        base,
        config_params=ConfigParameterGrid(**config_grid),
        election_params=ElectionParameterGrid(**election_grid),
        save_settings=save_settings,
        rng_seed=rng_seed,
        **settings,
    )


def saved_profile(run_dir, profile_id) -> RankProfile:
    return RankProfile.from_csv(run_dir / "profiles" / profile_id / "profile.csv")


def test_end_to_end_row_counts_and_columns(alpha_config):
    results_df = small_sweep(alpha_config)

    # 4 configs x 2 iterations x 2 generators x (4 STV settings + 2 Borda settings)
    assert len(results_df) == 4 * 2 * 2 * (4 + 2)
    assert list(results_df.columns) == [
        "profile_id",
        "config_id",
        "cohesion_mapping",
        "dirichlet_alphas",
        "iteration",
        "generator",
        "election_id",
        "election_method",
        "n_seats",
        "transfer",
        "error",
        "winners",
    ]
    last = results_df.iloc[-1]
    assert last["profile_id"] == "config_0003_iter_0001_gen_01_slate_bt"
    assert (last["config_id"], last["iteration"], last["generator"]) == (3, 1, "gen_01_slate_bt")
    assert last["cohesion_mapping"] == LOW_COHESION
    assert last["dirichlet_alphas"] == UNIFORM_ALPHAS
    # STV runs once per (n_seats, transfer); Borda doesn't take transfer, so once per n_seats.
    assert list(results_df["election_id"].unique()) == list(range(6))
    borda = results_df[results_df["election_method"] == "Borda"]
    assert list(borda["election_id"].unique()) == [4, 5]
    assert len(borda) == 4 * 2 * 2 * 2
    # Borda isn't sent transfer, so its cell is empty. Functions are written by name.
    assert borda["transfer"].isna().all()
    stv = results_df[results_df["election_method"] == "STV"]
    assert set(stv["transfer"]) == {"fractional_transfer", "random_transfer"}
    assert set(stv["n_seats"]) == {1, 2}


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
        alpha_config,
        generators=[slate_pl_profile_generator],
        election_methods=[Borda],
        progress_bar=False,
    )
    assert list(results_df["config_id"].unique()) == [0]
    assert list(results_df.columns) == RESULT_COLUMNS


def test_same_seed_gives_same_results(alpha_config):
    first = small_sweep(alpha_config, rng_seed=3)
    second = small_sweep(alpha_config, rng_seed=np.int64(3))
    different = small_sweep(alpha_config, rng_seed=4)

    pd.testing.assert_frame_equal(first, second)
    assert not first["winners"].equals(different["winners"])


def test_elections_are_paired_on_one_profile(alpha_config):
    results_df = small_sweep(alpha_config, generators=[slate_pl_profile_generator])
    rows_per_profile = results_df.groupby("profile_id")["election_method"].agg(list)
    assert all(methods == ["STV"] * 4 + ["Borda"] * 2 for methods in rows_per_profile)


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
    # election_id 0 is n_seats=1 and 1 is n_seats=99.
    failed = results_df["error"] != ""
    assert not failed[results_df["election_id"] == 0].any()
    assert failed[results_df["election_id"] == 1].all()


def test_settings_only_go_to_methods_that_take_them(alpha_config):
    results_df = small_sweep(
        alpha_config,
        election_methods=[Plurality, DominatingSets],
        election_grid={"n_seats": [1], "tiebreak": ["random"]},
        n_iterations=1,
    )
    assert (results_df["error"] == "").all()
    election_setups = pair_election_methods_with_params(
        [Plurality, DominatingSets], ElectionParameterGrid(n_seats=[1], tiebreak=["random"])
    )
    assert election_setups == [
        (Plurality, {"n_seats": 1, "tiebreak": "random"}),
        (DominatingSets, {}),
    ]


def test_setting_no_method_takes_raises(alpha_config):
    with pytest.raises(ValueError, match=r"take \['transfer'\]"):
        small_sweep(alpha_config, election_methods=[Borda], election_grid={"transfer": ["x"]})


def test_election_methods_can_be_partials(alpha_config):
    random_stv = partial(STV, transfer=random_transfer)
    results_df = small_sweep(
        alpha_config,
        config_grid={},
        election_methods=[random_stv, STV],
        election_grid={"n_seats": [1], "transfer": [fractional_transfer]},
        n_iterations=1,
    )
    # The partial's transfer is kept, so the grid's isn't sent to it.
    election_setups = pair_election_methods_with_params(
        [random_stv, STV], ElectionParameterGrid(n_seats=[1], transfer=[fractional_transfer])
    )
    assert election_setups == [
        (random_stv, {"n_seats": 1}),
        (STV, {"n_seats": 1, "transfer": fractional_transfer}),
    ]
    assert list(results_df["election_method"].unique()) == ["STV(transfer=random_transfer)", "STV"]
    assert (results_df["error"] == "").all()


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
    # The election method's own error is recorded.
    assert by_pair["gen_00_slate_pl", "Cumulative"] == (
        "ProfileError: Profile must be of type ScoreProfile."
    )
    assert by_pair["gen_01_name_cumulative", "Plurality"] == (
        "ProfileError: Profile must be of type RankProfile."
    )
    assert by_pair["gen_00_slate_pl", "Plurality"] == ""


def test_generator_matching_no_method_fails_its_rows(alpha_config):
    results_df = small_sweep(
        alpha_config,
        generators=[name_cumulative_profile_generator],
        election_grid={"n_seats": [1]},
        n_iterations=1,
    )
    assert results_df["error"].str.contains("must be of type RankProfile").all()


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
    with pytest.raises(TypeError, match="config_params must be a ConfigParameterGrid"):
        sweep(alpha_config, {"n_voters": [10]}, generators=[slate_pl_profile_generator])  # type: ignore[arg-type, ty:invalid-argument-type]
    with pytest.raises(TypeError, match="election_params must be an ElectionParameterGrid"):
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


def test_bad_generator_arguments_fail_their_rows(alpha_config):
    results_df = small_sweep(
        alpha_config,
        generators=[slate_pl_profile_generator, partial(ic_profile_generator, max_length=2)],  # type: ignore[call-arg, ty:unknown-argument]
        n_iterations=1,
    )
    errors = results_df.set_index("generator")["error"]
    assert errors["gen_01_ic"].str.startswith("Generator failed. TypeError").all()
    assert not errors["gen_00_slate_pl"].str.startswith("Generator failed.").any()


def test_invalid_config_fails_only_its_rows(alpha_config, tmp_path):
    # The second cohesion mapping leaves slate B unset for bloc X, so is_valid rejects it when
    # the generator runs.
    incomplete = {"X": {"A": 1.0}, "Y": HIGH_COHESION["Y"]}
    results_df = small_sweep(
        alpha_config,
        SaveSettings("run", tmp_path),
        config_grid={"cohesion_mapping": [HIGH_COHESION, incomplete]},
        n_iterations=1,
    )
    errors = results_df.set_index("config_id")["error"]
    assert not errors[0].str.startswith("Generator failed.").any()
    assert errors[1].str.startswith("Generator failed.").all()
    profile_folders = {p.name for p in (tmp_path / "run" / "profiles").iterdir()}
    assert all(name.startswith("config_0000") for name in profile_folders)


def test_settings_that_cannot_be_applied_fail_only_their_rows(alpha_config):
    results_df = small_sweep(alpha_config, config_grid={"n_voters": [-1, 60]}, n_iterations=1)
    errors = results_df.set_index("config_id")["error"]
    assert errors[0].str.startswith("Config settings failed. ValueError").all()
    assert not errors[1].str.startswith("Config settings failed.").any()


def test_a_job_run_alone_gives_the_sweeps_rows(alpha_config):
    results_df = small_sweep(alpha_config, rng_seed=7)
    grid = ConfigParameterGrid(**CONFIG_GRID)
    generators = [slate_pl_profile_generator, slate_bt_profile_generator]
    election_setups = pair_election_methods_with_params(
        [STV, Borda], ElectionParameterGrid(**ELECTION_GRID)
    )
    sweep_jobs = make_sweep_jobs(
        alpha_config, grid, generators, election_setups, 2, root_seed=7, resample_alphas=False
    )

    last_job = run_sweep_job(sweep_jobs[-1])
    expected = results_df[(results_df["config_id"] == 3) & (results_df["iteration"] == 1)]
    assert [row["winners"] for row in last_job] == expected["winners"].to_list()


def test_progress_bar(alpha_config, capsys):
    small_sweep(alpha_config, config_grid={}, n_iterations=1, progress_bar=True)
    assert "sweep" in capsys.readouterr().err


def test_unsupported_generator_raises(alpha_config):
    with pytest.raises(ValueError, match="is not a generator defined in VoteKit"):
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
    assert settings["profile_generators"][1] == {
        "name": "gen_01_slate_bt",
        "function": "slate_bt_profile_generator",
        "args": [],
        "keywords": {},
    }
    assert settings["configs"][3] == {
        "config_id": 3,
        "cohesion_mapping": LOW_COHESION,
        "dirichlet_alphas": UNIFORM_ALPHAS,
    }
    assert settings["election_setups"][1] == {
        "election_id": 1,
        "election_method": "STV",
        "n_seats": 1,
        "transfer": "random_transfer",
    }
    assert settings["election_setups"][4] == {
        "election_id": 4,
        "election_method": "Borda",
        "n_seats": 1,
    }


def test_saved_results_match_memory(alpha_config, tmp_path):
    save_settings = SaveSettings("run", tmp_path)
    results_df = small_sweep(alpha_config, save_settings)
    loaded = pd.read_csv(save_settings.run_dir / "results.csv")

    # The CSV holds the repr of values that aren't numbers or strings.
    for column in ("cohesion_mapping", "dirichlet_alphas", "winners"):
        results_df[column] = results_df[column].map(
            lambda value: "" if value is None else repr(value)
        )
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
    election_setups = pair_election_methods_with_params(
        [STV, Borda], ElectionParameterGrid(**ELECTION_GRID)
    )
    root_seed = results_root_seed(tmp_path / "run")
    for profile_id in PROFILE_IDS:
        profile = reproduce_profile(tmp_path / "run", profile_id)
        match = re.search(r"_iter_(\d+)_gen_(\d+)_", profile_id)
        assert match is not None
        iteration, generator_idx = (int(group) for group in match.groups())
        outcomes = [
            run_election(
                method,
                settings,
                profile,
                create_election_seed(root_seed, iteration, generator_idx, i),
            )
            for i, (method, settings) in enumerate(election_setups)
        ]

        saved = results_df[results_df["profile_id"] == profile_id]
        assert [winners for _, winners in outcomes] == saved["winners"].to_list()


def results_root_seed(run_dir) -> int:
    return json.loads((run_dir / "settings.json").read_text())["root_seed"]


def test_reproduce_with_fixed_preferences(fixed_config, tmp_path):
    sweep(
        fixed_config,
        ConfigParameterGrid(n_voters=[30, 60]),
        generators=[slate_pl_profile_generator],
        election_methods=[STV],
        save_settings=SaveSettings("run", tmp_path),
        progress_bar=False,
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


def test_spatial_positions_not_saved_but_reproduced(alpha_config, tmp_path):
    small_sweep(
        alpha_config,
        SaveSettings("run", tmp_path),
        generators=[spacial_profile_and_positions_generator],
        n_iterations=1,
    )

    profile_id = "config_0002_iter_0000_gen_00_spacial"
    profile_dir = tmp_path / "run" / "profiles" / profile_id
    assert {path.name for path in profile_dir.iterdir()} == {"profile.csv", "preference_df.csv"}

    profile, candidate_positions, voter_positions = reproduce_profile(tmp_path / "run", profile_id)
    assert profile == saved_profile(tmp_path / "run", profile_id)
    assert set(cast(dict, candidate_positions)) == set(alpha_config.candidates)
    assert len(voter_positions) == alpha_config.n_voters
