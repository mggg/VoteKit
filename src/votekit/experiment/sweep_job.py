from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from votekit.ballot_generator import BlocSlateConfig
from votekit.experiment.generators import Generator
from votekit.experiment.parameter_grids import ConfigParameterGrid, apply_settings
from votekit.experiment.saving import ProfileFormat, write_profile
from votekit.experiment.sweep_utils import (
    ElectionMethod,
    create_election_seed,
    create_pref_interval_seed,
    create_profile_seed,
    generate_profile,
    get_election_name,
    make_generator_names,
    make_profile_id,
    run_election,
)


@dataclass(frozen=True)
class SweepJob:
    """
    One (config, iteration) of a sweep, with everything it needs to run on its own.

    A job builds its config, makes one profile per generator, and runs every election on each
    profile. Jobs don't depend on each other, so they can run in any order. The base config,
    generators, and election setups are the same objects in every job, not copies.

    Attributes:
        config_id (int): The config's position in the ``ConfigParameterGrid``.
        config_settings (dict[str, Any]): The config's settings.
        iteration (int): The iteration.
        base_config (BlocSlateConfig): The config the settings are applied to.
        generators (tuple[Generator, ...]): The generators.
        generator_names (tuple[str, ...]): Their names, such as ``gen_01_slate_bt``.
        profile_ids (tuple[str, ...]): One per generator, such as
            ``config_0003_iter_0042_gen_01_slate_bt``.
        election_setups (tuple[tuple[ElectionMethod, dict[str, Any]], ...]): Every election
            method with the parameters it's constructed with, run on each profile.
        pref_interval_seed (int): Seed for drawing preference intervals from Dirichlet alphas.
        profile_seeds (tuple[int, ...]): One seed per generator.
        election_seeds (tuple[tuple[int, ...], ...]): Per generator, one seed per election setup.
        run_dir (Path | None): Where to write profiles, or None to keep them in memory only.
        profile_format (ProfileFormat): How to write profiles.
    """

    config_id: int
    config_settings: dict[str, Any]
    iteration: int
    base_config: BlocSlateConfig
    generators: tuple[Generator, ...]
    generator_names: tuple[str, ...]
    profile_ids: tuple[str, ...]
    election_setups: tuple[tuple[ElectionMethod, dict[str, Any]], ...]
    pref_interval_seed: int
    profile_seeds: tuple[int, ...]
    election_seeds: tuple[tuple[int, ...], ...]
    run_dir: Path | None = None
    profile_format: ProfileFormat = "csv"

    def create_results_row(
        self,
        generator_idx: int,
        election_id: int,
        error: str,
        winners: tuple[str, ...] | None = None,
    ) -> dict[str, object]:
        """
        One row of the results table: one election run on one generator's profile.

        The row has one column per swept config setting, with the value as given in the
        ``ConfigParameterGrid``, and one column per election setting the method was run with.
        Functions, such as ``transfer``, are written by name. A method's row leaves out settings
        it doesn't take, so those cells are empty. ``election_id`` is the election setup's
        position in ``election_setups``.

        Args:
            generator_idx (int): The generator's position in ``generators``.
            election_id (int): The election setup's position in ``election_setups``.
            error (str): The error message, or ``""`` if the election ran.
            winners (tuple[str, ...] | None): The elected candidates, or None if the
                election didn't run.

        Returns:
            dict[str, object]: The row, mapping column names to values.
        """
        election_method, election_settings = self.election_setups[election_id]
        return {
            "profile_id": self.profile_ids[generator_idx],
            "config_id": self.config_id,
            **self.config_settings,
            "iteration": self.iteration,
            "generator": self.generator_names[generator_idx],
            "election_id": election_id,
            "election_method": get_election_name(election_method),
            **{
                key: getattr(value, "__name__", value) if callable(value) else value
                for key, value in election_settings.items()
            },
            "error": error,
            "winners": winners,
        }


def make_sweep_jobs(
    base_config: BlocSlateConfig,
    config_grid: ConfigParameterGrid,
    generators: Sequence[Generator],
    election_setups: Sequence[tuple[ElectionMethod, dict[str, Any]]],
    n_iterations: int,
    root_seed: int,
    resample_alphas: bool,
    run_dir: Path | None = None,
    profile_format: ProfileFormat = "csv",
) -> list[SweepJob]:
    """
    Setup every job of the sweep, in run order.

    For each iteration, a new config is built from the base config and a set of the config grid
    parameters. This config will be passed to each profile generator, and every election method
    will be run with those created profiles.

    Because each config is associated with a specific iteration, the seeds depend on the iteration.
    Each iteration has a seed for sampling the preference interval. If ``resample_alphas`` is False,
    then the same seed will be used per iteration so that the same preference interval is sampled
    per iteration unless the dirchilet alphas are swept in the ``config_grid``. Likewise, a profile
    seed is created for each generator and an election seed based on the generator and election
    setup per iteration. These seeds will ensure a BlocSlateConfig, profile, and election results
    are all reproducible without rerunning the entire sweep.

    Args:
        base_config (BlocSlateConfig): Base profile configuration.
        config_grid (ConfigParameterGrid): Sweep of config parameters to apply to base config.
        generators(Sequence[Generator]): List of profile generators to create a profile from each
            config.
        election_setups (Sequence[tuple[ElectionMethod, dict[str, Any]]]): Each election method to
            run with its parameter settings.
        n_iterations (int): Total number of iterations.
        root_seed (int): Root seed that will be used to derive all other seeds.
        resample_alphas (bool): Whether to resample preference intervals from dirchlet alphas each
            iteration.
        run_dir (Path | None, optional): The directory to save results of each sweep job. No
            directory by default, so no results will be saved.
        profile_format (ProfileFormat, optional): The file format to save each profile. Profiles
            will be saved as csv by default.

    Returns:
        list[SweepJobs]: List of sweep jobs per iteration to run.
    """
    generator_names = tuple(make_generator_names(generators))
    n_setups = len(election_setups)
    seeds_by_iteration = [
        (
            create_pref_interval_seed(root_seed, iteration, resample_alphas),
            tuple(create_profile_seed(root_seed, iteration, g) for g in range(len(generators))),
            tuple(
                tuple(create_election_seed(root_seed, iteration, g, r) for r in range(n_setups))
                for g in range(len(generators))
            ),
        )
        for iteration in range(n_iterations)
    ]

    jobs = []
    for config_id, config_settings in enumerate(config_grid):
        for iteration in range(n_iterations):
            pref_interval_seed, profile_seeds, election_seeds = seeds_by_iteration[iteration]
            jobs.append(
                SweepJob(
                    config_id=config_id,
                    config_settings=config_settings,
                    iteration=iteration,
                    base_config=base_config,
                    generators=tuple(generators),
                    generator_names=generator_names,
                    profile_ids=tuple(
                        make_profile_id(config_id, len(config_grid), iteration, n_iterations, name)
                        for name in generator_names
                    ),
                    election_setups=tuple(election_setups),
                    pref_interval_seed=pref_interval_seed,
                    profile_seeds=profile_seeds,
                    election_seeds=election_seeds,
                    run_dir=run_dir,
                    profile_format=profile_format,
                )
            )
    return jobs


def run_sweep_job(job: SweepJob) -> list[dict[str, object]]:
    """
    Run one job and return its result rows: one per generator and election run.

    Errors are recorded on the rows they affect instead of raised, so one bad config or
    generator doesn't stop the sweep:

    - If the settings can't be applied to the base config, every row of the job has the error.
    - If a generator fails, including on an invalid config, which bloc-slate generators reject
      with ``BlocSlateConfig.is_valid``, every row of that generator's profile has the error.
    - If an election fails, its row has the error.

    Args:
        job (SweepJob): Sweep job to run.

    Returns:
        list[dict[str, object]]: List of results from the job.
    """
    try:
        config = apply_settings(
            job.base_config, job.config_settings, rng_seed=job.pref_interval_seed
        )
    except Exception as err:
        error = f"Config settings failed. {type(err).__name__}: {err}"
        return [
            job.create_results_row(generator_idx, election_id, error)
            for generator_idx in range(len(job.generators))
            for election_id in range(len(job.election_setups))
        ]

    rows: list[dict[str, object]] = []
    for generator_idx, generator in enumerate(job.generators):
        try:
            profile = generate_profile(generator, config, job.profile_seeds[generator_idx])
        except Exception as err:
            error = f"Generator failed. {type(err).__name__}: {err}"
            rows.extend(
                job.create_results_row(generator_idx, election_id, error)
                for election_id in range(len(job.election_setups))
            )
            continue

        if job.run_dir is not None:
            write_profile(
                job.run_dir / "profiles" / job.profile_ids[generator_idx],
                profile,
                config.preference_df,
                job.profile_format,
            )

        for election_id, (election_method, election_settings) in enumerate(job.election_setups):
            error, winners = run_election(
                election_method,
                election_settings,
                profile,
                job.election_seeds[generator_idx][election_id],
            )
            rows.append(job.create_results_row(generator_idx, election_id, error, winners))
    return rows
