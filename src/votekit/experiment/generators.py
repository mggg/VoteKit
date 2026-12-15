from __future__ import annotations

import inspect
from collections.abc import Callable

import apportionment.methods as apportion

from votekit.ballot_generator import (
    BlocSlateConfig,
    cambridge_profile_generator,
    clustered_spacial_profile_and_positions_generator,
    iac_profile_generator,
    ic_profile_generator,
    name_bt_profile_generator,
    name_bt_profile_generator_using_mcmc,
    name_cumulative_profile_generator,
    name_pl_profile_generator,
    onedim_spacial_profile_generator,
    slate_bt_profile_generator,
    slate_bt_profile_generator_using_mcmc,
    slate_pl_profile_generator,
    spacial_profile_and_positions_generator,
)
from votekit.pref_profile import PreferenceProfile, RankProfile, ScoreProfile

Generator = Callable[..., object]

# Generators that accept a BlocSlateConfig. Each maps to the profile type it makes.
BLOC_SLATE_GENERATORS: dict[Generator, type[PreferenceProfile]] = {
    name_pl_profile_generator: RankProfile,
    slate_pl_profile_generator: RankProfile,
    name_bt_profile_generator: RankProfile,
    slate_bt_profile_generator: RankProfile,
    name_bt_profile_generator_using_mcmc: RankProfile,
    slate_bt_profile_generator_using_mcmc: RankProfile,
    cambridge_profile_generator: RankProfile,
    name_cumulative_profile_generator: ScoreProfile,
}


def _extract_candidates_and_ballot_count_from_config(config: BlocSlateConfig) -> dict[str, object]:
    """Arguments for generators that take a candidate list and a total ballot count."""
    return {"candidates": config.candidates, "number_of_ballots": config.n_voters}


def _extract_share_of_ballots_per_candidate_from_config(
    config: BlocSlateConfig,
) -> dict[str, object]:
    """
    Arguments for the clustered spatial generator, which takes a ballot count per candidate.

    Each candidate's share of voters is the share of voters expected to rank it first under the
    config: the sum over blocs of ``bloc proportion x cohesion[bloc, candidate's slate] x
    preference[bloc, candidate]``. The shares are rounded to whole voters that sum to
    ``n_voters`` with the Huntington-Hill method, which the bloc-slate generators also use to
    split voters into blocs.

    The shares use the config's blocs, cohesion, and preferences, so the config is checked with
    ``BlocSlateConfig.is_valid`` first, the way the bloc-slate generators check it.

    Raises:
        Exception: The first error ``BlocSlateConfig.is_valid`` finds, if the config is invalid.
    """
    config.is_valid(raise_errors=True, raise_warnings=False)

    cohesion = config.cohesion_df.to_dict(orient="index")
    preferences = config.preference_df.to_dict(orient="index")
    shares = dict.fromkeys(config.candidates, 0.0)
    for bloc, bloc_share in config.bloc_proportions.items():
        for slate, candidates in config.slate_to_candidates.items():
            for candidate in candidates:
                shares[candidate] += (
                    bloc_share * cohesion[bloc][slate] * preferences[bloc][candidate]
                )

    counts = apportion.compute("huntington", list(shares.values()), config.n_voters, verbose=False)
    counts = counts if isinstance(counts, list) else [counts]
    return {
        "candidates": config.candidates,
        "number_of_ballots": dict(zip(shares, counts, strict=True)),
    }


# Generators that don't take a BlocSlateConfig. Each maps to the adapter that builds its arguments
# from the config. They all make RankProfiles.
STD_GENERATORS: dict[Generator, Callable[[BlocSlateConfig], dict[str, object]]] = {
    ic_profile_generator: _extract_candidates_and_ballot_count_from_config,
    iac_profile_generator: _extract_candidates_and_ballot_count_from_config,
    onedim_spacial_profile_generator: _extract_candidates_and_ballot_count_from_config,
    spacial_profile_and_positions_generator: _extract_candidates_and_ballot_count_from_config,
    clustered_spacial_profile_and_positions_generator: (
        _extract_share_of_ballots_per_candidate_from_config
    ),
}


def run_profile_generator(generator: Generator, config: BlocSlateConfig, rng_seed: int) -> object:
    """
    Run a profile generator with a config and any partial settings.

    The profile generator can be a bloc-slate generator that accepts a `BlocSlateConfig`, or
    a standard or spacial generator that need parameters adapted from the config as defined in
    `STD_GENERATORS`. A standard generator's partial arguments will replace any arguments derived
    from the config while a bloc-slate generator will always be given the config regardless of its
    partial.

    Args:
        profile_generator (Generator): Profile generator function, could be a partial.
        config (BlocSlateConfig): Bloc-slate config.
        rng_seed (int): Seed for profile generatator's RNG.

    Returns:
        object: What the generator returns: a profile, or for spatial generators that return
        positions, ``(profile, candidate_positions, voter_positions)``.
    """
    profile_generator_func = getattr(generator, "func", generator)

    profile_generator_args = {}
    if profile_generator_func in BLOC_SLATE_GENERATORS:
        profile_generator_args = {"config": config}
    else:
        partial_args = inspect.signature(profile_generator_func).bind_partial(
            *getattr(generator, "args", ()), **getattr(generator, "keywords", {})
        )
        adapted_config_params = STD_GENERATORS[profile_generator_func](config)
        profile_generator_args = {
            key: value
            for key, value in adapted_config_params.items()
            if key not in partial_args.arguments
        }

    return generator(**profile_generator_args, rng_seed=rng_seed)
