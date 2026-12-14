"""
The generators a sweep can use and how each one is called from a ``BlocSlateConfig``.

Every config in a sweep is a ``BlocSlateConfig``, so every generator has to run from one.
There are two kinds:

- **Bloc-slate generators** (``BLOC_SLATE_GENERATORS``) take the config itself.
- **Standard generators** (``STD_GENERATORS``) take candidates and a ballot count instead.
  Each has an adapter that builds those arguments from the config: ``config.candidates`` and
  ``config.n_voters``, or for the clustered spatial generator, a ballot count per candidate
  computed from the config's blocs, cohesion, and preferences.

Only the generators in these two tables can be used. A custom generator can't be passed, because
the harness wouldn't know how to call it from a config.

To set a generator's other arguments, wrap it in ``functools.partial``. Arguments set in the
partial are used as given, and the harness fills in only what's missing: the config, or the
adapter's ``candidates`` and ``number_of_ballots``. For example,
``partial(clustered_spacial_profile_and_positions_generator, number_of_ballots={...})`` uses
your counts. The one exception is ``rng_seed``, which the harness always supplies so every
profile gets its own seed.

``rng_seed`` only seeds what the generator draws itself. A spatial generator given its own
``voter_dist`` or ``candidate_dist`` calls that function as given, so the draws aren't
controlled by the sweep's seed. Leave them at their defaults for reproducible sweeps.
"""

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


def _candidates_and_ballot_count(config: BlocSlateConfig) -> dict[str, object]:
    """Arguments for generators that take a candidate list and a total ballot count."""
    return {"candidates": config.candidates, "number_of_ballots": config.n_voters}


def _candidates_and_first_choice_counts(config: BlocSlateConfig) -> dict[str, object]:
    """
    Arguments for the clustered spatial generator, which takes a ballot count per candidate.

    Each candidate's share of voters is the share of voters expected to rank it first under the
    config: the sum over blocs of ``bloc proportion x cohesion[bloc, candidate's slate] x
    preference[bloc, candidate]``. The shares are rounded to whole voters that sum to
    ``n_voters`` with the Huntington-Hill method, which the bloc-slate generators also use to
    split voters into blocs.
    """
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


# Generators that take the config. Each maps to the profile type it makes.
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

# Generators that don't take a config. Each maps to the adapter that builds its arguments from
# the config. They all make RankProfiles.
STD_GENERATORS: dict[Generator, Callable[[BlocSlateConfig], dict[str, object]]] = {
    ic_profile_generator: _candidates_and_ballot_count,
    iac_profile_generator: _candidates_and_ballot_count,
    onedim_spacial_profile_generator: _candidates_and_ballot_count,
    spacial_profile_and_positions_generator: _candidates_and_ballot_count,
    clustered_spacial_profile_and_positions_generator: _candidates_and_first_choice_counts,
}


def base_function(generator: Generator) -> Generator:
    """The VoteKit function behind a generator or a ``partial`` of one."""
    # Python flattens a partial of a partial, so one level of .func is enough.
    return getattr(generator, "func", generator)


def profile_type(generator: Generator) -> type[PreferenceProfile]:
    """The profile type a supported generator makes."""
    return BLOC_SLATE_GENERATORS.get(base_function(generator), RankProfile)


def missing_arguments(generator: Generator, config: BlocSlateConfig) -> dict[str, object]:
    """
    The arguments the harness adds from the config: the config itself, or the adapter's
    arguments that the generator's partial doesn't already set.

    Raises:
        TypeError: If the partial's own arguments don't fit the generator's signature.
    """
    function = base_function(generator)
    if function in BLOC_SLATE_GENERATORS:
        return {"config": config}

    already_set = inspect.signature(function).bind_partial(
        *getattr(generator, "args", ()), **getattr(generator, "keywords", {})
    )
    adapted = STD_GENERATORS[function](config)
    return {key: value for key, value in adapted.items() if key not in already_set.arguments}


def check_arguments(generator: Generator, config: BlocSlateConfig) -> None:
    """
    Check a generator can be called from a config, without running it.

    Catches arguments that clash with the ones the harness supplies, unknown arguments, and
    missing arguments. Bad values, such as a ``chain_length`` that's too short, are only found
    when the generator runs.

    Raises:
        TypeError: If the arguments don't fit the generator's signature.
    """
    keywords = {
        **getattr(generator, "keywords", {}),
        **missing_arguments(generator, config),
        "rng_seed": 0,
    }
    inspect.signature(base_function(generator)).bind(*getattr(generator, "args", ()), **keywords)


def generate(generator: Generator, config: BlocSlateConfig, rng_seed: int) -> object:
    """
    Run a supported generator from a config.

    Returns:
        object: What the generator returns: a profile, or for spatial generators that return
        positions, ``(profile, candidate_positions, voter_positions)``.
    """
    return generator(**missing_arguments(generator, config), rng_seed=rng_seed)
