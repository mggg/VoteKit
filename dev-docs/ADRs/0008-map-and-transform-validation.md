# 0008: Validation of mapped and transformed profiles

## Context

`map` and `transform` return a new profile built by `_from_matrix`, not by the public profile
constructors. `_from_matrix` trusts its matrix: it derives `candidates_cast` from the matrix but
does not check candidate names, normalization, or membership. Whether the resulting profile is
valid depends on what each method checks before calling it.

The two methods differ in how much of the matrix VoteKit builds. `map` receives one ranking or one
ballot's scores at a time from `row_transform_fn` and encodes them itself through the `RankMatrix`
or `ScoreMatrix` constructor. `transform` receives a whole matrix from a `ProfileTransform`, which
may come from a constructor or from `shallow_copy` and `object.__setattr__`, bypassing
`__post_init__`. [ADR 0001](0001-profile-array-ownership.md) lets internal operations skip checks
on fields they do not change. A caller's transform is not internal, so VoteKit cannot assume which
fields it changed.

## Decision

Matrices and profiles are validated when they are constructed. Matrix `__post_init__` checks the
candidate-set table and its uniqueness, ranking IDs and end-of-ranking padding, score columns,
weights, and that positive-weight ballots use only declared candidates. Built-in operations on a
validated matrix, such as `_apply_bin_mask`, grouping, and concatenation, preserve these
properties and are not checked again.

`map` checks the form of each returned row and raises `TransformContractError` if the ranking is
not a sequence of candidate sets or the scores are not a sequence of floats. Before encoding a
ranking, `map` checks that each candidate in a returned set is a string or a non-boolean integer.
Python considers `{1}`, `{True}`, and `{1.0}` equal, so deduplicating sets first could silently
credit an invalid entry to candidate `1`. A frozenset from the input matrix has already passed
this check. Recognizing that object by identity lets a callback reorder or truncate a ranking
without checking its members again. The matrix constructor then validates the encoded rankings and
candidate sets.

`transform` checks the matrix the `ProfileTransform` returns, before stacking it with the
unselected rows. The checks are cheap relative to the transform itself:

1. `candidates` has no duplicates.
2. `candidates`, with the candidates in its candidate-set table or its score columns, are valid
   candidate names with no surrounding whitespace.
3. `_validate_candidate_sets` or `_validate_score_columns` confirms the candidate-set table or
   score columns are well formed, and that all ballots use only declared candidates, and
   score columns must be exactly the candidates.

These checks run on the transformed matrix, not the stacked result as the unselected matrix comes
from the original profile and is therefore already validated.

`transform` validates the names of undeclared candidates in a rank matrix's candidate-set table
even though they are not in `candidates`, because the profile requires all candidates in the
profile to have valid names regardless of whether a vote is cast for them. A score matrix has no
undeclared candidates, since its score columns are exactly its candidates.

A candidate name with surrounding whitespace is rejected, not stripped. The constructors normalize
names before encoding them. However, a returned matrix has already encoded its names in the
candidate-set table or score columns, and stripping them would mean rebuilding that encoding.

`transform` checks every candidate name because the returned matrix can declare an entirely new
candidate list. Once `map` has checked the types in returned rankings, only newly appended names
need the profile's name and whitespace checks.

A caller's function or transform that breaks its contract raises `TransformContractError`. Invalid
profile data, such as a reserved candidate name, raises the same `ValueError` or `TypeError` as
the constructors. A row whose non-empty voter set does not match its weight when voters are
sampled raises `ValueError`.

## Considered Alternatives

Rebuilding the result through a public constructor would check everything, including ranking IDs
and padding. It would repeat the checks the matrix constructors already ran for `map` and for
concatenation. It would also normalize names, silently changing a transform's output instead of
reporting it.

## Consequences

`transform` checks candidate names and candidate sets, not the whole matrix structure. It assumes
the matrix a `ProfileTransform` returns is a valid matrix. A transform that builds its matrix
through a constructor has already been validated. A transform that uses fast paths instead, such
as the matrices' internal operations or `shallow_copy` and `object.__setattr__`, is asserting that
it has already done the checks those paths skip. This is true for the built-in `ProfileTransform`
classes. A matrix that bypasses the constructor and breaks the matrix contract is not detected by
`transform`. The caller sees the consequences later, when an operation on the profile depends on
the invalid structure.

The candidate checks are the exception because the profile assumes the candidate names are valid.
So, `map` and `transform` validates the candidate names prior to calling `_from_matrix` which
takes the matrix's candidates as the profile's candidates and derives `candidates_cast` from its
candidate sets without checking either. Names are validated on every entry in the candidate-set
table as well.

When rows are left unselected, concatenation runs the matrix constructor, so a structurally
invalid transformed matrix is rejected below probability 1 but accepted at probability 1. This
difference is a side effect of concatenation, not a guarantee `transform` makes, and it does not
change the assumption that the returned matrix is already valid.
