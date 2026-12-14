# 0009: Matrix-native binary profile format

## Context

VoteKit currently provides two ways to persist a `PreferenceProfile`: a custom CSV format and
Python pickle. Neither fits high-volume election modeling workflows well now that profiles store
their authoritative state in compact NumPy matrices (`RankMatrix`, `ScoreMatrix`, and
`ProfileVoterWeightData`).

The custom CSV format materializes `RankBallot` or `ScoreBallot` tuples on save and parses text
rows back through `Ballot` objects and a pandas `DataFrame` on load. It also drops information:
float weights are rounded to `weight_precision` decimals by default, `Fraction` weights are
rejected outright, empty profiles cannot be written, and callers must know in advance whether to
invoke `RankProfile.from_csv` or `ScoreProfile.from_csv`.

Pickle is lossless within a single Python environment, but it executes arbitrary code on untrusted
inputs (as noted in [ADR 0006](0006-profile-exports-and-provenance.md)), couples files to internal
Python class layouts that will change during the Rust storage migration, stores uncompressed
64-bit integer rankings and object-array framing, and cannot be read from Rust.

## Decision

Introduce a versioned, single-file binary format (`.vkp`) serialized directly from `RankMatrix`
and `ScoreMatrix` and restored directly through `RankProfile._from_matrix` and
`ScoreProfile._from_matrix`, without constructing intermediate `Ballot` objects or `DataFrame`s.

### Scope and compatibility boundary

The format captures the same semantic layer as VoteKit's CSVs, plus exact numerical fidelity:

- Profile kind (`RankProfile` or `ScoreProfile`), including empty profiles with zero ballots.
- Declared `candidates` in order, preserving the distinction between `str` and non-negative `int`
  identities.
- Ranked candidate sets (including empty positions, trailing padding, and ties) and
  `max_ranking_length` for `RankProfile`; nonnegative scores (including `+inf`) in declared
  candidate order for `ScoreProfile`. Saving fails if a score would lose precision on conversion
  to `float64`.
- Exact weights in both `WeightKind.FLOAT` and `WeightKind.FRACTION` representations, including
  arbitrary-precision `Fraction` numerators and denominators as required by
  [ADR 0005](0005-profile-numeric-contracts.md).
- Optional per-ballot `voter_sets` (controlled by `include_voter_set`).

`CleanedRankProfile` and `CleanedScoreProfile` provenance chains, non-default `ballot_index`
labels, non-contiguous `ranking_columns`, and independent `score_columns` orderings are
deliberately excluded. Saving a cleaned profile writes its current ballots and candidates as a
plain `RankProfile` or `ScoreProfile`, matching CSV semantics. Pickle remains available when a
caller needs the full Python object graph of ancestor cleaning chains on trusted files.

### Container and metadata design

The container uses a fixed 24-byte little-endian header (`magic`, `format_version`,
`profile_kind`, `section_count`, `total_file_size`, `toc_crc32`, and `header_crc32`), followed by
a 32-byte-per-entry typed section table (TOC) and 8-byte-aligned section payloads. Because both
the header (24 bytes) and each TOC entry (32 bytes) are multiples of 8 bytes, every TOC entry is
8-byte aligned and section 0 (`META`) begins immediately after the TOC with zero padding. Each TOC
entry carries a `u16` section ID, a `u16` compression tag (`0 = none`, `1 = zstd`), a byte offset,
stored and uncompressed lengths, and an IEEE CRC-32 checksum (`zlib.crc32`) checked before
decompression.

The default writer uses **Zstandard level 1**. Each compressed data section occupies a single
frame without a dictionary. The writer treats the matrix and each weight or voter buffer
independently, keeping small sections and those that do not compress well in raw form. The header,
TOC, and `META` remain uncompressed so the reader can locate sections and estimate memory
requirements before decoding any arrays.

A 22-byte fixed block at the start of `META` records dimensions, encodings, dtypes, and voter
presence. Length-prefixed candidate and (for ranked profiles) tie-set tables follow. Encoding the
weight kind in `weight_encoding` rules out conflicting fields and preserves the distinction
between empty float and Fraction arrays even when the file contains no weight sections.

### Version 1 array encoding and Rust migration path

Version 1 stores matrix payloads as little-endian C-order buffers narrowed to the smallest
lossless scalar dtype. Rankings use `i8`, `i16`, or `i32` and scores use `u8`, `u16`, `u32`, or
`f64`. Float weights use `u8` through `u64` or `f64`. Exact weights use pairs of unsigned integers
or variable-length little-endian integers with offset arrays. Uniform weights follow the same
rules because compression already handles repeated values efficiently. Readers can still share one
immutable `Fraction` across rows.

Writers canonicalize `RankMatrix` candidate-set IDs so singletons always map to `0..C-1` and only
used multi-candidate tie sets appear in `META`, matching the matrix-local ID contract in
[ADR 0004](0004-matrix-representation-and-operations.md).

Writers emit canonical minimal encodings so uncompressed files (`compression="none"`) are
byte-for-byte deterministic across Python and Rust implementations, while compressed files
guarantee identical uncompressed section bytes. Readers remain permissive about wider valid scalar
dtypes so future streaming or Rust writers can skip narrowing passes. Near the `2**50`
total-weight cap, Python and Rust can disagree on acceptance due to the different floating-point
reductions specified in [ADR 0005](0005-profile-numeric-contracts.md).

The TOC's `compression` tag and the `payload_encoding` field in `META` keep compression
independent of matrix layout. A future Rust core can read uncompressed v1 buffers as typed slices
and add bit-packed rankings or sparse CSR scores while retaining support for v1 files.

### Untrusted-input validation and memory use

Readers treat files as untrusted data and never invoke pickle or dynamic evaluation. They check
framing, alignment (`offset == align8(previous_end)`), zero padding, and each stored checksum
before decompression. Decompressed output must match the declared length exactly, including for
zero-length sections.

The Python reader estimates peak additional memory before large allocations, accounting for the
expanded matrix, Python objects, temporary copies, and decoder workspace. If the estimate exceeds
available memory, loading raises `MemoryError`. This best-effort check accommodates different
machines without imposing fixed file or election size limits.

Readers decode `META` first so remaining section IDs and known `raw_length`s are verified before
decompressing bulk arrays, and CSR offset lengths are verified before decoding variable-length
payloads. Because `_from_matrix` trusts its input matrix
([ADR 0008](0008-map-and-transform-validation.md)), the loader must explicitly validate candidate
names (including surrounding whitespace and reserved `Ranking_<N>` names), canonical `Fraction`
forms, CSR offset monotonicity before subtraction, and
`max_candidates_ranked <= max_ranking_length` alongside the invariants enforced by
`ProfileVoterWeightData`, `RankMatrix`, and `ScoreMatrix`.

### I/O and failure behavior

Paths use the same temporary-file replacement strategy as CSV and pickle. The writer needs
seekable output to finalize the header and TOC. It can also return bytes directly. The reader
accepts local files, bytes, streams, and URLs and processes non-seekable input incrementally.
Invalid files and profile-kind mismatches raise `ProfileError`. I/O and memory failures retain
their own exceptions.

## Considered Alternatives

- **Blosc with LZ4 and bitshuffle** compressed most benchmark inputs faster, particularly
  synthetic score matrices. Zstandard level 1 produced smaller payloads on all four ranked
  elections in both grouped and ungrouped form. Including profile construction in the timing left
  little difference in ranked load times. The tested C-Blosc 1 implementation also
  [limits a single input buffer](https://github.com/Blosc/c-blosc/blob/main/blosc/blosc.h) to just
  under 2 GiB, which would require a fallback or chunking for large matrices.
- **ZIP archive with `manifest.json`:** Avoids writing container framing in Python, but inherits
  ZIP's complex specification (ZIP64, timestamps, permissions, generic `PK` magic bytes, path
  traversal), locks compression to deflate, requires non-trivial ZIP dependencies in Rust, and
  adds JSON type-checking quirks (`NaN`, booleans, float/int ambiguity).
- **Apache Parquet or HDF5:** Requires heavy native dependencies (`pyarrow` or `h5py`) not in
  VoteKit's dependency list and fits variable-length candidate tie sets, mixed `str`/`int`
  candidate universes, and arbitrary-precision `Fraction` weights awkwardly.
- **Embedding NumPy `.npy` headers inside sections:** Saves a few bytes of metadata description in
  Python, but forces a future Rust reader to parse `.npy`'s Python-literal header format and
  exposes NumPy's `allow_pickle` surface.
- **JSON metadata block:** Convenient for arbitrary user-attached metadata, but unnecessary once
  the format is scoped to CSV-equivalent matrix data. An optional `USER_META` section can still be
  added later without making core profile metadata depend on a JSON parser.

## Consequences

The format supports `Fraction` weights and empty profiles for both profile kinds. Callers can load
either through `PreferenceProfile` without knowing the kind beforehand. Python 3.14 and later
provide `compression.zstd` in the standard library. Earlier supported versions require the
conditional dependency `backports.zstd`.

VoteKit owns the container framing, memory estimation, validation logic, and golden-fixture test
suite for the format. Existing `to_csv`/`from_csv` and `to_pickle`/`from_pickle` methods remain
intact for human-readable exchange and full Python object graphs. The
[VKP v1 specification](../specifications/binary-profile-format.md) defines the byte layout,
public Python interface, and validation contract. Rust storage integration for VKP is tracked in
[stage 2 of the matrix migration blueprint](../design-blueprints/rust-core-migration/stage-2-array-storage.md#binary-profile-format-vkp).
