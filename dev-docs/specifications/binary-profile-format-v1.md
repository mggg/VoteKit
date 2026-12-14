# Binary profile format (`.vkp`) v1

[ADR 0009](../ADRs/0009-binary-profile-format.md) ·
[ADR 0004](../ADRs/0004-matrix-representation-and-operations.md) ·
[ADR 0005](../ADRs/0005-profile-numeric-contracts.md) ·
[ADR 0008](../ADRs/0008-map-and-transform-validation.md)

## Overview

VKP is a compact, deterministic binary format for `RankProfile` and `ScoreProfile`. Reading and
writing operate directly on `RankMatrix` and `ScoreMatrix` without materializing ballots or
dataframes. VKP preserves the information in VoteKit's CSV exports and adds exact `float64` and
arbitrary-precision `Fraction` weights, empty-profile support, polymorphic loading, and strict
validation of untrusted files.

## Scope

Included in v1:

- `RankProfile` (including ties, empty ranking slots, trailing padding, `max_ranking_length`, and
  unranked declared candidates).
- `ScoreProfile` with nonnegative scores exactly representable as `float64`, including `0.0` for
  unscored candidates and `+inf`.
- Empty profiles (`num_ballots == 0`) for both `RankProfile` and `ScoreProfile`.
- Ordered `candidates` with distinct `str` and non-negative `int` identities (excluding `bool`,
  and keeping `"1"` and `1` distinct).
- Exact `WeightKind.FLOAT` and `WeightKind.FRACTION` weights, including arbitrary-precision
  numerators and denominators.
- Optional per-ballot `voter_sets` (`frozenset[str]`).

Excluded from v1 (matching CSV semantics):

- `CleanedRankProfile` and `CleanedScoreProfile` parent chains and alteration index sets. Saving a
  cleaned profile flattens it to a plain `RankProfile` or `ScoreProfile`.
- Non-default `ballot_index` labels (loaded profiles receive the default `0..N-1` index).
- Non-contiguous `ranking_columns` (`RankProfile` always restores `Ranking_1 .. Ranking_K`) and
  `score_columns` orderings distinct from `candidates` (scores are written in declared
  `candidates` order).

## Wire Format Specification (v1)

All multi-byte integers and floating-point values are **little-endian**. Checksums use standard
IEEE CRC-32 (`zlib.crc32(data) & 0xFFFFFFFF`).

### Alignment Function and File Layout

Define 8-byte alignment as:

```python
def align8(offset: int) -> int:
    return (offset + 7) & ~7
```

Because both the file header (24 bytes) and each TOC entry (32 bytes) are multiples of 8 bytes,
every TOC entry is 8-byte aligned and section 0 (`META`) begins immediately after the TOC with
zero intervening padding. Each subsequent section starts at `align8(previous_end)`, with `0..7`
zero (`0x00`) padding bytes between `previous_end` and `entry.offset`, and no trailing bytes after
the last section.

```text
Byte 0
+----------------------------------------------------------------------------------------+
| FILE HEADER (24 B, little-endian, uncompressed)                                        |
+-------------+-----+------+-------+-----------------+-----------------+-----------------+
| magic (5 B) | ver | kind | n_sec | total_file_size |    toc_crc32    |  header_crc32   |
|  "VKP\r\n"  |  1  | 1|2  | 1..9  |      (u64)      |      (u32)      |      (u32)      |
+-------------+-----+------+-------+-----------------+-----------------+-----------------+
|<----------------- covered by header_crc32 [0..20] ------------------>|
+========================================================================================+
Byte 24   (covered by toc_crc32 [24 .. 24 + n_sec * 32])
+----------------------------------------------------------------------------------------+
| SECTION TABLE / TOC (n_sec x 32 B, 8-byte aligned, strictly increasing section_id)     |
+-------------+---------------+---------------+---------+------------+-------------------+
| offset(u64) | stored_length |  raw_length   |  crc32  | section_id | compression_kind  |
| (8 B, %8=0) |     (u64)     |     (u64)     |  (u32)  |   (u16)    |   (u16: 0 | 1)    |
+-------------+---------------+---------------+---------+------------+-------------------+
| ... entry 0 (META, id=1) through entry n_sec - 1 ...                                   |
+========================================================================================+
Byte 24 + n_sec * 32   (0 pad bytes before META; always uncompressed)
+----------------------------------------------------------------------------------------+
| SECTION 1: META                                                                        |
+----------------------------------------------------------------------------------------+
| Part A: Fixed Metadata (22 B)                                                          |
|   num_ballots (u64) | max_ranking_length (u32) | num_candidates (u32)                  |
|   payload_encoding (u8) | payload_dtype (u8) | weight_encoding (u8)                    |
|   weight_dtype (u8) | weight_denominator_dtype (u8) | has_voters (u8)                  |
+----------------------------------------------------------------------------------------+
| Part B: Candidates Table (C entries, declared order)                                   |
|   [ tag=0: len(u32)+utf8 | tag=1: val(u64) | tag=2: len(u32)+minimal LE bigint ] * C   |
+----------------------------------------------------------------------------------------+
| Part C: Tie Sets Table (RankProfile only; omitted for ScoreProfile)                    |
|   num_tie_sets T (u32) | [ set_len (u32) + members (set_len x u32, sorted) ] * T       |
+========================================================================================+
| 0..7 zero bytes (0x00) to align8(META end)  [omitted when META is the only section]    |
+----------------------------------------------------------------------------------------+
| ACTIVE DATA SECTIONS (each at align8(previous_end), 0..7 zero pad bytes between;       |
| each independently raw [0] or one Zstd frame [1], with crc32 over stored bytes)        |
+----------------------------------------------------------------------------------------+
| Matrix (0 or 1 section, when N > 0 and width > 0):                                     |
|   [2] RANKINGS (N x K, i8|i16|i32)   OR   [3] SCORES (N x C, u8|u16|u32|f64)           |
+----------------------------------------------------------------------------------------+
| Weights (0, 1, 2, or 4 sections, when N > 0):                                          |
|   enc 2|3 -> [4] WEIGHTS (N, u8..u64|f64)                                              |
|   enc 4   -> [5] WEIGHTS_NUMERATOR (N) + [6] WEIGHTS_DENOMINATOR (N)                   |
|   enc 5   -> [7] WEIGHTS_NUMERATOR_OFFSETS (N+1) + [8] WEIGHTS_NUMERATOR_BYTES         |
|            + [9] WEIGHTS_DENOMINATOR_OFFSETS (N+1) + [10] WEIGHTS_DENOMINATOR_BYTES    |
+----------------------------------------------------------------------------------------+
| Voters (0 or 3 sections, when has_voters == 1 and N > 0):                              |
|   [11] VOTERS_ROW_OFFSETS (N+1, u64) -> [12] VOTERS_STR_OFFSETS (E+1, u64)             |
|                                      -> [13] VOTERS_STR_DATA (B bytes UTF-8)           |
+========================================================================================+
EOF == total_file_size == last_entry.offset + last_entry.stored_length (no trailing pad)
```

### File Header (24 bytes)

`struct` format: `"<5sBBBQII"`.

| Offset   | Size | Field             | Type  | Value / Meaning                                                    |
| -------- | ---- | ----------------- | ----- | ------------------------------------------------------------------ |
| `0..5`   | 5 B  | `magic`           | `5B`  | Literal `b"VKP\r\n"` (identifies format and detects CRLF mangling) |
| `5`      | 1 B  | `format_version`  | `u8`  | `1` (determines TOC and `META` layout)                             |
| `6`      | 1 B  | `profile_kind`    | `u8`  | `1 = RankProfile`, `2 = ScoreProfile`                              |
| `7`      | 1 B  | `section_count`   | `u8`  | Number of TOC entries (`1 <= section_count <= 9` in v1)            |
| `8..16`  | 8 B  | `total_file_size` | `u64` | Exact byte length of the entire file                               |
| `16..20` | 4 B  | `toc_crc32`       | `u32` | IEEE CRC-32 of TOC bytes `[24 .. 24 + section_count * 32]`         |
| `20..24` | 4 B  | `header_crc32`    | `u32` | IEEE CRC-32 of header bytes `[0..20]`                              |

### Section Table / TOC (`section_count * 32` bytes)

Starts at byte `24`. Each entry is 32 bytes (`"<QQQIHH"`), keeping every entry 8-byte aligned
without reserved padding bytes:

| Offset   | Size | Field              | Type  | Meaning                                                                     |
| -------- | ---- | ------------------ | ----- | --------------------------------------------------------------------------- |
| `0..8`   | 8 B  | `offset`           | `u64` | 8-byte-aligned byte offset of payload from start of file                    |
| `8..16`  | 8 B  | `stored_length`    | `u64` | Byte length stored on disk                                                  |
| `16..24` | 8 B  | `raw_length`       | `u64` | Exact uncompressed byte length                                              |
| `24..28` | 4 B  | `crc32`            | `u32` | IEEE CRC-32 of the **stored** payload bytes (verified before decompression) |
| `28..30` | 2 B  | `section_id`       | `u16` | Section ID enum (below)                                                     |
| `30..32` | 2 B  | `compression_kind` | `u16` | `0 = none`, `1 = zstd` (one Zstandard frame)                                |

#### Section ID Enum

| ID   | Name                          | Present when                          | Payload                                                          |
| ---- | ----------------------------- | ------------------------------------- | ---------------------------------------------------------------- |
| `1`  | `META`                        | Always (must be TOC entry `0`)        | Fixed 22 B block + Candidates Table + Tie Sets Table (rank only) |
| `2`  | `RANKINGS`                    | `rank`, `N > 0`, `K > 0`              | 2D C-order `i8`/`i16`/`i32` array, shape `(N, K)`                |
| `3`  | `SCORES`                      | `score`, `N > 0`, `C > 0`             | 2D C-order `u8`/`u16`/`u32`/`f64` array, shape `(N, C)`          |
| `4`  | `WEIGHTS`                     | `weight_encoding in {2, 3}` (`N > 0`) | 1D `u8..u64` or `f64` array, length `N`                          |
| `5`  | `WEIGHTS_NUMERATOR`           | `weight_encoding == 4` (`N > 0`)      | 1D unsigned int (`weight_dtype`), length `N`                     |
| `6`  | `WEIGHTS_DENOMINATOR`         | `weight_encoding == 4` (`N > 0`)      | 1D unsigned int (`weight_denominator_dtype`), length `N`         |
| `7`  | `WEIGHTS_NUMERATOR_OFFSETS`   | `weight_encoding == 5` (`N > 0`)      | 1D `u64` CSR offsets, length `N + 1`                             |
| `8`  | `WEIGHTS_NUMERATOR_BYTES`     | `weight_encoding == 5` (`N > 0`)      | Concatenated minimal unsigned little-endian numerator bytes      |
| `9`  | `WEIGHTS_DENOMINATOR_OFFSETS` | `weight_encoding == 5` (`N > 0`)      | 1D `u64` CSR offsets, length `N + 1`                             |
| `10` | `WEIGHTS_DENOMINATOR_BYTES`   | `weight_encoding == 5` (`N > 0`)      | Concatenated minimal unsigned little-endian denominator bytes    |
| `11` | `VOTERS_ROW_OFFSETS`          | `has_voters == 1` (`N > 0`)           | 1D `u64` CSR offsets, length `N + 1`                             |
| `12` | `VOTERS_STR_OFFSETS`          | `has_voters == 1` (`N > 0`)           | 1D `u64` UTF-8 byte offsets, length `E + 1`                      |
| `13` | `VOTERS_STR_DATA`             | `has_voters == 1` (`N > 0`)           | Concatenated UTF-8 voter strings, length `str_offsets[E]`        |

### Shared Dtype Enum

Used by `payload_dtype`, `weight_dtype`, and `weight_denominator_dtype`:

| Code | Name   | NumPy dtype | Rust type | Bytes |
| ---- | ------ | ----------- | --------- | ----- |
| `0`  | `none` | —           | —         | 0     |
| `1`  | `i8`   | `<i1`       | `i8`      | 1     |
| `2`  | `i16`  | `<i2`       | `i16`     | 2     |
| `3`  | `i32`  | `<i4`       | `i32`     | 4     |
| `4`  | `u8`   | `<u1`       | `u8`      | 1     |
| `5`  | `u16`  | `<u2`       | `u16`     | 2     |
| `6`  | `u32`  | `<u4`       | `u32`     | 4     |
| `7`  | `u64`  | `<u8`       | `u64`     | 8     |
| `8`  | `f64`  | `<f8`       | `f64`     | 8     |

### Section 1: `META` Layout

`META` contains a fixed 22-byte block, followed immediately by the Candidates Table, followed (for
`RankProfile` only) by the Tie Sets Table. No trailing bytes may follow the end of `META`.

#### Part A: Fixed Metadata Block (22 bytes, `"<QIIBBBBBB"`)

| Offset   | Size | Field                      | Type  | Rules                                                                                           |
| -------- | ---- | -------------------------- | ----- | ----------------------------------------------------------------------------------------------- |
| `0..8`   | 8 B  | `num_ballots`              | `u64` | Ballot row count $N$ (may be `0`)                                                               |
| `8..12`  | 4 B  | `max_ranking_length`       | `u32` | Ranking column count $K$ for `RankProfile`; must be `0` for `ScoreProfile`                      |
| `12..16` | 4 B  | `num_candidates`           | `u32` | Declared candidate count $C$                                                                    |
| `16`     | 1 B  | `payload_encoding`         | `u8`  | `0 = dense` in v1                                                                               |
| `17`     | 1 B  | `payload_dtype`            | `u8`  | `0` if payload has 0 elements; `{1, 2, 3}` for `RankProfile`; `{4, 5, 6, 8}` for `ScoreProfile` |
| `18`     | 1 B  | `weight_encoding`          | `u8`  | Determines both `WeightKind` and weight storage (table below)                                   |
| `19`     | 1 B  | `weight_dtype`             | `u8`  | Dtype of `WEIGHTS` or `WEIGHTS_NUMERATOR` (`0` when unused)                                     |
| `20`     | 1 B  | `weight_denominator_dtype` | `u8`  | Dtype of `WEIGHTS_DENOMINATOR` when `weight_encoding == 4` (`0` otherwise)                      |
| `21`     | 1 B  | `has_voters`               | `u8`  | `0` or `1` (must be `0` when `num_ballots == 0`)                                                |

#### Weight Encoding Enum (`weight_encoding`)

| Code | Name                    | Implied `WeightKind` | Valid `N` | `weight_dtype`     | `weight_denominator_dtype` | Required Sections                                                    |
| ---- | ----------------------- | -------------------- | --------- | ------------------ | -------------------------- | -------------------------------------------------------------------- |
| `0`  | `empty_float`           | `FLOAT`              | `N == 0`  | `0`                | `0`                        | None                                                                 |
| `1`  | `empty_fraction`        | `FRACTION`           | `N == 0`  | `0`                | `0`                        | None                                                                 |
| `2`  | `uint_exact`            | `FLOAT`              | `N > 0`   | `4..7` (`u8..u64`) | `0`                        | `4: WEIGHTS` (len `N`)                                               |
| `3`  | `float64`               | `FLOAT`              | `N > 0`   | `8` (`f64`)        | `0`                        | `4: WEIGHTS` (len `N`)                                               |
| `4`  | `fraction_uint_pairs`   | `FRACTION`           | `N > 0`   | `4..7` (`u8..u64`) | `4..7` (`u8..u64`)         | `5: WEIGHTS_NUMERATOR` (len `N`), `6: WEIGHTS_DENOMINATOR` (len `N`) |
| `5`  | `fraction_bigint_pairs` | `FRACTION`           | `N > 0`   | `0`                | `0`                        | `7..10: WEIGHTS_{NUMERATOR,DENOMINATOR}_{OFFSETS,BYTES}`             |

When `N == 0`, the weight encoding alone preserves the array's numeric kind. A newly constructed
empty profile defaults to `FLOAT`, but filtering all rows from a `FRACTION` matrix can leave an
empty object array with `WeightKind.FRACTION`. The reader restores the corresponding empty array
without reading a weight section. A nonempty profile whose weights are all zero still stores one
weight per ballot.

#### Part B: Candidates Table (starts at byte 22 of `META`)

Repeat `num_candidates` ($C$) times in declared order:

```text
type_tag: u8
  0 = utf8_str:  byte_len (u32) + byte_len valid UTF-8 bytes
  1 = u64_int:   value (u64)                                      (0 <= value < 2^64)
  2 = bigint:    byte_len (u32) + minimal unsigned little-endian  (value >= 2^64, no trailing 0x00)
```

Python `bool` candidates are rejected on write; `type_tag` cannot represent `bool` on read.

#### Part C: Tie Sets Table (`RankProfile` only; omitted for `ScoreProfile`)

```text
num_tie_sets: u32 (T; 0 when tie-free)
repeat T times:
  set_len: u32              (2 <= set_len <= C)
  members: set_len x u32    (strictly increasing indices into 0..C-1)
```

### Payload Section Encodings

#### `RANKINGS` (Section `2`)

On save, `RankMatrix` candidate-set IDs are remapped to canonical form:

- `-2`: explicit empty candidate set `frozenset()`
- `-1`: end-of-ranking padding `frozenset({"~"})` (trailing only)
- `0 .. C-1`: singleton set `{candidates[i]}`
- `C .. C+T-1`: distinct **used** tie sets (sets of size $\ge 2$), sorted lexicographically by
  their strictly increasing candidate-index tuples; unused `cand_sets` entries are pruned

When a ranking payload is present, `C + T` must not exceed $2^{31}$ (so the largest valid ID
`C + T - 1` fits in `i32`). `payload_dtype` selects the narrowest signed integer holding
`[-2, C + T - 1]`: `i8` when `C + T <= 128`, `i16` when `C + T <= 32768`, and `i32` otherwise.

#### `SCORES` (Section `3`)

Write scores in declared `candidates` order with zero encoded as `+0.0`. Because `ScoreMatrix`
canonicalizes `-0.0` to `+0.0` at construction time, valid score matrices already satisfy this
invariant on write; readers likewise canonicalize any `-0.0` in a `float64` payload through
`ScoreMatrix`. Every score must be exactly representable as `float64`. When a matrix uses extended
precision, the writer raises `ValueError` if conversion would round a value, underflow to zero, or
turn a finite value into infinity. If every score is a finite integer in `0..255`, `0..65535`, or
`0..2^32 - 1`, choose the narrowest of `u8`, `u16`, and `u32` that fits. Otherwise write `<f8`,
preserving fractional values and `+inf`.

#### `WEIGHTS*` (Sections `4..10`)

- **`WeightKind.FLOAT`:**
  - All floating-point weight values equal to zero are canonicalized to `+0.0` before
    serialization (for example, taking `np.abs(weights)` on a working copy whenever any `-0.0` is
    present in a non-integral `float64` weight array) so `[-0.0, 0.5]` and `[+0.0, 0.5]` serialize
    identically.
  - If `N == 0`: `empty_float`.
  - Else if all weights are exact integers (`np.array_equal(w, np.floor(w))`): `uint_exact`
    narrowed to the smallest of `u8`, `u16`, `u32`, `u64` (exact round-trip to `float64` since
    total ballot weight is capped at $2^{50} < 2^{53}$).
  - Else: `float64` (`<f8`).
- **`WeightKind.FRACTION`:**
  - If `N == 0`: `empty_fraction`.
  - Else if every reduced numerator and denominator fits in `u64`: `fraction_uint_pairs`,
    narrowing `WEIGHTS_NUMERATOR` (`weight_dtype`) and `WEIGHTS_DENOMINATOR`
    (`weight_denominator_dtype`) independently to the smallest of `u8`, `u16`, `u32`, `u64`.
  - Else: `fraction_bigint_pairs`. Each integer is encoded in minimal unsigned little-endian
    bytes: `0` as `0` bytes; any positive integer $v$ in `(v.bit_length() + 7) // 8` bytes with no
    trailing `0x00` byte. Every denominator is $\ge 1$ and reduced ($\gcd(n, d) = 1$).

Uniform weights follow the same encoding rules. When both unsigned integer arrays are uniform, the
Python reader may fill the object array with references to a single immutable `Fraction` after
validating the pair. The array still has `N` entries and total-weight validation includes every
row.

#### `VOTERS_*` (Sections `11..13`)

Written only when `include_voter_set=True`, `N > 0`, and
`voter_weight_data.voter_sets is not None` with at least one non-empty voter set. A collection of
entirely empty voter sets is semantically equivalent to `None` (`has_voters = 0`, matching
`ProfileVoterWeightData.from_df`). All voter entries must be `str` (otherwise save raises
`TypeError`). Within each ballot, voter names are sorted lexicographically in UTF-8/code-point
order:

- `VOTERS_ROW_OFFSETS`: `u64` array of length `N + 1`, starting at `0`, non-decreasing, ending at
  total voter count $E \ge 1$.
- `VOTERS_STR_OFFSETS`: `u64` array of length `E + 1`, starting at `0`, non-decreasing, ending at
  total UTF-8 byte length $B$.
- `VOTERS_STR_DATA`: `B` concatenated valid UTF-8 bytes. Because `""` is a valid `str` voter
  identifier in VoteKit, `B == 0` (a zero-byte `VOTERS_STR_DATA` section) is permitted when every
  stored voter string is `""`.

### Compression Policy and Determinism

The header, TOC, `META`, and alignment padding always remain uncompressed. A reader can therefore
determine the profile dimensions and locate all sections before decompressing data.

The writer defaults to `compression="zstd"`. After narrowing the arrays, it compresses each data
section of at least 64 bytes independently at **Zstandard level 1**. The ranking or score matrix,
each weight array or bigint buffer, and each voter offset or string buffer are separate sections.
Each compressed section contains one complete Zstandard frame without a dictionary. The writer
stores the frame (`compression_kind = 1`) only if it is smaller than the raw bytes. Otherwise it
stores the raw bytes (`compression_kind = 0`). With `compression="none"`, every section uses code
`0`.

Level 1 and the size threshold govern the writer. Readers use each TOC entry's `compression_kind`
code and accept valid frames regardless of compression level or savings.

#### Determinism Guarantees

The writer orders sections by increasing `section_id`, selects the narrowest permitted scalar
dtypes, canonicalizes zero to `+0.0`, sorts used tie sets lexicographically, and writes reduced
fractions and minimal bigint bytes.

- **Uncompressed (`compression="none"`):** Cross-implementation byte determinism. Given identical
  ordered candidate identities, ordered ballot rows, ranking or score values, weight kinds and
  values, voter-set contents, and preserved profile metadata (`max_ranking_length`), conforming
  canonical writers produce byte-identical uncompressed files independently of internal
  candidate-set IDs, array memory layout, and implementation language.
- **Compressed (`zstd`):** Encoding determinism. Uncompressed section bytes are identical across
  implementations, while exact compressed output bytes depend on the underlying compression
  library and version (still deterministic within the same environment).

#### Canonical Writer vs. Valid Reader

Readers strictly enforce all structural, safety, and semantic invariants below, while accepting
valid non-minimal encodings that a future streaming or Rust writer might emit without a narrowing
pre-pass: wider valid scalar dtypes (for example `i16` rankings when `i8` would suffice, or `f64`
weights when `uint_exact` would suffice), signed `-0.0` in `float64` weight or score payloads
(canonicalized to `+0.0` on load), and valid unused tie sets.

## Decode Order and Memory Requirements

File size alone is a poor predictor of peak memory because a compressed `i8` ranking section
expands to an owned `np.intp` matrix and even an empty profile can declare a large tuple of
ranking column names. Version 1 therefore imposes no fixed policy limits on election dimensions or
section sizes beyond the wire types and structural constraints, relying instead on best-effort
checks against `psutil.virtual_memory().available` before large allocations.

Before reading `META`, the reader checks `2 * META.stored_length` against available memory to
cover the stored buffer and chunked-read assembly. Once the fixed 22-byte block and Stage 1 TOC
lengths pass validation, `_estimate_storage` computes an upfront estimate of the additional memory
required to finish loading the profile. Because the TOC already records `raw_length` for
`VOTERS_STR_OFFSETS`, `VOTERS_STR_DATA`, `WEIGHTS_NUMERATOR_BYTES`, and
`WEIGHTS_DENOMINATOR_BYTES`, that single estimate accounts for all retained uncompressed sections
and variable-length object counts without waiting for offset sections to arrive:

- Every remaining section's uncompressed `raw_length` (all decompressed data sections stay
  resident in a dictionary until profile construction finishes).
- Destination matrix, weight storage, and temporary conversion/validation buffers (estimated at
  `20` bytes per matrix cell plus `24` bytes per ballot, with an additional `192` bytes per ballot
  for `Fraction` weight objects).
- Column labels and candidate metadata (`96 * K + 320 * C` for ranked profiles, `256 * C` for
  scored profiles).
- Variable-length Python objects derived from TOC lengths: `288 * N + 160 * E` for voter sets and
  string objects (where `E = VOTERS_STR_OFFSETS.raw_length // 8 - 1`), `4 * raw_length` for
  decoded voter string storage, and `3 * raw_length` for each bigint weight byte section.

Before unpacking the candidate and tie-set tables in `META`, the reader checks that estimate plus
`16 * len(META) + 192 * C` (covering expansion of 4-byte tie indices into Python sets) and frees
the raw `META` buffer as soon as the tables are decoded.

Data sections are then read and decompressed sequentially in TOC order. Before each section, the
reader checks `remaining_storage + 2 * entry.stored_length` against available memory and passes
the remaining headroom into the Zstandard decoder via `DecompressionParameter.window_log_max`.
Querying `lower, upper = DecompressionParameter.window_log_max.bounds()`, the decoder raises
`MemoryError` directly if remaining memory is below `1 << lower` (avoiding `0`, which selects the
library default, and out-of-range values) and otherwise clamps `window_log_max` to
`min(upper, remaining.bit_length() - 1)`. If a frame still requires a larger window than that
clamped limit, `zstd.ZstdError` surfaces as `ProfileError`. Each compressed `stored` buffer is
released immediately after decompression, and `entry.raw_length` is subtracted from
`remaining_storage` once the raw buffer is resident since available memory already reflects it.

Any budget failure raises `MemoryError` reporting the estimated requirement and available memory.
This check is best-effort because other processes can consume memory concurrently and allocator or
exact-rational overhead can vary. The reader enforces the byte-length and decompression bounds
below independently on every machine.

```mermaid
flowchart TD
    A["Validate header and TOC"] --> B["Check memory for META and verify its CRC"]
    B --> C["Decode fixed META, check Stage 1 lengths, and estimate storage"]
    C --> D["Check table-expansion budget, decode candidates and ties, free META"]
    D --> E["Read and decompress data sections in TOC order, checking budget and CSR offsets"]
    E --> F["Decode weights, voters, and matrix, then construct profile via _from_matrix"]
```

## Public Python Interface

`PreferenceProfile` defines the public VKP methods, which `RankProfile`, `ScoreProfile`, and
cleaned subclasses inherit:

- `profile.to_vkp(fpath=None, *, include_voter_set=True, compression="zstd") -> bytes | None`
  - Serializes `RankProfile` or `ScoreProfile` matrices (including cleaned subclasses, which
    flatten to plain profiles). Rejects an untyped base `PreferenceProfile` without a concrete
    matrix.
  - Writes to a `str` or `PathLike` path via `_prepare_profile_output` (replacing the target
    atomically only after closing the completed temporary file, leaving any existing file
    untouched on failure), writes to a seekable `BinaryIO` stream relative to its starting
    position (leaving the stream open, and rejecting non-seekable streams before writing any
    bytes), or returns `bytes` when `fpath is None`.
  - Accepts `compression="zstd"` or `compression="none"`.
- `PreferenceProfile.from_vkp(fpath) -> RankProfile | ScoreProfile`
  - Accepts `bytes`, a local `str` or `PathLike` path, a URL string beginning with `http://`,
    `https://`, `ftp://`, or `file:` (case-insensitive, matching `from_pickle`), or a `BinaryIO`
    stream positioned at the header (caller-owned streams stay open at EOF on success).
  - Dispatches on `profile_kind` when called on `PreferenceProfile`. Calling
    `RankProfile.from_vkp` or `ScoreProfile.from_vkp` (or a cleaned subclass) requires the
    matching `profile_kind` and returns a plain `RankProfile` or `ScoreProfile`.

| Condition                                                                                                                                                                      | Exception          |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------ |
| Malformed or unsupported VKP data, failed checksum or decompression (including frames exceeding a clamped Zstandard window), violated profile invariant, or wrong profile kind | `ProfileError`     |
| Empty path, non-regular destination path, unknown `compression`, non-seekable output stream, untyped base profile, or score not exactly representable as `float64`             | `ValueError`       |
| Unsupported input/output type (including text streams or streams returning non-`bytes`), or non-string voter identifier on save                                                | `TypeError`        |
| Estimated decoding memory or minimum Zstandard decoder window exceeds available memory                                                                                         | `MemoryError`      |
| Local filesystem or remote transport failure                                                                                                                                   | Original `OSError` |

## Validation Contract (Load Path)

All validation runs before constructing or publishing a profile. Fixed-width implementations (such
as Rust) must use checked arithmetic for all offset additions (`offset + stored_length`) and
expected-length multiplications (`N * K * itemsize`).

1. **Header and TOC framing:**
   - File length is at least 24 bytes and equals `total_file_size`. For `bytes` and regular local
     files (`os.fstat`), `header.total_file_size` is checked against the known byte length right
     after unpacking the header, before reading `META` or checking its memory budget. For URLs,
     non-regular files, and caller-provided streams, the reader reads sequentially in bounded 1
     MiB chunks without buffering an unknown-size stream upfront, rejects premature EOF, and reads
     one extra byte after the final section to reject trailing data.
   - `unpack_header` checks that the header is 24 bytes, `magic == b"VKP\r\n"`, and `header_crc32`
     matches `zlib.crc32(header[:20]) & 0xFFFFFFFF`, then validates `format_version == 1`,
     `profile_kind in {1, 2}`, `1 <= section_count <= 9`, and
     `24 + section_count * 32 <= total_file_size`.
   - `toc_crc32` matches `zlib.crc32(toc_bytes) & 0xFFFFFFFF`.
   - TOC entry `0` has `section_id == 1` (`META`); `section_id`s are known, unique, and strictly
     increasing.
   - Starting from `previous_end = 24 + section_count * 32`, each entry satisfies
     `entry.offset == align8(previous_end)`, `entry.offset + entry.stored_length <=
total_file_size` (checked), every byte in `[previous_end : entry.offset]` is `0x00`, and
     after the last entry `previous_end == total_file_size`.
2. **Per-section decompression safety:**
   - Verify stored length and stored `crc32` before decompressing.
   - Reject `compression_kind` codes outside `{0, 1}`. Require `compression_kind == 0` for `META`.
   - When `compression_kind == 0`, require `stored_length == raw_length`.
   - For `compression_kind == 1`, require the standard Zstandard frame magic `b"\x28\xb5\x2f\xfd"`
     (rejecting skippable frames) and `dictionary_id == 0`. If the frame declares a content size,
     it must equal `raw_length`. Use a fresh `ZstdDecompressor` for the section and call
     `decompress(data, max_length=raw_length + 1)`. The extra byte detects excess output even for
     an expected length of zero. Require `len(out) == raw_length`, `eof == True`, and empty
     `unused_data` to reject truncation, concatenated frames, and trailing bytes.
3. **Metadata and staged TOC length checks:**
   - `META` has at least 22 bytes and parsing Parts A, B, and (for rank) C consumes all of
     `META.raw_length` exactly.
   - Check that counts and length prefixes fit the remaining metadata bytes before allocating
     tables or reading their entries.
   - When a ranking payload is present, enforce `C + T <= 2**31`.
   - All enum fields (`payload_encoding`, `payload_dtype`, `weight_encoding`, `weight_dtype`,
     `weight_denominator_dtype`, `has_voters`) are valid and mutually consistent with
     `profile_kind` and `num_ballots`.
   - The set of section IDs in the TOC equals the exact set required by `META` (no missing or
     extraneous sections).
   - **Stage 1 (before decoding any data section):** Verify exact `raw_length` for all
     `META`-determined sections:
     - `RANKINGS`: `N * K * itemsize(payload_dtype)`
     - `SCORES`: `N * C * itemsize(payload_dtype)`
     - `WEIGHTS`: `N * itemsize(weight_dtype)`
     - `WEIGHTS_NUMERATOR` / `WEIGHTS_DENOMINATOR`: `N * itemsize` using the corresponding dtype
     - `WEIGHTS_NUMERATOR_OFFSETS`, `WEIGHTS_DENOMINATOR_OFFSETS`, `VOTERS_ROW_OFFSETS`:
       `8 * (N + 1)`
     - `VOTERS_STR_OFFSETS` must have `raw_length >= 16` and `raw_length % 8 == 0`.
   - **Stage 2 (as each offset section arrives):**
     - Before reading each bigint byte section, check its `raw_length` against the final offset in
       the corresponding numerator or denominator offset array.
     - Verify `E = row_offsets[N]` satisfies `E >= 1` (enforced jointly with Stage 1's
       `raw_length >= 16`) and `VOTERS_STR_OFFSETS.raw_length == 8 * (E + 1)`.
   - **Stage 3 (after decoding `VOTERS_STR_OFFSETS`):**
     - Verify `VOTERS_STR_DATA.raw_length == str_offsets[E]`.
4. **Candidate, tie-set, ranking, score, weight, and voter invariants:**
   - Candidate strings are valid UTF-8. Bigint candidates represent values $\ge 2^{64}$ with no
     trailing `0x00` byte. Candidates are unique and pass
     `_validate_candidate_names(candidates, context, require_stripped_names=True)`, which rejects
     surrounding whitespace, `"~"`, `":"`, and reserved `Ranking_\d+` names. For `ScoreProfile`,
     `ScoreMatrix` additionally rejects the reserved column names `"Weight"` and `"Voter Set"`.
   - Tie-set lengths satisfy `2 <= set_len <= C`, member indices are strictly increasing in
     `0..C-1`, and tie sets are distinct and lexicographically sorted.
   - For `RANKINGS`: every entry must be `-2`, `-1`, or an integer in `[0, C + T)` (rejecting
     unknown sentinels such as `-3` or out-of-range IDs). Within each row, every entry following
     the first `-1` must also be `-1` (rejecting non-trailing padding such as `[0, -1, 1]`).
     Repeated candidates across ranking positions (for example `[0, 0, 1]` or `[3, 0, -1]` where
     tie set `3` contains candidate `0`) are valid `RankProfile` data per
     [ADR 0004](../ADRs/0004-matrix-representation-and-operations.md) and are preserved, counting
     each distinct candidate once per ballot toward `max_candidates_ranked <= max_ranking_length`.
   - Scores reject `NaN`, `-inf`, and negative finite values (positive infinity is preserved;
     `-0.0` is canonicalized to `+0.0`).
   - Float weights reject `NaN`, `+inf`, `-inf`, and negative values (`-0.0` in `float64` payloads
     is canonicalized to `+0.0`). Total float weight is checked against `2**50` using the
     implementation's [ADR 0005](../ADRs/0005-profile-numeric-contracts.md) reduction (`math.fsum`
     in Python, scalar Neumaier summation in Rust) so load-time validation agrees with
     `total_ballot_wt`. Near the cap, the two reductions can round differently. For example,
     Python rejects the weights `[2**50, 2**-3, 2**-56]` because `math.fsum` rounds their total to
     `2**50 + 0.25`. Scalar Neumaier summation in the same row order yields `2**50`, so a Rust
     reader following ADR 0005 would accept the same file. Version 1 permits this difference in
     acceptance while preserving each individual weight exactly.
   - CSR offset arrays (`WEIGHTS_NUMERATOR_OFFSETS`, `WEIGHTS_DENOMINATOR_OFFSETS`,
     `VOTERS_ROW_OFFSETS`, `VOTERS_STR_OFFSETS`) validate `offsets[0] == 0`, monotonicity
     (`not np.any(offsets[:-1] > offsets[1:])`) **before** computing unsigned lengths, and
     `offsets[-1]` against the target section's `raw_length` (or `8 * (offsets[-1] + 1)` for
     `VOTERS_ROW_OFFSETS`).
   - Every `Fraction` has denominator $\ge 1$ and is reduced ($\gcd(n, d) = 1$). Each nonempty
     bigint slice must end in a nonzero byte. Check the total against `2**50` with exact rational
     summation per [ADR 0005](../ADRs/0005-profile-numeric-contracts.md). Distinct large
     denominators can make this computation expensive even for small input files.
   - For voters: UTF-8 decoding succeeds and voters within each ballot are strictly increasing
     (unique and canonically ordered).
5. **Matrix and profile construction:**
   - Construct `ProfileVoterWeightData`, `RankMatrix` (or `ScoreMatrix`), and
     `RankProfile._from_matrix` (or `ScoreProfile._from_matrix`).
   - For `RankProfile` with `max_ranking_length > 0` and `num_tie_sets > 0`, verify
     `matrix.max_candidates_ranked() <= max_ranking_length` before returning (matching
     `RankProfile.__init__`, since `_from_matrix` does not re-check this).
