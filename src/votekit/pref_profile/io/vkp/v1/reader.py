"""
Read VKP v1 in section order, including from streams that cannot seek.
"""

import struct
from typing import BinaryIO, Literal

import numpy as np
import psutil

from votekit._df_schema import RANKING_COLUMN_PREFIX
from votekit.constants import EMPTY_CANDIDATE_SET, END_OF_RANKING_SET
from votekit.exceptions import ProfileError
from votekit.pref_profile.io.vkp import read_exact
from votekit.pref_profile.io.vkp.v1.container import decompress_section, unpack_header, unpack_toc
from votekit.pref_profile.io.vkp.v1.format import (
    DTYPE_TO_NUMPY,
    HEADER_STRUCT,
    DType,
    FixedMetadata,
    ProfileKind,
    SectionId,
    TocEntry,
    WeightEncoding,
)
from votekit.pref_profile.io.vkp.v1.metadata import (
    decode_voters,
    unpack_fixed_metadata,
    unpack_tables,
)
from votekit.pref_profile.io.vkp.v1.weights import decode_weights
from votekit.pref_profile.pref_profile import RankProfile, ScoreProfile
from votekit.pref_profile.profile_matrix import ProfileVoterWeightData, RankMatrix, ScoreMatrix
from votekit.types import Candidate

_EXPECTED_PROFILE_KINDS: dict[str, ProfileKind] = {
    "rank": ProfileKind.RANK,
    "score": ProfileKind.SCORE,
}

_OFFSET_TARGETS: dict[SectionId, SectionId] = {
    SectionId.WEIGHTS_NUMERATOR_OFFSETS: SectionId.WEIGHTS_NUMERATOR_BYTES,
    SectionId.WEIGHTS_DENOMINATOR_OFFSETS: SectionId.WEIGHTS_DENOMINATOR_BYTES,
    SectionId.VOTERS_ROW_OFFSETS: SectionId.VOTERS_STR_OFFSETS,
    SectionId.VOTERS_STR_OFFSETS: SectionId.VOTERS_STR_DATA,
}


def _check_budget(required_bytes: int) -> int:
    """
    Check the estimated allocation against currently available memory.

    Args:
        required_bytes (int): Estimated bytes still needed to complete the read.

    Returns:
        int: Bytes left for the decompression window at the time of the check.

    Raises:
        MemoryError: The estimated allocation exceeds available memory.
    """
    available_bytes = psutil.virtual_memory().available

    if required_bytes > available_bytes:
        raise MemoryError(
            f"VKP decoding needs approximately {required_bytes} bytes, {available_bytes} available."
        )

    return available_bytes - required_bytes


def _validate_layout(
    meta: FixedMetadata, kind: ProfileKind, entries: dict[SectionId, TocEntry]
) -> None:
    """
    Check that the table of contents describes the payloads required by META.

    Matrix dimensions and scalar widths determine the uncompressed lengths of fixed-width arrays.
    A length of None defers the exact check until the reader knows the final offset in the
    preceding index.

    Args:
        meta (FixedMetadata): Validated dimensions, weight encoding and voter flag.
        kind (ProfileKind): Profile kind from the header.
        entries (dict[SectionId, TocEntry]): All table entries except META.

    Raises:
        ProfileError: A section is missing or unexpected, a fixed length disagrees with META, or
            the voter string offsets cannot delimit at least one identifier.
    """
    num_ballots = meta.num_ballots
    expected_section_lengths: dict[SectionId, int | None] = {}

    if meta.payload_dtype is not DType.NONE:
        column_bytes = num_ballots * DTYPE_TO_NUMPY[meta.payload_dtype].itemsize

        if kind is ProfileKind.RANK:
            expected_section_lengths[SectionId.RANKINGS] = column_bytes * meta.max_ranking_length
        else:
            expected_section_lengths[SectionId.SCORES] = column_bytes * meta.num_candidates

    if meta.weight_encoding in (WeightEncoding.UINT_EXACT, WeightEncoding.FLOAT64):
        expected_section_lengths[SectionId.WEIGHTS] = (
            num_ballots * DTYPE_TO_NUMPY[meta.weight_dtype].itemsize
        )
    elif meta.weight_encoding is WeightEncoding.FRACTION_UINT_PAIRS:
        expected_section_lengths[SectionId.WEIGHTS_NUMERATOR] = (
            num_ballots * DTYPE_TO_NUMPY[meta.weight_dtype].itemsize
        )
        expected_section_lengths[SectionId.WEIGHTS_DENOMINATOR] = (
            num_ballots * DTYPE_TO_NUMPY[meta.weight_denominator_dtype].itemsize
        )
    elif meta.weight_encoding is WeightEncoding.FRACTION_BIGINT_PAIRS:
        expected_section_lengths[SectionId.WEIGHTS_NUMERATOR_OFFSETS] = 8 * (num_ballots + 1)
        expected_section_lengths[SectionId.WEIGHTS_NUMERATOR_BYTES] = None
        expected_section_lengths[SectionId.WEIGHTS_DENOMINATOR_OFFSETS] = 8 * (num_ballots + 1)
        expected_section_lengths[SectionId.WEIGHTS_DENOMINATOR_BYTES] = None

    if meta.has_voters:
        expected_section_lengths[SectionId.VOTERS_ROW_OFFSETS] = 8 * (num_ballots + 1)
        expected_section_lengths[SectionId.VOTERS_STR_OFFSETS] = None
        expected_section_lengths[SectionId.VOTERS_STR_DATA] = None

    if expected_section_lengths.keys() != entries.keys():
        mismatch = expected_section_lengths.keys() ^ entries.keys()

        raise ProfileError(f"Sections disagree with META: {mismatch}.")

    for section_id, expected_bytes in expected_section_lengths.items():
        actual_bytes = entries[section_id].raw_length

        if expected_bytes is not None and actual_bytes != expected_bytes:
            raise ProfileError(
                f"{section_id.name} requires {expected_bytes} bytes, found {actual_bytes}."
            )

        if section_id is SectionId.VOTERS_STR_OFFSETS and (
            actual_bytes < 16 or actual_bytes % 8 != 0
        ):
            raise ProfileError(
                f"Invalid VOTERS_STR_OFFSETS length ({actual_bytes} bytes): "
                "must be at least 16 and a multiple of 8."
            )


def _check_offsets(
    section_id: SectionId, raw_bytes: bytes, entries: dict[SectionId, TocEntry]
) -> None:
    """
    Check that consecutive offsets partition the entire section they index.

    Voter row offsets count names. For N names the next section holds N + 1 offsets, including the
    endpoint, at eight bytes each. The other offset arrays already count bytes. Repeated offsets
    are valid for empty sets, empty strings and zero numerators.

    Args:
        section_id (SectionId): Identifies what each offset counts.
        raw_bytes (bytes): Uncompressed uint64 offsets with a validated section length.
        entries (dict[SectionId, TocEntry]): Payload entries including the indexed section.

    Raises:
        ProfileError: Offsets start above zero, decrease or imply the wrong target length.
    """
    offsets = np.frombuffer(raw_bytes, "<u8")

    if offsets[0] != 0 or np.any(offsets[:-1] > offsets[1:]):
        raise ProfileError(f"{section_id.name} must start at zero and never decrease.")

    target = _OFFSET_TARGETS[section_id]
    final_offset = int(offsets[-1])

    if section_id is SectionId.VOTERS_ROW_OFFSETS:
        expected_byte_length = 8 * (final_offset + 1)
    else:
        expected_byte_length = final_offset

    actual_byte_length = entries[target].raw_length

    if actual_byte_length != expected_byte_length:
        raise ProfileError(
            f"{target.name} length ({actual_byte_length} bytes) disagrees with "
            f"{section_id.name} (expected {expected_byte_length} bytes)."
        )


def _estimate_storage_bytes(
    meta: FixedMetadata, kind: ProfileKind, entries: dict[SectionId, TocEntry]
) -> int:
    """
    Estimate additional bytes for the retained sections and matrix construction.

    A narrow stored matrix can expand to native-width IDs or float64 scores. The estimate includes
    conversion buffers, validation masks, the owned matrix and Python objects for weights and
    voter sets. The length of the string offset array gives the name count before any strings are
    decoded.

    Args:
        meta (FixedMetadata): Validated ballot counts, dimensions and weight encoding.
        kind (ProfileKind): Determines the matrix width and column labels.
        entries (dict[SectionId, TocEntry]): Validated payload entries excluding META.

    Returns:
        int: Estimated bytes needed after reading META, excluding temporary compressed input and
            decompression windows. Allocator overhead and rational sums can vary.
    """
    num_ballots = meta.num_ballots

    if kind is ProfileKind.RANK:
        num_columns = meta.max_ranking_length
        estimated_bytes = 96 * num_columns + 320 * meta.num_candidates
    else:
        num_columns = meta.num_candidates
        estimated_bytes = 256 * num_columns

    estimated_bytes += num_ballots * num_columns * 20 + num_ballots * 24

    if meta.weight_encoding in (
        WeightEncoding.FRACTION_UINT_PAIRS,
        WeightEncoding.FRACTION_BIGINT_PAIRS,
    ):
        estimated_bytes += num_ballots * 192

    for section_id, entry in entries.items():
        estimated_bytes += entry.raw_length

        if section_id is SectionId.VOTERS_STR_OFFSETS:
            estimated_bytes += 288 * num_ballots + 160 * (entry.raw_length // 8 - 1)
        elif section_id is SectionId.VOTERS_STR_DATA:
            estimated_bytes += 4 * entry.raw_length
        elif section_id in (SectionId.WEIGHTS_NUMERATOR_BYTES, SectionId.WEIGHTS_DENOMINATOR_BYTES):
            estimated_bytes += 3 * entry.raw_length

    return estimated_bytes


def _read_sections(
    stream: BinaryIO,
    entries: dict[SectionId, TocEntry],
    *,
    previous_end: int,
    remaining_storage_bytes: int,
) -> dict[SectionId, bytes]:
    """
    Read the payload sections in file order and require EOF after the last one.

    Each offset array must account for its target section before that section is read. Each memory
    check uses a fresh measurement of available memory. Subtracting the sizes of sections already
    in memory from the remaining estimate avoids counting them twice.

    Args:
        stream (BinaryIO): Input positioned immediately after META.
        entries (dict[SectionId, TocEntry]): Payload entries in table of contents order.
        previous_end (int): Byte offset immediately after META, relative to the container.
        remaining_storage_bytes (int): Estimated bytes for unread sections and construction.

    Returns:
        dict[SectionId, bytes]: Uncompressed payloads with verified checksums and offsets.

    Raises:
        ProfileError: Padding is nonzero, a section or offset is invalid, or the input ends before
            or after the declared boundary.
        MemoryError: Available memory cannot accommodate the estimated read or decoder window.
        TypeError: The stream returns non-bytes data during a section read.
        OSError: The stream fails during a read.
    """
    sections: dict[SectionId, bytes] = {}

    for section_id, entry in entries.items():
        padding = read_exact(stream, entry.offset - previous_end)

        if any(byte != 0 for byte in padding):
            raise ProfileError(f"Nonzero padding before {section_id.name}.")

        window_budget_bytes = _check_budget(remaining_storage_bytes + 2 * entry.stored_length)
        stored_bytes = read_exact(stream, entry.stored_length)
        raw_bytes = decompress_section(
            stored_bytes, entry, remaining_memory_bytes=window_budget_bytes
        )
        del stored_bytes

        if section_id in _OFFSET_TARGETS:
            _check_offsets(section_id, raw_bytes, entries)

        sections[section_id] = raw_bytes
        remaining_storage_bytes -= entry.raw_length
        previous_end = entry.end

    if len(stream.read(1)) > 0:
        raise ProfileError("Trailing bytes after the final VKP section.")

    return sections


def _build_profile(
    meta: FixedMetadata,
    kind: ProfileKind,
    candidates: tuple[Candidate, ...],
    ties: list[frozenset[Candidate]],
    sections: dict[SectionId, bytes],
) -> RankProfile | ScoreProfile:
    """
    Construct a profile from the validated layout and decoded sections.

    The section checks establish sizes and offsets. The shared data and matrix constructors
    validate the decoded ballot values, including the total weight, before the profile takes
    ownership of the matrix.

    Args:
        meta (FixedMetadata): Validated matrix dimensions and section encodings.
        kind (ProfileKind): Profile kind declared in the file header.
        candidates (tuple[Candidate, ...]): Candidates in the order declared in META.
        ties (list[frozenset[Candidate]]): Tied sets in ranking ID order, empty for scores.
        sections (dict[SectionId, bytes]): Uncompressed sections other than META with verified
            lengths and offsets.

    Returns:
        RankProfile | ScoreProfile: A profile of the declared kind with its own matrix and
            the original ballot order.

    Raises:
        ProfileError: A weight or voter encoding is invalid, the total weight exceeds the
            supported limit, or a ballot ranks too many distinct candidates.
        ValueError: The decoded weights, rankings, or scores violate the matrix constraints.
    """
    weights, weight_kind = decode_weights(meta, sections)

    try:
        voters = decode_voters(sections)
    except UnicodeDecodeError as exc:
        raise ProfileError("Invalid UTF-8 in VOTERS_STR_DATA.") from exc

    shared = ProfileVoterWeightData(weights=weights, voter_sets=voters, weight_kind=weight_kind)
    num_ballots = meta.num_ballots

    if kind is ProfileKind.SCORE:
        if meta.payload_dtype is DType.NONE:
            scores = np.empty((num_ballots, len(candidates)), dtype=np.float64)
        else:
            values = np.frombuffer(sections[SectionId.SCORES], DTYPE_TO_NUMPY[meta.payload_dtype])
            scores = values.astype(np.float64, copy=False).reshape(num_ballots, len(candidates))

        matrix = ScoreMatrix(
            voter_weight_data=shared,
            scores=scores,
            score_columns=candidates,
            candidates=candidates,
        )
        return ScoreProfile._from_matrix(matrix)

    return _build_rank_profile(meta, candidates, ties, sections, shared)


def _build_rank_profile(
    meta: FixedMetadata,
    candidates: tuple[Candidate, ...],
    ties: list[frozenset[Candidate]],
    sections: dict[SectionId, bytes],
    shared: ProfileVoterWeightData,
) -> RankProfile:
    """
    Restore the candidate-set lookup table and validate the ranking length.

    Without ties, the number of positions bounds the number of distinct ranked candidates. A tie
    can put several candidates in one position, so those ballots require a separate count.
    Repeated appearances of the same candidate count only once.

    Args:
        meta (FixedMetadata): Ballot count, ranking width, and stored ranking ID type.
        candidates (tuple[Candidate, ...]): Candidates in singleton ID order.
        ties (list[frozenset[Candidate]]): Tied sets in ID order after the singletons.
        sections (dict[SectionId, bytes]): Uncompressed payloads. RANKINGS is absent when
            either matrix dimension is zero.
        shared (ProfileVoterWeightData): Validated weights and voter sets in ballot order.

    Returns:
        RankProfile: The restored profile with the ranking width declared in META.

    Raises:
        ValueError: A ranking ID is out of range or end-of-ranking markers appear anywhere
            except at the end of a row.
        ProfileError: A ballot ranks more distinct candidates than `max_ranking_length` allows.
    """
    num_ballots = meta.num_ballots
    max_ranking_length = meta.max_ranking_length

    if meta.payload_dtype is DType.NONE:
        rankings = np.empty((num_ballots, max_ranking_length), dtype=np.intp)
    else:
        values = np.frombuffer(sections[SectionId.RANKINGS], DTYPE_TO_NUMPY[meta.payload_dtype])
        rankings = values.reshape(num_ballots, max_ranking_length)

    if len(ties) > 0:
        matrix = RankMatrix(
            voter_weight_data=shared,
            rankings=rankings,
            cand_sets=(
                EMPTY_CANDIDATE_SET,
                END_OF_RANKING_SET,
                *(frozenset({c}) for c in candidates),
                *ties,
            ),
            ranking_columns=tuple(
                f"{RANKING_COLUMN_PREFIX}{i + 1}" for i in range(max_ranking_length)
            ),
            candidates=candidates,
        )

        if max_ranking_length > 0:
            max_ranked = matrix.max_candidates_ranked()

            if max_ranked > max_ranking_length:
                raise ProfileError(
                    f"Distinct candidates ranked ({max_ranked}) exceed "
                    f"max_ranking_length ({max_ranking_length})."
                )
    else:
        matrix = RankMatrix.from_candidate_ids(
            rankings=rankings, candidates=candidates, voter_weight_data=shared
        )

    return RankProfile._from_matrix(matrix, max_ranking_length=max_ranking_length)


def read_vkp_stream(
    stream: BinaryIO,
    *,
    prefix: bytes = b"",
    expected_profile_kind: Literal["rank", "score"] | None = None,
    expected_file_size: int | None = None,
) -> RankProfile | ScoreProfile:
    """
    Decode one VKP v1 container sequentially from a binary stream without seeking.

    For a known input size, a mismatch with the header is a format error even if the declared
    sections would exceed available memory. For a stream of unknown length, the reader checks for
    premature EOF during each read and for trailing bytes after the final section.

    Args:
        stream (BinaryIO): Binary stream positioned immediately after `prefix`.
        prefix (bytes, optional): Leading header bytes already read during version dispatch.
            Defaults to `b""`.
        expected_profile_kind (Literal["rank", "score"] | None, optional): Required profile kind,
            or None to accept either kind. Defaults to None.
        expected_file_size (int | None, optional): Total container length in bytes, including
            `prefix`. Defaults to None for streams of unknown length.

    Returns:
        RankProfile | ScoreProfile: A plain profile with independently owned matrix storage.

    Raises:
        ProfileError: The container, metadata, or matrix data is invalid or has the wrong kind.
        MemoryError: The estimated allocation or minimum decoder window exceeds available memory.
        TypeError: The stream returns non-bytes data.
        ValueError: The supplied prefix is longer than the v1 header.
        OSError: The stream fails during a read.
    """
    if len(prefix) > HEADER_STRUCT.size:
        raise ValueError(
            f"Prefix length ({len(prefix)}) exceeds VKP v1 header size ({HEADER_STRUCT.size})."
        )

    header_bytes = prefix + read_exact(stream, HEADER_STRUCT.size - len(prefix))
    header = unpack_header(header_bytes)
    kind = header.profile_kind

    if expected_profile_kind is not None:
        required_kind = _EXPECTED_PROFILE_KINDS[expected_profile_kind]

        if kind is not required_kind:
            raise ProfileError(f"Expected {required_kind.name} profile, found {kind.name}.")

    if expected_file_size is not None and header.total_file_size != expected_file_size:
        raise ProfileError(
            f"Header declares {header.total_file_size} bytes, "
            f"but input has {expected_file_size} bytes."
        )

    toc_bytes = read_exact(stream, header.toc_size)
    meta_entry, *remaining_entries = unpack_toc(toc_bytes, header)
    payload_entries = {entry.section_id: entry for entry in remaining_entries}

    _check_budget(2 * meta_entry.stored_length)
    meta_bytes = decompress_section(read_exact(stream, meta_entry.stored_length), meta_entry)

    try:
        meta = unpack_fixed_metadata(meta_bytes, kind)
        _validate_layout(meta, kind, payload_entries)

        # Tie members expand from four-byte indices to Python set entries.
        estimated_storage_bytes = _estimate_storage_bytes(meta, kind, payload_entries)
        _check_budget(estimated_storage_bytes + 16 * len(meta_bytes) + 192 * meta.num_candidates)

        candidates, ties = unpack_tables(meta_bytes, meta, kind)
    except (ValueError, TypeError, struct.error) as exc:
        raise ProfileError(f"Invalid VKP META: {exc}") from exc

    del meta_bytes

    sections = _read_sections(
        stream,
        payload_entries,
        previous_end=meta_entry.end,
        remaining_storage_bytes=estimated_storage_bytes,
    )

    try:
        return _build_profile(meta, kind, candidates, ties, sections)
    except (ValueError, OverflowError, TypeError) as exc:
        raise ProfileError(f"Invalid VKP {kind.name} profile: {exc}") from exc
