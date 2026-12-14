"""
Canonicalize profile matrices and write seekable VKP v1 containers.
"""

from io import BytesIO, TextIOBase
from os import PathLike
from typing import BinaryIO, Literal

import numpy as np

from votekit.pref_profile.io._output import _prepare_profile_output
from votekit.pref_profile.io.vkp import align8
from votekit.pref_profile.io.vkp.v1.container import (
    compress_section,
    compute_crc32,
    pack_header,
    pack_toc,
)
from votekit.pref_profile.io.vkp.v1.format import (
    DTYPE_TO_NUMPY,
    HEADER_STRUCT,
    TOC_ENTRY_STRUCT,
    CompressionKind,
    DType,
    FixedMetadata,
    PayloadEncoding,
    ProfileKind,
    SectionId,
    TocEntry,
    narrow_unsigned_dtype,
)
from votekit.pref_profile.io.vkp.v1.metadata import encode_voters, pack_metadata
from votekit.pref_profile.io.vkp.v1.weights import encode_weights
from votekit.pref_profile.profile_matrix import RankMatrix, ScoreMatrix

_COMPRESSION_BY_NAME: dict[str, CompressionKind] = {
    "none": CompressionKind.NONE,
    "zstd": CompressionKind.ZSTD,
}


def _encode_rankings(matrix: RankMatrix) -> tuple[DType, bytes, list[tuple[int, ...]]]:
    """
    Encode ranking positions with IDs determined by candidate order and tie membership.

    Each candidate reserves its declared index even if no ballot ranks it alone. Used ties follow
    the singletons in lexicographic order of their candidate indices. Adding two to each source ID
    puts the empty position (-2) and end of ranking (-1) in the first two lookup slots, where they
    map back to themselves.

    Args:
        matrix (RankMatrix): Validated rankings and their candidate-set lookup table.

    Returns:
        tuple[DType, bytes, list[tuple[int, ...]]]: Stored ID type, row-major ranking bytes and
            the ordered ties for META. A matrix with no elements uses `DType.NONE`.

    Raises:
        ValueError: The singleton and tie IDs exceed the signed 32-bit range.
    """
    if matrix.rankings.size == 0:
        return DType.NONE, b"", []

    candidate_indices = {candidate: i for i, candidate in enumerate(matrix.candidates)}
    mapping = np.zeros(len(matrix.cand_sets), dtype=np.intp)
    mapping[:2] = (-2, -1)

    used = np.zeros(len(mapping), dtype=bool)
    used[matrix.rankings + 2] = True

    tie_slots: dict[tuple[int, ...], int] = {}
    for slot in (np.flatnonzero(used[2:]) + 2).tolist():
        members = matrix.cand_sets[slot]

        if len(members) == 1:
            mapping[slot] = candidate_indices[next(iter(members))]
        else:
            tie_slots[tuple(sorted(candidate_indices[c] for c in members))] = slot

    ties = sorted(tie_slots)
    num_ranking_ids = len(candidate_indices) + len(ties)

    if num_ranking_ids > 2**31:
        raise ValueError(f"Ranking IDs ({num_ranking_ids}) exceed the signed 32-bit range (2**31).")

    for index, tie in enumerate(ties, start=len(candidate_indices)):
        mapping[tie_slots[tie]] = index

    if num_ranking_ids <= 128:
        dtype = DType.I8
    elif num_ranking_ids <= 32768:
        dtype = DType.I16
    else:
        dtype = DType.I32

    wire_ids = mapping.astype(DTYPE_TO_NUMPY[dtype])
    return dtype, wire_ids[matrix.rankings + 2].tobytes(), ties


def _encode_scores(matrix: ScoreMatrix) -> tuple[DType, bytes]:
    """
    Encode scores in declared candidate order without rounding any values.

    Integral scores below `2**32` fit in an unsigned array. A fractional score, a larger integer
    or positive infinity requires float64 storage for the entire matrix.

    Args:
        matrix (ScoreMatrix): Validated scores whose columns may differ from candidate order.

    Returns:
        tuple[DType, bytes]: Stored scalar type and row-major score bytes. A matrix with no
            elements uses `DType.NONE` and an empty payload.

    Raises:
        ValueError: A score cannot be represented exactly as a float64.
    """
    if matrix.scores.size == 0:
        return DType.NONE, b""

    scores = matrix.scores

    if matrix.score_columns != matrix.candidates:
        column_indices = {name: i for i, name in enumerate(matrix.score_columns)}
        scores = scores[:, [column_indices[c] for c in matrix.candidates]]

    with np.errstate(over="ignore", under="ignore"):
        scores_f64 = scores.astype("<f8", copy=False)

    if scores.dtype.itemsize > 8 and not np.array_equal(scores_f64, scores):
        raise ValueError("VKP requires scores exactly representable as float64.")

    maximum = scores_f64.max()

    if maximum < 2**32 and np.array_equal(scores_f64, np.floor(scores_f64)):
        dtype = narrow_unsigned_dtype(int(maximum))
        return dtype, scores_f64.astype(DTYPE_TO_NUMPY[dtype]).tobytes()

    return DType.F64, scores_f64.tobytes()


def _encode_sections(
    matrix: RankMatrix | ScoreMatrix, include_voter_set: bool
) -> dict[SectionId, bytes]:
    """
    Build the uncompressed sections and describe their encodings in META.

    A matrix with zero rows or columns has no payload section. Its dimensions still belong in META
    so the reader can distinguish, for example, zero ballots from zero positions.

    Args:
        matrix (RankMatrix | ScoreMatrix): Validated matrix in ballot order.
        include_voter_set (bool): Include voter identifiers when at least one ballot has them.

    Returns:
        dict[SectionId, bytes]: Uncompressed payloads keyed by section ID, including META.
            The writer adds alignment padding between sections.

    Raises:
        ValueError: Candidate identities are invalid or repeated, a ranking ID exceeds the signed
            32-bit range, or a score loses precision in float64.
        TypeError: A candidate has an unsupported type or a voter identifier is not a string.
        ProfileError: A candidate name is reserved for a ranking column.
    """
    voter_weight_data = matrix.voter_weight_data
    weights = encode_weights(voter_weight_data)
    voters = encode_voters(voter_weight_data.voter_sets) if include_voter_set else {}
    sections = weights.sections | voters

    if isinstance(matrix, RankMatrix):
        dtype, payload, ties = _encode_rankings(matrix)
        section_id = SectionId.RANKINGS
        max_ranking_length = matrix.num_ranking_positions
    else:
        dtype, payload = _encode_scores(matrix)
        section_id = SectionId.SCORES
        max_ranking_length = 0
        ties = None

    if len(payload) > 0:
        sections[section_id] = payload

    meta = FixedMetadata(
        num_ballots=len(matrix),
        max_ranking_length=max_ranking_length,
        num_candidates=len(matrix.candidates),
        payload_encoding=PayloadEncoding.DENSE,
        payload_dtype=dtype,
        weight_encoding=weights.encoding,
        weight_dtype=weights.dtype,
        weight_denominator_dtype=weights.denominator_dtype,
        has_voters=len(voters) > 0,
    )
    sections[SectionId.META] = pack_metadata(meta, matrix.candidates, ties)

    return sections


def _write_all(stream: BinaryIO, data: bytes) -> None:
    """
    Retry short writes until the stream accepts all bytes or stops making progress.

    Args:
        stream (BinaryIO): Writable binary stream at the destination offset.
        data (bytes): Bytes to write in order from the current position.

    Raises:
        TypeError: The stream cannot accept binary data.
        OSError: A write fails or returns zero or None while bytes remain.
    """
    remaining = memoryview(data)

    while len(remaining) > 0:
        written = stream.write(remaining)

        if written is None or written == 0:
            raise OSError("Incomplete VKP write.")

        remaining = remaining[written:]


def _write_stream(
    stream: BinaryIO,
    matrix: RankMatrix | ScoreMatrix,
    include_voter_set: bool,
    compression: CompressionKind,
) -> None:
    """
    Write one container starting at the stream's current position.

    Compression determines each section's stored length and checksum, so the writer reserves space
    for the header and table of contents and fills them in after the last section. Offsets are
    relative to the start of this container even at a nonzero stream position.

    On success, the stream stays open just past the last section. Any existing bytes beyond that
    position remain intact. A failed write can leave a partial container in the stream.

    Args:
        stream (BinaryIO): Seekable binary stream that supports overwriting the reserved header
            and table of contents.
        matrix (RankMatrix | ScoreMatrix): Validated matrix in ballot order.
        include_voter_set (bool): Include voter identifiers when at least one ballot has them.
        compression (CompressionKind): Requested method for eligible sections. The writer keeps
            a compressed section only if it saves space.

    Raises:
        ValueError: The stream cannot seek, the compression method is unknown, or the matrix
            cannot be represented in VKP v1 without loss.
        TypeError: The stream cannot accept binary data, a candidate has an unsupported type,
            or a voter identifier is not a string.
        ProfileError: A candidate name is reserved for a ranking column.
        OSError: A stream operation fails or a write makes no progress.
        zstd.ZstdError: Zstandard compression fails.
    """
    if not hasattr(stream, "seekable") or not stream.seekable():
        raise ValueError("VKP output requires a seekable binary stream.")

    sections = _encode_sections(matrix, include_voter_set)

    start_offset = stream.tell()
    current_offset = HEADER_STRUCT.size + len(sections) * TOC_ENTRY_STRUCT.size
    _write_all(stream, bytes(current_offset))

    entries: list[TocEntry] = []
    for section_id in sorted(sections):
        raw_bytes = sections.pop(section_id)
        stored_bytes, method = compress_section(section_id, raw_bytes, compression)
        aligned_offset = align8(current_offset)

        _write_all(stream, bytes(aligned_offset - current_offset))
        _write_all(stream, stored_bytes)

        entry = TocEntry(
            offset=aligned_offset,
            stored_length=len(stored_bytes),
            raw_length=len(raw_bytes),
            crc32=compute_crc32(stored_bytes),
            section_id=section_id,
            compression_kind=method,
        )
        entries.append(entry)
        current_offset = entry.end

    toc_bytes = pack_toc(entries)
    header_bytes = pack_header(
        profile_kind=ProfileKind.RANK if isinstance(matrix, RankMatrix) else ProfileKind.SCORE,
        section_count=len(entries),
        total_file_size=current_offset,
        toc_crc32=compute_crc32(toc_bytes),
    )

    stream.seek(start_offset)
    _write_all(stream, header_bytes + toc_bytes)
    stream.seek(start_offset + current_offset)


def write_vkp(
    matrix: RankMatrix | ScoreMatrix,
    fpath: str | PathLike | BinaryIO | None,
    *,
    include_voter_set: bool = True,
    compression: Literal["zstd", "none"] = "zstd",
) -> bytes | None:
    """
    Write a VKP v1 container in ballot order with canonical ranking IDs or score columns.

    Path writes replace the destination atomically after the temporary file closes. A stream stays
    open at the end of the container on success and may retain partial data on failure. The writer
    does not truncate a stream, so the caller must remove any old trailing bytes before reading
    the result as a complete VKP file.

    Args:
        matrix (RankMatrix | ScoreMatrix): Validated matrix in ballot order.
        fpath (str | PathLike | BinaryIO | None): Path, seekable stream, or None for bytes.
        include_voter_set (bool, optional): Include voter identifiers when present. Defaults to
            True. Empty voter sets on every ballot require no voter sections.
        compression (Literal["zstd", "none"], optional): Use "zstd" for eligible sections when it
            saves space or "none" for uncompressed output. Defaults to "zstd".

    Returns:
        bytes | None: File contents for an in-memory write, otherwise None.

    Raises:
        ValueError: The path is empty or names an existing nonregular file, the stream cannot
            seek, the compression method is unknown, a ranking ID exceeds the signed 32-bit range,
            or a score loses precision in float64.
        TypeError: The destination cannot accept binary data or a voter identifier is not a
            string.
        OSError: The destination could not be written or replaced.
    """
    method = _COMPRESSION_BY_NAME.get(compression)

    if method is None:
        supported = ", ".join(repr(name) for name in _COMPRESSION_BY_NAME)
        raise ValueError(
            f"Unsupported VKP compression ({compression!r}). Supported values: {supported}."
        )

    if fpath is None:
        buffer = BytesIO()
        _write_stream(buffer, matrix, include_voter_set, method)
        return buffer.getvalue()

    if isinstance(fpath, (str, PathLike)):
        if fpath == "":
            raise ValueError("File path must be provided.")

        with _prepare_profile_output(fpath) as (temporary, destination):
            with temporary.open("wb") as stream:
                _write_stream(stream, matrix, include_voter_set, method)

            temporary.replace(destination)

        return None

    if isinstance(fpath, TextIOBase) or not hasattr(fpath, "write"):
        raise TypeError("Expected a path or a binary output stream.")

    _write_stream(fpath, matrix, include_voter_set, method)

    return None
