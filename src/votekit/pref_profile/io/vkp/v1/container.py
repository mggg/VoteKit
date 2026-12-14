"""
Encode and validate VKP v1 headers, tables of contents, and individual sections.

Offsets refer to the start of the file. The table describes where padding belongs. Checking the
padding bytes and the actual file length requires access to the input stream.
"""

import sys
import zlib
from collections.abc import Sequence

from votekit.exceptions import ProfileError
from votekit.pref_profile.io.vkp import VKP_MAGIC, align8
from votekit.pref_profile.io.vkp.v1.format import (
    COMPRESSION_THRESHOLD_BYTES,
    FORMAT_VERSION,
    HEADER_STRUCT,
    MAX_SECTION_COUNT,
    MIN_SECTION_COUNT,
    TOC_ENTRY_STRUCT,
    U32_STRUCT,
    ZSTD_COMPRESSION_LEVEL,
    CompressionKind,
    FileHeader,
    ProfileKind,
    SectionId,
    TocEntry,
)

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

_ZSTD_FRAME_MAGIC = b"\x28\xb5\x2f\xfd"


def compute_crc32(data: bytes | memoryview) -> int:
    """
    Compute the unsigned IEEE CRC-32 used by VKP.

    Args:
        data (bytes | memoryview): Bytes covered by the checksum. For a section, these are the
            stored bytes excluding alignment padding.

    Returns:
        int: Checksum in the range 0 through `2**32 - 1`.
    """
    return zlib.crc32(data) & 0xFFFFFFFF


def compress_section(
    section_id: SectionId, raw_bytes: bytes, compression_kind: CompressionKind
) -> tuple[bytes, CompressionKind]:
    """
    Choose how to store a section and return its encoded bytes.

    META and payloads shorter than 64 bytes always use uncompressed storage. For eligible
    payloads, a request for Zstandard takes effect only if compression saves space. The table of
    contents records the method returned here.

    Args:
        section_id (SectionId): Identifier of the section being written.
        raw_bytes (bytes): Uncompressed section payload.
        compression_kind (CompressionKind): Requested compression method.

    Returns:
        tuple[bytes, CompressionKind]: Stored payload bytes and the compression kind actually
            used.

    Raises:
        ValueError: The requested method is not a member of `CompressionKind`.
        zstd.ZstdError: Zstandard compression fails.
    """
    if not isinstance(compression_kind, CompressionKind):
        supported = ", ".join(kind.name for kind in CompressionKind)
        raise ValueError(
            f"Unsupported compression kind: {compression_kind!r}. Supported values: {supported}."
        )

    if (
        section_id is SectionId.META
        or compression_kind is CompressionKind.NONE
        or len(raw_bytes) < COMPRESSION_THRESHOLD_BYTES
    ):
        return raw_bytes, CompressionKind.NONE

    compressed = zstd.compress(raw_bytes, level=ZSTD_COMPRESSION_LEVEL)

    if len(compressed) < len(raw_bytes):
        return compressed, CompressionKind.ZSTD

    return raw_bytes, CompressionKind.NONE


def decompress_section(
    stored_bytes: bytes, entry: TocEntry, *, remaining_memory_bytes: int | None = None
) -> bytes:
    """
    Verify the stored length and CRC-32 before decoding a section.

    A compressed section must contain exactly one Zstandard frame that can be decoded without a
    dictionary. The decoder allows one extra byte of output so it can detect excess data even when
    the expected length is zero.

    Args:
        stored_bytes (bytes): Section bytes excluding alignment padding.
        entry (TocEntry): Table entry for this section.
        remaining_memory_bytes (int | None, optional): Budget for the Zstandard window after
            accounting for the input, output, and other live allocations. Defaults to None, which
            uses the library's window limit. Uncompressed sections ignore this budget.

    Returns:
        bytes: Exactly `entry.raw_length` bytes. Uncompressed sections reuse `stored_bytes`.

    Raises:
        ProfileError: The stored bytes disagree with the table entry, the frame is invalid or
            exceeds the decoder window limit, or bytes follow the frame.
        MemoryError: The budget is too small for the minimum Zstandard window.
    """
    if len(stored_bytes) != entry.stored_length:
        raise ProfileError(
            f"Section {entry.section_id.name} stored length ({len(stored_bytes)}) does not match "
            f"TOC entry stored_length ({entry.stored_length})."
        )

    computed_crc32 = compute_crc32(stored_bytes)
    if computed_crc32 != entry.crc32:
        raise ProfileError(
            f"Section {entry.section_id.name} CRC32 mismatch: "
            f"TOC recorded {entry.crc32}, computed {computed_crc32}."
        )

    if entry.compression_kind is CompressionKind.NONE:
        return stored_bytes

    _validate_frame_header(stored_bytes, entry)
    decompressor = _build_decompressor(entry.section_id, remaining_memory_bytes)

    try:
        raw_bytes = decompressor.decompress(stored_bytes, max_length=entry.raw_length + 1)
    except zstd.ZstdError as exc:
        raise ProfileError(
            f"Failed to decompress Zstandard section {entry.section_id.name}."
        ) from exc

    if len(raw_bytes) > entry.raw_length:
        raise ProfileError(
            f"Section {entry.section_id.name} decompressed output exceeds expected "
            f"raw_length ({entry.raw_length})."
        )

    if not decompressor.eof:
        raise ProfileError(f"Section {entry.section_id.name} contains a truncated Zstandard frame.")

    if len(decompressor.unused_data) > 0:
        raise ProfileError(
            f"Section {entry.section_id.name} has {len(decompressor.unused_data)} trailing byte(s) "
            "after its Zstandard frame."
        )

    if len(raw_bytes) != entry.raw_length:
        raise ProfileError(
            f"Section {entry.section_id.name} decompressed to {len(raw_bytes)} bytes, "
            f"expected {entry.raw_length}."
        )

    return raw_bytes


def _validate_frame_header(stored_bytes: bytes, entry: TocEntry) -> None:
    """
    Require a standard Zstandard frame with no dictionary ID.

    A frame may omit its content size. When present, the size must agree with the table of
    contents before decoding begins.

    Args:
        stored_bytes (bytes): Compressed section after verifying its stored length and CRC-32.
        entry (TocEntry): Table entry giving the section ID and expected uncompressed length.

    Raises:
        ProfileError: The frame header is malformed or violates these constraints.
    """
    if not stored_bytes.startswith(_ZSTD_FRAME_MAGIC):
        raise ProfileError(
            f"Section {entry.section_id.name} does not start with a standard Zstandard frame."
        )

    try:
        frame_info = zstd.get_frame_info(stored_bytes)
    except zstd.ZstdError as exc:
        raise ProfileError(
            f"Section {entry.section_id.name} has an invalid Zstandard frame header."
        ) from exc

    if frame_info.dictionary_id != 0:
        raise ProfileError(
            f"Section {entry.section_id.name} requires Zstandard dictionary "
            f"id={frame_info.dictionary_id}, which is not supported."
        )

    if (
        frame_info.decompressed_size is not None
        and frame_info.decompressed_size != entry.raw_length
    ):
        raise ProfileError(
            f"Section {entry.section_id.name} declares {frame_info.decompressed_size} decompressed "
            f"bytes, but TOC entry expects {entry.raw_length}."
        )


def _build_decompressor(
    section_id: SectionId, remaining_memory_bytes: int | None
) -> zstd.ZstdDecompressor:
    """
    Create a Zstandard decoder with an optional window limit.

    Zstandard expresses the limit as a base-two logarithm. Rounding down keeps the window within
    budget. A limit of zero selects the library default, so a budget below the smallest supported
    window must fail explicitly.

    Args:
        section_id (SectionId): Identifies the section in memory diagnostics.
        remaining_memory_bytes (int | None): Window budget in bytes, or None for the library
            default.

    Returns:
        zstd.ZstdDecompressor: A fresh decoder for one frame.

    Raises:
        MemoryError: The budget cannot accommodate the smallest supported window.
    """
    zstd_options: dict[int, int] | None = None

    if remaining_memory_bytes is not None:
        lower, upper = zstd.DecompressionParameter.window_log_max.bounds()
        min_sliding_window_bytes = 1 << lower

        if remaining_memory_bytes < min_sliding_window_bytes:
            raise MemoryError(
                f"Section {section_id.name} requires at least {min_sliding_window_bytes} "
                f"bytes for the Zstandard decoder window, but only {remaining_memory_bytes} "
                "bytes are available."
            )

        window_log_max = min(upper, remaining_memory_bytes.bit_length() - 1)
        zstd_options = {zstd.DecompressionParameter.window_log_max: window_log_max}

    return zstd.ZstdDecompressor(options=zstd_options)


def pack_header(
    *, profile_kind: ProfileKind, section_count: int, total_file_size: int, toc_crc32: int
) -> bytes:
    """
    Serialize a VKP v1 header with a CRC-32 covering its first 20 bytes.

    Args:
        profile_kind (ProfileKind): Whether the file stores a rank or score profile.
        section_count (int): Number of TOC entries written in the file.
        total_file_size (int): Exact byte length of the completed file.
        toc_crc32 (int): IEEE CRC-32 checksum of the serialized TOC bytes.

    Returns:
        bytes: The 24-byte little-endian file header.

    Raises:
        ValueError: The profile kind, section count, file size, or checksum is invalid.
    """
    FileHeader(
        format_version=FORMAT_VERSION,
        profile_kind=profile_kind,
        section_count=section_count,
        total_file_size=total_file_size,
        toc_crc32=toc_crc32,
        header_crc32=0,
    )

    header_body = HEADER_STRUCT.pack(
        VKP_MAGIC,
        FORMAT_VERSION,
        profile_kind.value,
        section_count,
        total_file_size,
        toc_crc32,
        0,
    )[: -U32_STRUCT.size]

    header_crc32 = compute_crc32(header_body)

    return header_body + U32_STRUCT.pack(header_crc32)


def unpack_header(data: bytes) -> FileHeader:
    """
    Verify and unpack a 24-byte VKP v1 file header.

    Args:
        data (bytes): Exactly the first 24 bytes of the file, including the magic signature.

    Returns:
        FileHeader: Header fields with a verified header checksum. The table checksum and declared
            file size still require verification against the file contents.

    Raises:
        ProfileError: Header length, magic signature, CRC-32 checksum, or field values are
            invalid.
    """
    if len(data) != HEADER_STRUCT.size:
        raise ProfileError(
            f"Data length {len(data)} is not equal to expected header size {HEADER_STRUCT.size}."
        )

    (
        magic,
        format_version,
        profile_kind_value,
        section_count,
        total_file_size,
        toc_crc32,
        header_crc32,
    ) = HEADER_STRUCT.unpack(data)

    if magic != VKP_MAGIC:
        raise ProfileError(f"Invalid magic signature: {magic!r}.")

    computed_crc32 = compute_crc32(data[: -U32_STRUCT.size])
    if header_crc32 != computed_crc32:
        raise ProfileError(
            f"Header CRC32 mismatch: expected {header_crc32}, computed {computed_crc32}."
        )

    try:
        return FileHeader(
            format_version=format_version,
            profile_kind=ProfileKind(profile_kind_value),
            section_count=section_count,
            total_file_size=total_file_size,
            toc_crc32=toc_crc32,
            header_crc32=header_crc32,
        )
    except ValueError as exc:
        raise ProfileError(f"Invalid VKP v1 header: {exc}") from exc


def pack_toc(entries: Sequence[TocEntry]) -> bytes:
    """
    Serialize the table of contents in file order.

    META starts immediately after the table. Each subsequent section starts at the first 8-byte
    boundary at or beyond the preceding section's end.

    Args:
        entries (Sequence[TocEntry]): Entries in strictly increasing `SectionId` order, starting
            with `SectionId.META`.

    Returns:
        bytes: Concatenated 32-byte little-endian TOC entries.

    Raises:
        ValueError: Entry count, ordering, or 8-byte section alignment violates VKP v1 rules.
    """
    section_count = len(entries)
    if not (MIN_SECTION_COUNT <= section_count <= MAX_SECTION_COUNT):
        raise ValueError(
            f"TOC must have between {MIN_SECTION_COUNT} and {MAX_SECTION_COUNT} entries, "
            f"got {section_count}."
        )

    toc_end = HEADER_STRUCT.size + section_count * TOC_ENTRY_STRUCT.size
    previous_entry: TocEntry | None = None
    packed_entries: list[bytes] = []

    for entry in entries:
        _validate_section_position(entry, previous_entry, toc_end)

        packed_entries.append(
            TOC_ENTRY_STRUCT.pack(
                entry.offset,
                entry.stored_length,
                entry.raw_length,
                entry.crc32,
                entry.section_id.value,
                entry.compression_kind.value,
            )
        )

        previous_entry = entry

    return b"".join(packed_entries)


def unpack_toc(data: bytes, header: FileHeader) -> tuple[TocEntry, ...]:
    """
    Verify and unpack the table of contents for a validated VKP v1 header.

    Section IDs must increase strictly from META onward. The first section follows the table
    immediately, and each subsequent offset allows only the padding required for 8-byte alignment.
    The last section must end at the file size declared in the header.

    Args:
        data (bytes): Raw TOC bytes immediately following the file header.
        header (FileHeader): Validated header describing the TOC length, checksum, and file size.

    Returns:
        tuple[TocEntry, ...]: Validated TOC entries in file order.

    Raises:
        ProfileError: The table has the wrong length or checksum, an entry is invalid, or the
            section layout disagrees with the header or the VKP v1 alignment and ordering rules.
    """
    if len(data) != header.toc_size:
        raise ProfileError(
            f"TOC length ({len(data)}) does not match expected size ({header.toc_size}) "
            f"for {header.section_count} section(s)."
        )

    computed_crc32 = compute_crc32(data)
    if computed_crc32 != header.toc_crc32:
        raise ProfileError(
            f"TOC CRC32 mismatch: header recorded {header.toc_crc32}, computed {computed_crc32}."
        )

    entries: list[TocEntry] = []
    previous_entry: TocEntry | None = None

    for index in range(header.section_count):
        (
            offset,
            stored_length,
            raw_length,
            crc32,
            section_id_value,
            compression_kind_value,
        ) = TOC_ENTRY_STRUCT.unpack_from(data, index * TOC_ENTRY_STRUCT.size)

        try:
            entry = TocEntry(
                offset=offset,
                stored_length=stored_length,
                raw_length=raw_length,
                crc32=crc32,
                section_id=SectionId(section_id_value),
                compression_kind=CompressionKind(compression_kind_value),
            )

            _validate_section_position(entry, previous_entry, header.toc_end)
        except ValueError as exc:
            raise ProfileError(f"Invalid VKP v1 TOC entry at index {index}: {exc}") from exc

        if entry.end > header.total_file_size:
            raise ProfileError(
                f"Section {entry.section_id.name} end ({entry.end}) exceeds "
                f"total_file_size ({header.total_file_size})."
            )

        entries.append(entry)
        previous_entry = entry

    if entries[-1].end != header.total_file_size:
        raise ProfileError(
            f"Final section ends at byte {entries[-1].end}, "
            f"which does not match total_file_size ({header.total_file_size})."
        )

    return tuple(entries)


def _validate_section_position(
    entry: TocEntry, previous_entry: TocEntry | None, toc_end: int
) -> None:
    """
    Check the section's place in the sequence of IDs and its byte offset.

    Args:
        entry (TocEntry): Section whose ID and starting offset are being checked.
        previous_entry (TocEntry | None): Immediately preceding entry, or None for the first
            section.
        toc_end (int): Byte offset immediately after the table of contents, relative to the
            start of the container. META must begin at this offset.

    Raises:
        ValueError: META is missing from the first position, the IDs fail to increase, or the
            section starts at the wrong offset.
    """
    if previous_entry is None:
        if entry.section_id is not SectionId.META:
            raise ValueError(f"First TOC entry must be META, got {entry.section_id.name}.")

        expected_offset = toc_end
    else:
        if entry.section_id <= previous_entry.section_id:
            raise ValueError(
                "TOC section IDs must be strictly increasing. "
                f"{entry.section_id.name} ({entry.section_id.value}) followed "
                f"{previous_entry.section_id.name} ({previous_entry.section_id.value})."
            )

        expected_offset = align8(previous_entry.end)

    if entry.offset != expected_offset:
        raise ValueError(
            f"Section {entry.section_id.name} offset ({entry.offset}) must equal "
            f"the expected aligned offset ({expected_offset})."
        )
