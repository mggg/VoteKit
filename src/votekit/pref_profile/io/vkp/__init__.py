"""
Shared prefix framing, alignment, and format-version dispatch for VoteKit Profile (VKP) files.

The first six bytes contain the five-byte magic signature followed by the format version. Reading
only those six bytes lets the dispatcher route non-seekable streams to the matching version reader
before assuming a header layout.
"""

from __future__ import annotations

import os
import stat
import urllib.request
from io import BytesIO, TextIOBase
from os import PathLike
from struct import Struct
from typing import TYPE_CHECKING, BinaryIO, Literal

from votekit.exceptions import ProfileError

if TYPE_CHECKING:
    from votekit.pref_profile.pref_profile import RankProfile, ScoreProfile
    from votekit.pref_profile.profile_matrix import RankMatrix, ScoreMatrix

VKP_MAGIC = b"VKP\r\n"
PREFIX_STRUCT = Struct("<5sB")
CURRENT_WRITE_VERSION = 1
SUPPORTED_READ_VERSIONS = (1,)

_MAX_READ_CHUNK_BYTES = 1024 * 1024


def align8(offset: int) -> int:
    """
    Find the first 8-byte boundary at or beyond a file offset.

    Args:
        offset (int): Byte offset from the start of the file.

    Returns:
        int: Aligned byte offset. The difference from the input is the number of padding bytes
            before the next section (0 through 7).
    """
    return (offset + 7) & ~7


def read_exact(stream: BinaryIO, byte_count: int) -> bytes:
    """
    Read a declared byte count in bounded requests, allowing short reads from remote sources.

    Args:
        stream (BinaryIO): Readable binary stream positioned at the first byte to read.
        byte_count (int): Nonnegative number of bytes required.

    Returns:
        bytes: Exactly `byte_count` bytes read sequentially from `stream`.

    Raises:
        TypeError: The stream returns a non-bytes object.
        ProfileError: The stream reaches EOF before `byte_count` bytes are read.
    """
    buffer = BytesIO()
    remaining_bytes = byte_count

    while remaining_bytes != 0:
        chunk = stream.read(min(remaining_bytes, _MAX_READ_CHUNK_BYTES))

        if not isinstance(chunk, bytes):
            raise TypeError("VKP input requires a binary stream.")

        if len(chunk) == 0:
            raise ProfileError("Unexpected end of VKP file.")

        if len(chunk) == remaining_bytes and buffer.tell() == 0:
            return chunk

        buffer.write(chunk)
        remaining_bytes -= len(chunk)

    return buffer.getvalue()


def write_vkp(
    matrix: RankMatrix | ScoreMatrix,
    fpath: str | PathLike | BinaryIO | None,
    *,
    include_voter_set: bool = True,
    compression: Literal["zstd", "none"] = "zstd",
    format_version: int = CURRENT_WRITE_VERSION,
) -> bytes | None:
    """
    Save a ranked or scored ballot matrix in the requested VKP format version.

    A path is replaced only after the complete file has been written. A caller-owned stream
    stays open and may contain a partial write on failure. Writing starts at its current
    position and leaves any bytes beyond the new container intact.

    Args:
        matrix (RankMatrix | ScoreMatrix): Validated matrix in ballot order.
        fpath (str | PathLike | BinaryIO | None): Destination path, seekable binary stream, or
            None to return file bytes.
        include_voter_set (bool, optional): Include voter identifiers when present. Set to
            False to omit them from every ballot. Defaults to True.
        compression (Literal["zstd", "none"], optional): Use "zstd" where compression saves
            space or "none" to store every section uncompressed. Defaults to "zstd".
        format_version (int, optional): VKP format version to write. Defaults to
            `CURRENT_WRITE_VERSION`.

    Returns:
        bytes | None: File contents for an in-memory write, otherwise None.

    Raises:
        ValueError: The version or compression method is unsupported, the path is empty or
            names an existing nonregular file, the stream cannot seek, or a score loses
            precision in float64.
        TypeError: The destination cannot accept binary data or a voter identifier is not a
            string.
        OSError: The destination could not be written or replaced.
    """
    if format_version == 1:
        from votekit.pref_profile.io.vkp.v1.writer import write_vkp as write_vkp_v1

        return write_vkp_v1(
            matrix,
            fpath,
            include_voter_set=include_voter_set,
            compression=compression,
        )

    raise ValueError(
        f"Unsupported VKP write format version ({format_version}). "
        f"Current write version: {CURRENT_WRITE_VERSION}."
    )


def _read_stream(
    stream: BinaryIO,
    *,
    expected_profile_kind: Literal["rank", "score"] | None,
    expected_file_size: int | None = None,
) -> RankProfile | ScoreProfile:
    """
    Identify the format before interpreting any version-specific header fields.

    The version reader receives the consumed prefix so it can verify the complete header
    even when the stream cannot seek back to the beginning.

    Args:
        stream (BinaryIO): Binary stream positioned at the VKP prefix. The container must end
            at EOF. The caller retains ownership of the stream.
        expected_profile_kind (Literal["rank", "score"] | None): Required profile kind, or None
            to accept either kind.
        expected_file_size (int | None, optional): Known size of the container in bytes,
            including the prefix. Defaults to None when the size is unknown.

    Returns:
        RankProfile | ScoreProfile: The profile reconstructed by the reader for this version.

    Raises:
        ProfileError: The signature or version is unsupported, the container is malformed, or
            the declared profile kind differs from the requested kind.
        MemoryError: Estimated additional storage exceeds available memory.
        TypeError: The stream does not supply bytes.
        OSError: Reading from the stream fails.
    """
    prefix = read_exact(stream, PREFIX_STRUCT.size)
    magic, format_version = PREFIX_STRUCT.unpack(prefix)

    if magic != VKP_MAGIC:
        raise ProfileError(f"Invalid magic signature: {magic!r}.")

    if format_version not in SUPPORTED_READ_VERSIONS:
        supported = ", ".join(str(version) for version in SUPPORTED_READ_VERSIONS)
        raise ProfileError(
            f"Unsupported VKP format version ({format_version}). Supported versions: {supported}."
        )

    if format_version == 1:
        from votekit.pref_profile.io.vkp.v1.reader import read_vkp_stream

        return read_vkp_stream(
            stream,
            prefix=prefix,
            expected_profile_kind=expected_profile_kind,
            expected_file_size=expected_file_size,
        )

    raise ProfileError(f"No reader registered for VKP format version ({format_version}).")


def read_vkp(
    fpath: str | PathLike | bytes | BinaryIO,
    *,
    expected_profile_kind: Literal["rank", "score"] | None = None,
) -> RankProfile | ScoreProfile:
    """
    Restore a ranked or scored profile from a single VKP container.

    A caller-owned stream may be non-seekable. Reading starts at the current position and
    requires EOF immediately after the container. The stream stays open on success or failure.

    Args:
        fpath (str | PathLike | bytes | BinaryIO): Local path, HTTP, HTTPS, FTP or file URL,
            complete file contents as bytes, or binary stream positioned at the header.
        expected_profile_kind (Literal["rank", "score"] | None, optional): Required profile kind,
            or None to accept either kind. Defaults to None.

    Returns:
        RankProfile | ScoreProfile: A plain profile of the kind declared in the header, with
            independently owned matrix storage and a default ballot index.

    Raises:
        ProfileError: The container or profile is invalid, unsupported, or of the wrong kind.
        MemoryError: Estimated additional storage exceeds available memory.
        TypeError: The source cannot supply binary data.
        OSError: Local or remote input fails.
    """
    if isinstance(fpath, bytes):
        return _read_stream(
            BytesIO(fpath),
            expected_profile_kind=expected_profile_kind,
            expected_file_size=len(fpath),
        )

    if isinstance(fpath, str) and fpath.lower().startswith(
        ("http://", "https://", "ftp://", "file:")
    ):
        with urllib.request.urlopen(fpath) as response:
            return _read_stream(response, expected_profile_kind=expected_profile_kind)

    if isinstance(fpath, (str, PathLike)):
        with open(fpath, "rb") as stream:
            stat_result = os.fstat(stream.fileno())
            file_size = stat_result.st_size if stat.S_ISREG(stat_result.st_mode) else None
            return _read_stream(
                stream,
                expected_profile_kind=expected_profile_kind,
                expected_file_size=file_size,
            )

    if isinstance(fpath, TextIOBase) or not hasattr(fpath, "read"):
        raise TypeError("Expected VKP bytes, a path, a URL, or a binary input stream.")

    return _read_stream(fpath, expected_profile_kind=expected_profile_kind)
