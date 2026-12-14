"""
Shared prefix framing, alignment, and format-version dispatch for VoteKit Profile (VKP) files.

The first six bytes contain the five-byte magic signature followed by the format version. Reading
only those six bytes lets the dispatcher route non-seekable streams to the matching version reader
before assuming a header layout.
"""

from __future__ import annotations

from io import BytesIO
from struct import Struct
from typing import BinaryIO

from votekit.exceptions import ProfileError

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
        byte_count (int): Exact number of bytes required.

    Returns:
        bytes: Exactly `byte_count` bytes read sequentially from `stream`.

    Raises:
        TypeError: The stream returns a non-bytes object.
        ProfileError: The stream reaches EOF before `byte_count` bytes are read.
    """
    buffer = BytesIO()
    remaining_bytes = byte_count

    while remaining_bytes:
        chunk = stream.read(min(remaining_bytes, _MAX_READ_CHUNK_BYTES))
        if not isinstance(chunk, bytes):
            raise TypeError("VKP input requires a binary stream.")
        if not chunk:
            raise ProfileError("Unexpected end of VKP file.")

        if len(chunk) == remaining_bytes and not buffer.tell():
            return chunk

        buffer.write(chunk)
        remaining_bytes -= len(chunk)

    return buffer.getvalue()
