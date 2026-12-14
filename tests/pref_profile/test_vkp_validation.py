from dataclasses import replace
from pathlib import Path
from zlib import crc32

import pytest

from votekit.exceptions import ProfileError
from votekit.pref_profile.io.vkp.v1 import container
from votekit.pref_profile.io.vkp.v1.format import (
    TOC_ENTRY_STRUCT,
    CompressionKind,
    SectionId,
    TocEntry,
)

FIXTURES = Path(__file__).parent / "data" / "vkp" / "v1"


def _fixture(name: str) -> bytes:
    return (FIXTURES / f"{name}.vkp").read_bytes()


@pytest.mark.parametrize("index,value", [(0, 128), (1, 31), (2, 33), (4, 2), (5, 1), (5, 7)])
def test_invalid_metadata_table_entry(index, value):
    data = _fixture("single_rank")
    fields = list(TOC_ENTRY_STRUCT.unpack_from(data, 24))
    fields[index] = value
    table = TOC_ENTRY_STRUCT.pack(*fields) + data[56:120]
    header = replace(container.unpack_header(data[:24]), toc_crc32=crc32(table))
    with pytest.raises(ProfileError):
        container.unpack_toc(table, header)


def _compressed_entry(data: bytes, raw_length: int) -> TocEntry:
    return TocEntry(
        128, len(data), raw_length, crc32(data), SectionId.RANKINGS, CompressionKind.ZSTD
    )


def test_single_zstd_frame_and_window_budget():
    frame = container.zstd.compress(bytes(128))
    entry = _compressed_entry(frame, 128)
    with pytest.raises(MemoryError):
        container.decompress_section(frame, entry, remaining_memory_bytes=0)

    for invalid in (frame + frame, frame + b"x", frame[:-1], frame[:5], b""):
        with pytest.raises(ProfileError):
            container.decompress_section(invalid, _compressed_entry(invalid, 128))

    with pytest.raises(ProfileError):
        container.decompress_section(frame, replace(entry, raw_length=0))


def test_compression_threshold_and_fallback():
    for section, payload, expected in (
        (SectionId.META, bytes(64), CompressionKind.NONE),
        (SectionId.SCORES, bytes(63), CompressionKind.NONE),
        (SectionId.SCORES, bytes(64), CompressionKind.ZSTD),
        (SectionId.SCORES, bytes(range(64)), CompressionKind.NONE),
    ):
        stored, method = container.compress_section(section, payload, CompressionKind.ZSTD)
        assert method is expected
        entry = TocEntry(128, len(stored), len(payload), crc32(stored), section, method)
        assert container.decompress_section(stored, entry) == payload


def test_zero_length_section_and_frame_without_declared_content_size():
    for payload in (b"", b"excess"):
        frame = container.zstd.compress(
            payload,
            options={
                container.zstd.CompressionParameter.content_size_flag: 0,
            },
        )
        entry = _compressed_entry(frame, 0)
        if payload:
            with pytest.raises(ProfileError, match="exceeds"):
                container.decompress_section(frame, entry)
        else:
            assert container.decompress_section(frame, entry) == b""


def test_dictionary_dependent_frame_is_rejected():
    frame = container.zstd.compress(b"A")
    # Set the one-byte dictionary ID flag and insert its value before the content size.
    frame = frame[:4] + bytes([frame[4] | 1, 7]) + frame[5:]
    with pytest.raises(ProfileError, match="dictionary"):
        container.decompress_section(frame, _compressed_entry(frame, 1))


def test_skippable_zstd_frame_is_rejected():
    skippable = b"\x50\x2a\x4d\x18\x00\x00\x00\x00"
    with pytest.raises(ProfileError, match="standard Zstandard frame"):
        container.decompress_section(skippable, _compressed_entry(skippable, 0))
