from dataclasses import replace
from io import BytesIO
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from zlib import crc32

import numpy as np
import pytest

from votekit.exceptions import ProfileError
from votekit.pref_profile import PreferenceProfile, RankProfile, ScoreProfile
from votekit.pref_profile.io import vkp
from votekit.pref_profile.io.vkp.v1 import container, metadata, reader
from votekit.pref_profile.io.vkp.v1.format import (
    HEADER_STRUCT,
    TOC_ENTRY_STRUCT,
    CompressionKind,
    DType,
    FixedMetadata,
    PayloadEncoding,
    SectionId,
    TocEntry,
    WeightEncoding,
)

FIXTURES = Path(__file__).parent / "data" / "vkp" / "v1"


def _fixture(name: str) -> bytes:
    return (FIXTURES / f"{name}.vkp").read_bytes()


def _sections(name: str) -> dict[int, bytes]:
    data = _fixture(name)
    table = data[24 : 24 + 32 * data[7]]
    return {
        code: data[start : start + size]
        for start, size, _, _, code, _ in TOC_ENTRY_STRUCT.iter_unpack(table)
    }


def _assemble(kind: int, sections: dict[int, bytes]) -> bytes:
    """
    Wrap raw sections in a v1 container with matching lengths and checksums.

    Recomputing the framing independently of the writer lets a malformed payload reach
    the reader's semantic checks without failing an earlier checksum check.
    """
    count = len(sections)
    start = 24 + count * 32
    table = bytearray()
    body = bytearray()
    for code, payload in sections.items():
        body.extend(bytes(-len(body) % 8))
        table.extend(
            TOC_ENTRY_STRUCT.pack(
                start + len(body), len(payload), len(payload), crc32(payload), code, 0
            )
        )
        body.extend(payload)

    header = HEADER_STRUCT.pack(b"VKP\r\n", 1, kind, count, start + len(body), crc32(table), 0)
    return header[:20] + pack("<I", crc32(header[:20])) + table + body


@pytest.mark.parametrize("index", [0, 5, 7, 16, 20, 24, 55, 120, -1])
def test_corrupt_header_toc_and_sections(index):
    data = bytearray(_fixture("single_rank"))
    data[index] ^= 1
    with pytest.raises(ProfileError):
        PreferenceProfile.from_vkp(bytes(data))


def test_exact_file_framing():
    data = _fixture("single_rank")
    for malformed in (data[:-1], data + b"x", data[:-2] + b"x" + data[-1:]):
        with pytest.raises(ProfileError):
            RankProfile.from_vkp(malformed)


@pytest.mark.parametrize("index,value", [(0, 128), (1, 31), (2, 33), (4, 2), (5, 1), (5, 7)])
def test_invalid_metadata_table_entry(index, value):
    data = _fixture("single_rank")
    fields = list(TOC_ENTRY_STRUCT.unpack_from(data, 24))
    fields[index] = value
    table = TOC_ENTRY_STRUCT.pack(*fields) + data[56:120]
    header = replace(container.unpack_header(data[:24]), toc_crc32=crc32(table))
    with pytest.raises(ProfileError):
        container.unpack_toc(table, header)


@pytest.mark.parametrize("ranking", [b"\xfd\0\xff", b"\x01\0\xff", b"\0\xff\0"])
def test_invalid_ranking_ids_and_padding(ranking):
    sections = _sections("single_rank")
    sections[1] = sections[1][:8] + pack("<I", 3) + sections[1][12:]
    sections[2] = ranking
    with pytest.raises(ProfileError):
        RankProfile.from_vkp(_assemble(1, sections))


def test_ties_count_distinct_candidates_and_require_ordered_members():
    sections = _sections("tied_rank")
    original = sections[1]
    for pair in ((1, 0), (0, 0), (0, 2)):
        sections[1] = original[:-8] + pack("<II", *pair)
        with pytest.raises(ProfileError):
            RankProfile.from_vkp(_assemble(1, sections))

    sections[1] = original[:8] + pack("<I", 1) + original[12:]
    sections[2] = bytes([2, 1])
    with pytest.raises(ProfileError, match="max_ranking_length"):
        RankProfile.from_vkp(_assemble(1, sections))


@pytest.mark.parametrize("candidate", [" A", "A ", "~", "Ranking_2", "x:y"])
def test_invalid_candidate_names(candidate):
    sections = _sections("single_rank")
    sections[1] = sections[1][:22] + pack("<BI", 0, len(candidate)) + candidate.encode() + bytes(4)
    with pytest.raises(ProfileError):
        RankProfile.from_vkp(_assemble(1, sections))


@pytest.mark.parametrize(
    "name,code,payload",
    [
        ("fractional_weights", 6, pack("<HH", 0, 257)),
        ("fractional_weights", 6, pack("<HH", 2, 4)),
        ("bigint_weights", 7, pack("<QQQ", 0, 10, 9)),
        ("bigint_weights", 8, bytes(9)),
        ("voters", 11, pack("<QQQ", 0, 1, 1)),
        ("voters", 12, pack("<QQQ", 0, 2, 1)),
        ("voters", 12, pack("<QQQ", 0, 1, 1)),
        ("voters", 13, b"\xff\xff"),
        ("infinite_scores", 3, pack("<dd", -1.0, 0.0)),
        ("infinite_scores", 3, pack("<dd", np.nan, 0.0)),
        ("infinite_scores", 4, pack("<d", np.inf)),
        ("infinite_scores", 4, pack("<d", 2**51)),
        ("infinite_scores", 4, pack("<d", -1.0)),
    ],
)
def test_invalid_section_contents(name, code, payload):
    sections = _sections(name)
    sections[code] = payload
    with pytest.raises(ProfileError):
        PreferenceProfile.from_vkp(_assemble(1 if name == "single_rank" else 2, sections))


def test_voter_names_are_strictly_increasing():
    sections = _sections("voters")
    sections[12] = pack("<QQQ", 0, 1, 2)
    for names in (b"aa", b"ba"):
        sections[13] = names
        with pytest.raises(ProfileError):
            ScoreProfile.from_vkp(_assemble(2, sections))


def test_nonminimal_encodings_canonicalize_on_save():
    sections = _sections("single_rank")
    sections[1] = sections[1][:17] + bytes([2, 3, 8]) + sections[1][20:]
    sections[2] = bytes(2)
    sections[4] = pack("<d", 1.0)
    profile = RankProfile.from_vkp(_assemble(1, sections))
    assert profile.to_vkp(compression="none") == _fixture("single_rank")


def test_bad_section_set_and_lengths_fail_before_data_reads():
    sections = _sections("single_rank")
    for malformed in ({1: sections[1], 2: sections[2]}, {**sections, 5: b""}, {**sections, 2: b""}):
        stream = BytesIO(_assemble(1, malformed))
        with pytest.raises(ProfileError):
            RankProfile.from_vkp(stream)
        assert stream.tell() == 24 + 32 * len(malformed) + len(sections[1])


def test_memory_estimate_includes_empty_ranking_labels_and_matrix_expansion(monkeypatch):
    monkeypatch.setattr(reader.psutil, "virtual_memory", lambda: SimpleNamespace(available=4096))
    sections = _sections("empty_rank")
    sections[1] = bytes(8) + bytes([255]) * 4 + sections[1][12:]
    with pytest.raises(MemoryError):
        RankProfile.from_vkp(_assemble(1, sections))

    sections = _sections("single_rank")
    sections[1] = pack("<Q", 500) + sections[1][8:]
    sections[2] = bytes(500)
    sections[4] = bytes(500)
    with pytest.raises(MemoryError):
        RankProfile.from_vkp(_assemble(1, sections))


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


@pytest.mark.parametrize("position,value", [(5, 2), (6, 0), (7, 0), (7, 10)])
def test_invalid_header_fields_with_valid_checksum(position, value):
    data = bytearray(_fixture("empty_rank"))
    data[position] = value
    data[20:24] = pack("<I", crc32(data[:20]))
    with pytest.raises(ProfileError):
        RankProfile.from_vkp(bytes(data))


@pytest.mark.parametrize(
    "position,value", [(16, 1), (17, 4), (18, 0), (19, 8), (20, 5), (21, 2), (22, 3)]
)
def test_invalid_metadata_codes(position, value):
    sections = _sections("single_rank")
    meta = bytearray(sections[1])
    meta[position] = value
    sections[1] = bytes(meta)
    with pytest.raises(ProfileError):
        RankProfile.from_vkp(_assemble(1, sections))


def test_malformed_candidate_and_tie_tables():
    sections = _sections("tied_rank")
    original = sections[1]
    for meta in (
        original[:28] + original[22:28] + original[34:],
        original[:34] + pack("<I", 2) + original[38:] * 2,
        original[:23] + pack("<I", 2**32 - 1) + original[27:],
        original[:22] + b"\x02" + pack("<I", 9) + bytes(9) + original[28:],
        original + b"\x00",
        original[:-1],
    ):
        sections[1] = meta
        with pytest.raises(ProfileError):
            RankProfile.from_vkp(_assemble(1, sections))


def test_weight_cap_uses_accurate_float_sum():
    sections = _sections("infinite_scores")
    sections[1] = pack("<Q", 3) + sections[1][8:]
    sections[3] *= 3
    sections[4] = pack("<ddd", 2**50, 2**-3, 2**-56)
    with pytest.raises(ProfileError, match="Total ballot weight"):
        ScoreProfile.from_vkp(_assemble(2, sections))


def test_zero_length_section_and_frame_without_declared_content_size():
    for payload in (b"", b"excess"):
        frame = container.zstd.compress(
            payload,
            options={
                container.zstd.CompressionParameter.content_size_flag: 0,
            },
        )
        entry = _compressed_entry(frame, 0)
        if len(payload) > 0:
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


@pytest.mark.parametrize("candidate", ["Weight", "Voter Set"])
def test_reserved_score_candidate_names_rejected(candidate):
    sections = _sections("infinite_scores")
    encoded_name = candidate.encode()
    sections[1] = (
        sections[1][:12]
        + pack("<I", 1)
        + sections[1][16:22]
        + pack("<BI", 0, len(encoded_name))
        + encoded_name
    )
    sections[3] = pack("<d", 1.0)
    with pytest.raises(ProfileError, match="reserved"):
        ScoreProfile.from_vkp(_assemble(2, sections))


def test_truncated_known_size_input_raises_profile_error_before_memory_check(tmp_path, monkeypatch):
    monkeypatch.setattr(reader.psutil, "virtual_memory", lambda: SimpleNamespace(available=4096))
    huge_meta_size = 10_000_000
    toc = TOC_ENTRY_STRUCT.pack(56, huge_meta_size, huge_meta_size, 0, SectionId.META, 0)
    header_body = HEADER_STRUCT.pack(b"VKP\r\n", 1, 1, 1, 56 + huge_meta_size, crc32(toc), 0)[:20]
    truncated = header_body + pack("<I", crc32(header_body)) + toc

    with pytest.raises(ProfileError, match="Header declares"):
        PreferenceProfile.from_vkp(truncated)

    path = tmp_path / "truncated.vkp"
    path.write_bytes(truncated)
    with pytest.raises(ProfileError, match="Header declares"):
        PreferenceProfile.from_vkp(path)


def test_truncated_candidate_tag_raises_profile_error():
    sections = _sections("single_rank")
    # The first name alone satisfies the minimum byte count for two candidates.
    # The reader must still detect the missing second tag.
    meta = bytearray(sections[1][:22])
    meta[12:16] = pack("<I", 2)
    meta.extend(pack("<BI", 0, 10) + b"0123456789")
    sections[1] = bytes(meta)
    with pytest.raises(ProfileError, match="Truncated candidate entry"):
        RankProfile.from_vkp(_assemble(1, sections))


def test_pack_metadata_rejects_mismatched_candidate_count():
    meta = FixedMetadata(
        num_ballots=0,
        max_ranking_length=0,
        num_candidates=2,
        payload_encoding=PayloadEncoding.DENSE,
        payload_dtype=DType.NONE,
        weight_encoding=WeightEncoding.EMPTY_FLOAT,
        weight_dtype=DType.NONE,
        weight_denominator_dtype=DType.NONE,
        has_voters=False,
    )
    with pytest.raises(ValueError, match="Candidate count"):
        metadata.pack_metadata(meta, ("A",), [])


def test_version_dispatch_checks_prefix_before_v1_header_length():
    future_prefix = vkp.PREFIX_STRUCT.pack(vkp.VKP_MAGIC, 2)
    with pytest.raises(ProfileError, match="Unsupported VKP format version"):
        PreferenceProfile.from_vkp(future_prefix)

    with pytest.raises(ValueError, match="Unsupported VKP write format version"):
        vkp.write_vkp(RankProfile()._matrix, None, format_version=2)
