from dataclasses import replace

import pytest

from votekit.pref_profile.io.vkp.v1.format import (
    CompressionKind,
    DType,
    FileHeader,
    FixedMetadata,
    PayloadEncoding,
    ProfileKind,
    SectionId,
    TocEntry,
    WeightEncoding,
)


@pytest.mark.parametrize(
    ("section_count", "toc_size", "toc_end"),
    [(1, 32, 56), (9, 288, 312)],
)
def test_header_toc_bounds(section_count: int, toc_size: int, toc_end: int) -> None:
    header = FileHeader(1, ProfileKind.RANK, section_count, toc_end, 0, 0)

    assert header.toc_size == toc_size
    assert header.toc_end == toc_end

    with pytest.raises(ValueError, match="total_file_size"):
        replace(header, total_file_size=toc_end - 1)


@pytest.mark.parametrize(
    ("record", "field", "value"),
    [
        (FileHeader(1, ProfileKind.RANK, 1, 82, 0, 0), "section_count", 1.5),
        (FileHeader(1, ProfileKind.RANK, 1, 82, 0, 0), "format_version", True),
        (FileHeader(1, ProfileKind.RANK, 1, 82, 0, 0), "section_count", ProfileKind.RANK),
        (TocEntry(56, 26, 26, 0, SectionId.META, CompressionKind.NONE), "offset", 56.0),
        (
            FixedMetadata(
                num_ballots=0,
                max_ranking_length=0,
                num_candidates=0,
                payload_encoding=PayloadEncoding.DENSE,
                payload_dtype=DType.NONE,
                weight_encoding=WeightEncoding.EMPTY_FLOAT,
                weight_dtype=DType.NONE,
                weight_denominator_dtype=DType.NONE,
                has_voters=False,
            ),
            "num_candidates",
            0.5,
        ),
    ],
)
def test_integer_fields_reject_wrong_types_within_range(
    record: FileHeader | TocEntry | FixedMetadata, field: str, value: object
) -> None:
    with pytest.raises(ValueError, match=field):
        replace(record, **{field: value})
