"""
Binary layouts and on-disk codes for VKP version 1.

The file header precedes the table of contents. Each table entry gives a section's file offset,
stored and uncompressed lengths, checksum of the stored bytes, ID, and compression method. All
multibyte fields use little-endian byte order.
"""

from dataclasses import dataclass
from enum import IntEnum
from struct import Struct

import numpy as np

FORMAT_VERSION = 1

MIN_SECTION_COUNT = 1
MAX_SECTION_COUNT = 9

COMPRESSION_THRESHOLD_BYTES = 64
ZSTD_COMPRESSION_LEVEL = 1

_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1

HEADER_STRUCT = Struct("<5sBBBQII")
FIXED_METADATA_STRUCT = Struct("<QIIBBBBBB")
TOC_ENTRY_STRUCT = Struct("<QQQIHH")

U32_STRUCT = Struct("<I")
U64_STRUCT = Struct("<Q")


class ProfileKind(IntEnum):
    """
    Header code identifying whether ballot rows contain rankings or candidate scores.
    """

    RANK = 1
    SCORE = 2


class CompressionKind(IntEnum):
    """
    Storage method for a single section. ZSTD denotes one Zstandard frame.
    """

    NONE = 0
    ZSTD = 1


class SectionId(IntEnum):
    """
    Identifier for a section in the table of contents.

    META comes first and determines which other sections are present. Within the voter sections,
    row offsets index the sequence of voter strings and string offsets index the concatenated
    UTF-8 bytes. Both offset arrays include a final end offset.
    """

    META = 1
    RANKINGS = 2
    SCORES = 3
    WEIGHTS = 4
    WEIGHTS_NUMERATOR = 5
    WEIGHTS_DENOMINATOR = 6
    WEIGHTS_NUMERATOR_OFFSETS = 7
    WEIGHTS_NUMERATOR_BYTES = 8
    WEIGHTS_DENOMINATOR_OFFSETS = 9
    WEIGHTS_DENOMINATOR_BYTES = 10
    VOTERS_ROW_OFFSETS = 11
    VOTERS_STR_OFFSETS = 12
    VOTERS_STR_DATA = 13


class DType(IntEnum):
    """
    Scalar type for ranking, score, and weight arrays on disk.

    The numeric suffix gives the width in bits. NONE marks an unused dtype field in META.
    """

    NONE = 0
    I8 = 1
    I16 = 2
    I32 = 3
    U8 = 4
    U16 = 5
    U32 = 6
    U64 = 7
    F64 = 8


class PayloadEncoding(IntEnum):
    """
    Layout of the ranking or score matrix. DENSE stores ballot rows consecutively.
    """

    DENSE = 0


class WeightEncoding(IntEnum):
    """
    Representation of ballot weights on disk and their numeric kind in memory.

    EMPTY_FLOAT and EMPTY_FRACTION preserve the weight kind when there are no ballot rows.
    UINT_EXACT stores integral float weights as unsigned integers. FLOAT64 preserves the 64-bit
    floating-point representation. Both fraction encodings store reduced numerators and
    denominators separately. FRACTION_UINT_PAIRS uses a fixed integer width for each array.
    FRACTION_BIGINT_PAIRS uses byte offsets to delimit integers of variable width.
    """

    EMPTY_FLOAT = 0
    EMPTY_FRACTION = 1
    UINT_EXACT = 2
    FLOAT64 = 3
    FRACTION_UINT_PAIRS = 4
    FRACTION_BIGINT_PAIRS = 5


class CandidateTypeTag(IntEnum):
    """
    Tag preceding each candidate in the metadata table.

    UTF8_STR preserves string identities such as `"1"` alongside the integer `1`. U64_INT stores
    nonnegative integers below `2**64`. BIGINT stores larger integers in the fewest little-endian
    bytes that represent the value.
    """

    UTF8_STR = 0
    U64_INT = 1
    BIGINT = 2


DTYPE_TO_NUMPY: dict[DType, np.dtype] = {
    DType.I8: np.dtype("<i1"),
    DType.I16: np.dtype("<i2"),
    DType.I32: np.dtype("<i4"),
    DType.U8: np.dtype("<u1"),
    DType.U16: np.dtype("<u2"),
    DType.U32: np.dtype("<u4"),
    DType.U64: np.dtype("<u8"),
    DType.F64: np.dtype("<f8"),
}

RANKING_DTYPES: frozenset[DType] = frozenset(
    {
        DType.I8,
        DType.I16,
        DType.I32,
    }
)


SCORE_DTYPES: frozenset[DType] = frozenset(
    {
        DType.U8,
        DType.U16,
        DType.U32,
        DType.F64,
    }
)

UNSIGNED_INT_DTYPES: frozenset[DType] = frozenset(
    {
        DType.U8,
        DType.U16,
        DType.U32,
        DType.U64,
    }
)


def narrow_unsigned_dtype(maximum: int) -> DType:
    """
    Choose the narrowest unsigned type that can store every value in an array.

    Args:
        maximum (int): Largest value in the array. The caller must ensure that all values
            are nonnegative and below `2**64`.

    Returns:
        DType: The smallest of `U8`, `U16`, `U32`, and `U64` that can represent `maximum`.
    """
    if maximum < 256:
        return DType.U8
    if maximum < 65536:
        return DType.U16
    if maximum < 2**32:
        return DType.U32
    return DType.U64


def _require_integer(field: str, value: object) -> None:
    """
    Reject booleans and integer enum members even though both are subclasses of `int`.

    Args:
        field (str): Field name to include in the error message.
        value (object): Supplied field value before range validation.

    Raises:
        ValueError: The value is a boolean, an `IntEnum` member, or a non-integer.
    """
    if not isinstance(value, int) or isinstance(value, (bool, IntEnum)):
        raise ValueError(f"{field} ({value!r}) must be an integer.")


@dataclass(frozen=True, slots=True)
class FileHeader:
    """
    Fields following the magic signature in the 24-byte VKP v1 header.

    The declared file size must accommodate the header and one table of contents entry per
    section. Verifying the signature, both checksums, and the actual file size requires access to
    the file bytes and belongs to the container parser.

    Attributes:
        format_version (int): Version of the binary layout. Must be 1.
        profile_kind (ProfileKind): Determines how to interpret the ballot matrix.
        section_count (int): Number of sections, including META. Must be between 1 and 9.
        total_file_size (int): Length of the entire file in bytes, including padding.
        toc_crc32 (int): CRC-32 of the complete table of contents.
        header_crc32 (int): CRC-32 of the first 20 header bytes, including `toc_crc32`.

    Raises:
        ValueError: A field has the wrong type or falls outside its allowed range, or the declared
            file size cannot accommodate the header and table of contents.
    """

    format_version: int
    profile_kind: ProfileKind
    section_count: int
    total_file_size: int
    toc_crc32: int
    header_crc32: int

    def __post_init__(self) -> None:
        """
        Check the header fields and the minimum file size implied by the section count.

        Raises:
            ValueError: A field is invalid for v1 or the table of contents would extend past
                the declared end of the file.
        """
        _require_integer("format_version", self.format_version)
        _require_integer("section_count", self.section_count)
        _require_integer("total_file_size", self.total_file_size)
        _require_integer("toc_crc32", self.toc_crc32)
        _require_integer("header_crc32", self.header_crc32)

        if self.format_version != FORMAT_VERSION:
            raise ValueError(
                f"format_version ({self.format_version}) must be {FORMAT_VERSION} for VKP v1."
            )

        if not isinstance(self.profile_kind, ProfileKind):
            raise ValueError(f"profile_kind ({self.profile_kind!r}) must be a ProfileKind member.")

        if not (MIN_SECTION_COUNT <= self.section_count <= MAX_SECTION_COUNT):
            raise ValueError(
                f"section_count ({self.section_count}) must be between "
                f"{MIN_SECTION_COUNT} and {MAX_SECTION_COUNT}."
            )

        if not (self.toc_end <= self.total_file_size <= _U64_MAX):
            raise ValueError(
                f"total_file_size ({self.total_file_size}) must be between "
                f"{self.toc_end} and {_U64_MAX}."
            )

        if not (0 <= self.toc_crc32 <= _U32_MAX):
            raise ValueError(f"toc_crc32 ({self.toc_crc32}) must fit in u32.")

        if not (0 <= self.header_crc32 <= _U32_MAX):
            raise ValueError(f"header_crc32 ({self.header_crc32}) must fit in u32.")

    @property
    def toc_size(self) -> int:
        """
        Size of the table of contents in bytes, excluding the file header.
        """
        return self.section_count * TOC_ENTRY_STRUCT.size

    @property
    def toc_end(self) -> int:
        """
        Byte offset immediately after the table of contents, relative to the container start.
        """
        return HEADER_STRUCT.size + self.toc_size


@dataclass(frozen=True, slots=True)
class TocEntry:
    """
    Location, size, and storage method of one VKP v1 section.

    Each section starts on an 8-byte boundary. The container parser checks that this is the first
    such boundary after the preceding data, that sections appear in the required order, and that
    each section fits in the file.

    Attributes:
        offset (int): Byte offset of the section from the start of the file.
        stored_length (int): Number of bytes on disk, excluding alignment padding.
        raw_length (int): Number of bytes after decompression. For uncompressed sections, this
            equals `stored_length`.
        crc32 (int): CRC-32 of the stored bytes, verifiable before decompression.
        section_id (SectionId): Identifies the data in this section.
        compression_kind (CompressionKind): Compression applied to this section. META always uses
            `CompressionKind.NONE`.

    Raises:
        ValueError: A field has the wrong type, a value or section end is out of range, the offset
            is misaligned, META is compressed, or an uncompressed section declares unequal
            lengths.
    """

    offset: int
    stored_length: int
    raw_length: int
    crc32: int
    section_id: SectionId
    compression_kind: CompressionKind

    def __post_init__(self) -> None:
        """
        Check the section's alignment, byte range, and compression constraints in isolation.

        Raises:
            ValueError: A field is invalid, the section end exceeds the unsigned 64-bit range,
                or the compression method conflicts with the section ID or lengths.
        """
        _require_integer("offset", self.offset)
        _require_integer("stored_length", self.stored_length)
        _require_integer("raw_length", self.raw_length)
        _require_integer("crc32", self.crc32)

        if not isinstance(self.section_id, SectionId):
            raise ValueError(f"section_id ({self.section_id!r}) must be a SectionId member.")

        if not isinstance(self.compression_kind, CompressionKind):
            raise ValueError(
                f"compression_kind ({self.compression_kind!r}) must be a CompressionKind member."
            )

        if not (0 <= self.offset <= _U64_MAX):
            raise ValueError(f"offset ({self.offset}) must fit in u64.")

        if self.offset % 8 != 0:
            raise ValueError(
                f"Section {self.section_id.name} offset ({self.offset}) must be 8-byte aligned."
            )

        if not (0 <= self.stored_length <= _U64_MAX):
            raise ValueError(f"stored_length ({self.stored_length}) must fit in u64.")

        if not (0 <= self.raw_length <= _U64_MAX):
            raise ValueError(f"raw_length ({self.raw_length}) must fit in u64.")

        if self.end > _U64_MAX:
            raise ValueError(f"Section {self.section_id.name} end ({self.end}) exceeds u64 range.")

        if not (0 <= self.crc32 <= _U32_MAX):
            raise ValueError(f"crc32 ({self.crc32}) must fit in u32.")

        if self.section_id is SectionId.META and self.compression_kind is not CompressionKind.NONE:
            raise ValueError(
                f"META section must use CompressionKind.NONE, got {self.compression_kind.name}."
            )

        if self.compression_kind is CompressionKind.NONE and self.stored_length != self.raw_length:
            raise ValueError(
                f"Uncompressed section {self.section_id.name} stored_length "
                f"({self.stored_length}) must equal raw_length ({self.raw_length})."
            )

    @property
    def end(self) -> int:
        """
        Exclusive byte offset of the section end, before any padding for the next section.
        """
        return self.offset + self.stored_length


@dataclass(frozen=True, slots=True)
class FixedMetadata:
    """
    Matrix dimensions and storage choices in the first 22 bytes of META.

    With no ballot rows, the file omits the matrix, weights, and voter sections. The weight
    encoding still distinguishes an empty float array from an empty array of fractions.

    For profiles with ballot rows, the header's profile kind determines which dimension gives the
    matrix width. The metadata parser uses that information to check the payload dtype and to
    require a zero ranking length for score profiles.

    Attributes:
        num_ballots (int): Number of matrix rows, including zero-weight ballots.
        max_ranking_length (int): Number of ranking columns, including any trailing padding.
        num_candidates (int): Number of declared candidates and, for scores, the matrix width.
        payload_encoding (PayloadEncoding): Layout of the ballot matrix.
        payload_dtype (DType): Scalar type of the matrix entries, or `DType.NONE` when the matrix
            has no elements.
        weight_encoding (WeightEncoding): Storage format and numeric kind of the ballot weights.
        weight_dtype (DType): Scalar type of stored float weights or fixed-width numerators,
            including unsigned integers for integral float weights. Otherwise `DType.NONE`.
        weight_denominator_dtype (DType): Unsigned type of fixed-width denominators, chosen
            independently of the numerator type. Otherwise `DType.NONE`.
        has_voters (bool): Whether the file includes voter identifiers.

    Raises:
        ValueError: A field has the wrong type, a dimension is out of range, an empty profile
            declares a payload dtype or voters, or the weight encoding is inconsistent with the
            ballot count or weight dtypes.
    """

    num_ballots: int
    max_ranking_length: int
    num_candidates: int
    payload_encoding: PayloadEncoding
    payload_dtype: DType
    weight_encoding: WeightEncoding
    weight_dtype: DType
    weight_denominator_dtype: DType
    has_voters: bool

    def __post_init__(self) -> None:
        """
        Check the metadata constraints that hold for both ranked and scored profiles.

        Raises:
            ValueError: A field is invalid or the payload, voter flag, or weight encoding is
                inconsistent with the ballot count or declared scalar types.
        """
        _require_integer("num_ballots", self.num_ballots)
        _require_integer("max_ranking_length", self.max_ranking_length)
        _require_integer("num_candidates", self.num_candidates)

        if not (0 <= self.num_ballots <= _U64_MAX):
            raise ValueError(f"num_ballots ({self.num_ballots}) must fit in u64.")

        if not (0 <= self.max_ranking_length <= _U32_MAX):
            raise ValueError(f"max_ranking_length ({self.max_ranking_length}) must fit in u32.")

        if not (0 <= self.num_candidates <= _U32_MAX):
            raise ValueError(f"num_candidates ({self.num_candidates}) must fit in u32.")

        if not isinstance(self.payload_encoding, PayloadEncoding):
            raise ValueError(
                f"payload_encoding ({self.payload_encoding!r}) must be a PayloadEncoding member."
            )

        if not isinstance(self.payload_dtype, DType):
            raise ValueError(f"payload_dtype ({self.payload_dtype!r}) must be a DType member.")

        if not isinstance(self.weight_encoding, WeightEncoding):
            raise ValueError(
                f"weight_encoding ({self.weight_encoding!r}) must be a WeightEncoding member."
            )

        if not isinstance(self.weight_dtype, DType):
            raise ValueError(f"weight_dtype ({self.weight_dtype!r}) must be a DType member.")

        if not isinstance(self.weight_denominator_dtype, DType):
            raise ValueError(
                f"weight_denominator_dtype ({self.weight_denominator_dtype!r}) "
                "must be a DType member."
            )

        if not isinstance(self.has_voters, bool):
            raise ValueError(f"has_voters ({self.has_voters!r}) must be a bool.")

        if self.num_ballots == 0:
            if self.payload_dtype is not DType.NONE:
                raise ValueError(
                    f"payload_dtype ({self.payload_dtype.name}) must be NONE when num_ballots is 0."
                )

            if self.has_voters:
                raise ValueError("has_voters must be False when num_ballots is 0.")

        self._validate_weight_encoding()

    def _validate_weight_encoding(self) -> None:
        """
        Check that the ballot count and both weight dtypes agree with the encoding.

        Empty arrays and arbitrary-precision fractions both leave the two dtype fields unused. For
        arbitrary-precision fractions, offsets delimit each integer's bytes.

        Raises:
            ValueError: The encoding requires a different ballot count or weight dtype.
        """
        match self.weight_encoding:
            case WeightEncoding.EMPTY_FLOAT | WeightEncoding.EMPTY_FRACTION:
                if self.num_ballots != 0:
                    raise ValueError(
                        f"{self.weight_encoding.name} requires num_ballots == 0, "
                        f"got {self.num_ballots}."
                    )
                if (
                    self.weight_dtype is not DType.NONE
                    or self.weight_denominator_dtype is not DType.NONE
                ):
                    raise ValueError(
                        f"{self.weight_encoding.name} requires NONE weight dtypes, got "
                        f"({self.weight_dtype.name}, {self.weight_denominator_dtype.name})."
                    )

            case WeightEncoding.UINT_EXACT:
                if self.num_ballots == 0:
                    raise ValueError("UINT_EXACT requires num_ballots > 0.")
                if self.weight_dtype not in UNSIGNED_INT_DTYPES:
                    raise ValueError(
                        f"UINT_EXACT requires an unsigned integer weight_dtype, "
                        f"got {self.weight_dtype.name}."
                    )
                if self.weight_denominator_dtype is not DType.NONE:
                    raise ValueError(
                        f"UINT_EXACT requires weight_denominator_dtype == NONE, "
                        f"got {self.weight_denominator_dtype.name}."
                    )

            case WeightEncoding.FLOAT64:
                if self.num_ballots == 0:
                    raise ValueError("FLOAT64 requires num_ballots > 0.")
                if self.weight_dtype is not DType.F64:
                    raise ValueError(
                        f"FLOAT64 requires weight_dtype == F64, got {self.weight_dtype.name}."
                    )
                if self.weight_denominator_dtype is not DType.NONE:
                    raise ValueError(
                        f"FLOAT64 requires weight_denominator_dtype == NONE, "
                        f"got {self.weight_denominator_dtype.name}."
                    )

            case WeightEncoding.FRACTION_UINT_PAIRS:
                if self.num_ballots == 0:
                    raise ValueError("FRACTION_UINT_PAIRS requires num_ballots > 0.")
                if self.weight_dtype not in UNSIGNED_INT_DTYPES:
                    raise ValueError(
                        f"FRACTION_UINT_PAIRS requires an unsigned integer weight_dtype, "
                        f"got {self.weight_dtype.name}."
                    )
                if self.weight_denominator_dtype not in UNSIGNED_INT_DTYPES:
                    raise ValueError(
                        "FRACTION_UINT_PAIRS requires an unsigned integer "
                        f"weight_denominator_dtype, got {self.weight_denominator_dtype.name}."
                    )

            case WeightEncoding.FRACTION_BIGINT_PAIRS:
                if self.num_ballots == 0:
                    raise ValueError("FRACTION_BIGINT_PAIRS requires num_ballots > 0.")
                if (
                    self.weight_dtype is not DType.NONE
                    or self.weight_denominator_dtype is not DType.NONE
                ):
                    raise ValueError(
                        f"FRACTION_BIGINT_PAIRS requires NONE weight dtypes, got "
                        f"({self.weight_dtype.name}, {self.weight_denominator_dtype.name})."
                    )
