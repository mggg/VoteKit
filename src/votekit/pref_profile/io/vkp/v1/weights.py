"""
Exact storage of float and rational ballot weights.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import gcd

import numpy as np
from numpy.typing import NDArray

from votekit.exceptions import ProfileError
from votekit.pref_profile.io.vkp.v1.format import (
    DTYPE_TO_NUMPY,
    DType,
    FixedMetadata,
    SectionId,
    WeightEncoding,
    narrow_unsigned_dtype,
)
from votekit.pref_profile.profile_matrix import ProfileVoterWeightData, WeightKind


@dataclass(frozen=True, slots=True)
class EncodedWeights:
    """
    Describe how to recover the ballot weights from META and the uncompressed sections.

    The encoding determines the in-memory weight kind independently of the scalar types on disk.
    In particular, an unsigned array can store integral float weights or one component of a
    fraction.

    Attributes:
        encoding (WeightEncoding): Identifies the numeric kind and the sections to decode.
        dtype (DType): Scalar type of weights or numerators, or NONE for variable-width integers
            and empty arrays.
        denominator_dtype (DType): Independently chosen denominator type for fixed-width
            fractions. All other encodings use NONE.
        sections (dict[SectionId, bytes]): Payloads in ballot order, keyed by section ID.
    """

    encoding: WeightEncoding
    dtype: DType
    denominator_dtype: DType
    sections: dict[SectionId, bytes]


def encode_weights(voter_weight_data: ProfileVoterWeightData) -> EncodedWeights:
    """
    Encode ballot weights without losing precision or changing their numeric kind.

    With no ballots, `EMPTY_FLOAT` and `EMPTY_FRACTION` distinguish the two possible kinds even
    though neither has a weight section. A nonempty profile with total weight zero still stores a
    weight for every row.

    Args:
        voter_weight_data (ProfileVoterWeightData): Validated weights and their numeric kind.

    Returns:
        EncodedWeights: The storage choices and payloads needed to recover every weight.
    """
    weights = voter_weight_data.weights

    if weights.size == 0:
        empty_encoding = (
            WeightEncoding.EMPTY_FLOAT
            if voter_weight_data.weight_kind is WeightKind.FLOAT
            else WeightEncoding.EMPTY_FRACTION
        )

        return EncodedWeights(
            encoding=empty_encoding,
            dtype=DType.NONE,
            denominator_dtype=DType.NONE,
            sections={},
        )

    if voter_weight_data.weight_kind is WeightKind.FLOAT:
        return _encode_float_weights(weights)

    return _encode_fraction_weights(weights)


def _encode_float_weights(weights: NDArray) -> EncodedWeights:
    """
    Store float weights as unsigned integers only when every weight is integral.

    The total weight is at most `2**50` and each weight is nonnegative, so every integral weight
    fits in an unsigned 64-bit integer and converts back to float64 exactly.

    Args:
        weights (NDArray): Nonempty array of validated float64 weights in ballot order.

    Returns:
        EncodedWeights: The WEIGHTS section and its encoding and scalar type. A single
            fractional value requires float64 storage for the entire array.
    """
    if np.array_equal(weights, np.floor(weights)):
        dtype = narrow_unsigned_dtype(int(weights.max()))
        encoding = WeightEncoding.UINT_EXACT
    else:
        dtype = DType.F64
        encoding = WeightEncoding.FLOAT64

        # Weights are already validated nonnegative, so signbit is set only on -0.0.
        if np.signbit(weights).any():
            weights = np.abs(weights)

    payload = weights.astype(DTYPE_TO_NUMPY[dtype], copy=False).tobytes()

    return EncodedWeights(
        encoding=encoding,
        dtype=dtype,
        denominator_dtype=DType.NONE,
        sections={SectionId.WEIGHTS: payload},
    )


def _encode_fraction_weights(weights: NDArray) -> EncodedWeights:
    """
    Store numerators and denominators in separate arrays aligned by ballot position.

    Each array uses its own smallest unsigned type. If any component exceeds 64 bits, both arrays
    use variable-width integers with separate byte offsets.

    Args:
        weights (NDArray): Nonempty array of validated `Fraction` values in ballot order.

    Returns:
        EncodedWeights: Numerator and denominator sections, any offset tables, and the encoding
            and scalar types to record in META.
    """
    numerators = [int(weight.numerator) for weight in weights]
    denominators = [int(weight.denominator) for weight in weights]
    max_numerator, max_denominator = max(numerators), max(denominators)

    if max(max_numerator, max_denominator) < 2**64:
        numerator_dtype = narrow_unsigned_dtype(max_numerator)
        denominator_dtype = narrow_unsigned_dtype(max_denominator)

        return EncodedWeights(
            encoding=WeightEncoding.FRACTION_UINT_PAIRS,
            dtype=numerator_dtype,
            denominator_dtype=denominator_dtype,
            sections={
                SectionId.WEIGHTS_NUMERATOR: np.asarray(
                    numerators, DTYPE_TO_NUMPY[numerator_dtype]
                ).tobytes(),
                SectionId.WEIGHTS_DENOMINATOR: np.asarray(
                    denominators, DTYPE_TO_NUMPY[denominator_dtype]
                ).tobytes(),
            },
        )

    numerator_offsets, numerator_bytes = _encode_integers(numerators)
    denominator_offsets, denominator_bytes = _encode_integers(denominators)

    return EncodedWeights(
        encoding=WeightEncoding.FRACTION_BIGINT_PAIRS,
        dtype=DType.NONE,
        denominator_dtype=DType.NONE,
        sections={
            SectionId.WEIGHTS_NUMERATOR_OFFSETS: numerator_offsets,
            SectionId.WEIGHTS_NUMERATOR_BYTES: numerator_bytes,
            SectionId.WEIGHTS_DENOMINATOR_OFFSETS: denominator_offsets,
            SectionId.WEIGHTS_DENOMINATOR_BYTES: denominator_bytes,
        },
    )


def _encode_integers(values: list[int]) -> tuple[bytes, bytes]:
    """
    Encode unsigned integers in the fewest little-endian bytes needed for each value.

    Args:
        values (list[int]): Nonnegative numerators or positive denominators in ballot order.

    Returns:
        tuple[bytes, bytes]: Unsigned 64-bit byte offsets followed by the concatenated integer
            data. The offsets include a final endpoint. Equal adjacent offsets represent zero,
            which occupies no bytes.
    """
    offsets = np.zeros(len(values) + 1, dtype="<u8")
    payload = bytearray()

    for index, value in enumerate(values, start=1):
        payload.extend(value.to_bytes((value.bit_length() + 7) // 8, "little"))
        offsets[index] = len(payload)

    return offsets.tobytes(), bytes(payload)


def _decode_integers(offsets: bytes, payload: bytes) -> list[int]:
    """
    Decode one unsigned integer per ballot from a variable-width component array.

    Args:
        offsets (bytes): Little-endian uint64 offsets already checked to start at zero, never
            decrease and end at the payload length.
        payload (bytes): Concatenated little-endian integers in ballot order.

    Returns:
        list[int]: Decoded values, with zero for each empty byte slice.

    Raises:
        ProfileError: A nonempty slice has a redundant most significant zero byte.
    """
    values: list[int] = []
    start_byte = 0

    for offset in np.frombuffer(offsets, "<u8")[1:]:
        end_byte = int(offset)

        if end_byte > start_byte and payload[end_byte - 1] == 0:
            raise ProfileError(
                f"Non-minimal bigint in fraction weights (byte slice [{start_byte}:{end_byte}])."
            )

        values.append(int.from_bytes(payload[start_byte:end_byte], "little"))
        start_byte = end_byte

    return values


def _decode_fraction(numerator: int, denominator: int) -> Fraction:
    """
    Check that the stored pair is in lowest terms before `Fraction` can reduce it.

    In particular, the only valid representation of zero is 0/1.

    Args:
        numerator (int): Unsigned numerator read from the file.
        denominator (int): Unsigned denominator for the same ballot.

    Returns:
        Fraction: The exact ballot weight.

    Raises:
        ProfileError: The denominator is zero or the pair has a common factor greater than one.
    """
    if denominator == 0 or gcd(numerator, denominator) != 1:
        raise ProfileError(
            f"Fraction weight {numerator}/{denominator} must be reduced "
            "with a positive denominator."
        )

    return Fraction(numerator, denominator)


def decode_weights(
    meta: FixedMetadata, sections: dict[SectionId, bytes]
) -> tuple[NDArray, WeightKind]:
    """
    Restore one float64 or exact fraction per ballot in the original row order.

    Uniform fixed-width fractions can share a single immutable value. The shared voter data
    constructor still counts every row when validating the total weight.

    Args:
        meta (FixedMetadata): Weight encoding, scalar types, and row count.
        sections (dict[SectionId, bytes]): Uncompressed sections with verified lengths and, for
            variable-width integers, verified byte offsets.

    Returns:
        tuple[NDArray, WeightKind]: A float64 array or an object array of `Fraction` values and
            its numeric kind, including for an empty profile.

    Raises:
        ProfileError: A fraction is unreduced, has a zero denominator, or uses redundant high
            bytes.
    """
    encoding = meta.weight_encoding

    if encoding is WeightEncoding.EMPTY_FLOAT:
        return np.empty(0, np.float64), WeightKind.FLOAT

    if encoding is WeightEncoding.EMPTY_FRACTION:
        return np.empty(0, object), WeightKind.FRACTION

    if encoding in (WeightEncoding.UINT_EXACT, WeightEncoding.FLOAT64):
        stored = np.frombuffer(sections[SectionId.WEIGHTS], DTYPE_TO_NUMPY[meta.weight_dtype])
        weights = stored.astype(np.float64)
        weights[weights == 0] = 0.0

        return weights, WeightKind.FLOAT

    if encoding is WeightEncoding.FRACTION_UINT_PAIRS:
        numerators = np.frombuffer(
            sections[SectionId.WEIGHTS_NUMERATOR], DTYPE_TO_NUMPY[meta.weight_dtype]
        )
        denominators = np.frombuffer(
            sections[SectionId.WEIGHTS_DENOMINATOR], DTYPE_TO_NUMPY[meta.weight_denominator_dtype]
        )

        if np.all(numerators == numerators[0]) and np.all(denominators == denominators[0]):
            weight = _decode_fraction(int(numerators[0]), int(denominators[0]))

            return np.full(meta.num_ballots, weight, object), WeightKind.FRACTION
    else:
        numerators = _decode_integers(
            sections[SectionId.WEIGHTS_NUMERATOR_OFFSETS],
            sections[SectionId.WEIGHTS_NUMERATOR_BYTES],
        )
        denominators = _decode_integers(
            sections[SectionId.WEIGHTS_DENOMINATOR_OFFSETS],
            sections[SectionId.WEIGHTS_DENOMINATOR_BYTES],
        )

    fractions = np.fromiter(
        (
            _decode_fraction(int(numerator), int(denominator))
            for numerator, denominator in zip(numerators, denominators, strict=True)
        ),
        dtype=object,
        count=meta.num_ballots,
    )

    return fractions, WeightKind.FRACTION
