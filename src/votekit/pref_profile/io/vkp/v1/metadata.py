"""
VKP v1 candidate identities, tie tables, and ballot-to-voter offsets.
"""

from io import BytesIO

import numpy as np
from numpy.typing import NDArray

from votekit.exceptions import ProfileError
from votekit.pref_profile.io.vkp.v1.format import (
    FIXED_METADATA_STRUCT,
    RANKING_DTYPES,
    SCORE_DTYPES,
    U32_STRUCT,
    U64_STRUCT,
    CandidateTypeTag,
    DType,
    FixedMetadata,
    PayloadEncoding,
    ProfileKind,
    SectionId,
    WeightEncoding,
)
from votekit.types import Candidate
from votekit.utils.common_utils import _validate_candidate_names


def _validate_unique_candidates(candidates: tuple[Candidate, ...]) -> None:
    """
    Check that each candidate has a valid identity and occupies a single index in META.

    An integer and its decimal string, such as `1` and `"1"`, identify distinct candidates.
    Declaring both emits a warning because their printed names can be indistinguishable.

    Args:
        candidates (tuple[Candidate, ...]): Candidate identities in declared order.

    Raises:
        TypeError: A candidate is a boolean or has an unsupported type.
        ValueError: An integer is negative, a name is invalid or has surrounding whitespace,
            or an identity appears more than once.
        ProfileError: A candidate name is reserved for a ranking column.
    """
    _validate_candidate_names(candidates, "VKP candidates", require_stripped_names=True)

    seen: set[Candidate] = set()
    for candidate in candidates:
        if candidate in seen:
            raise ValueError(f"Duplicate VKP candidate: {candidate!r}.")

        seen.add(candidate)


def pack_metadata(
    meta: FixedMetadata, candidates: tuple[Candidate, ...], ties: list[tuple[int, ...]] | None
) -> bytes:
    """
    Encode matrix dimensions, candidate identities and any ranking ties in META.

    Candidate type tags distinguish integer identifiers from names such as `"1"`. A ranked profile
    with no ties stores a tie count of zero. A scored profile omits the count entirely.

    Args:
        meta (FixedMetadata): Matrix dimensions and section encodings.
        candidates (tuple[Candidate, ...]): Distinct normalized strings or nonnegative integer
            identifiers in declared order.
        ties (list[tuple[int, ...]] | None): Used ties in lexicographic order for rankings, or
            None for scores. The caller supplies strictly increasing candidate indices within each
            tie.

    Returns:
        bytes: Complete uncompressed META payload.

    Raises:
        ValueError: Candidate identities are invalid or repeated, or their count differs from
            `meta.num_candidates`.
        TypeError: A candidate is a boolean or has an unsupported type.
        ProfileError: A candidate name is reserved for a ranking column.
    """
    if len(candidates) != meta.num_candidates:
        raise ValueError(
            f"Candidate count ({len(candidates)}) does not match meta.num_candidates "
            f"({meta.num_candidates})."
        )

    _validate_unique_candidates(candidates)

    result = bytearray(
        FIXED_METADATA_STRUCT.pack(
            meta.num_ballots,
            meta.max_ranking_length,
            meta.num_candidates,
            meta.payload_encoding,
            meta.payload_dtype,
            meta.weight_encoding,
            meta.weight_dtype,
            meta.weight_denominator_dtype,
            meta.has_voters,
        )
    )

    for candidate in candidates:
        if isinstance(candidate, str):
            result.append(CandidateTypeTag.UTF8_STR)
            payload = candidate.encode()
        elif candidate < 2**64:
            result.append(CandidateTypeTag.U64_INT)
            result.extend(U64_STRUCT.pack(candidate))
            continue
        else:
            result.append(CandidateTypeTag.BIGINT)
            payload = candidate.to_bytes((candidate.bit_length() + 7) // 8, "little")

        result.extend(U32_STRUCT.pack(len(payload)))
        result.extend(payload)

    if ties is not None:
        result.extend(U32_STRUCT.pack(len(ties)))

        for members in ties:
            result.extend(U32_STRUCT.pack(len(members)))
            result.extend(np.asarray(members, dtype="<u4").tobytes())

    return bytes(result)


def unpack_fixed_metadata(data: bytes, kind: ProfileKind) -> FixedMetadata:
    """
    Validate the fixed META fields against the profile kind and available table bytes.

    Rankings have one column per position and scores have one column per candidate. A matrix with
    either dimension zero must declare `DType.NONE`. The remaining bytes must accommodate at least
    the smallest possible entry for each declared candidate.

    Args:
        data (bytes): Complete META section, including the variable-length tables.
        kind (ProfileKind): Profile kind from the file header.

    Returns:
        FixedMetadata: Fields consistent with the profile kind and empty dimensions.

    Raises:
        ProfileError: The block is truncated, the voter flag is invalid, the matrix shape or type
            disagrees with the profile kind, or the candidate table cannot fit.
        ValueError: An encoding or scalar type is unknown, or the fixed fields are inconsistent.
    """
    if len(data) < FIXED_METADATA_STRUCT.size:
        raise ProfileError(
            f"Truncated fixed META block: got {len(data)} bytes, "
            f"need at least {FIXED_METADATA_STRUCT.size}."
        )

    (
        num_ballots,
        max_ranking_length,
        num_candidates,
        payload_encoding_code,
        payload_dtype_code,
        weight_encoding_code,
        weight_dtype_code,
        weight_denominator_dtype_code,
        has_voters_flag,
    ) = FIXED_METADATA_STRUCT.unpack_from(data)

    if has_voters_flag > 1:
        raise ProfileError(f"META has_voters ({has_voters_flag}) must be 0 or 1.")

    meta = FixedMetadata(
        num_ballots=num_ballots,
        max_ranking_length=max_ranking_length,
        num_candidates=num_candidates,
        payload_encoding=PayloadEncoding(payload_encoding_code),
        payload_dtype=DType(payload_dtype_code),
        weight_encoding=WeightEncoding(weight_encoding_code),
        weight_dtype=DType(weight_dtype_code),
        weight_denominator_dtype=DType(weight_denominator_dtype_code),
        has_voters=has_voters_flag == 1,
    )

    if kind is ProfileKind.SCORE and max_ranking_length > 0:
        raise ProfileError(
            f"Score profiles require max_ranking_length == 0, got {max_ranking_length}."
        )

    num_columns = max_ranking_length if kind is ProfileKind.RANK else num_candidates
    allowed_dtypes = RANKING_DTYPES if kind is ProfileKind.RANK else SCORE_DTYPES

    if num_ballots == 0 or num_columns == 0:
        allowed_dtypes = frozenset({DType.NONE})

    if meta.payload_dtype not in allowed_dtypes:
        allowed_names = ", ".join(dtype.name for dtype in sorted(allowed_dtypes))
        raise ProfileError(
            f"Invalid META payload_dtype ({meta.payload_dtype.name}) for {kind.name} matrix "
            f"of shape ({num_ballots}, {num_columns}). Allowed: {allowed_names}."
        )

    # Even an empty string needs a one-byte tag and a four-byte length.
    remaining_bytes = len(data) - FIXED_METADATA_STRUCT.size

    if num_candidates * 5 > remaining_bytes:
        raise ProfileError(
            f"Candidate count ({num_candidates}) requires at least {num_candidates * 5} bytes, "
            f"but only {remaining_bytes} META bytes remain."
        )

    return meta


def _read_candidate(stream: BytesIO, meta_end_offset: int) -> Candidate:
    """
    Decode one tagged candidate without reading a variable-length value past META.

    Integers below `2**64` have a dedicated tag and occupy eight bytes. Larger integers use the
    fewest little-endian bytes possible, so their last byte must be nonzero.

    Args:
        stream (BytesIO): META stream positioned at the candidate's type tag.
        meta_end_offset (int): Byte offset immediately after META in `stream`.

    Returns:
        Candidate: The decoded name or nonnegative integer identifier.

    Raises:
        ProfileError: The tag is missing, the payload extends past META, or a large integer
            uses more bytes than necessary or fits in the fixed-width representation.
        ValueError: The type tag is unknown.
        UnicodeDecodeError: The candidate name is not valid UTF-8.
        struct.error: The fixed-width integer or payload length is truncated.
    """
    raw_tag = stream.read(1)

    if len(raw_tag) == 0:
        raise ProfileError("Truncated candidate entry in META.")

    tag = CandidateTypeTag(raw_tag[0])

    if tag is CandidateTypeTag.U64_INT:
        return U64_STRUCT.unpack(stream.read(U64_STRUCT.size))[0]

    payload_length = U32_STRUCT.unpack(stream.read(U32_STRUCT.size))[0]
    remaining_bytes = meta_end_offset - stream.tell()

    if payload_length > remaining_bytes:
        raise ProfileError(
            f"Candidate length ({payload_length} bytes) exceeds remaining META bytes "
            f"({remaining_bytes})."
        )

    payload = stream.read(payload_length)

    if tag is CandidateTypeTag.UTF8_STR:
        return payload.decode()

    if payload_length <= 8 or payload[-1] == 0:
        raise ProfileError(f"Noncanonical bigint candidate in META (byte length {payload_length}).")

    return int.from_bytes(payload, "little")


def unpack_tables(
    data: bytes, meta: FixedMetadata, kind: ProfileKind
) -> tuple[tuple[Candidate, ...], list[frozenset[Candidate]]]:
    """
    Restore candidate identities and tied sets in the order used by ranking IDs.

    Singleton IDs index the declared candidates. Tie IDs start immediately after the last
    singleton and index the ties in lexicographic order of their candidate-index tuples. Even an
    unused tie occupies an ID, so dropping it could change the meaning of later IDs.

    Args:
        data (bytes): Complete META section.
        meta (FixedMetadata): Validated counts and payload type.
        kind (ProfileKind): Only ranked profiles have a tie table.

    Returns:
        tuple[tuple[Candidate, ...], list[frozenset[Candidate]]]: Candidates in declared order and
            tied sets in ranking ID order. The list is empty for scores.

    Raises:
        ProfileError: A table violates the ordering, size, or identity constraints.
        ValueError: A candidate tag, name, or UTF-8 sequence is invalid.
        struct.error: A fixed-width field is truncated.
    """
    stream = BytesIO(data)
    stream.seek(FIXED_METADATA_STRUCT.size)

    candidates = tuple(_read_candidate(stream, len(data)) for _ in range(meta.num_candidates))
    _validate_unique_candidates(candidates)

    ties: list[frozenset[Candidate]] = []
    if kind is ProfileKind.RANK:
        ties = _read_ties(
            stream,
            len(data),
            candidates,
            has_payload=meta.payload_dtype is not DType.NONE,
        )

    trailing_bytes = len(data) - stream.tell()

    if trailing_bytes > 0:
        raise ProfileError(f"Found {trailing_bytes} trailing byte(s) in META.")

    return candidates, ties


def _read_ties(
    stream: BytesIO,
    meta_end_offset: int,
    candidates: tuple[Candidate, ...],
    *,
    has_payload: bool,
) -> list[frozenset[Candidate]]:
    """
    Read distinct ties in the order that assigns their ranking IDs.

    The smallest tie occupies three unsigned 32-bit fields for its length and two members.
    Checking the indices before converting them to a set preserves evidence of duplicate or
    out-of-order members.

    Args:
        stream (BytesIO): META stream positioned at the tie count.
        meta_end_offset (int): Byte offset immediately after META in `stream`.
        candidates (tuple[Candidate, ...]): Candidates indexed by the zero-based tie members.
        has_payload (bool): Whether the ranking matrix has entries. Only then must every
            singleton and tie ID fit in a signed 32-bit integer.

    Returns:
        list[frozenset[Candidate]]: Ties in ranking ID order, starting immediately after the
            singleton IDs. Unused ties retain their positions.

    Raises:
        ProfileError: The table exceeds the available bytes, a tie has an invalid size or
            member index, the members or ties are out of order or repeated, or a ranking ID
            exceeds the supported range.
        struct.error: The tie count or a member count is truncated.
    """
    tie_count = U32_STRUCT.unpack(stream.read(U32_STRUCT.size))[0]
    remaining_bytes = meta_end_offset - stream.tell()

    if tie_count * 12 > remaining_bytes:
        raise ProfileError(
            f"Tie count ({tie_count}) requires at least {tie_count * 12} bytes, "
            f"but only {remaining_bytes} META bytes remain."
        )

    total_ranking_ids = tie_count + len(candidates)

    if has_payload and total_ranking_ids > 2**31:
        raise ProfileError(
            f"Ranking IDs ({total_ranking_ids}) exceed the signed 32-bit range (2**31)."
        )

    ties: list[frozenset[Candidate]] = []
    previous_members: tuple[int, ...] = ()

    for _ in range(tie_count):
        member_count = U32_STRUCT.unpack(stream.read(U32_STRUCT.size))[0]
        available_bytes = meta_end_offset - stream.tell()

        if not 2 <= member_count <= len(candidates) or 4 * member_count > available_bytes:
            raise ProfileError(
                f"Invalid tie length ({member_count}) for {len(candidates)} candidate(s) "
                f"with {available_bytes} META bytes remaining."
            )

        members = tuple(i for (i,) in U32_STRUCT.iter_unpack(stream.read(4 * member_count)))

        if members[-1] >= len(candidates) or any(a >= b for a, b in zip(members, members[1:])):
            raise ProfileError(
                f"Tie indices {members} must be strictly increasing and below {len(candidates)}."
            )

        if members <= previous_members:
            raise ProfileError(
                f"Ties must be distinct and lexicographically ordered: "
                f"{members} followed {previous_members}."
            )

        ties.append(frozenset(candidates[i] for i in members))
        previous_members = members

    return ties


def encode_voters(voters: NDArray | None) -> dict[SectionId, bytes]:
    """
    Encode voter identifiers in ballot order with separate offsets for rows and names.

    Row offsets count names. String offsets count UTF-8 bytes. An empty voter set leaves the row
    offset unchanged, whereas a set containing `""` advances it by one without adding any bytes.
    If every set is empty, the file omits all three voter sections.

    Args:
        voters (NDArray | None): One set of strings per ballot, or None to omit voter data. Names
            are sorted within each ballot.

    Returns:
        dict[SectionId, bytes]: The three voter payloads, or an empty mapping.

    Raises:
        TypeError: A voter identifier is not a string.
        UnicodeEncodeError: A voter identifier cannot be encoded as UTF-8.
    """
    if voters is None or all(len(names) == 0 for names in voters):
        return {}

    row_offsets = np.zeros(len(voters) + 1, dtype="<u8")
    str_offsets: list[int] = [0]
    payload = bytearray()

    for row_index, names in enumerate(voters, start=1):
        if not all(isinstance(name, str) for name in names):
            raise TypeError("VKP voter identifiers must be strings.")

        for name in sorted(names):
            payload.extend(name.encode())
            str_offsets.append(len(payload))

        row_offsets[row_index] = len(str_offsets) - 1

    return {
        SectionId.VOTERS_ROW_OFFSETS: row_offsets.tobytes(),
        SectionId.VOTERS_STR_OFFSETS: np.asarray(str_offsets, dtype="<u8").tobytes(),
        SectionId.VOTERS_STR_DATA: bytes(payload),
    }


def decode_voters(sections: dict[SectionId, bytes]) -> NDArray | None:
    """
    Restore one voter set per ballot, checking that names strictly increase within each row.

    Args:
        sections (dict[SectionId, bytes]): Uncompressed sections. The caller has checked that row
            offsets span the names and string offsets span the UTF-8 bytes.

    Returns:
        NDArray | None: Frozen voter sets in row order, or None when omitted.

    Raises:
        ProfileError: A ballot contains duplicate or out-of-order voter identifiers.
        UnicodeDecodeError: A string slice contains invalid UTF-8.
    """
    if SectionId.VOTERS_ROW_OFFSETS not in sections:
        return None

    row_offsets = np.frombuffer(sections[SectionId.VOTERS_ROW_OFFSETS], "<u8")
    str_offsets = np.frombuffer(sections[SectionId.VOTERS_STR_OFFSETS], "<u8")
    payload = sections[SectionId.VOTERS_STR_DATA]
    voters = np.empty(len(row_offsets) - 1, dtype=object)

    for row_index, end_entry in enumerate(row_offsets[1:]):
        names: list[str] = []

        for entry_index in range(int(row_offsets[row_index]), int(end_entry)):
            start_byte = int(str_offsets[entry_index])
            end_byte = int(str_offsets[entry_index + 1])
            name = payload[start_byte:end_byte].decode()

            if len(names) > 0 and name <= names[-1]:
                raise ProfileError(
                    f"Voters in row {row_index} must be distinct and sorted: "
                    f"{name!r} followed {names[-1]!r}."
                )

            names.append(name)

        voters[row_index] = frozenset(names)

    return voters
