from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from functools import cached_property
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Generic, Literal, Self, TypeVar, overload

import pandas as pd

from votekit._df_schema import RANKING_COLUMN_PREFIX
from votekit.ballot import Ballot, RankBallot, ScoreBallot
from votekit.exceptions import ProfileError
from votekit.pref_profile.io.pickle import read_pickle_from_path_or_url, write_pickle
from votekit.pref_profile.pref_profile._candidate_names import _normalize_unique_candidates
from votekit.pref_profile.profile_matrix import ProfileMatrix, RankMatrix, ScoreMatrix
from votekit.pref_profile.profile_matrix.shared_data import _sum_ballot_weights
from votekit.types import Candidate, Numeric

if TYPE_CHECKING:
    from votekit.pref_profile.pref_profile.rank_profile import RankProfile
    from votekit.pref_profile.pref_profile.score_profile import ScoreProfile


MatrixT = TypeVar("MatrixT", bound=ProfileMatrix | None)
BallotT = TypeVar("BallotT", bound=Ballot)


def _infer_profile_type(
    ballots: Sequence[Ballot], df: pd.DataFrame
) -> type[RankProfile] | type[ScoreProfile] | type[PreferenceProfile[None, Ballot]]:
    """
    Select the profile type for a direct PreferenceProfile construction.

    A dataframe with a ranking-prefixed column selects RankProfile; other dataframes select
    ScoreProfile. Without a dataframe, all ballots must have the same type. Empty inputs retain
    the base PreferenceProfile type.

    Args:
        ballots (Sequence[Ballot]): Ballots used when no dataframe is supplied.
        df (pd.DataFrame): Input dataframe, or a default empty dataframe when absent.

    Returns:
        type[RankProfile] | type[ScoreProfile] | type[PreferenceProfile[None, Ballot]]: The class
            to allocate and initialize. Empty ballots with no dataframe select the base profile,
            whose matrix is None.

    Raises:
        ProfileError: The ballot sequence does not consist entirely of rank or score ballots.
    """
    from votekit.pref_profile.pref_profile.rank_profile import RankProfile
    from votekit.pref_profile.pref_profile.score_profile import ScoreProfile

    if not df.equals(pd.DataFrame()):
        if any(c.startswith(RANKING_COLUMN_PREFIX) for c in df.columns if isinstance(c, str)):
            return RankProfile
        return ScoreProfile

    if len(ballots) == 0:
        return PreferenceProfile
    if all(isinstance(ballot, RankBallot) for ballot in ballots):
        return RankProfile
    if all(isinstance(ballot, ScoreBallot) for ballot in ballots):
        return ScoreProfile

    score_count = sum(isinstance(ballot, ScoreBallot) for ballot in ballots)
    rank_count = sum(isinstance(ballot, RankBallot) for ballot in ballots)
    raise ProfileError(
        "Profile cannot contain RankBallots and ScoreBallots. There are "
        f"{score_count} ScoreBallots and {rank_count} RankBallots."
    )


class PreferenceProfile(Generic[MatrixT, BallotT]):
    """
    PreferenceProfile class, contains ballots and candidates for a given election. This is a
    frozen class, so you need to create a new PreferenceProfile any time you want to edit the
    ballots, candidates, etc.

    Calling PreferenceProfile directly infers RankProfile or ScoreProfile from the inputs. With no
    ballots or dataframe, it creates an empty PreferenceProfile. Explicit calls to RankProfile,
    ScoreProfile, or their subclasses preserve the requested type and reject incompatible ballot
    types. Total ballot weight must not exceed 2**50.

    MatrixT and BallotT identify the matrix and ballot types. RankProfile specializes them as
    RankMatrix and RankBallot; ScoreProfile uses ScoreMatrix and ScoreBallot. Both concrete
    profiles have a matrix even when empty. The empty base profile uses None and Ballot.

    Args:
        ballots (Sequence[Ballot], optional): Ballots to store. Defaults to empty tuple.
        candidates (Sequence[Candidate], optional): Declared candidates. Candidate can be a str or
            int. Defaults to empty tuple. If empty, computes this from every candidate on a ballot
            regardless of weight. Candidates can be strings, integers, or mix of both.
        max_ranking_length (int | None, optional): The length of the longest allowable ballot,
            i.e., how many candidates are allowed to be ranked in an election. Defaults to None.
            None and 0 infer the length from ranked ballots. A nonempty ranked dataframe requires
            an explicit nonzero length. Ignored for score profiles.
        df (pd.DataFrame, optional): Input ballot dataframe. Defaults to an empty dataframe.
        candidates_cast (Sequence[Candidate], optional): Candidates cast for an empty base
            profile. Defaults to empty tuple. Concrete profiles compute this from their ballots or
            dataframe.
        include_zero_score (bool | None, optional): Deprecated as of VoteKit 3.6.0 and scheduled
            for removal in VoteKit 3.7.0. It no longer does anything, and passing it emits a
            DeprecationWarning. Defaults to None.

    Attributes:
        ballots (tuple[BallotT, ...]): Cached ballots in source order on concrete profiles. Access
            on an empty base profile raises NotImplementedError.
        candidates (tuple[Candidate, ...]): Tuple of candidates. Candidates can be strings,
            integers, or mix of both.
        max_ranking_length (int | None): The length of the longest allowable ballot, i.e., how
            many candidates are allowed to be ranked in an election. None for score profiles.
        df (pandas.DataFrame): Detached dataframe export of the ballots. Each access creates a new
            dataframe; editing it does not change the profile.
        candidates_cast (tuple[Candidate, ...]): Tuple of candidates who appear on any ballot with
            positive weight, either in the ranking or in the score dictionary. Candidates can be
            strings, integers, or mix of both.
        total_ballot_wt (Numeric): Sum of ballot weights.
        num_ballots (int): Length of ballot list.

    Raises:
        ProfileError: a data frame and ballot list are passed to the init method.
        ProfileError: max_ranking_length is set but a ballot ranking excedes the length.
        ProfileError: a candidate is found on a ballot that is not listed on a provided candidate
            list.
        ProfileError: Total ballot weight exceeds 2**50.
        ProfileError: candidates must be unique.
        ProfileError: candidates must not have names matching ranking columns.
        DeprecationWarning: ``include_zero_score`` is passed.

    """

    _is_frozen: bool = False
    _matrix: MatrixT

    @overload
    def __new__(
        cls,
        *,
        df: pd.DataFrame,
        ballots: Sequence[Ballot] = tuple(),
        candidates: Sequence[Candidate] = tuple(),
        max_ranking_length: int | None = None,
        **kwargs,
    ) -> RankProfile | ScoreProfile | PreferenceProfile[None, Ballot]: ...

    @overload
    def __new__(
        cls,
        *,
        ballots: tuple[()] = tuple(),
        candidates: Sequence[Candidate] = tuple(),
        max_ranking_length: int | None = None,
        candidates_cast: Sequence[Candidate] = tuple(),
        include_zero_score: bool | None = None,
    ) -> PreferenceProfile[None, Ballot]: ...

    @overload
    def __new__(
        cls,
        *,
        ballots: Sequence[RankBallot],
        candidates: Sequence[Candidate] = tuple(),
        max_ranking_length: int | None = None,
        include_zero_score: bool | None = None,
    ) -> RankProfile | PreferenceProfile[None, Ballot]: ...

    @overload
    def __new__(
        cls,
        *,
        ballots: Sequence[ScoreBallot],
        candidates: Sequence[Candidate] = tuple(),
        max_ranking_length: int | None = None,
    ) -> ScoreProfile | PreferenceProfile[None, Ballot]: ...

    @overload
    def __new__(
        cls,
        *,
        ballots: Sequence[Ballot],
        candidates: Sequence[Candidate] = tuple(),
        max_ranking_length: int | None = None,
        **kwargs,
    ) -> RankProfile | ScoreProfile | PreferenceProfile[None, Ballot]: ...

    def __new__(
        cls,
        *,
        ballots: Sequence[Ballot] = tuple(),
        candidates: Sequence[Candidate] = tuple(),
        max_ranking_length: int | None = None,
        df: pd.DataFrame = pd.DataFrame(),
        **kwargs,
    ) -> Self | RankProfile | ScoreProfile | PreferenceProfile[None, Ballot]:
        if not df.equals(pd.DataFrame()) and len(ballots) != 0:
            raise ProfileError(
                "Cannot pass a dataframe and a ballot list to profile init method. Must pick one."
            )

        if cls is not PreferenceProfile:
            return super().__new__(cls)

        profile_type = _infer_profile_type(ballots, df)
        return object.__new__(profile_type)

    def __init__(
        self: PreferenceProfile[None, Ballot],
        *,
        ballots: Sequence[Ballot] = tuple(),
        candidates_cast: Sequence[Candidate] = tuple(),
        candidates: Sequence[Candidate] = tuple(),
        max_ranking_length: int | None = None,
        df: pd.DataFrame = pd.DataFrame(),
        include_zero_score: bool | None = None,
    ):
        if include_zero_score is not None:
            warnings.warn(
                "include_zero_score is deprecated as of VoteKit 3.6.0 and will be removed in "
                "VoteKit 3.7.0. It no longer does anything: ScoreBallot always keeps explicit zero "
                "scores, and a ballot read from a ScoreProfile has a score for every candidate, "
                "including zeros.",
                DeprecationWarning,
                stacklevel=2,
            )
        self._matrix = None
        self.candidates_cast = _normalize_unique_candidates(
            candidates_cast, f"{type(self).__name__}.candidates_cast"
        )
        self.candidates = _normalize_unique_candidates(
            candidates, f"{type(self).__name__}.candidates"
        )
        self.max_ranking_length = max_ranking_length

        self._validate_candidates()
        self._finalize_profile()

    def _finalize_profile(self) -> None:
        """
        Compute matrix-derived metadata and freeze the initialized profile.
        """
        self.total_ballot_wt = self._find_total_ballot_wt()
        self.num_ballots = self._find_num_ballots()
        self._is_frozen = True

    def to_df(self) -> pd.DataFrame:
        """
        Export a detached dataframe; changes to it do not affect the profile.

        Each call constructs a fresh dataframe from the authoritative matrix. Retain the returned
        dataframe locally when performing several pandas operations on the same export.

        Returns:
            pd.DataFrame: Ballot data and index labels with independent array storage. Immutable
                candidate and voter sets may be shared with the matrix.
        """
        if self._matrix is None:
            raise NotImplementedError
        return self._matrix.to_df()

    @property
    def df(self) -> pd.DataFrame:
        """
        Deprecated alias for to_df(), returning a fresh dataframe on each access.

        Deprecated as of VoteKit 3.6.0 and scheduled for removal in the next major release. Use
        to_df() to make dataframe construction explicit, and retain its result locally when
        performing several pandas operations on the same export.

        Returns:
            pd.DataFrame: Detached snapshot of the profile's ballot data and index labels.
        """
        warnings.warn(
            "PreferenceProfile.df is deprecated as of VoteKit 3.6.0 and will be removed "
            "in the next major release. Use to_df() instead: profiles now construct a fresh "
            "dataframe on each call. Save the result locally when reusing it.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.to_df()

    def _find_num_ballots(self) -> int:
        """
        Compute and set the number of ballots.

        Returns:
            int: num ballots
        """
        return len(self._matrix) if self._matrix is not None else 0

    def _find_total_ballot_wt(self) -> Numeric:
        """
        Sum the weights stored in the authoritative matrix.

        Returns:
            Numeric: Total ballot weight, or zero when no matrix is attached.
        """
        if self._matrix is None:
            return 0

        return _sum_ballot_weights(self._matrix.voter_weight_data.weights)

    def _validate_candidates(self) -> None:
        """
        Check that all candidates cast are declared after candidate normalization.

        Raises:
            ProfileError: Candidates cast are undeclared.
        """
        if not set(self.candidates_cast).issubset(self.candidates):
            raise ProfileError(
                "Candidates cast are not a subset of candidates list. The following "
                " candidates are in candidates_cast but not candidates: "
                f"{set(self.candidates_cast) - set(self.candidates)}."
            )

    def __setattr__(self, name, value):
        if getattr(self, "_is_frozen", False):
            raise AttributeError(f"Cannot modify frozen instance: tried to set '{name}'")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if getattr(self, "_is_frozen", False):
            raise AttributeError(f"Cannot delete attribute '{name}' from frozen instance")
        super().__delattr__(name)

    def __eq__(self, other):
        if not isinstance(other, PreferenceProfile):
            return False
        if set(self.candidates) != set(other.candidates):
            return False
        if set(self.candidates_cast) != set(other.candidates_cast):
            return False
        if self.total_ballot_wt != other.total_ballot_wt:
            return False

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp_1 = self.group_ballots()
            pp_2 = other.group_ballots()
        for b in pp_1.ballots:
            if b not in pp_2.ballots:
                return False
        for b in pp_2.ballots:
            if b not in pp_1.ballots:
                return False
        return True

    def __str__(self) -> str:
        repr_str = "PrefenceProfile"
        repr_str += (
            f"Candidates: {self.candidates}\n"
            f"Candidates who received votes: {self.candidates_cast}\n"
            f"Total number of Ballot objects: {self.num_ballots}\n"
            f"Total weight of Ballot objects: {self.total_ballot_wt}\n"
        )

        return repr_str

    __repr__ = __str__

    def group_ballots(self) -> PreferenceProfile[MatrixT, BallotT]:
        """
        Combine equal ballots into a new profile with the same matrix and ballot types.

        Returns:
            PreferenceProfile[MatrixT, BallotT]: Grouped profile. Concrete implementations need
                not preserve the subclass; cleaned profiles return ordinary rank or score
                profiles.

        Raises:
            NotImplementedError: The base profile does not implement ballot grouping.
        """
        raise NotImplementedError

    def copy(self) -> PreferenceProfile[MatrixT, BallotT]:
        """
        Copy a profile while preserving its matrix and ballot types.

        Returns:
            PreferenceProfile[MatrixT, BallotT]: New profile. Concrete implementations determine
                storage sharing and whether the subclass is preserved.

        Raises:
            NotImplementedError: The base profile does not implement copying.
        """
        raise NotImplementedError

    def get_ballot(self, row: int) -> BallotT:
        """
        Materialize one ballot without constructing or caching the full ballot tuple.

        Args:
            row (int): Positional row index, with negative indices counted from the end. Source
                dataframe labels do not affect positional lookup.

        Returns:
            BallotT: Ballot with the stored weight and voters, including zero-weight rows. The
                concrete profile determines the ballot type.

        Raises:
            IndexError: The row is outside the profile.
            NotImplementedError: The profile does not implement ballot access.
        """
        raise NotImplementedError

    def iter_ballots(self) -> Iterator[BallotT]:
        """
        Iterate over ballots without materializing or caching the full ballot tuple.

        Returns:
            Iterator[BallotT]: Fresh ballots in source row order, including zero-weight rows. An
                existing ballot cache is not used. The concrete profile determines the ballot
                type.

        Raises:
            NotImplementedError: The profile does not implement ballot iteration.
        """
        raise NotImplementedError

    @cached_property
    def ballots(self) -> tuple[BallotT, ...]:
        """
        Materialize and cache all ballots in source row order.

        Returns:
            tuple[BallotT, ...]: Ballots with stored weights and voters, including zero-weight
                rows. The concrete profile determines the ballot type.

        Raises:
            NotImplementedError: The profile does not implement ballot access.
        """
        raise NotImplementedError

    def to_csv(
        self,
        fpath: str | PathLike | Path | None = None,
        include_voter_set: bool = False,
        weight_precision: int = 2,
    ) -> str | None:
        """
        Export a ranked or scored profile in VoteKit CSV format.

        RankProfile and ScoreProfile each define their own CSV layout. An empty, untyped
        PreferenceProfile has no layout to export.

        Args:
            fpath (str | PathLike | Path | None, optional): Destination for the UTF-8 file. An
                existing file is replaced only after the write succeeds. Defaults to None, which
                returns the CSV as text.
            include_voter_set (bool, optional): Write each ballot's voter names in sorted order.
                Defaults to False, so imported ballots have empty voter sets.
            weight_precision (int, optional): Decimal places to retain when rounding ballot
                weights. Defaults to 2. Rounding each ballot can change the total weight.

        Returns:
            str | None: CSV text when ``fpath`` is None, otherwise None.

        Raises:
            NotImplementedError: The base profile has no CSV format.
            ProfileError: The profile has no ballots.
            ValueError: The path is empty, the destination exists but is not a regular file, or
                the profile stores weights as ``Fraction`` values.
        """
        raise NotImplementedError

    @classmethod
    def from_csv(cls, fpath: str | PathLike | Path) -> Self:
        """
        Load a VoteKit CSV file using the selected profile type.

        Call ``RankProfile.from_csv`` or ``ScoreProfile.from_csv`` to select the layout.
        ``PreferenceProfile.from_csv`` does not infer the type from the file.

        Args:
            fpath (str | PathLike | Path): Path to a UTF-8 VoteKit CSV file.

        Returns:
            Self: Profile constructed by the selected class.

        Raises:
            NotImplementedError: The base profile has no CSV reader.
            ValueError: The file does not match the selected format.
            ProfileError: The data violates profile constraints.
        """
        raise NotImplementedError

    @overload
    def to_vkp(
        self,
        fpath: None = None,
        *,
        include_voter_set: bool = True,
        compression: Literal["zstd", "none"] = "zstd",
    ) -> bytes: ...

    @overload
    def to_vkp(
        self,
        fpath: str | PathLike | BinaryIO,
        *,
        include_voter_set: bool = True,
        compression: Literal["zstd", "none"] = "zstd",
    ) -> None: ...

    def to_vkp(
        self,
        fpath: str | PathLike | BinaryIO | None = None,
        *,
        include_voter_set: bool = True,
        compression: Literal["zstd", "none"] = "zstd",
    ) -> bytes | None:
        """
        Save a ranked or scored profile in VoteKit's binary format.

        VKP preserves ballot order, candidate identities and exact ballot weights. A cleaned
        profile saves its current ballots without the parent history or source index labels. An
        existing file is replaced only after the complete write succeeds.

        Args:
            fpath (str | PathLike | BinaryIO | None, optional): Destination path or seekable
                binary stream. A stream stays open and may contain partial data on failure.
                Defaults to None, which returns the file contents.
            include_voter_set (bool, optional): Save voter identifiers. Defaults to True.
            compression (Literal["zstd", "none"], optional): Use "zstd" to compress sections when
                doing so saves space or "none" for deterministic uncompressed bytes. Defaults to
                "zstd".

        Returns:
            bytes | None: The complete file when `fpath` is None, otherwise None.

        Raises:
            ValueError: The profile lacks a concrete kind, a score loses precision in float64, the
                compression method or path is invalid, or the stream cannot seek.
            TypeError: The destination type is unsupported or a voter identifier is not a string.
            OSError: Writing or replacing the destination fails.
        """
        from votekit.pref_profile.io.vkp import write_vkp

        if not isinstance(self._matrix, (RankMatrix, ScoreMatrix)):
            raise ValueError("VKP requires a RankProfile or ScoreProfile, even when empty.")

        return write_vkp(
            self._matrix,
            fpath,
            include_voter_set=include_voter_set,
            compression=compression,
        )

    @classmethod
    def from_vkp(cls, fpath: str | PathLike | BinaryIO | bytes) -> RankProfile | ScoreProfile:
        """
        Load a ranked or scored profile from a complete VKP file.

        Calling this method on RankProfile or ScoreProfile requires the corresponding file kind.
        Loaded profiles have a default ballot index, consecutive ranking labels or score columns
        in declared candidate order, and no cleaning history.

        Args:
            fpath (str | PathLike | BinaryIO | bytes): Local path, HTTP, HTTPS, FTP or file URL,
                binary stream at the header, or file contents. Caller-owned streams stay open.

        Returns:
            RankProfile | ScoreProfile: The concrete profile identified by the header.

        Raises:
            ProfileError: The file is malformed, unsupported, or of the wrong profile kind.
            TypeError: The source type is unsupported.
            MemoryError: Estimated decoding requirements exceed available memory.
            OSError: Reading the file or remote source fails.
        """
        from votekit.pref_profile.io.vkp import read_vkp
        from votekit.pref_profile.pref_profile import RankProfile, ScoreProfile

        expected_profile_kind: Literal["rank", "score"] | None = None
        if issubclass(cls, RankProfile):
            expected_profile_kind = "rank"
        elif issubclass(cls, ScoreProfile):
            expected_profile_kind = "score"

        return read_vkp(fpath, expected_profile_kind=expected_profile_kind)

    def to_pickle(self, fpath: str | PathLike | Path) -> None:
        """
        Save the profile and its subclass state to a pickle file.

        Pickle preserves the stored weights, voter sets, and any cleaning history. The destination
        directory must allow temporary files. An existing file is replaced only after
        serialization succeeds.

        Args:
            fpath (str | PathLike | Path): Destination for the serialized profile.

        Raises:
            ValueError: The path is empty or the destination exists but is not a regular file.
            OSError: The temporary file could not be written or the destination replaced.
        """
        write_pickle(self, fpath)

    @classmethod
    def from_pickle(cls, fpath: str | PathLike | Path) -> PreferenceProfile:
        """
        Restore a profile from a trusted pickle file or URL.

        Unpickling can execute code before the profile type is checked. Only load data from a
        source you trust. The stored class determines the result, so calling this method on
        ``RankProfile`` can still return a ``ScoreProfile``.

        Args:
            fpath (str | PathLike | Path): Local path or HTTP, HTTPS, FTP, or file URL. Only
                strings are interpreted as URLs.

        Returns:
            PreferenceProfile: The stored profile, including its subclass state.

        Raises:
            FileNotFoundError: The local file does not exist.
            ValueError: The decoded object is not a preference profile.
        """
        return read_pickle_from_path_or_url(fpath)
