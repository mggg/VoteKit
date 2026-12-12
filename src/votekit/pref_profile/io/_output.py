from collections.abc import Generator
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def _prepare_profile_output(fpath: str | PathLike) -> Generator[tuple[Path, Path], None, None]:
    """
    Reserve a temporary output path on the destination filesystem.

    The caller closes the completed file and explicitly replaces the destination inside the
    context. Leaving the context removes any unpublished output, including after an interrupted
    write. For existing files, the temporary file inherits the destination's read, write, and
    execute permission bits.

    Args:
        fpath (str | PathLike): Destination path. Symbolic links resolve to their targets.

    Yields:
        tuple[Path, Path]: Temporary output path and resolved destination, in that order.

    Raises:
        ValueError: The destination exists but is not a regular file.
        OSError: The destination directory cannot accommodate temporary output.
    """
    destination = Path(fpath).resolve()
    if destination.exists() and not destination.is_file():
        raise ValueError(f"Profile output must be a regular file: {destination}")

    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "profile"
        if destination.exists():
            temporary.touch()
            temporary.chmod(destination.stat().st_mode & 0o777)

        yield temporary, destination
