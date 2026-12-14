"""Resolve one pinned study file. Use a private, unsynchronised local cache.

Local candidates are file paths in preference order. The cache key is the
lowercase SHA-256, independent of the archive filename. No index or eviction.
"""
import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile


# Windows reparse point, offline, recall on open, recall on data access.
_UNAVAILABLE = 0x400 | 0x1000 | 0x40000 | 0x400000


def _path(path: Path, *, archive=False) -> Path:
    """Validate lexically, without resolving symlinks or probing the archive."""
    if ".." in path.parts or not path.name or "\0" in str(path):
        raise ValueError(f"Invalid path: {path}")
    if os.name != "nt":
        return path.absolute()
    import ctypes

    if hasattr(os.path, "isreserved"):
        reserved = os.path.isreserved(path)
    else:  # Python 3.11–3.12
        reserved = any(Path(p).is_reserved() or re.search(r'[<>:"|?*\x00-\x1f]|[. ]$', p)
                       for p in path.parts if p != path.anchor)
    if bool(path.drive) != bool(path.root) or path.drive.startswith(("\\\\?", "\\\\.")) or reserved:
        raise ValueError(f"Invalid Windows path: {path}")
    path = path.absolute()
    if not archive and (path.drive.upper() == "Z:" or path.drive.startswith("\\")
                        or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3, 6)):
        raise ValueError(f"Expected a local drive: {path}")
    return path


def _check(path: Path, *, mkdir=False) -> os.stat_result:
    """Inspect parents first. Never follow a link to inspect its children."""
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if not mkdir:
                raise
            try:
                part.mkdir(mode=0o700)
            except FileExistsError:
                pass  # Inspect a concurrent creator's directory before use.
            info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & _UNAVAILABLE:
            raise ValueError(f"Link or cloud placeholder: {part}")
        kind = stat.S_ISDIR if mkdir or part != path else stat.S_ISREG
        if not kind(info.st_mode):
            raise ValueError(f"Unexpected file type: {part}")
    return info


@contextmanager
def _reader(path: Path):
    info = _check(path)
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError(f"File changed before opening: {path}")
        yield stream
        after = _check(path)
        if (not os.path.samestat(info, after) or info.st_size != after.st_size
                or info.st_mtime_ns != after.st_mtime_ns):
            raise ValueError(f"File changed during read: {path}")


def _matches(path: Path, key: str) -> bool:
    with _reader(path) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == key


def _cached(target: Path, key: str) -> Path:
    if not _matches(target, key):
        raise ValueError(f"Cache SHA-256 mismatch, left untouched: {target}")
    return target


def resolve(source: Path, sha256: str, cache: Path, local: list[Path], *, offline=False) -> Path:
    """Return a verified file. Offline misses raise FileNotFoundError without writes."""
    if not isinstance(sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", sha256):
        raise ValueError("Expected 64 hexadecimal digits for SHA-256")
    key = sha256.lower()
    for candidate in local:
        if candidate == source:
            continue
        try:
            path = _path(candidate)
            if _matches(path, key):
                return path
        except (OSError, ValueError):
            continue  # Missing, unsafe or unavailable optional copy.

    cache = _path(cache)
    target = cache / key
    if target == source or cache == source:
        raise ValueError("Cache and archive paths coincide")
    try:
        return _cached(target, key)
    except FileNotFoundError:
        if offline:
            raise FileNotFoundError(f"No local copy of {key} (offline)") from None

    source = _path(source, archive=True)
    if cache == source or cache in source.parents or source in cache.parents:
        raise ValueError("Keep the cache separate from the archive")
    staged = None
    try:
        with _reader(source) as src:
            _check(cache, mkdir=True)
            tmp = tempfile.NamedTemporaryFile(dir=cache, suffix=".part", delete=False)
            staged = Path(tmp.name)
            with tmp:
                shutil.copyfileobj(src, tmp, length=1024 * 1024)
                tmp.seek(0)
                if hashlib.file_digest(tmp, "sha256").hexdigest() != key:
                    raise ValueError(f"Archive SHA-256 mismatch: {source}")
        try:
            os.link(staged, target)  # Atomic create, never replace a winner.
        except FileExistsError:
            return _cached(target, key)
        return target
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Archive file")
    parser.add_argument("--sha256", required=True, help="Full SHA-256 hex digest")
    parser.add_argument("--cache", required=True, type=Path, help="Private local cache directory")
    parser.add_argument("--local", action="append", default=[], type=Path, help="Local file (repeatable)")
    parser.add_argument("--offline", action="store_true", help="Never access the archive or write")
    args = parser.parse_args(argv)
    try:
        print(resolve(**vars(args)))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
