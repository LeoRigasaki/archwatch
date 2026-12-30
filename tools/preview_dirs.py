"""Tool-owned preview directories: the only places a preview build may create, replace or delete.

A preview is named, never given as an arbitrary path. It lives at build/previews/<name>, where <name> is lower-case
letters, digits and hyphens. An existing preview is replaced only if it is a real directory (not a symlink) holding
the marker this module writes, so a typo, a repository path, production output, an unrelated directory, a symlink or
a parent directory can never be deleted. Builds are staged in a sibling directory and swapped in only after they
succeed; a failed or interrupted build removes only its own staging directory and leaves the previous preview intact.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIEW_ROOT = ROOT / "build" / "previews"
MARKER = ".archwatch-preview.json"
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


class UnsafePreview(ValueError):
    pass


def root():
    """The preview root: inside the repository's build directory, created if absent, never a symlink."""
    base = PREVIEW_ROOT
    build = base.parent
    for path in (build, base):
        if path.is_symlink():
            raise UnsafePreview(f"{path} is a symlink; previews are only written to real directories")
    if base == ROOT / "build" / "previews" and not build.resolve().is_relative_to(ROOT.resolve()):
        raise UnsafePreview(f"{build} resolves outside the repository")
    base.mkdir(parents=True, exist_ok=True)
    return base


def owned(path: Path, name: str) -> bool:
    """Whether `path` is a preview this module wrote for `name`."""
    marker = path / MARKER
    if path.is_symlink() or not path.is_dir() or marker.is_symlink() or not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text())
    except (OSError, ValueError):
        return False
    return data.get("tool") == "archwatch-preview" and data.get("name") == name


def target(name: str) -> Path:
    """build/previews/<name>, refusing any name that is not a plain preview name or any foreign existing directory."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise UnsafePreview(f"preview name {name!r} must be lower-case letters, digits and hyphens")
    path = root() / name
    if path.is_symlink():
        raise UnsafePreview(f"{path} is a symlink; it is never replaced")
    if path.exists() and not owned(path, name):
        raise UnsafePreview(f"{path} exists and is not a preview written by this tool; it is left untouched")
    return path


def from_out(out) -> str:
    """The preview name for an --out argument, accepted only when it is build/previews/<name> itself."""
    path = Path(out)
    path = path if path.is_absolute() else Path.cwd() / path
    parent = Path(os.path.abspath(path.parent))
    if parent != Path(os.path.abspath(PREVIEW_ROOT)):
        raise UnsafePreview(f"--out must be {PREVIEW_ROOT}/<name>, not {out}")
    return path.name


@contextmanager
def staged(name: str, **marker):
    """Yield a fresh staging directory; on success it replaces build/previews/<name> atomically."""
    final = target(name)
    staging = Path(tempfile.mkdtemp(prefix=f".staging-{name}-", dir=root()))
    try:
        yield staging
        (staging / MARKER).write_text(json.dumps({"tool": "archwatch-preview", "name": name, **marker},
                                                 indent=1, sort_keys=True) + "\n")  # fmt: skip
        final = target(name)  # re-checked: nothing may have replaced it with a foreign directory meanwhile
        previous = None
        if final.exists():
            previous = final.with_name(f".previous-{name}-{os.getpid()}-{time.monotonic_ns()}")
            os.replace(final, previous)
        try:
            os.replace(staging, final)
        except BaseException:
            if previous is not None:
                os.replace(previous, final)
            raise
        if previous is not None and owned(previous, name):
            shutil.rmtree(previous)
    except BaseException:
        if staging.exists() and staging.parent == root() and staging.name.startswith(".staging-"):
            shutil.rmtree(staging)
        raise
