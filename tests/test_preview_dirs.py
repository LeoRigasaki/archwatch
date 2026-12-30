"""Preview output safety (tools/preview_dirs.py): only tool-owned preview directories are ever replaced."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]

import preview_dirs as pd  # noqa: E402


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(pd, "PREVIEW_ROOT", tmp_path / "build" / "previews")
    return tmp_path / "build" / "previews"


def build(name, content="v1", fail=False, **marker):
    with pd.staged(name, **marker) as out:
        (out / "index.html").write_text(content)
        if fail:
            raise RuntimeError("build failed")
    return pd.PREVIEW_ROOT / name


def test_a_preview_is_created_and_replaced(root):
    before = {p: p.stat().st_mtime_ns for p in (ROOT / "site").glob("*") if p.is_file()}
    out = build("demo")
    assert (out / "index.html").read_text() == "v1" and pd.owned(out, "demo")
    build("demo", "v2")
    assert {p: p.stat().st_mtime_ns for p in (ROOT / "site").glob("*") if p.is_file()} == before
    assert (out / "index.html").read_text() == "v2"
    assert sorted(p.name for p in root.iterdir()) == ["demo"]  # no staging or previous directory left behind


def test_a_failed_build_keeps_the_previous_preview(root):
    out = build("demo")
    with pytest.raises(RuntimeError):
        build("demo", "v2", fail=True)
    assert (out / "index.html").read_text() == "v1"
    assert sorted(p.name for p in root.iterdir()) == ["demo"]


def test_an_interrupted_build_keeps_the_previous_preview(root):
    out = build("demo")
    with pytest.raises(KeyboardInterrupt):
        with pd.staged("demo") as staging:
            (staging / "index.html").write_text("partial")
            raise KeyboardInterrupt
    assert (out / "index.html").read_text() == "v1" and sorted(p.name for p in root.iterdir()) == ["demo"]


@pytest.mark.parametrize("name", ["", "..", "../x", "/tmp/x", "a/b", "Demo", ".hidden", "x" * 70, "site", None])
def test_names_that_are_not_plain_preview_names_are_refused(root, name):
    if name == "site":  # a plain name is fine, but it can only ever mean build/previews/site
        assert pd.target(name) == root / "site"
        return
    with pytest.raises(pd.UnsafePreview):
        pd.target(name)


def test_a_foreign_directory_is_never_replaced(root):
    root.mkdir(parents=True)
    foreign = root / "demo"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("keep")
    with pytest.raises(pd.UnsafePreview, match="not a preview written by this tool"):
        build("demo")
    assert (foreign / "notes.txt").read_text() == "keep"


def test_a_marker_for_another_name_or_a_forged_marker_is_refused(root):
    build("demo")
    (root / "other").mkdir()
    (root / "other" / pd.MARKER).write_text((root / "demo" / pd.MARKER).read_text())  # claims name "demo"
    with pytest.raises(pd.UnsafePreview):
        build("other")
    (root / "bad").mkdir()
    (root / "bad" / pd.MARKER).write_text("{not json")
    with pytest.raises(pd.UnsafePreview):
        build("bad")


def test_symlinks_are_never_followed_or_replaced(root, tmp_path):
    root.mkdir(parents=True)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "data.txt").write_text("keep")
    os.symlink(victim, root / "demo")
    with pytest.raises(pd.UnsafePreview, match="symlink"):
        build("demo")
    assert (victim / "data.txt").read_text() == "keep" and (root / "demo").is_symlink()
    real = build("real")
    marker = real / pd.MARKER
    marker.unlink()
    os.symlink(victim / "data.txt", marker)
    with pytest.raises(pd.UnsafePreview):
        build("real")
    assert (victim / "data.txt").read_text() == "keep"


def test_a_symlinked_preview_root_is_refused(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "build").mkdir()
    os.symlink(elsewhere, tmp_path / "build" / "previews")
    monkeypatch.setattr(pd, "PREVIEW_ROOT", tmp_path / "build" / "previews")
    with pytest.raises(pd.UnsafePreview, match="symlink"):
        build("demo")
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("out", [".", "..", "site", "build", "build/production", "build/previews", "/tmp",
                                 "build/previews/demo/nested", "build/other/demo"])  # fmt: skip
def test_out_paths_outside_tool_owned_previews_are_refused(out, monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(pd.UnsafePreview):
        pd.from_out(out)


def test_an_out_path_naming_a_preview_is_accepted(monkeypatch):
    monkeypatch.chdir(ROOT)
    assert pd.from_out("build/previews/demo") == "demo"
