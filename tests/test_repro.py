"""Tests for src.repro: git dirty-state tracking in run_info.json."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from src import repro


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "results" / "m.json").write_text("{}\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_git_dirty_files(repo: Path) -> None:
    assert repro.git_dirty_files(repo) == []
    (repo / "results" / "m.json").write_text('{"a": 1}\n')  # excluded
    (repo / "new.py").write_text("untracked\n")  # untracked: ignored
    assert repro.git_dirty_files(repo) == []
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert repro.git_dirty_files(repo) == ["src/a.py"]
    _git(repo, "add", "src/a.py")  # staged changes count too
    assert repro.git_dirty_files(repo) == ["src/a.py"]


def test_make_run_dir_records_dirty(repo: Path, tmp_path_factory: pytest.TempPathFactory,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    (repo / "src" / "a.py").write_text("x = 3\n")
    orig = repro.git_dirty_files
    monkeypatch.setattr(repro, "git_dirty_files", lambda: orig(repo))
    out = tmp_path_factory.mktemp("res")
    cfg = {"paths": {"results_dir": str(out)}, "seed": 1}
    run_dir = repro.make_run_dir(cfg, "exp", "r1")
    info = json.loads((run_dir / "run_info.json").read_text())
    assert info["git_dirty"] is True and info["git_dirty_files"] == ["src/a.py"]
