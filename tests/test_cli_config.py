"""--config of the API and its tools: a second config never reaches the real database."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.api import admin, main, relabel
from src.api.db import Database
from src.config import load_api_config, load_config
from src.eval import live_stats


def rehearsal(tmp_path: Path, **api: Any) -> Path:
    """Rehearsal config in tmp_path; `api` overrides on top of a separate database."""
    c = copy.deepcopy(load_config())
    key = {"key_file": str(tmp_path / "rehearsal.key")}
    c["api"].update({"db_path": str(tmp_path / "rehearsal.db"), "template_encryption": key, **api})
    c["auth"]["password_hash"].update(time_cost=1, memory_cost_kib=1024, parallelism=1)
    path = tmp_path / "rehearsal.yaml"
    path.write_text(yaml.safe_dump(c))
    return path


def test_rehearsal_config_must_not_use_the_real_database(tmp_path: Path) -> None:
    real = load_config()["api"]["db_path"]
    path = rehearsal(tmp_path, db_path=real)
    with pytest.raises(ValueError, match=r"api\.db_path"):
        load_api_config(path)
    for call in (lambda: main.main(["--config", str(path)]),
                 lambda: admin.main(["create-admin", "--name", "x", "--config", str(path)]),
                 lambda: relabel.main(["--attempt-id", "1", "--scenario", "genuine",
                                       "--config", str(path)]),
                 lambda: live_stats.main(["--out", str(tmp_path / "o"), "--config", str(path)])):
        with pytest.raises(SystemExit, match=r"api\.db_path"):
            call()


def test_rehearsal_config_needs_its_own_key(tmp_path: Path) -> None:
    path = rehearsal(tmp_path, template_encryption=load_config()["api"]["template_encryption"])
    with pytest.raises(ValueError, match="key_file"):
        load_api_config(path)


def test_default_config_is_accepted() -> None:
    assert load_api_config() == load_config()


def test_api_serves_the_given_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(main, "create_app", lambda cfg: seen.update(cfg=cfg))
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: seen.update(host=host, port=port))
    path = rehearsal(tmp_path, port=8123)
    with pytest.raises(SystemExit, match="no template key"):
        main.main(["--config", str(path)])
    admin.main(["init-key", "--config", str(path)])
    main.main(["--config", str(path)])
    assert seen["cfg"]["api"]["db_path"] == str(tmp_path / "rehearsal.db")
    assert seen["port"] == 8123


def test_tools_use_the_database_of_the_config(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    path = rehearsal(tmp_path)
    monkeypatch.setattr("getpass.getpass", lambda _: "Adm1n-Test-Passw0rd")
    admin.main(["create-admin", "--name", "root", "--config", str(path)])
    db = Database(tmp_path / "rehearsal.db")
    assert db.execute("SELECT login FROM admins").fetchone()["login"] == "root"
    uid = db.create_user("spk01", 0.0)
    aid = db.log_attempt(user_id=uid, created_at=1.0, accepted=0, scenario="genuine")
    db.close()
    assert relabel.main(["--attempt-id", str(aid), "--scenario", "impostor",
                         "--config", str(path)]) == 0
    live_stats.main(["--out", str(tmp_path / "out"), "--config", str(path)])
    stats = json.loads((tmp_path / "out/stats.json").read_text())
    assert stats["db_path"] == str(tmp_path / "rehearsal.db") and stats["n_attempts"] == 1
