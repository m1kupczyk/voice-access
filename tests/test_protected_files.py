"""Protected files demo: GET /files, GET /files/{id} (voice session required, audited)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.api.protected_files import FILE_DENIED, FILE_DOWNLOAD, file_id
from src.api.service import ApiError
from tests import test_api, test_auth
from tests.test_api import Env
from tests.test_auth import _pin_session, create_user, drop_user_session, voice_login

env = test_api.env
CONTENT = b"secret report\n"


cfg = test_api.cfg


@pytest.fixture
def files(env: Env, tmp_path: Path) -> Path:
    base = (tmp_path / "protected").resolve()
    env.client.app.state.files.base = base
    for user, name in (("spk01", "raport.txt"), ("spk02", "cudzy.txt")):
        (base / user).mkdir(parents=True)
        (base / user / name).write_bytes(CONTENT)
    (base / "outside.txt").write_bytes(b"not yours")
    return base


def _events(env: Env, uid: int) -> list[str]:
    rows = env.service.db.execute("SELECT event FROM auth_events WHERE user_id = ? AND event IN "
                                  "(?, ?) ORDER BY id", (uid, FILE_DOWNLOAD, FILE_DENIED))
    return [r["event"] for r in rows.fetchall()]


def _audit(env: Env, action: str) -> list[dict[str, Any]]:
    return test_auth._audit(env, action)


def test_no_session_401(env: Env, files: Path) -> None:
    drop_user_session(env)
    assert env.client.get("/files").status_code == 401
    assert env.client.get(f"/files/{file_id('raport.txt')}").status_code == 401


def test_pin_session_403_and_audited(env: Env, files: Path) -> None:
    uid = create_user(env)
    _pin_session(env)
    r = env.client.get("/files")
    assert (r.status_code, r.json()["detail"]) == (403, "voice session required")
    r = env.client.get(f"/files/{file_id('raport.txt')}")
    assert r.status_code == 403 and CONTENT not in r.content
    assert _events(env, uid) == [FILE_DENIED]   # the listing is refused but not logged
    a = _audit(env, FILE_DENIED)[0]
    assert a["target"] == f"user:{uid}" and a["new_value"]["session_method"] == "pin"
    assert a["new_value"]["reason"] == "voice session required"


def test_voice_session_list_and_download_200(env: Env, files: Path) -> None:
    uid = create_user(env)
    assert voice_login(env, "spk01", ok=True).status_code == 200
    body = env.client.get("/files").json()
    assert body["items"] == [{"id": file_id("raport.txt"), "name": "raport.txt",
                              "size": len(CONTENT)}]
    r = env.client.get(f"/files/{body['items'][0]['id']}")
    assert r.status_code == 200 and r.content == CONTENT
    assert "raport.txt" in r.headers["content-disposition"]
    assert _events(env, uid) == [FILE_DOWNLOAD]
    a = _audit(env, FILE_DOWNLOAD)[0]
    assert a["new_value"] == {"file": "raport.txt", "size": len(CONTENT),
                              "session_method": "voice"}
    assert env.client.get("/admin/audit", params={"action": FILE_DOWNLOAD}).json()["total"] == 1


def test_pin_session_allowed_when_not_required(env: Env, files: Path) -> None:
    env.client.app.state.files.require_voice = False
    create_user(env)
    _pin_session(env)
    r = env.client.get(f"/files/{file_id('raport.txt')}")
    assert r.status_code == 200 and r.content == CONTENT


def test_other_users_file_404(env: Env, files: Path) -> None:
    uid = create_user(env)
    create_user(env, "spk02", hz=test_api.SPEAKER_B_HZ)
    assert voice_login(env, "spk01", ok=True).status_code == 200
    r = env.client.get(f"/files/{file_id('cudzy.txt')}")
    assert r.status_code == 404 and CONTENT not in r.content
    assert _events(env, uid) == [FILE_DENIED]
    assert _audit(env, FILE_DENIED)[0]["new_value"]["reason"] == "file not found"


@pytest.mark.parametrize("fid", ["raport.txt", "...", file_id("../outside.txt"),
                                 file_id("../spk02/cudzy.txt")])
def test_path_traversal_404(env: Env, files: Path, fid: str) -> None:
    """Names and relative paths are not ids: refused in the handler and logged."""
    uid = create_user(env)
    assert voice_login(env, "spk01", ok=True).status_code == 200
    r = env.client.get(f"/files/{fid}")
    assert (r.status_code, r.json()["detail"]) == (404, "file not found")
    assert _events(env, uid) == [FILE_DENIED]


@pytest.mark.parametrize("fid", ["..%2Foutside.txt", "..%2F..%2Fconfig.yaml",
                                 "%2E%2E%2Fspk02%2Fcudzy.txt", "../outside.txt"])
def test_path_traversal_encoded_404(env: Env, files: Path, fid: str) -> None:
    """Slashes never reach the handler; the API path stays a JSON 404, not the SPA."""
    create_user(env)
    assert voice_login(env, "spk01", ok=True).status_code == 200
    r = env.client.get(f"/files/{fid}")
    assert r.status_code == 404 and r.headers["content-type"].startswith("application/json")
    assert b"not yours" not in r.content and CONTENT not in r.content


def test_open_file_rejects_paths(env: Env, files: Path) -> None:
    """Service level: a path as id never resolves, even outside the router."""
    uid = create_user(env)
    assert voice_login(env, "spk01", ok=True).status_code == 200
    me = env.client.app.state.auth.session(
        env.client.cookies.get(test_auth._cookies(env)[0]), "user")
    for fid in ("../outside.txt", "../spk02/cudzy.txt", str(files / "spk01" / "raport.txt")):
        with pytest.raises(ApiError) as e:
            env.client.app.state.files.open_file(me, fid)
        assert e.value.status_code == 404
    assert _events(env, uid) == [FILE_DENIED] * 3


def test_symlink_out_of_user_dir_not_served(env: Env, files: Path) -> None:
    (files / "spk01" / "link.txt").symlink_to(files / "outside.txt")
    create_user(env)
    assert voice_login(env, "spk01", ok=True).status_code == 200
    assert [i["name"] for i in env.client.get("/files").json()["items"]] == ["raport.txt"]
    assert env.client.get(f"/files/{file_id('link.txt')}").status_code == 404


def test_no_directory_empty_list(env: Env, files: Path) -> None:
    create_user(env, "spk03")
    assert voice_login(env, "spk03", ok=True).status_code == 200
    assert env.client.get("/files").json()["items"] == []
