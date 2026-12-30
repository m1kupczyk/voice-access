"""Operator CLI: first admin account, template key, encryption of an existing database.

The password is read with getpass, never from arguments or logs; the key is never printed.

Run: python -m src.api.admin create-admin --name <name> [--config PATH] [--db PATH]
     python -m src.api.admin init-key [--config PATH]
     python -m src.api.admin encrypt-db [--config PATH] [--db PATH]
"""

from __future__ import annotations

import argparse
import getpass
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.api.auth import create_admin
from src.api.db import KEY_ID, Database
from src.api.template_crypto import TemplateKeyError, create_key, key_path, load_key
from src.api.template_migration import encrypt_database
from src.config import DEFAULT_CONFIG_PATH, load_api_config


def _create_admin(cfg: dict[str, Any], db_path: str, name: str) -> None:
    password = getpass.getpass("Password: ")
    if getpass.getpass("Repeat password: ") != password:
        raise SystemExit("passwords do not match")
    db = Database(db_path)
    try:
        admin_id = create_admin(db, cfg, name, password, time.time())
    except ValueError as e:
        raise SystemExit(str(e)) from None
    finally:
        db.close()
    print(f"admin {name.strip()!r} created (id {admin_id}) in {db_path}")


def _init_key(cfg: dict[str, Any], db_path: str) -> None:
    """New key, unless the database already needs an older one."""
    if Path(db_path).is_file():
        db = Database(db_path)
        try:
            stored = db.get_meta(KEY_ID)
        finally:
            db.close()
        if stored is not None:
            raise TemplateKeyError(f"{db_path} is encrypted with key {stored}: restore that key "
                                   "from its backup; a new one cannot read the templates")
    path = key_path(cfg)
    print(f"key {create_key(path).key_id} written to {path}\n"
          "Copy it to an offline medium, apart from the database backups and not to a cloud. "
          "Without it every user has to enroll again.")


def _encrypt_db(cfg: dict[str, Any], db_path: str) -> None:
    out = encrypt_database(Path(db_path), load_key(key_path(cfg)))
    n = out["encrypted"]
    print(f"{db_path}: encrypted {n['embeddings']} templates and {n['enroll_requests']} request "
          f"samples with key {out['key_id']}")
    if out["backup"] is not None:
        print(f"backup with READABLE templates: {out['backup']} (delete it yourself once the "
              "encrypted database is confirmed to work)")


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m src.api.admin", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("create-admin", help="create an admin account (password via getpass)")
    c.add_argument("--name", required=True, help="admin login")
    k = sub.add_parser("init-key", help="create the template key file (never overwrites)")
    e = sub.add_parser("encrypt-db", help="encrypt templates stored before encryption existed; "
                                          "keeps a backup; stop the server first")
    for x in (c, k, e):
        x.add_argument("--db", default=None, help="SQLite path (default: api.db_path)")
        x.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = p.parse_args(argv)
    try:
        cfg = load_api_config(args.config)
        db_path = args.db or cfg["api"]["db_path"]
        if args.command == "create-admin":
            _create_admin(cfg, db_path, args.name)
        elif args.command == "init-key":
            _init_key(cfg, db_path)
        else:
            _encrypt_db(cfg, db_path)
    except ValueError as err:   # config and key errors
        raise SystemExit(str(err)) from None


if __name__ == "__main__":
    main()
