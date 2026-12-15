"""Admin bootstrap CLI. The password is read with getpass, never from arguments or logs.

Run: python -m src.api.admin create-admin --name <name> [--db PATH]
"""

from __future__ import annotations

import argparse
import getpass
import time
from collections.abc import Sequence

from src.api.auth import create_admin
from src.api.db import Database
from src.config import load_config


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config()
    p = argparse.ArgumentParser(prog="python -m src.api.admin", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("create-admin", help="create an admin account (password via getpass)")
    c.add_argument("--name", required=True, help="admin login")
    c.add_argument("--db", default=cfg["api"]["db_path"], help="SQLite path (default: api.db_path)")
    args = p.parse_args(argv)

    password = getpass.getpass("Password: ")
    if getpass.getpass("Repeat password: ") != password:
        raise SystemExit("passwords do not match")
    db = Database(args.db)
    try:
        admin_id = create_admin(db, cfg, args.name, password, time.time())
    except ValueError as e:
        raise SystemExit(str(e)) from None
    finally:
        db.close()
    print(f"admin {args.name.strip()!r} created (id {admin_id}) in {args.db}")


if __name__ == "__main__":
    main()
