"""Application-independent entry points."""

import argparse
import asyncio
import os
import sqlite3
import subprocess
import sys
import venv

from .query import ACTIONS, encode, query
from .share import package, synchronize
from .store import Index


def setup(root, offline):
    folder = root / ".venv-repo-intel"
    python = folder / "bin/python"
    if folder.is_symlink():
        raise ValueError("unsafe tooling environment")
    if not python.exists():
        venv.create(folder, with_pip=True)
    req = root / "tools/repo_intel/requirements.txt"
    cmd = [str(python), "-m", "pip", "install", "--only-binary=:all:", "-q", "-r", str(req)]
    subprocess.run(cmd + (["--no-index"] if offline else []), check=True)
    print(encode(synchronize(Index(root), offline)), flush=True)
    os.execv(python, [str(python), str(root / "repo-intel"), "check"])


def main(root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            *ACTIONS,
            "setup",
            "index",
            "rebuild",
            "sync",
            "serve",
            "check",
            "benchmark",
            "package",
        ],
    )
    parser.add_argument("q", nargs="?", default="")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--path", default="")
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    index = Index(root)
    cmd = args.command
    try:
        if cmd == "setup":
            setup(root, args.offline)
        elif cmd in ("index", "rebuild"):
            with index.snapshot(rebuild=cmd == "rebuild", validate=True) as (_, stats):
                print(encode(stats))
        elif cmd == "sync":
            print(encode(synchronize(index, args.offline)))
        elif cmd == "package":
            package(index)
        elif cmd in ("serve", "check", "benchmark"):
            from .server import check, serve

            if cmd == "serve":
                serve(index)
                return
            health = asyncio.run(check(root))
            if cmd == "benchmark":
                from .benchmark import run

                run(index, health["tool_est_tokens"])
            else:
                print(encode(health))
        else:
            print(
                encode(query(index, cmd, args.q, args.path, args.budget, args.limit, args.offset))
            )
    except (
        ValueError,
        OSError,
        sqlite3.DatabaseError,
        subprocess.CalledProcessError,
        ModuleNotFoundError,
    ) as exc:
        sys.exit(f"repo-intel: {exc}. Try ./repo-intel setup or rebuild.")
