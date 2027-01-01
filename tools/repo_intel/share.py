"""Import immutable, verified snapshots from this repository's default branch."""

import contextlib
import io
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .store import SCHEMA, compatible, config, connect, digest, git, metadata

REPO = "bramble50/mmp_kg"
BRANCH = "master"
WORKFLOW = ".github/workflows/repo-intel.yml"
MAX_BYTES = 64 << 20


def api(endpoint, binary=False):
    raw = subprocess.run(
        ["gh", "api", "--hostname", "github.com", f"repos/{REPO}{endpoint}"],
        capture_output=True,
        check=True,
        timeout=25,
        env={**os.environ, "GH_PROMPT_DISABLED": "1"},
    ).stdout
    return raw if binary else json.loads(raw)


def candidates(root):
    url = git(root, "remote", "get-url", "origin").decode().strip()
    if url.removesuffix(".git") not in (
        "https://github.com/" + REPO,
        "git@github.com:" + REPO,
        "ssh://git@github.com/" + REPO,
    ):
        return
    if api("")["default_branch"] != BRANCH:
        return
    workflow = api("/actions/workflows/repo-intel.yml")
    if workflow["path"] != WORKFLOW:
        return
    commits = (
        git(root, "rev-list", "--first-parent", "-1000", "origin/" + BRANCH).decode().splitlines()
    )
    runs = api(
        f"/actions/workflows/{workflow['id']}/runs?branch={BRANCH}&status=success&per_page=50"
    )
    trusted = [
        r
        for r in runs["workflow_runs"]
        if r["repository"]["full_name"] == REPO
        and r["head_repository"]["full_name"] == REPO
        and r["head_branch"] == BRANCH
        and r["head_sha"] in commits
        and r["event"] in ("push", "workflow_dispatch")
        and r["conclusion"] == "success"
        and r["workflow_id"] == workflow["id"]
        and r["path"] == WORKFLOW
    ]
    for run in sorted(trusted, key=lambda r: (commits.index(r["head_sha"]), -r["id"])):
        sha = run["head_sha"]
        for a in api(f"/actions/runs/{run['id']}/artifacts")["artifacts"]:
            if (
                not a["expired"]
                and a["size_in_bytes"] <= MAX_BYTES
                and a["name"] == f"repo-intel-v{SCHEMA}-{sha}-{run['run_attempt']}"
                and re.fullmatch(r"sha256:[0-9a-f]{64}", a.get("digest") or "")
            ):
                yield sha, a


def verify(blob, artifact, sha, target, version):
    if len(blob) > MAX_BYTES or "sha256:" + digest(blob) != artifact["digest"]:
        raise ValueError("artifact digest mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if (
            sorted(z.namelist()) != ["index.sqlite", "manifest.json"]
            or sum(x.file_size for x in z.infolist()) > MAX_BYTES
        ):
            raise ValueError("unexpected archive")
        manifest = json.loads(z.read("manifest.json"))
        data = z.read("index.sqlite")
    if manifest != identity(sha, data):
        raise ValueError("manifest mismatch")
    target.write_bytes(data)
    with contextlib.closing(connect(target)) as db:
        if (
            not compatible(db, version, True)
            or metadata(db)["sha"] != sha
            or metadata(db)["dirty"] != "[]"
        ):
            raise ValueError("incompatible or dirty snapshot")


def identity(sha, data):
    return {
        "repository": REPO,
        "branch": BRANCH,
        "workflow": WORKFLOW,
        "sha": sha,
        "schema": SCHEMA,
        "sha256": digest(data),
    }


ERRORS = (
    OSError,
    subprocess.SubprocessError,
    ValueError,
    KeyError,
    TypeError,
    zipfile.BadZipFile,
    sqlite3.DatabaseError,
)


def synchronize(index, offline=False):
    # Keep downloads ignored and on the same filesystem as the final rename.
    # Release the lock during network I/O so existing MCP sessions can query.
    with index.lock():
        staging = tempfile.TemporaryDirectory(dir=index.cache)
    with staging as tmp:
        seed = None
        reason = "offline" if offline else "no compatible artifact"
        if not offline:
            try:
                for sha, a in candidates(index.root):
                    try:
                        blob = api(f"/actions/artifacts/{a['id']}/zip", True)
                        target = Path(tmp) / "download.sqlite"
                        verify(blob, a, sha, target, config(index.root)[1])
                    except ERRORS:
                        reason = "artifact rejected"
                        continue
                    seed = target
                    reason = sha
                    break
            except ERRORS:
                reason = "GitHub unavailable"
        with index.snapshot(seed=seed, validate=True) as (_, stats):
            return dict(stats, shared=reason)


def package(index):
    # Called only by CI. Copy exactly the two outputs in the upload allowlist.
    with index.snapshot(validate=True) as (_db, stats):
        if (
            stats["dirty"]
            or git(index.root, "status", "--porcelain", "--untracked-files=all").strip()
        ):
            raise ValueError("refusing to package a dirty checkout")
        if stats["sha"] != os.environ.get("GITHUB_SHA"):
            raise ValueError("wrong checkout")
        data = index.path.read_bytes()
        folder = index.cache / "publish"
        folder.mkdir(exist_ok=True)
        (folder / "index.sqlite").write_bytes(data)
        (folder / "manifest.json").write_text(json.dumps(identity(stats["sha"], data)))
