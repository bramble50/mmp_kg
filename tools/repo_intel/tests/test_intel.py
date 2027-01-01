"""Black-box checkout tests. All Git history and worktree edits are temporary."""

import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from tools.repo_intel import share
from tools.repo_intel.query import encode, estimate, query
from tools.repo_intel.store import Index, config, connect, digest, git, metadata, read

ROOT = Path(__file__).resolve().parents[3]


class Checkout(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.idx = Index(self.root)
        self.git("init", "-b", "master")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        self.write(".gitignore", ".repo-intel/\nignored.py\n")
        self.write("src/pkg/__init__.py", 'from .base import Shape\n__all__=["Shape"]\n')
        self.write(
            "src/pkg/base.py",
            "class Shape:\n    width: int\n    def area(self) -> int:\n        return self.width\n\ndef render(x: Shape) -> int:\n    return x.area()\n",
        )
        self.write(
            "src/pkg/app.py",
            "from .base import Shape, render as draw\nclass Square(Shape): pass\ndef main():\n    return draw(Square())\n",
        )
        self.write(
            "tests/test_area.py", "from pkg.base import render\ndef test_it():\n    render(None)\n"
        )
        self.write("docs/info.rst", "See src/pkg/base.py\n")
        self.commit("base")

    def git(self, *args):
        return git(self.root, *args).decode().strip()

    def write(self, path, text):
        dest = self.root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)

    def commit(self, title):
        self.git("add", "-A")
        self.git("commit", "-m", title)

    def ask(self, action, q="", **options):
        return query(self.idx, action, q, **options)["results"]

    def test_structure(self):
        self.assertIn("Shape.area(self) -> int", self.ask("symbol", "area")[0][1])
        self.assertIn("Shape.width: int", self.ask("overview", "pkg.base")[2])
        self.assertIn("export", encode(self.ask("deps", "src/pkg/__init__.py")))
        self.assertIn("pkg.base.render", encode(self.ask("deps", "main")))
        self.assertIn("Square", encode(self.ask("implementations", "Shape")))
        self.assertIn("main", encode(self.ask("callers", "render")))
        self.assertIn("call?", encode(self.ask("callers", "render")))
        self.assertIn("test_it", encode(self.ask("tests", "render")))
        self.assertIn("info.rst", encode(self.ask("refs", "src/pkg/base.py")))
        self.assertIn("app.py", encode(self.ask("impact", "pkg.base")))
        self.assertIn("Shape.area", encode(self.ask("search", "area", limit=3)))
        self.assertIn("render", encode(self.ask("task", "render", limit=1)))
        self.assertIn("return x.area()", encode(self.ask("source", "render")))

    def test_budget_pagination(self):
        self.write("large.py", "".join(f"def extra_{i}(): pass\n" for i in range(60)))
        page = query(self.idx, "overview", "large", budget=128, limit=100)
        self.assertTrue(page["truncated"])
        self.assertLessEqual(estimate(page), 128)
        self.assertEqual(page["est_tokens"], estimate(page))
        self.assertNotEqual(
            page["results"][0], self.ask("overview", "large", offset=page["next"])[0]
        )
        with self.assertRaises(ValueError):
            self.ask("map", budget=1)
        self.assertIn("return", encode(self.ask("source", "render", offset=1, limit=1)))

    def test_dirty_and_rename(self):
        self.ask("status")
        self.write("new.py", "def added(): pass\n")
        self.git("add", "new.py")
        self.write("new.py", "\n\ndef modified(): pass\n")
        self.write("local.py", "def unstaged(): pass\n")
        self.assertIn("new.py:3", encode(self.ask("symbol", "modified")))
        self.assertFalse(self.ask("symbol", "added"))
        self.assertIn("unstaged", encode(self.ask("changes")))
        (self.root / "local.py").unlink()
        self.git("mv", "src/pkg/app.py", "src/pkg/moved.py")
        self.assertNotIn("app.py", encode(self.ask("callers", "render")))
        self.assertIn("moved.py", encode(self.ask("callers", "render")))
        self.assertFalse(self.ask("symbol", "unstaged"))
        (self.root / "src/pkg/moved.py").unlink()
        self.assertFalse(self.ask("callers", "render", path="src/"))
        self.git("restore", "new.py")
        self.assertTrue(self.ask("symbol", "added"))
        with self.idx.snapshot() as (_, stats):
            self.assertEqual(stats["updated"], 0)

    def test_branch_switch_and_revert(self):
        self.ask("map")
        self.git("switch", "-c", "topic")
        self.write("src/pkg/base.py", "def other(): pass\n")
        self.commit("topic")
        self.assertIn("other", encode(self.ask("changes", "master")))
        self.assertFalse(self.ask("symbol", "render"))
        self.assertTrue(self.ask("symbol", "other"))
        self.git("switch", "master")
        self.assertFalse(self.ask("symbol", "other"))
        self.assertTrue(self.ask("symbol", "render"))
        self.write("src/pkg/base.py", "\n\ndef other(): pass\n")
        self.ask("status")
        self.git("restore", "src/pkg/base.py")
        self.assertTrue(self.ask("symbol", "render"))

    def test_fallback_and_exclusions(self):
        for name in (
            "ignored.py",
            ".env",
            "secret.py",
            "credentials.toml",
            "vendor/x.py",
            "bundle.min.js",
            "build/gen.py",
            "hidden.py",
            "a.key.txt",
        ):
            self.write(name, "def forbidden(): pass\n")
        self.write("broken.py", "def syntaxoops(\n")
        self.write("example.rs", "fn curiousfallback() {}\n")
        self.write("binary.py", "bad\0data")
        self.write("generated.py", "# @generated\ndef forbidden(): pass\n")
        self.write(".repo-intelignore", "hidden.*\n")
        self.assertIn("example.rs", encode(self.ask("search", "curiousfallback")))
        self.assertIn("broken.py", encode(self.ask("status")))
        self.assertFalse(self.ask("search", "forbidden"))
        self.write(".repo-intelignore", "src/pkg/base.py\n")
        self.assertFalse(self.ask("symbol", "render"))
        self.assertIn("hidden.py", encode(self.ask("symbol", "forbidden")))

    def test_containment(self):
        (self.root / "link.py").symlink_to(self.root / "src/pkg/app.py")
        (self.root / "outside").symlink_to(self.root / "src/pkg")
        for p in ("../escape.py", "/etc/passwd", "link.py", "outside/app.py", ".git/config"):
            self.assertIsNone(read(self.root, p))
            with self.assertRaises(ValueError):
                self.ask("source", "main", path=p)
        self.assertEqual(len(self.ask("symbol", "main")), 1)

    def test_ignore_changes_and_source_race(self):
        self.ask("status")
        self.write(".gitignore", ".repo-intel/\nsrc/pkg/base.py\n")
        self.assertFalse(self.ask("symbol", "render"))
        self.git("restore", ".gitignore")
        self.assertTrue(self.ask("symbol", "render"))
        with (
            patch("tools.repo_intel.query.read", return_value=("", "changed")),
            self.assertRaisesRegex(ValueError, "source changed"),
        ):
            self.ask("source", "render")

    def test_untracked_file_becomes_ignored_and_returns(self):
        self.write("notes.py", "def draft_note(): return 'first'\n")
        self.assertTrue(self.ask("source", "draft_note"))
        self.write(".git/info/exclude", "notes.py\n")
        self.assertEqual(query(self.idx, "status")["dirty"], 0)
        with self.assertRaises(ValueError):
            self.ask("source", "draft_note")
        self.write("notes.py", "def revised_note(): pass\n")
        self.assertFalse(self.ask("symbol", "draft_note"))
        self.assertFalse(self.ask("symbol", "revised_note"))
        self.assertNotIn("notes.py", encode(self.ask("search", "draft_note")))
        self.write(".git/info/exclude", "")
        self.assertTrue(self.ask("source", "revised_note"))

    def test_checkout_excludes_apply_to_clean_files_and_imported_seed(self):
        rules = ".git/custom-excludes"
        self.git("config", "core.excludesFile", str(self.root / rules))
        self.assertTrue(self.ask("symbol", "render"))
        seed = self.idx.cache / "seed.sqlite"
        seed.write_bytes(self.idx.path.read_bytes())
        self.write(rules, "src/pkg/base.py\n")
        self.assertFalse(self.ask("symbol", "render"))
        with self.idx.snapshot(seed=seed) as (db, _):
            self.assertIsNone(
                db.execute("SELECT 1 FROM files WHERE path='src/pkg/base.py'").fetchone()
            )
        self.write(rules, "")
        self.assertTrue(self.ask("source", "render"))
        self.write(".git/info/exclude", "src/pkg/base.py\n")
        self.assertFalse(self.ask("symbol", "render"))
        self.write(".git/info/exclude", "")
        self.assertTrue(self.ask("symbol", "render"))

    def test_module_constant_references(self):
        self.write(
            "threshold.py",
            "def enough(n): return n >= MIN_SHARED\n"
            "MIN_SHARED = 5\n"
            "def describe(): return f'need {MIN_SHARED}'\n",
        )
        refs = self.ask("refs", "MIN_SHARED")
        self.assertEqual(
            [row[:2] for row in refs],
            [["threshold.py:1", "enough"], ["threshold.py:3", "describe"]],
        )

    def test_source_budget_and_rollback(self):
        self.write("page.py", "def example():\n" + "    print('abc')\n" * 99)
        page = query(self.idx, "source", "example", limit=100, budget=128)
        self.assertTrue(page["truncated"])
        self.assertLessEqual(estimate(page), 128)
        self.assertEqual(page["next"], page["results"][0][1].count("\n") + 1)
        self.write("page.py", "def fresh(): pass\n")
        with (
            patch("tools.repo_intel.store.extract", side_effect=RuntimeError("interrupted")),
            self.assertRaises(RuntimeError),
        ):
            self.ask("symbol", "fresh")
        with contextlib.closing(connect(self.idx.path)) as db:
            self.assertTrue(db.execute("SELECT 1 FROM symbols WHERE name='example'").fetchone())
        self.assertTrue(self.ask("symbol", "fresh"))
        self.assertFalse(self.ask("symbol", "example"))

    def test_no_source_reread_and_concurrent_recovery(self):
        self.ask("status")
        with patch("tools.repo_intel.store.extract", side_effect=AssertionError):
            self.assertTrue(self.ask("symbol", "render"))
        self.idx.path.write_bytes(b"damaged")
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda _: self.ask("symbol", "render"), range(6)))
        self.assertTrue(all(x and x == rows[0] for x in rows))
        with contextlib.closing(connect(self.idx.path)) as db, db:
            db.execute("UPDATE meta SET value='0' WHERE key='schema'")
        with self.idx.snapshot() as (db, stats):
            self.assertEqual(stats["mode"], "full")
            self.assertEqual(metadata(db)["schema"], "1")
        self.idx.path.unlink()
        self.assertTrue(self.ask("symbol", "main"))

    def test_shared_sync(self):
        sha = self.git("rev-parse", "HEAD")
        self.git("remote", "add", "origin", f"https://github.com/{share.REPO}.git")
        self.git("update-ref", "refs/remotes/origin/master", sha)
        with patch.dict(os.environ, GITHUB_SHA=sha):
            share.package(self.idx)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for name in ("index.sqlite", "manifest.json"):
                archive.write(self.idx.cache / "publish" / name, name)
        blob = buf.getvalue()
        art = {
            "id": 3,
            "name": f"repo-intel-v1-{sha}-1",
            "digest": "sha256:" + digest(blob),
            "expired": False,
            "size_in_bytes": len(blob),
        }
        run = {
            "id": 2,
            "repository": {"full_name": share.REPO},
            "head_repository": {"full_name": share.REPO},
            "head_branch": "master",
            "head_sha": sha,
            "event": "push",
            "conclusion": "success",
            "workflow_id": 1,
            "path": share.WORKFLOW,
            "run_attempt": 1,
        }

        def api(url, binary=False):
            if binary:
                return blob
            if not url:
                return {"default_branch": "master"}
            if "workflows/repo-intel" in url:
                return {"id": 1, "path": share.WORKFLOW}
            if "artifacts" in url:
                return {"artifacts": [art]}
            return {"workflow_runs": [run]}

        self.idx.path.unlink()
        self.write("dirty.py", "def unpublished(): pass\n")
        with patch.object(share, "api", api):
            stats = share.synchronize(self.idx)
            self.assertEqual(stats["shared"], sha)
            self.assertEqual(stats["updated"], 1)
            self.assertTrue(self.ask("symbol", "unpublished"))
            art["expired"] = True
            self.assertFalse(list(share.candidates(self.root)))
            art["expired"] = False
            run["event"] = "pull_request"
            self.assertFalse(list(share.candidates(self.root)))
            run["event"] = "push"
            run["head_repository"] = {"full_name": "elsewhere/fork"}
            self.assertFalse(list(share.candidates(self.root)))
        with self.assertRaises(ValueError):
            share.verify(blob + b"x", art, sha, self.idx.cache / "bad", config(self.root)[1])
        with self.assertRaises(ValueError):
            share.package(self.idx)
        self.assertEqual(share.synchronize(self.idx, True)["updated"], 0)


class Protocol(unittest.TestCase):
    def test_config_and_stdio(self):
        from tools.repo_intel.server import check

        self.assertTrue(asyncio.run(check(ROOT))["ready"])

    def test_stdio_actions_and_read_only_schema(self):
        from mcp import Client, StdioServerParameters

        async def exercise():
            params = StdioServerParameters(command=str(ROOT / "repo-intel"), args=["serve"])
            async with Client(params, read_timeout_seconds=30) as client:
                tools = await client.list_tools()
                self.assertTrue(tools.tools[0].annotations.read_only_hint)
                for action, q in [
                    ("callers", "fit_train_only"),
                    ("task", "document_key"),
                    ("source", "check_reuse_provenance"),
                    ("map", ""),
                ]:
                    response = await client.call_tool(
                        "repo", {"action": action, "q": q, "limit": 2, "budget": 256}
                    )
                    self.assertFalse(response.is_error)
                    body = json.loads(response.content[0].text)
                    self.assertTrue(body["fresh"] and body["results"])
                    self.assertLessEqual(estimate(body), 256)
                invalid = await client.call_tool("repo", {"action": "rebuild"})
                self.assertTrue(invalid.is_error)

        asyncio.run(exercise())
