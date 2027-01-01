"""Unit and E2E tests for ticket URL resolution across tracker, engine, and CLI."""

from __future__ import annotations

import io
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from forge.cli import main as cli_main
from forge.config import load_config
from forge.engine import ForgeEngine
from forge.store import ForgeStore
from forge.tracker import is_ticket_url, resolve_ticket_id


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _write_exec(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class TestTicketUrlResolution(unittest.TestCase):
    def test_plain_ids_pass_through(self) -> None:
        self.assertEqual(resolve_ticket_id("ENG-123"), "ENG-123")
        self.assertEqual(resolve_ticket_id("  T-1  "), "T-1")
        self.assertEqual(resolve_ticket_id("42"), "42")
        self.assertFalse(is_ticket_url("ENG-123"))
        with self.assertRaises(ValueError):
            resolve_ticket_id("   ")

    def test_common_tracker_url_formats(self) -> None:
        self.assertEqual(resolve_ticket_id("https://acme.atlassian.net/browse/ENG-123"), "ENG-123")
        self.assertEqual(
            resolve_ticket_id("https://acme.atlassian.net/jira/software/projects/ENG/boards/5?selectedIssue=ENG-456"),
            "ENG-456",
        )
        self.assertEqual(
            resolve_ticket_id("https://linear.app/team/issue/eng-789/add-hover-notes"),
            "ENG-789",
        )
        self.assertEqual(
            resolve_ticket_id("https://tracker.example.com/tasks/APP-2325/details?tab=notes#top"),
            "APP-2325",
        )
        self.assertEqual(
            resolve_ticket_id("https://github.com/org/repo/issues/42"),
            "42",
        )
        self.assertEqual(
            resolve_ticket_id("https://tracker.example.com/tasks/abc123def/comments"),
            "abc123def",
        )
        self.assertEqual(
            resolve_ticket_id("https://tracker.example.com/board?task_id=OPS-99"),
            "OPS-99",
        )
        self.assertEqual(
            resolve_ticket_id("https://tracker.example.com/item/1234#OPS-88"),
            "OPS-88",
        )
        self.assertEqual(
            resolve_ticket_id("https://tracker.example.com/view#OPS-88"),
            "OPS-88",
        )
        # Custom url_pattern takes priority
        self.assertEqual(
            resolve_ticket_id(
                "https://custom.example.com/items/v2/ref-9001",
                url_pattern=r"/v2/(?P<ticket_id>ref-\d+)",
            ),
            "ref-9001",
        )
        with self.assertRaises(ValueError):
            resolve_ticket_id("https://example.com/")

    def test_engine_and_cli_accept_ticket_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            repo = root / "app"
            repo.mkdir(parents=True)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Forge URL Test")
            (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "initial")

            seen_ticket = root / "seen_ticket.txt"
            tracker_bin = _write_exec(
                root / "fake_tracker",
                f"""import json, sys
from pathlib import Path
Path({str(seen_ticket)!r}).write_text(sys.argv[2], encoding="utf-8")
print(json.dumps({{"id": sys.argv[2], "title": "URL ticket", "body": "Update app.py"}}))
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                """import json
plan = {
    "ticket_id": "ENG-555",
    "title": "URL ticket",
    "summary": "1 PR",
    "prs": [{"id": "pr-1", "repo": "app", "title": "Update", "summary": "s", "depends_on": [], "scope_tag": "pr-1", "target_files": ["app.py"], "acceptance_criteria": ["ok"]}],
    "questions": [],
    "design_markdown": "# Plan",
}
print(json.dumps({"type": "result", "num_turns": 1, "result": json.dumps(plan), "total_cost_usd": 0.02}), flush=True)
""",
            )
            cfg_path = root / "forge.toml"
            cfg_path.write_text(
                f"""
[factory]
max_parallel_slots = 1
local_only = true
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"

[tracker]
fetch_cmd = "{tracker_bin} view {{ticket_id}}"

[egm]
mode = "off"
auto_draft = "off"

[repos.app]
path = "{repo}"
base_branch = "main"
""",
                encoding="utf-8",
            )
            url = "https://tracker.example.com/tasks/ENG-555?tab=1"
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)

            res = eng.run_ticket(url, dry_run=True)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["ticketId"], "ENG-555")
            self.assertEqual(seen_ticket.read_text(encoding="utf-8"), "ENG-555")
            saved_ticket = json.loads((store.run_dir("ENG-555") / "ticket.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_ticket["url"], url)

            # `forge status <URL> --json` resolves to ENG-555
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--config", str(cfg_path), "status", url, "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["run"]["ticket_id"], "ENG-555")


if __name__ == "__main__":
    unittest.main()
