"""Unit and end-to-end tests for Forge v0.2.2 post-implement polish stage."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from forge.config import load_config
from forge.engine import ForgeEngine
from forge.planner import PlanPR, TicketPlan
from forge.polish import (
    build_overengineering_review_prompt,
    build_simplify_prompt,
    has_overengineering_findings,
)
from forge.store import ForgeStore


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


class TestPolishStage(unittest.TestCase):
    def test_has_overengineering_findings_and_prompt_guardrails(self) -> None:
        self.assertFalse(has_overengineering_findings(""))
        self.assertFalse(has_overengineering_findings("no findings"))
        self.assertFalse(has_overengineering_findings("`No findings.`"))
        self.assertFalse(has_overengineering_findings("No over-engineering findings."))
        self.assertTrue(has_overengineering_findings("service.py:4 — unused wrapper — inline return"))

        plan = TicketPlan(
            ticket_id="T-1",
            title="Demo",
            summary="Demo",
            prs=[
                PlanPR(
                    id="pr-1",
                    repo="app",
                    title="Safe API",
                    summary="api",
                    acceptance_criteria=["Validate input at boundary"],
                )
            ],
        )
        simp = build_simplify_prompt(plan, plan.prs[0], "origin/main", "service.py | 5 +++")
        self.assertIn("behavior-preserving", simp)
        self.assertIn("trust-boundary validation", simp)
        self.assertIn("Do NOT run `git commit`", simp)

        oe = build_overengineering_review_prompt(plan, plan.prs[0], "origin/main", "+def x(): pass")
        self.assertIn("Strict Read-Only Protocol", oe)
        self.assertIn("Validate input at boundary", oe)
        self.assertIn("Validation at trust boundaries", oe)
        self.assertIn("Error handling that prevents data loss", oe)
        self.assertIn("inline loops", oe)
        self.assertIn("providers/", oe)
        self.assertIn("DO flag reinvented loops or wrappers", oe)

    def _run_polish_e2e(self, *, overeng_text: str) -> tuple:
        tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_obj.cleanup)
        root = Path(tmp_obj.name)
        state_dir = root / "state"
        repo = root / "app"
        bare = root / "app.git"
        events_log = root / "events.jsonl"

        _git(root, "init", "--bare", str(bare))
        repo.mkdir(parents=True)
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "Forge Test")
        (repo / "service.py").write_text("def run():\n    return 0\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "initial")
        _git(repo, "remote", "add", "origin", str(bare))
        _git(repo, "push", "-u", "origin", "main")
        _git(bare, "symbolic-ref", "HEAD", "refs/heads/main")

        tracker_bin = _write_exec(
            root / "tracker_cli",
            """
import json, sys
if sys.argv[1] == "view":
    print(json.dumps({"id": sys.argv[2], "title": "Polish demo", "body": "Simple feature."}))
""",
        )
        test_bin = _write_exec(
            root / "run_tests",
            f"""
import json
from pathlib import Path
with Path({str(events_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"name": "test_cmd"}}) + "\\n")
""",
        )
        claude_bin = _write_exec(
            root / "fake_claude",
            f"""
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
argv = sys.argv[1:]
allowed = ""
if "--allowedTools" in argv:
    allowed = argv[argv.index("--allowedTools") + 1]
ev = Path({str(events_log)!r})
def rec(name, extra=None):
    row = {{"name": name}}
    if extra:
        row.update(extra)
    with ev.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\\n")
def emit(text, cost=0.05):
    print(json.dumps({{"type": "result", "result": text, "total_cost_usd": cost, "num_turns": 1}}), flush=True)

if "planning a multi-PR implementation" in prompt:
    plan = {{
        "ticket_id": "TICKET-300",
        "title": "Polish demo",
        "summary": "Demo.",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "Service update", "summary": "update", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["returns 1"]}},
        ],
        "questions": [],
        "design_markdown": "# Demo",
    }}
    emit("```json\\n" + json.dumps(plan) + "\\n```")
elif "implementing **pr-1**" in prompt:
    rec("implement")
    (Path.cwd() / "service.py").write_text("def _wrap(x):\\n    return x\\n\\ndef run():\\n    return _wrap(1)\\n", encoding="utf-8")
    emit("implemented")
elif "code simplification pass" in prompt:
    rec("simplify")
    (Path.cwd() / "service.py").write_text("def _wrap(x): return x\\n\\ndef run():\\n    return _wrap(1)\\n", encoding="utf-8")
    emit("collapsed _wrap signature")
elif "over-engineering only" in prompt:
    rec("overeng_review", {{"allowedTools": allowed}})
    emit({overeng_text!r})
elif "safe over-engineering cuts" in prompt:
    rec("overeng_apply")
    (Path.cwd() / "service.py").write_text("def run():\\n    return 1\\n", encoding="utf-8")
    emit("Applied: inlined _wrap.")
else:
    emit("OK")
""",
        )
        cfg_path = root / "forge.toml"
        cfg_path.write_text(
            f"""
[factory]
max_parallel_slots = 1
max_cost_per_pr_usd = 5.0
max_repair_passes = 0
local_only = true
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"

[polish]
simplify = true
overengineering = true
max_cost_usd = 1.0

[tracker]
fetch_cmd = "{tracker_bin} view {{ticket_id}}"

[repos.app]
path = "{repo}"
base_branch = "main"
test_cmd = "{test_bin}"
""",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        store = ForgeStore(cfg.resolved_state_dir)
        eng = ForgeEngine(cfg, store)

        r_plan = eng.run_ticket("TICKET-300", dry_run=True)
        self.assertTrue(r_plan["ok"])
        r_exec = eng.approve_ticket("TICKET-300", skip_seal=True, no_reconcile=True)
        self.assertTrue(r_exec["ok"], r_exec)

        events = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        pr_dir = store.run_dir("TICKET-300") / "pr-1"
        return repo, pr_dir, events

    def test_simplify_and_overengineering_run_before_verigate(self) -> None:
        repo, pr_dir, events = self._run_polish_e2e(
            overeng_text="service.py:1 — single-use _wrap helper — return 1 directly"
        )
        names = [e["name"] for e in events]
        self.assertEqual(names, ["implement", "simplify", "overeng_review", "overeng_apply", "test_cmd"])

        rev_ev = next(e for e in events if e["name"] == "overeng_review")
        self.assertEqual(rev_ev["allowedTools"], "Read,Grep,Glob")

        self.assertTrue((pr_dir / "simplify.md").is_file())
        self.assertIn("Applied: inlined _wrap.", (pr_dir / "overengineering.md").read_text(encoding="utf-8"))

        final_code = _git(repo, "show", "forge/ticket-300-pr-1:service.py")
        self.assertNotIn("_wrap", final_code)
        self.assertIn("return 1", final_code)

        log_subjects = _git(repo, "log", "--format=%s", "-n", "4", "forge/ticket-300-pr-1")
        self.assertIn("refactor(TICKET-300): simplify pr-1", log_subjects)
        self.assertIn("refactor(TICKET-300): remove over-engineering in pr-1", log_subjects)

    def test_overengineering_no_findings_skips_apply(self) -> None:
        repo, pr_dir, events = self._run_polish_e2e(overeng_text="no findings")
        names = [e["name"] for e in events]
        self.assertEqual(names, ["implement", "simplify", "overeng_review", "test_cmd"])
        self.assertNotIn("overeng_apply", names)
        self.assertIn("no findings", (pr_dir / "overengineering.md").read_text(encoding="utf-8"))
        # Simplified version kept when no over-engineering findings exist
        self.assertIn("def _wrap(x): return x", _git(repo, "show", "forge/ticket-300-pr-1:service.py"))


if __name__ == "__main__":
    unittest.main()
