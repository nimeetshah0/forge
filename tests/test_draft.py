"""Unit and E2E tests for Forge v0.5.0: clarity gate, egm-draft state machine, scope-change pause, and live.jsonl."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from forge.config import load_config
from forge.draft import (
    DRAFT_SECTIONS,
    heuristic_vagueness_signals,
    load_draft_state,
)
from forge.engine import ForgeEngine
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


def _setup_mini_repo(root: Path, *, auto_draft: str = "auto", egm_mode: str = "lean"):
    state_dir = root / "state"
    repo = root / "app"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Forge Draft Test")
    (repo / "service.py").write_text("def list_items():\n    return []\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")

    calls_log = root / "calls.jsonl"
    ticket_body_file = root / "ticket_body.txt"
    ticket_body_file.write_text("Add notes preview.", encoding="utf-8")

    tracker_bin = _write_exec(
        root / "fake_tracker",
        f"""import json, sys
from pathlib import Path
body = Path({str(ticket_body_file)!r}).read_text(encoding="utf-8")
if sys.argv[1] == "view":
    print(json.dumps({{"id": sys.argv[2], "title": "Notes preview", "body": body}}))
else:
    print("ok")
""",
    )

    mode_flag = root / "clarity_mode.txt"
    mode_flag.write_text("VAGUE", encoding="utf-8")
    manual_edit_seen = root / "manual_edit_seen.txt"

    claude_bin = _write_exec(
        root / "fake_claude",
        f"""import json, sys
from pathlib import Path
prompt = sys.stdin.read()
calls_p = Path({str(calls_log)!r})
def rec(name):
    with calls_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"stage": name}}) + "\\n")
def emit(txt, cost=0.05):
    print(json.dumps({{"type": "assistant", "message": {{"id": "m1", "content": [{{"type": "tool_use", "id": "t1", "name": "Read", "input": {{"file_path": "service.py"}}}}]}}}}), flush=True)
    print(json.dumps({{"type": "result", "num_turns": 1, "result": txt, "total_cost_usd": cost}}), flush=True)

if "assessing whether a software ticket is concrete enough" in prompt:
    rec("clarity")
    cm = Path({str(mode_flag)!r}).read_text(encoding="utf-8").strip()
    if cm == "GARBAGE":
        emit("not valid json at all")
    elif cm == "CLEAR":
        emit(json.dumps({{"clarity": "CLEAR", "confidence": "HIGH", "gaps": [], "architectural_forks": [], "rationale": "Exact contract specified."}}))
    else:
        emit(json.dumps({{"clarity": "VAGUE", "confidence": "HIGH", "gaps": ["Missing click-through destination"], "architectural_forks": ["New tab vs existing tab"], "rationale": "Multiple valid UX/architecture choices."}}))
elif "running headless `egm-draft`" in prompt:
    if "MANUAL_EDIT_MARKER" in prompt:
        Path({str(manual_edit_seen)!r}).write_text("yes", encoding="utf-8")
    if "Complete ALL remaining section(s)" in prompt:
        rec("draft_finish")
        md = "# Notes Preview\\n\\n## Overview\\nMANUAL_EDIT_MARKER\\n\\n## Technical Plan\\nNew org tab.\\n\\n## Alternatives Considered\\nRejected by author: location link.\\n\\n## Detailed Implementation Plan\\n- Modify `service.py`\\n"
        emit(json.dumps({{"draft_markdown": md, "section_summary": "- Completed remaining sections", "decisions": []}}), cost=0.08)
    elif "ONLY the `technical_plan` section" in prompt:
        rec("draft_technical_plan")
        md = "# Notes Preview\\n\\n## Overview\\nMANUAL_EDIT_MARKER\\n\\n## Technical Plan\\nOption selected: " + ("D1=2" if "D1=2" in prompt else "pending") + "\\n"
        emit(json.dumps({{"draft_markdown": md, "section_summary": "- Drafted technical plan", "decisions": []}}))
    else:
        rec("draft_overview")
        emit(json.dumps({{
            "draft_markdown": "# Notes Preview\\n\\n## Overview\\nInitial overview draft.\\n",
            "section_summary": "- Framed problem and goals\\n- Flagged destination fork",
            "decisions": [{{
                "id": "D1",
                "question": "Where should clicking a note land?",
                "why": "Affects route surface and PR count",
                "options": [
                    {{"id": "1", "title": "Location Notes tab", "mechanism": "Link to existing tab", "tradeoffs": "Smaller diff", "failure_modes": "Read-only on closed cases"}},
                    {{"id": "2", "title": "New Org Notes tab", "mechanism": "Add org-level tab route", "tradeoffs": "Unified UX", "failure_modes": "Larger PR stack"}},
                ],
            }}],
        }}))
elif "EGM Goldfish reviewer" in prompt or "sole responsibility is to review" in prompt or "Review the design" in prompt:
    rec("egm_goldfish")
    emit("NO FINDINGS")
elif "egm-resolve" in prompt or "Elephant" in prompt:
    rec("egm_resolve")
    emit(json.dumps({{
        "ticket_id": "T-101",
        "title": "Notes preview",
        "summary": "Resolved 1-PR plan.",
        "prs": [{{"id": "pr-1", "repo": "app", "title": "Org notes tab", "summary": "Add tab", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["renders org notes"]}}],
        "questions": [],
        "design_markdown": "# Final Design",
        "resolution_notes": [],
    }}))
elif "reconciling an existing" in prompt:
    rec("reconcile")
    emit(json.dumps({{
        "ticket_id": "T-202",
        "title": "Expanded plan",
        "summary": "Expanded to 2 PRs.",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "API", "summary": "api", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["api"]}},
            {{"id": "pr-2", "repo": "app", "title": "UI", "summary": "ui", "depends_on": ["pr-1"], "scope_tag": "pr-2", "target_files": ["ui.py"], "acceptance_criteria": ["ui"]}},
        ],
        "questions": [],
        "design_markdown": "# Expanded",
    }}))
else:
    rec("plan")
    emit(json.dumps({{
        "ticket_id": "T-101",
        "title": "Notes preview",
        "summary": "1-PR plan.",
        "prs": [{{"id": "pr-1", "repo": "app", "title": "Org notes tab", "summary": "Add tab", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["renders org notes"]}}],
        "questions": [],
        "design_markdown": "# Plan",
    }}))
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
comment_cmd = "{tracker_bin} comment {{ticket_id}}"
status_cmd = "{tracker_bin} status {{ticket_id}}"

[egm]
mode = "{egm_mode}"
auto_draft = "{auto_draft}"

[repos.app]
path = "{repo}"
base_branch = "main"
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    store = ForgeStore(cfg.resolved_state_dir)
    return cfg, store, calls_log, mode_flag, manual_edit_seen


class TestDraftAndClarityGate(unittest.TestCase):
    def test_heuristic_vagueness_signals(self) -> None:
        sigs = heuristic_vagueness_signals({"id": "T-1", "body": "Add export"}, "")
        self.assertEqual(len(sigs), 2)
        clear = heuristic_vagueness_signals(
            {"id": "T-2", "body": "Update GET /api/items schema in service.py to return total count. Acceptance criteria: 200 JSON."},
            "",
        )
        self.assertEqual(clear, [])

    def test_clarity_gate_routes_vague_clear_and_fails_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, store, calls_log, mode_flag, _ = _setup_mini_repo(root, auto_draft="auto", egm_mode="lean")
            eng = ForgeEngine(cfg, store)

            # 1. VAGUE -> enters DRAFTING, skips premature plan/EGM review
            mode_flag.write_text("VAGUE", encoding="utf-8")
            r_vague = eng.run_ticket("T-VAGUE", dry_run=True)
            self.assertTrue(r_vague["ok"], r_vague)
            self.assertEqual(r_vague["status"], "DRAFTING")
            self.assertEqual(r_vague["section"], "overview")
            self.assertIn("D1", r_vague["draftMarkdown"])
            self.assertIn("Location Notes tab", r_vague["draftMarkdown"])
            self.assertNotIn("(Recommended)", r_vague["draftMarkdown"])
            stages = [json.loads(l)["stage"] for l in calls_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(stages, ["clarity", "draft_overview"])

            # 2. CLEAR -> goes straight to PAUSED_APPROVAL (PR DAG)
            calls_log.write_text("", encoding="utf-8")
            mode_flag.write_text("CLEAR", encoding="utf-8")
            r_clear = eng.run_ticket("T-CLEAR", dry_run=True)
            self.assertTrue(r_clear["ok"], r_clear)
            self.assertEqual(r_clear["status"], "PAUSED_APPROVAL")
            self.assertEqual(r_clear["prCount"], 1)

            # 3. GARBAGE clarity JSON -> fails safe to CLEAR
            calls_log.write_text("", encoding="utf-8")
            mode_flag.write_text("GARBAGE", encoding="utf-8")
            r_safe = eng.run_ticket("T-SAFE", dry_run=True)
            self.assertTrue(r_safe["ok"], r_safe)
            self.assertEqual(r_safe["status"], "PAUSED_APPROVAL")

    def test_egm_draft_state_machine_revise_manual_edit_finish_and_live_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, store, _calls_log, mode_flag, manual_edit_seen = _setup_mini_repo(root, auto_draft="auto", egm_mode="lean")
            eng = ForgeEngine(cfg, store)

            mode_flag.write_text("VAGUE", encoding="utf-8")
            r0 = eng.run_ticket("T-101", dry_run=True)
            self.assertEqual(r0["status"], "DRAFTING")
            self.assertEqual(store.get_run("T-101")["status"], "DRAFTING")

            # Cannot approve while still in DRAFTING
            r_blk = eng.approve_ticket("T-101", skip_seal=True)
            self.assertFalse(r_blk["ok"])
            self.assertEqual(r_blk["status"], "DRAFTING")

            # Inspect mode is read-only ($0.00)
            r_insp = eng.draft_ticket("T-101")
            self.assertTrue(r_insp["ok"])
            self.assertEqual(r_insp["section"], "overview")

            # Manual edit on disk is preserved and sent to next round
            draft_path = Path(r0["draftPath"])
            draft_path.write_text("# Notes Preview\n\n## Overview\nMANUAL_EDIT_MARKER\n", encoding="utf-8")

            # Revise stays on overview
            r_rev = eng.draft_ticket("T-101", revise="Keep it org-scoped only")
            self.assertTrue(r_rev["ok"])
            self.assertEqual(r_rev["section"], "overview")
            self.assertEqual(manual_edit_seen.read_text(encoding="utf-8"), "yes")

            # Approve overview with Rule 13 choice -> moves to technical_plan
            r_tp = eng.draft_ticket("T-101", approve=True, choose="D1=2")
            self.assertTrue(r_tp["ok"], r_tp)
            self.assertEqual(r_tp["status"], "DRAFTING")
            self.assertEqual(r_tp["section"], "technical_plan")
            self.assertIn("D1=2", draft_path.read_text(encoding="utf-8"))

            # Finish remaining sections -> promotes to design.md + plan.json -> PAUSED_APPROVAL
            r_fin = eng.draft_ticket("T-101", finish=True)
            self.assertTrue(r_fin["ok"], r_fin)
            self.assertEqual(r_fin["status"], "PAUSED_APPROVAL")
            self.assertEqual(r_fin["prCount"], 1)

            rdir = store.run_dir("T-101")
            self.assertTrue((rdir / "design.md").is_file())
            self.assertTrue((rdir / "plan.json").is_file())
            st = load_draft_state(rdir)
            self.assertIsNotNone(st)
            self.assertEqual(st.status, "COMPLETED")
            self.assertEqual(st.completed_sections, list(DRAFT_SECTIONS))

            # Structured live.jsonl recorded milestones and tool calls
            live_lines = [
                json.loads(line)
                for line in (rdir / "live.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(any(ev["kind"] == "tool" and "Read" in ev["text"] for ev in live_lines))
            self.assertTrue(any(ev["stage"] == "clarity" for ev in live_lines))
            self.assertTrue(any(ev["stage"] == "draft" for ev in live_lines))

    def test_approve_scope_change_pause_and_yes_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, store, _calls_log, _mode_flag, _ = _setup_mini_repo(root, auto_draft="off", egm_mode="off")
            eng = ForgeEngine(cfg, store)

            from forge.planner import PlanPR, TicketPlan
            p1 = TicketPlan(
                ticket_id="T-202",
                title="Scope change",
                summary="1 PR",
                prs=[PlanPR(id="pr-1", repo="app", title="API", target_files=["service.py"])],
            )
            store.upsert_run("T-202", status="PAUSED_APPROVAL", plan_json=json.dumps(p1.to_dict()))
            eng._save_plan("T-202", p1)

            # Reconcile expands 1 -> 2 PRs -> pauses for confirmation
            r_pause = eng.approve_ticket("T-202", answers="Split into API + UI", skip_seal=True)
            self.assertTrue(r_pause["ok"], r_pause)
            self.assertEqual(r_pause["status"], "PAUSED_APPROVAL")
            self.assertTrue(r_pause["scopeChanged"])
            self.assertEqual(r_pause["prCount"], 2)

            # Reset to 1 PR and pass yes=True -> proceeds past pause into execution/completion
            eng._save_plan("T-202", p1, update_pending=True)
            store.upsert_run("T-202", status="PAUSED_APPROVAL")
            r_go = eng.approve_ticket("T-202", answers="Split into API + UI", skip_seal=True, yes=True)
            self.assertFalse(r_go.get("scopeChanged", False))
            self.assertNotEqual(r_go.get("status"), "PAUSED_APPROVAL")


if __name__ == "__main__":
    unittest.main()
