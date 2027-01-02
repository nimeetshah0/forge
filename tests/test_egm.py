"""Unit and end-to-end tests for Forge v0.2.0 EGM integration."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from forge.config import load_config
from forge.egm import (
    discover_egm_plugin_dir,
    load_draft_template,
    load_reviewer_persona,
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


def _make_synthetic_egm_plugin(root: Path) -> Path:
    pdir = root / "egm-plugin"
    (pdir / "agents").mkdir(parents=True)
    (pdir / "skills" / "egm-draft" / "references").mkdir(parents=True)
    (pdir / "skills" / "egm-drift-report").mkdir(parents=True)
    (pdir / "resources" / "document_standards").mkdir(parents=True)

    (pdir / "skills" / "egm-draft" / "references" / "design_doc.md").write_text(
        "# Custom EGM Template\n\n## Overview\n## Detailed Implementation Plan\n",
        encoding="utf-8",
    )
    (pdir / "skills" / "egm-drift-report" / "SKILL.md").write_text(
        "---\nname: egm-drift-report\n---\n\nCustom drift instructions.\n",
        encoding="utf-8",
    )
    for agent in (
        "codebase_details",
        "implementation_readiness",
        "design_critic",
        "zoom_out",
        "comprehension",
        "structural",
        "style",
        "inventive_catalyst",
    ):
        (pdir / "agents" / f"{agent}.md").write_text(
            f"---\nname: egm-{agent}\n---\n\nCustom persona for {agent}.\n",
            encoding="utf-8",
        )
    for std in ("implementation-readiness-standard", "feature-spec-standard", "zoom-out-standard"):
        (pdir / "resources" / "document_standards" / f"{std}.md").write_text(
            f"# {std}\n\nCustom standard body.\n",
            encoding="utf-8",
        )
    return pdir


class TestEgmIntegration(unittest.TestCase):
    def test_plugin_discovery_and_loaders_with_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = _make_synthetic_egm_plugin(root)
            found = discover_egm_plugin_dir(str(pdir))
            self.assertEqual(found, pdir.resolve())

            tpl = load_draft_template(found)
            self.assertIn("Custom EGM Template", tpl)

            persona, std = load_reviewer_persona("egm-codebase-details", found)
            self.assertEqual(persona, "Custom persona for codebase_details.")
            self.assertNotIn("name: egm-codebase_details", persona)
            self.assertIn("implementation-readiness-standard", std)

            # Fallback when plugin_dir is None
            fb_tpl = load_draft_template(None)
            self.assertIn("Detailed Implementation Plan", fb_tpl)
            fb_persona, fb_std = load_reviewer_persona("design", None)
            self.assertIn("Design Critic Goldfish", fb_persona)
            self.assertTrue(fb_std)

    def test_lean_spec_full_and_drift_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            repo = root / "app"
            bare = root / "app.git"
            pdir = _make_synthetic_egm_plugin(root)
            events_log = root / "events.jsonl"
            plan_prompt_log = root / "plan_prompt.txt"
            gh_body_log = root / "gh_body.txt"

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
    print(json.dumps({"id": sys.argv[2], "title": "EGM feature", "body": "Add safe export."}))
""",
            )
            gh_bin = _write_exec(
                root / "fake_gh",
                f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
if args[:2] == ["pr", "list"]:
    print("[]")
elif args[:2] == ["pr", "create"]:
    bf = args[args.index("--body-file") + 1]
    Path({str(gh_body_log)!r}).write_text(Path(bf).read_text(encoding="utf-8"), encoding="utf-8")
    print("https://example.com/org/repo/pull/77")
elif args[:2] == ["pr", "view"]:
    print(json.dumps({{"number": 77, "url": "https://example.com/org/repo/pull/77"}}))
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                f"""
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
ev = Path({str(events_log)!r})
def rec(kind, name):
    with ev.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"kind": kind, "name": name}}) + "\\n")
def emit(text, cost=0.10):
    print(json.dumps({{"type": "result", "result": text, "total_cost_usd": cost, "num_turns": 1}}), flush=True)

if "planning a multi-PR implementation" in prompt:
    Path({str(plan_prompt_log)!r}).write_text(prompt, encoding="utf-8")
    rec("plan", "draft")
    plan = {{
        "ticket_id": "TICKET-200",
        "title": "EGM feature",
        "summary": "Initial draft.",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "Export API", "summary": "export", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["safe export"]}},
        ],
        "questions": ["Existing question?"],
        "design_markdown": "# EGM feature\\n\\n## Overview\\nInitial draft.",
    }}
    emit("```json\\n" + json.dumps(plan) + "\\n```")
elif "Forge headless Goldfish review" in prompt:
    tag = prompt.split("`", 2)[1]
    rec("review", tag)
    emit(f"**[Major]** {{tag}} found a gap in service.py")
elif "headless `egm-resolve`" in prompt:
    rec("resolve", "elephant")
    out = {{
        "ticket_id": "TICKET-200",
        "title": "EGM feature",
        "summary": "Resolved draft.",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "Export API (refined)", "summary": "export with limit", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["safe export", "handles empty"]}},
        ],
        "questions": ["Existing question?", "Should empty input return 200 or 204?"],
        "design_markdown": "# EGM feature\\n\\n## Overview\\nRefined design with limit.",
        "resolution_notes": [
            {{"reviewer": "codebase_details", "severity": "Major", "action": "PROPOSE_FIX", "summary": "Add empty handling", "rationale": "Matches service contract"}},
            {{"reviewer": "design_critic", "severity": "Major", "action": "ESCALATE", "summary": "Empty status code", "rationale": "Product choice"}},
            {{"reviewer": "implementation_readiness", "severity": "Nit", "action": "CONTEST", "summary": "Helper already exists", "rationale": "service.py:1"}},
        ],
    }}
    emit("```json\\n" + json.dumps(out) + "\\n```")
elif "Run an EGM drift check" in prompt:
    rec("drift", "pr-1")
    emit("- Missing retry limit mentioned in design doc.")
elif "implementing **pr-1**" in prompt:
    rec("implement", "pr-1")
    (Path.cwd() / "service.py").write_text("def run():\\n    return 1\\n", encoding="utf-8")
    emit("implemented")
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
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"
gh_bin = "{gh_bin}"

[tracker]
fetch_cmd = "{tracker_bin} view {{ticket_id}}"

[egm]
mode = "lean"
plugin_dir = "{pdir}"
drift_report = true

[repos.app]
path = "{repo}"
base_branch = "main"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)

            # 1. Lean mode: draft uses template -> 3 parallel Goldfish -> headless egm-resolve
            r_lean = eng.run_ticket("TICKET-200", dry_run=True)
            self.assertTrue(r_lean["ok"], r_lean)
            self.assertIn("Custom EGM Template", plan_prompt_log.read_text(encoding="utf-8"))
            self.assertEqual(r_lean["egm"]["reviewCount"], 3)
            self.assertEqual(r_lean["egm"]["fixesApplied"], 1)
            self.assertEqual(r_lean["egm"]["escalatedCount"], 1)
            self.assertEqual(r_lean["egm"]["contestedCount"], 1)
            self.assertIn("Should empty input return 200 or 204?", r_lean["questions"])

            rdir = store.run_dir("TICKET-200")
            self.assertTrue((rdir / "egm-review-summary.md").is_file())
            self.assertTrue((rdir / "egm-resolve.md").is_file())
            self.assertIn("Refined design with limit.", (rdir / "design.md").read_text(encoding="utf-8"))

            ev_lean = [json.loads(l) for l in events_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            rev_names = sorted(e["name"] for e in ev_lean if e["kind"] == "review")
            self.assertEqual(rev_names, ["codebase_details", "design_critic", "implementation_readiness"])

            # 2. Approve & execute PR with drift_report = true -> drift section in Draft PR body
            r_exec = eng.approve_ticket("TICKET-200", answers="204 on empty", skip_seal=True, no_reconcile=True)
            self.assertTrue(r_exec["ok"], r_exec)
            self.assertTrue((rdir / "pr-1" / "egm-drift.md").is_file())
            pr_body = gh_body_log.read_text(encoding="utf-8")
            self.assertIn("### Design Drift Check (EGM)", pr_body)
            self.assertIn("Missing retry limit mentioned in design doc.", pr_body)

            # 3. --spec handoff uses spec_reviewers (only 2 reviewers)
            events_log.write_text("", encoding="utf-8")
            spec_p = root / "design_draft.md"
            spec_p.write_text("# Pre-written Spec\n\n## Overview\nReady.\n", encoding="utf-8")
            r_spec = eng.run_ticket("TICKET-201", spec_file=spec_p, dry_run=True)
            self.assertTrue(r_spec["ok"])
            self.assertEqual(r_spec["egm"]["reviewCount"], 2)
            ev_spec = [json.loads(l) for l in events_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            spec_revs = sorted(e["name"] for e in ev_spec if e["kind"] == "review")
            self.assertEqual(spec_revs, ["codebase_details", "implementation_readiness"])

            # 4. --egm full runs all 5 stages (10 reviewer calls total)
            events_log.write_text("", encoding="utf-8")
            r_full = eng.run_ticket("TICKET-202", dry_run=True, egm_mode="full")
            self.assertTrue(r_full["ok"])
            self.assertEqual(r_full["egm"]["reviewCount"], 10)

            # 5. Post-reconcile scope expansion triggers reuse audit (codebase_details + zoom_out)
            events_log.write_text("", encoding="utf-8")
            claude_rec = _write_exec(
                root / "fake_claude_rec",
                f"""import json, sys
from pathlib import Path
prompt = sys.stdin.read()
ev_p = Path({str(events_log)!r})
def rec(kind, name):
    with ev_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"kind": kind, "name": name}}) + "\\n")
def emit(txt):
    print(json.dumps({{"type": "result", "num_turns": 1, "result": txt, "total_cost_usd": 0.03}}), flush=True)
if "reconciling an existing" in prompt:
    rec("reconcile", "reconcile")
    emit(json.dumps({{
        "ticket_id": "TICKET-203",
        "title": "Expanded",
        "summary": "2 PRs",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "API", "summary": "batch", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["returns matching ids"]}},
            {{"id": "pr-2", "repo": "app", "title": "UI", "summary": "tab", "depends_on": ["pr-1"], "scope_tag": "pr-2", "target_files": ["ui.py"], "acceptance_criteria": ["renders tab"]}},
        ],
        "questions": [],
        "design_markdown": "# Reconciled",
    }}))
elif "Mode: REVIEW" in prompt:
    for r in ("codebase_details", "zoom_out"):
        if f"`{{r}}`" in prompt:
            rec("review", r)
            break
    emit("[Major] Reuse existing chunk helper in providers/")
elif "egm-resolve" in prompt:
    rec("resolve", "resolve")
    emit(json.dumps({{
        "ticket_id": "TICKET-203",
        "title": "Expanded",
        "summary": "2 PRs reusing chunk helper",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "API", "summary": "reuse chunk helper", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["returns matching ids"]}},
            {{"id": "pr-2", "repo": "app", "title": "UI", "summary": "tab", "depends_on": ["pr-1"], "scope_tag": "pr-2", "target_files": ["ui.py"], "acceptance_criteria": ["renders tab"]}},
        ],
        "questions": [],
        "design_markdown": "# Reconciled with reuse",
        "resolution_notes": [{{"action": "PROPOSE_FIX", "summary": "Reuse shared chunk helper"}}],
    }}))
else:
    emit("OK")
""",
            )
            cfg.factory.claude_bin = str(claude_rec)
            from forge.planner import PlanPR as _PR, TicketPlan as _TP
            p_init = _TP(
                ticket_id="TICKET-203",
                title="Initial",
                summary="1 PR",
                prs=[_PR(id="pr-1", repo="app", title="API", target_files=["service.py"])],
            )
            store.upsert_run("TICKET-203", status="PAUSED_APPROVAL", plan_json=json.dumps(p_init.to_dict()))
            eng._save_plan("TICKET-203", p_init)
            r_rec = eng.approve_ticket("TICKET-203", answers="Add UI tab too", skip_seal=True)
            self.assertTrue(r_rec["ok"], r_rec)
            self.assertEqual(r_rec["status"], "PAUSED_APPROVAL")
            self.assertTrue(r_rec["scopeChanged"])
            ev_rec = [json.loads(l) for l in events_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            rec_revs = sorted(e["name"] for e in ev_rec if e["kind"] == "review")
            self.assertEqual(rec_revs, ["codebase_details", "zoom_out"])
            rdir_203 = store.run_dir("TICKET-203")
            self.assertTrue((rdir_203 / "egm-reconcile-review-summary.md").is_file())
            self.assertTrue((rdir_203 / "egm-reconcile-resolve.md").is_file())
            saved_203 = json.loads((rdir_203 / "plan.json").read_text(encoding="utf-8"))
            self.assertIn("reusing chunk helper", saved_203["summary"])


if __name__ == "__main__":
    unittest.main()
