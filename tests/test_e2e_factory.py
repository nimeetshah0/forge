"""End-to-end test for Forge v0.1.0: 1-ticket -> parallel + stacked multi-PR with real Verigate."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from forge.config import load_config
from forge.engine import ForgeEngine
from forge.store import ForgeStore


_SCRATCH_VERIGATE = Path("/Users/nshah/.gemini/antigravity/scratch/verigate/bin/verigate")
VERIGATE_BIN = (
    _SCRATCH_VERIGATE
    if _SCRATCH_VERIGATE.is_file()
    else Path.home() / ".gemini" / "config" / "plugins" / "verigate" / "bin" / "verigate"
)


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


class TestE2EFactory(unittest.TestCase):
    def test_full_multi_repo_stacked_repair_sync_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            be_repo = root / "backend"
            fe_repo = root / "frontend"
            be_bare = root / "backend.git"
            fe_bare = root / "frontend.git"
            tracker_log = root / "tracker_log.jsonl"
            gh_db = root / "gh_prs.json"
            teardown_log = root / "teardown.log"
            autofix_log = root / "autofix.log"

            # Init bare remotes & repos
            for repo, bare, files in (
                (be_repo, be_bare, {"src/__init__.py": "", "src/quota.py": "def limit():\n    return 0\n"}),
                (fe_repo, fe_bare, {"src/banner.js": "export function banner() { return 'none'; }\n"}),
            ):
                _git(root, "init", "--bare", str(bare))
                repo.mkdir(parents=True)
                _git(repo, "init", "-b", "main")
                _git(repo, "config", "user.email", "test@example.com")
                _git(repo, "config", "user.name", "Forge Test")
                for rel, txt in files.items():
                    fp = repo / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(txt, encoding="utf-8")
                _git(repo, "add", ".")
                _git(repo, "commit", "-m", "initial")
                _git(repo, "remote", "add", "origin", str(bare))
                _git(repo, "push", "-u", "origin", "main")
                _git(bare, "symbolic-ref", "HEAD", "refs/heads/main")

            # Fake internal ticketing CLI
            tracker_bin = _write_exec(
                root / "tracker_cli",
                f"""
import json, sys
from pathlib import Path
log = Path({str(tracker_log)!r})
cmd = sys.argv[1]
if cmd == "view":
    print(json.dumps({{"id": sys.argv[2], "title": "Add export quotas", "body": "Support quotas across backend and frontend."}}))
elif cmd == "comment":
    tid = sys.argv[2]
    body = Path(sys.argv[4]).read_text(encoding="utf-8")
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"cmd": "comment", "ticket": tid, "body": body}}) + "\\n")
elif cmd == "status":
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"cmd": "status", "ticket": sys.argv[2], "status": sys.argv[3]}}) + "\\n")
""",
            )

            # Fake gh CLI persisting PRs in gh_prs.json (with flock for parallel PRs)
            gh_bin = _write_exec(
                root / "gh_cli",
                f"""
import fcntl, json, sys
from pathlib import Path
db = Path({str(gh_db)!r})
lock_p = Path({str(root / 'gh_prs.lock')!r})
with lock_p.open("a+") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    prs = json.loads(db.read_text()) if db.exists() else []
    args = sys.argv[1:]
    if args[:2] == ["pr", "list"]:
        head = args[args.index("--head") + 1]
        hits = [p for p in prs if p["head"] == head]
        print(json.dumps(hits))
    elif args[:2] == ["pr", "create"]:
        num = len(prs) + 101
        base = args[args.index("--base") + 1]
        head = args[args.index("--head") + 1]
        title = args[args.index("--title") + 1]
        body = Path(args[args.index("--body-file") + 1]).read_text(encoding="utf-8")
        url = f"https://example.test/pr/{{num}}"
        prs.append({{"number": num, "url": url, "state": "OPEN", "baseRefName": base, "head": head, "title": title, "body": body}})
        db.write_text(json.dumps(prs, indent=2))
        print(url)
    elif args[:2] == ["pr", "view"]:
        target = args[2]
        hit = next((p for p in prs if str(p["number"]) == target or p["head"] == target), {{}})
        print(json.dumps(hit))
    elif args[:2] == ["pr", "edit"]:
        target = args[2]
        hit = next((p for p in prs if str(p["number"]) == target), None)
        if hit:
            if "--base" in args:
                hit["baseRefName"] = args[args.index("--base") + 1]
            if "--body-file" in args:
                hit["body"] = Path(args[args.index("--body-file") + 1]).read_text(encoding="utf-8")
            db.write_text(json.dumps(prs, indent=2))
""",
            )

            # Fake claude CLI handling plan, implement, repair, skeptic (with 1 MAJOR), and catch
            claude_bin = _write_exec(
                root / "claude_cli",
                """
import json, os, sys
from pathlib import Path

prompt = sys.stdin.read()
cwd = Path.cwd()

def emit(text, cost=0.25):
    print(json.dumps({"type": "result", "result": text, "total_cost_usd": cost, "num_turns": 1}), flush=True)

if "planning a multi-PR implementation" in prompt:
    plan = {
        "ticket_id": "TICKET-420",
        "title": "Add export quotas",
        "summary": "Backend schema + enforcement (stacked) and frontend banner (parallel).",
        "prs": [
            {"id": "pr-1", "repo": "backend", "title": "Quota limit helper", "summary": "Add limit=10", "depends_on": [], "scope_tag": "pr-1", "target_files": ["src/quota.py"], "acceptance_criteria": ["limit() returns 10"]},
            {"id": "pr-2", "repo": "backend", "title": "Enforce quota check", "summary": "Add allowed(n)", "depends_on": ["pr-1"], "scope_tag": "pr-2", "target_files": ["src/quota.py"], "acceptance_criteria": ["allowed(n) checks n <= limit()"]},
            {"id": "pr-3", "repo": "frontend", "title": "Quota banner", "summary": "Return quota message", "depends_on": [], "scope_tag": "pr-3", "target_files": ["src/banner.js"], "acceptance_criteria": ["banner() returns quota text"]},
        ],
        "questions": ["Which status enum values (active, paused, closed, archived) count toward quota?"],
        "design_markdown": "# Export Quotas Design",
    }
    emit("```json\\n" + json.dumps(plan) + "\\n```", cost=0.10)
elif "implementing **pr-1**" in prompt:
    (cwd / "src" / "quota.py").write_text("def limit():\\n    return 10\\n", encoding="utf-8")
    emit("Implemented pr-1", cost=0.30)
elif "implementing **pr-2**" in prompt:
    # Deliberately introduce a bug on first pass (swallowed error!) so anti-cheat blocks -> repair pass fixes it!
    (cwd / "src" / "quota.py").write_text(
        "def limit():\\n    return 10\\n\\ndef allowed(n):\\n    try:\\n        return n <= limit()\\n    except Exception:\\n        pass\\n",
        encoding="utf-8",
    )
    emit("Implemented pr-2 (with bug)", cost=0.30)
elif "Repair Pass 1" in prompt and "pr-2" in prompt:
    (cwd / "src" / "quota.py").write_text(
        "def limit():\\n    return 10\\n\\ndef allowed(n):\\n    return n <= limit()\\n",
        encoding="utf-8",
    )
    emit("Fixed pr-2 root cause", cost=0.20)
elif "implementing **pr-3**" in prompt:
    (cwd / "src" / "banner.js").write_text("export function banner() { return 'quota: 10'; }\\n", encoding="utf-8")
    emit("Implemented pr-3", cost=0.25)
elif "verigate-skeptic" in prompt:
    if (cwd / "src" / "quota.py").exists() and "def allowed" in (cwd / "src" / "quota.py").read_text():
        # Emit a real verified MAJOR anchored to src/quota.py line 4
        emit(json.dumps({
            "path": "src/quota.py",
            "line": 4,
            "severity": "MAJOR",
            "summary": "Document negative input behavior for allowed(n)",
            "quote": "def allowed(n):",
            "executionTrace": "allowed(-1) returns True without explicit guard",
            "caller_guard_checked": True,
        }), cost=0.05)
    else:
        emit("NO FINDINGS", cost=0.05)
elif "catching JiTTests" in prompt:
    emit(json.dumps({"candidates": []}), cost=0.05)
else:
    emit("OK", cost=0.05)
""",
            )

            cfg_path = root / "forge.toml"
            cfg_path.write_text(
                f"""
[factory]
max_parallel_slots = 2
max_cost_per_pr_usd = 5.0
max_repair_passes = 2
stacked_mode = "stack"
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"
gh_bin = "{gh_bin}"
verigate_bin = "{VERIGATE_BIN if VERIGATE_BIN.is_file() else ''}"

[tracker]
fetch_cmd = "{tracker_bin} view {{ticket_id}}"
comment_cmd = "{tracker_bin} comment {{ticket_id}} --file {{body_file}}"
status_cmd = "{tracker_bin} status {{ticket_id}} {{status}}"

[repos.backend]
path = "{be_repo}"
base_branch = "main"
autofix_cmd = "echo backend-slot-{{slot}} >> {autofix_log}"
test_cmd = "python3 -c 'import sys; sys.path.insert(0, \"src\"); import quota; assert quota.limit() == 10'"
teardown_cmd = "echo backend-slot-{{slot}} >> {teardown_log}"

[repos.frontend]
path = "{fe_repo}"
base_branch = "main"
autofix_cmd = "echo frontend-slot-{{slot}} >> {autofix_log}"
test_cmd = "node -e 'import(\"./src/banner.js\").then(m => {{ if (!m.banner().includes(\"10\")) process.exit(1); }})'"
teardown_cmd = "echo frontend-slot-{{slot}} >> {teardown_log}"
""",
                encoding="utf-8",
            )

            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            progress_lines: list = []
            eng = ForgeEngine(cfg, store, progress_fn=progress_lines.append)

            # 1. Run -> pauses at PAUSED_APPROVAL
            r_plan = eng.run_ticket("TICKET-420")
            self.assertTrue(r_plan["ok"], r_plan)
            self.assertEqual(r_plan["status"], "PAUSED_APPROVAL")
            self.assertEqual(r_plan["prCount"], 3)
            self.assertTrue(tracker_log.is_file())

            # 2. Approve -> runs pr-1 & pr-3 in parallel, then stacks pr-2 onto pr-1 (with repair pass!)
            r_exec = eng.approve_ticket(
                "TICKET-420",
                answers="1. Only active+paused count.",
                skip_seal=True,
                no_reconcile=True,
            )
            self.assertTrue(r_exec["ok"], r_exec)
            self.assertEqual(r_exec["status"], "COMPLETED")
            self.assertEqual(store.list_slots(), [])  # zero leaked slots!
            joined_progress = "\n".join(progress_lines)
            self.assertIn("plan.jsonl", joined_progress)
            self.assertIn("implement.jsonl", joined_progress)
            self.assertIn("repair-1.jsonl", joined_progress)
            if VERIGATE_BIN.is_file():
                self.assertIn("verigate-pass-1.md", joined_progress)
            self.assertTrue(teardown_log.is_file())
            self.assertEqual(len(teardown_log.read_text().splitlines()), 3)
            # 1 autofix each for pr-1 & pr-3, plus 2 for pr-2 (initial pass + post-repair pass)
            self.assertEqual(len(autofix_log.read_text().splitlines()), 4)

            prs_by_id = {r["pr_id"]: r for r in store.list_prs("TICKET-420")}
            self.assertEqual(prs_by_id["pr-1"]["base_branch"], "main")
            self.assertEqual(prs_by_id["pr-2"]["base_branch"], prs_by_id["pr-1"]["branch_name"])
            self.assertEqual(prs_by_id["pr-3"]["base_branch"], "main")
            self.assertEqual(prs_by_id["pr-2"]["repair_pass"], 1)  # caught swallowed error & repaired!

            # Verify Draft PRs & surfaced Major in pr-2 body
            gh_prs = {p["head"]: p for p in json.loads(gh_db.read_text())}
            self.assertEqual(len(gh_prs), 3)
            pr2_gh = gh_prs[prs_by_id["pr-2"]["branch_name"]]
            self.assertEqual(pr2_gh["baseRefName"], prs_by_id["pr-1"]["branch_name"])
            if VERIGATE_BIN.is_file():
                self.assertIn("Verified Majors", pr2_gh["body"])
                self.assertIn("Document negative input behavior", pr2_gh["body"])

            # 3. Simulate squash-merge of pr-1 onto main -> forge sync rebases & re-targets pr-2
            _git(be_repo, "checkout", "main")
            _git(be_repo, "merge", "--squash", prs_by_id["pr-1"]["branch_name"])
            _git(be_repo, "commit", "-m", "squash: pr-1")
            _git(be_repo, "push", "origin", "main")

            all_gh = json.loads(gh_db.read_text())
            for p in all_gh:
                if p["head"] == prs_by_id["pr-1"]["branch_name"]:
                    p["state"] = "MERGED"
            gh_db.write_text(json.dumps(all_gh, indent=2))

            sync_res = eng.sync_ticket("TICKET-420")
            self.assertTrue(sync_res["ok"], sync_res)
            acts = {a["pr_id"]: a["action"] for a in sync_res["actions"]}
            self.assertEqual(acts["pr-1"], "MARKED_MERGED")
            self.assertEqual(acts["pr-2"], "REBASED")
            self.assertEqual(store.get_pr("TICKET-420", "pr-2")["base_branch"], "main")

            # Verify gh baseRefName updated to main
            updated_gh = {p["head"]: p for p in json.loads(gh_db.read_text())}
            self.assertEqual(updated_gh[prs_by_id["pr-2"]["branch_name"]]["baseRefName"], "main")

    def test_orphan_clean_sweeps_dead_pid_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            cfg_path = root / "forge.toml"
            repo_dir = root / "repo"
            repo_dir.mkdir()
            _git(repo_dir, "init", "-b", "main")
            cfg_path.write_text(
                f'[factory]\nstate_dir = "{state_dir}"\n[repos.app]\npath = "{repo_dir}"\n',
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)

            fake_wt = state_dir / "worktrees" / "dead-slot"
            fake_wt.mkdir(parents=True)
            sid = store.claim_slot(2, "T-OLD", "pr-1", "app", str(fake_wt))
            self.assertEqual(sid, 1)
            # Mark PID as non-existent
            conn = store._connect()
            conn.execute("UPDATE slots SET pid = 999999 WHERE slot_id = 1")
            conn.commit()
            conn.close()

            res = eng.sandboxes.clean_orphans(force=False)
            self.assertEqual(len(res["cleaned"]), 1)
            self.assertEqual(store.list_slots(), [])
            self.assertFalse(fake_wt.exists())

    def test_reconcile_plan_and_fail_fast_redacted_holdout_repair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            repo = root / "app"
            bare = root / "app.git"
            events_log = root / "events.jsonl"
            repair_prompt_log = root / "repair_prompt.txt"
            _git(root, "init", "--bare", str(bare))
            repo.mkdir(parents=True)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Forge Test")
            (repo / "service.py").write_text("def fetch():\n    return None\n", encoding="utf-8")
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
    print(json.dumps({"id": sys.argv[2], "title": "Latest note", "body": "Return latest note."}))
""",
            )
            gh_bin = _write_exec(
                root / "gh_cli",
                """
import json, sys
args = sys.argv[1:]
if args[:2] == ["pr", "list"]:
    print("[]")
elif args[:2] == ["pr", "create"]:
    print("https://example.test/pr/201")
""",
            )
            # Fake verigate: pass 1 fails holdouts (triggers fail-fast!), pass 2 passes holdouts
            verigate_bin = _write_exec(
                root / "fake_verigate",
                f"""
import json, sys
from pathlib import Path

args = sys.argv[1:]
ev = Path({str(events_log)!r})
def rec(name):
    with ev.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"tool": "verigate", "name": name}}) + "\\n")

state_file = Path({str(root / 'v_pass.txt')!r})
if args[:2] == ["acceptance", "audit-diff"]:
    print(json.dumps({{"ok": True, "violations": []}}))
elif args[:2] == ["acceptance", "run"]:
    rec("acceptance_run")
    n = int(state_file.read_text()) + 1 if state_file.exists() else 1
    state_file.write_text(str(n))
    if n == 1:
        print(json.dumps({{
            "ok": False,
            "status": "HOLDOUT_FAILED",
            "reason": "Holdout suite failed all 3 trial(s).",
            "trialsPassed": 0,
            "trialsTotal": 3,
            "trials": [{{"trial": 1, "ok": False, "output": "FAIL org-latest-note-model > returns camelCase DTO"}}],
        }}))
        sys.exit(1)
    else:
        print(json.dumps({{"ok": True, "status": "PASS", "trialsPassed": 3, "trialsTotal": 3, "trials": []}}))
elif args[:2] == ["skeptic", "brief"]:
    rec("skeptic_brief")
    brief = Path({str(root / 'skeptic_brief.md')!r})
    brief.write_text("# brief\\n", encoding="utf-8")
    print(json.dumps({{"path": str(brief)}}))
elif args[:2] == ["skeptic", "verify"]:
    rec("skeptic_verify")
    print(json.dumps({{"accepted": []}}))
elif args[:1] == ["catch"]:
    rec("catch")
    print(json.dumps({{"confirmedBugs": [], "droppedCandidates": [{{"id": "C1", "targetFile": "service.py", "summary": "handles blank value", "failedOnPr": True}}]}}))
elif args[:1] == ["report"]:
    n = int(state_file.read_text()) if state_file.exists() else 1
    if "--markdown" in args:
        print("Verigate report markdown")
    elif n == 1:
        print(json.dumps({{
            "ok": False,
            "verdict": "VERIGATE BLOCKED",
            "codeBlockers": ["Holdout suite failed all 3 trial(s)."],
            "vrrStop": {{"decision": "CONTINUE_REPAIR"}},
        }}))
        sys.exit(1)
    else:
        print(json.dumps({{
            "ok": True,
            "verdict": "VERIGATE PASS",
            "codeBlockers": [],
            "vrrStop": {{"decision": "STOP_PASS"}},
        }}))
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                f"""
import json, sys
from pathlib import Path

prompt = sys.stdin.read()
ev = Path({str(events_log)!r})
def rec(name):
    with ev.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"tool": "claude", "name": name}}) + "\\n")

def emit(text, cost=0.10):
    print(json.dumps({{"type": "result", "result": text, "total_cost_usd": cost, "num_turns": 1}}), flush=True)

if "planning a multi-PR implementation" in prompt:
    plan = {{
        "ticket_id": "TICKET-900",
        "title": "Latest note",
        "summary": "Initial 1-PR draft.",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "Draft API", "summary": "raw fetch", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["fetch works"]}},
        ],
        "questions": ["Batch endpoint?"],
        "design_markdown": "# Draft",
    }}
    emit("```json\\n" + json.dumps(plan) + "\\n```")
elif "reconciling an existing" in prompt:
    rec("reconcile")
    plan = {{
        "ticket_id": "TICKET-900",
        "title": "Latest note",
        "summary": "Reconciled 2-PR plan.",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "DTO + batch API", "summary": "camelCase DTO + batch presence", "depends_on": [], "scope_tag": "pr-1", "target_files": ["service.py"], "acceptance_criteria": ["returns camelCase DTO"]}},
            {{"id": "pr-2", "repo": "app", "title": "UI tab", "summary": "New tab", "depends_on": ["pr-1"], "scope_tag": "pr-2", "target_files": ["ui.py"], "acceptance_criteria": ["shows icon only when present"]}},
        ],
        "questions": [],
        "design_markdown": "# Reconciled",
    }}
    emit("```json\\n" + json.dumps(plan) + "\\n```")
elif "verigate-eval-author" in prompt:
    rec("seal")
    emit("SEALED")
elif "implementing **pr-1**" in prompt:
    (Path.cwd() / "service.py").write_text("def fetch():\\n    return {{'Id': '1'}}\\n", encoding="utf-8")
    emit("impl pr-1")
elif "implementing **pr-2**" in prompt:
    (Path.cwd() / "ui.py").write_text("def render():\\n    return 'tab'\\n", encoding="utf-8")
    emit("impl pr-2")
elif "Repair Pass 1" in prompt:
    rec("repair-1")
    Path({str(repair_prompt_log)!r}).write_text(prompt, encoding="utf-8")
    (Path.cwd() / "service.py").write_text("def fetch():\\n    return {{'id': '1'}}\\n", encoding="utf-8")
    emit("fixed DTO")
elif "verigate-skeptic" in prompt:
    rec("skeptic")
    emit("NO FINDINGS")
elif "catching JiTTests" in prompt:
    rec("catch_writer")
    emit(json.dumps({{"candidates": [{{"id": "C1", "target_file": "service.py", "is_new_code": True, "summary": "blank", "code": "assert True"}}]}}))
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
max_repair_passes = 2
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"
gh_bin = "{gh_bin}"
verigate_bin = "{verigate_bin}"

[tracker]
fetch_cmd = "{tracker_bin} view {{ticket_id}}"

[repos.app]
path = "{repo}"
base_branch = "main"
branch_prefix = "dev"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            progress: list = []
            eng = ForgeEngine(cfg, store, progress_fn=progress.append)

            r_plan = eng.run_ticket("TICKET-900")
            self.assertTrue(r_plan["ok"])
            self.assertEqual(r_plan["prCount"], 1)

            # Seed fake seal status file so approve_ticket sees has_seal=True for pr-1
            rdir = store.run_dir("TICKET-900")
            r_exec = eng.approve_ticket("TICKET-900", answers="Add batch endpoint and split into 2 PRs", skip_seal=True)
            # Scope expanded 1 -> 2 PRs, so approve pauses once for confirmation before sealing
            self.assertTrue(r_exec["ok"], r_exec)
            self.assertEqual(r_exec["status"], "PAUSED_APPROVAL")
            self.assertTrue(r_exec["scopeChanged"])
            # Re-verify reconciled plan.json and SQLite rows
            saved_plan = json.loads((rdir / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved_plan["prs"]), 2)
            self.assertEqual([r["pr_id"] for r in store.list_prs("TICKET-900")], ["pr-1", "pr-2"])
            self.assertEqual(store.get_pr("TICKET-900", "pr-1")["title"], "DTO + batch API")

            # Now test fail-fast + redacted holdout output directly with has_seal=True
            events_log.write_text("", encoding="utf-8")
            (root / "v_pass.txt").unlink(missing_ok=True)
            store.upsert_pr("TICKET-900", "pr-1", status="PENDING", stage="planned", repair_pass=0)
            store.upsert_pr("TICKET-900", "pr-2", status="PENDING", stage="planned", repair_pass=0)
            from forge.planner import TicketPlan as _TP
            rec_plan = _TP.from_dict(saved_plan)
            res = eng._execute_dag("TICKET-900", rec_plan, "Add batch endpoint", {"app": True})
            self.assertTrue(res["ok"], res)

            ev_names = [json.loads(line)["name"] for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            # Order check: first acceptance_run -> repair-1 (NO skeptic/catch_writer before repair-1!) -> second acceptance_run -> skeptic -> catch_writer
            first_repair_idx = ev_names.index("repair-1")
            self.assertNotIn("skeptic", ev_names[:first_repair_idx])
            self.assertNotIn("catch_writer", ev_names[:first_repair_idx])
            self.assertIn("skeptic", ev_names[first_repair_idx:])
            self.assertIn("catch_writer", ev_names[first_repair_idx:])

            # Redacted holdout failure title reached repair-1 prompt
            rep_txt = repair_prompt_log.read_text(encoding="utf-8")
            self.assertIn("FAIL org-latest-note-model > returns camelCase DTO", rep_txt)

            # Pass report markdown files persisted on disk
            self.assertTrue((rdir / "pr-1" / "verigate-pass-1.md").is_file())
            self.assertTrue((rdir / "pr-1" / "verigate-pass-2.md").is_file())
            self.assertIn("skipping skeptic/catch until holdouts pass", "\n".join(progress))

    def test_gh_auth_switch_and_delivery_only_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            repo = root / "app"
            bare = root / "app.git"
            events_log = root / "events.jsonl"
            gh_log = root / "gh_calls.jsonl"
            fail_auth_flag = root / "fail_auth.flag"
            fail_auth_flag.write_text("1", encoding="utf-8")

            _git(root, "init", "--bare", str(bare))
            repo.mkdir(parents=True)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Forge Test")
            (repo / "app.py").write_text("def ok():\n    return 0\n", encoding="utf-8")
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
    print(json.dumps({"id": sys.argv[2], "title": "Auth retry", "body": "Two stacked PRs."}))
""",
            )
            gh_bin = _write_exec(
                root / "fake_gh",
                f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
gh_log = Path({str(gh_log)!r})
with gh_log.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if args[:2] == ["auth", "switch"]:
    if Path({str(fail_auth_flag)!r}).exists():
        print("token expired", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)
if args[:2] == ["pr", "list"]:
    print("[]")
elif args[:2] == ["pr", "create"]:
    head = args[args.index("--head") + 1]
    print("https://example.com/org/repo/pull/" + ("101" if "pr-1" in head else "102"))
elif args[:2] == ["pr", "view"]:
    head = args[2]
    num = 101 if "pr-1" in head else 102
    print(json.dumps({{"number": num, "url": f"https://example.com/org/repo/pull/{{num}}"}}))
""",
            )
            verigate_bin = _write_exec(
                root / "fake_verigate",
                f"""
import json, sys
from pathlib import Path
ev = Path({str(events_log)!r})
with ev.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "verigate", "args": sys.argv[1:3]}}) + "\\n")
args = sys.argv[1:]
if args[:1] == ["triage"]:
    print(json.dumps({{"goldfishRoster": []}}))
elif args[:2] == ["acceptance", "audit-diff"]:
    print(json.dumps({{"ok": True, "findings": []}}))
elif args[:1] == ["report"]:
    print(json.dumps({{"ok": True, "verdict": "VERIGATE PASS", "findings": [], "markdown": "# Report OK"}}))
else:
    print(json.dumps({{"ok": True}}))
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                f"""
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
ev = Path({str(events_log)!r})
def rec(name):
    with ev.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"tool": "claude", "name": name}}) + "\\n")
def emit(text, cost=0.10):
    print(json.dumps({{"type": "result", "result": text, "total_cost_usd": cost, "num_turns": 1}}), flush=True)
if "planning a multi-PR implementation" in prompt:
    rec("plan")
    plan = {{
        "ticket_id": "TICKET-950",
        "title": "Auth retry",
        "summary": "Two stacked PRs.",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "First", "summary": "first", "depends_on": [], "scope_tag": "pr-1", "target_files": ["app.py"], "acceptance_criteria": ["ok"]}},
            {{"id": "pr-2", "repo": "app", "title": "Second", "summary": "second", "depends_on": ["pr-1"], "scope_tag": "pr-2", "target_files": ["app.py"], "acceptance_criteria": ["ok2"]}},
        ],
        "questions": [],
        "design_markdown": "# Design",
    }}
    emit("```json\\n" + json.dumps(plan) + "\\n```")
elif "reconciling an existing" in prompt:
    rec("reconcile")
    plan = {{
        "ticket_id": "TICKET-950",
        "title": "Auth retry",
        "summary": "Reconciled.",
        "prs": [
            {{"id": "pr-1", "repo": "app", "title": "First updated", "summary": "first", "depends_on": [], "scope_tag": "pr-1", "target_files": ["app.py"], "acceptance_criteria": ["ok"]}},
            {{"id": "pr-2", "repo": "app", "title": "Second", "summary": "second", "depends_on": ["pr-1"], "scope_tag": "pr-2", "target_files": ["app.py"], "acceptance_criteria": ["ok2"]}},
        ],
        "questions": [],
        "design_markdown": "# Reconciled",
    }}
    emit("```json\\n" + json.dumps(plan) + "\\n```")
elif "implementing **pr-1**" in prompt:
    rec("impl-pr-1")
    (Path.cwd() / "app.py").write_text("def ok():\\n    return 1\\n", encoding="utf-8")
    emit("impl pr-1")
elif "implementing **pr-2**" in prompt:
    rec("impl-pr-2")
    (Path.cwd() / "app.py").write_text("def ok():\\n    return 2\\n", encoding="utf-8")
    emit("impl pr-2")
elif "verigate-skeptic" in prompt:
    rec("skeptic-pr")
    emit("NO FINDINGS")
elif "catching JiTTests" in prompt:
    rec("catch-pr")
    emit(json.dumps({{"candidates": []}}))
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
max_repair_passes = 1
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"
gh_bin = "{gh_bin}"
verigate_bin = "{verigate_bin}"

[tracker]
fetch_cmd = "{tracker_bin} view {{ticket_id}}"

[repos.app]
path = "{repo}"
base_branch = "main"
gh_user = "work-user"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)

            r_plan = eng.run_ticket("TICKET-950")
            self.assertTrue(r_plan["ok"])

            # Attempt 1: pr-1 passes verification but fails gh auth switch -> BLOCKED, pr-2 stays PENDING
            r1 = eng.approve_ticket("TICKET-950", skip_seal=True, no_reconcile=True)
            self.assertFalse(r1["ok"])
            pr1_row = store.get_pr("TICKET-950", "pr-1")
            pr2_row = store.get_pr("TICKET-950", "pr-2")
            self.assertEqual(pr1_row["status"], "BLOCKED")
            self.assertEqual(pr1_row["last_verdict"], "VERIGATE PASS")
            self.assertIn("gh auth switch", pr1_row["error"])
            self.assertEqual(pr2_row["status"], "PENDING")

            # Attempt 2: fix gh auth and resume -> pr-1 skips implement/verigate, pushes, opens PR, then pr-2 runs
            fail_auth_flag.unlink()
            events_log.write_text("", encoding="utf-8")
            gh_log.write_text("", encoding="utf-8")

            r2 = eng.resume_ticket("TICKET-950")
            self.assertTrue(r2["ok"], r2)
            self.assertEqual(store.get_pr("TICKET-950", "pr-1")["status"], "DRAFT_OPEN")
            self.assertEqual(store.get_pr("TICKET-950", "pr-2")["status"], "DRAFT_OPEN")
            self.assertEqual(store.get_pr("TICKET-950", "pr-2")["base_branch"], "forge/ticket-950-pr-1")

            ev_after = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            claude_names = [e["name"] for e in ev_after if e["tool"] == "claude"]
            self.assertNotIn("impl-pr-1", claude_names)
            self.assertIn("impl-pr-2", claude_names)

            gh_calls = [json.loads(line) for line in gh_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(gh_calls[0][:4], ["auth", "switch", "--user", "work-user"])
            pr_create_idx = next(i for i, c in enumerate(gh_calls) if c[:2] == ["pr", "create"])
            self.assertLess(0, pr_create_idx)

            # Verify bare origin actually received both pushed branches
            remote_heads = _git(bare, "branch", "--list")
            self.assertIn("forge/ticket-950-pr-1", remote_heads)
            self.assertIn("forge/ticket-950-pr-2", remote_heads)

            # Also confirm approve_ticket reconciliation resets a previously BLOCKED PR back to PENDING
            store.upsert_pr("TICKET-950", "pr-1", status="BLOCKED", stage="blocked", last_verdict="VERIGATE BLOCKED", error="old")
            store.upsert_pr("TICKET-950", "pr-2", status="PENDING", stage="planned", error="")
            fail_auth_flag.write_text("1", encoding="utf-8")
            eng.approve_ticket("TICKET-950", answers="Update pr-1 title", skip_seal=True)
            reconciled_pr1 = store.get_pr("TICKET-950", "pr-1")
            self.assertEqual(reconciled_pr1["title"], "First updated")
            self.assertEqual(reconciled_pr1["last_verdict"], "VERIGATE PASS")

    def test_fetches_origin_base_and_clears_stale_branch_on_reconcile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            repo = root / "app"
            bare = root / "app.git"
            other = root / "other"
            gh_log = root / "gh_calls.jsonl"

            _git(root, "init", "--bare", str(bare))
            repo.mkdir(parents=True)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Forge Test")
            (repo / "shared.py").write_text("VERSION = 1\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "commit A")
            _git(repo, "remote", "add", "origin", str(bare))
            _git(repo, "push", "-u", "origin", "main")
            _git(bare, "symbolic-ref", "HEAD", "refs/heads/main")

            # Advance origin/main to commit B from a second clone, leaving local repo on stale commit A
            _git(root, "clone", str(bare), str(other))
            _git(other, "config", "user.email", "other@example.com")
            _git(other, "config", "user.name", "Other Dev")
            (other / "shared.py").write_text("VERSION = 2\n", encoding="utf-8")
            _git(other, "add", ".")
            _git(other, "commit", "-m", "commit B upstream")
            _git(other, "push", "origin", "main")
            upstream_sha = _git(other, "rev-parse", "HEAD")

            # Create a stale local branch for pr-1 off old commit A
            _git(repo, "branch", "dev/ticket-960-pr-1", "main")
            stale_sha = _git(repo, "rev-parse", "main")
            self.assertNotEqual(stale_sha, upstream_sha)

            tracker_bin = _write_exec(
                root / "tracker_cli",
                """
import json, sys
if sys.argv[1] == "view":
    print(json.dumps({"id": sys.argv[2], "title": "Fresh base test", "body": "Avoid merge conflicts."}))
""",
            )
            gh_bin = _write_exec(
                root / "fake_gh",
                f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
with Path({str(gh_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if args[:2] == ["pr", "list"]:
    print("[]")
elif args[:2] == ["pr", "create"]:
    print("https://example.com/org/repo/pull/201")
elif args[:2] == ["pr", "view"]:
    print(json.dumps({{"number": 201, "url": "https://example.com/org/repo/pull/201"}}))
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                """
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
def emit(text, cost=0.10):
    print(json.dumps({"type": "result", "result": text, "total_cost_usd": cost, "num_turns": 1}), flush=True)
if "planning a multi-PR implementation" in prompt or "reconciling an existing" in prompt:
    plan = {
        "ticket_id": "TICKET-960",
        "title": "Fresh base test",
        "summary": "Add feature.py",
        "prs": [
            {"id": "pr-1", "repo": "app", "title": "Add feature", "summary": "add feature", "depends_on": [], "scope_tag": "pr-1", "target_files": ["feature.py"], "acceptance_criteria": ["works"]},
        ],
        "questions": [],
        "design_markdown": "# Fresh base",
    }
    emit("```json\\n" + json.dumps(plan) + "\\n```")
elif "implementing **pr-1**" in prompt:
    (Path.cwd() / "feature.py").write_text("VALUE = 42\\n", encoding="utf-8")
    emit("impl done")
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

[repos.app]
path = "{repo}"
base_branch = "main"
branch_prefix = "dev"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)

            r_plan = eng.run_ticket("TICKET-960", dry_run=True)
            self.assertTrue(r_plan["ok"])
            # Simulate previous BLOCKED run with stale branch
            store.upsert_pr("TICKET-960", "pr-1", status="BLOCKED", stage="blocked", error="old")

            r_exec = eng.approve_ticket("TICKET-960", answers="Proceed fresh", skip_seal=True)
            self.assertTrue(r_exec["ok"], r_exec)

            # 1. Local main working tree was NOT mutated (still at commit A)
            self.assertEqual((repo / "shared.py").read_text(encoding="utf-8"), "VERSION = 1\n")
            # 2. Reconcile deleted the stale branch and re-cut dev/ticket-960-pr-1 off origin/main (commit B)
            self.assertIn("VERSION = 2", _git(repo, "show", "dev/ticket-960-pr-1:shared.py"))
            self.assertEqual(_git(repo, "merge-base", upstream_sha, "dev/ticket-960-pr-1"), upstream_sha)
            # 3. GitHub PR was created with --base main (NOT origin/main) and configured branch prefix
            gh_calls = [json.loads(line) for line in gh_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            create_call = next(c for c in gh_calls if c[:2] == ["pr", "create"])
            self.assertEqual(create_call[create_call.index("--base") + 1], "main")
            self.assertEqual(create_call[create_call.index("--head") + 1], "dev/ticket-960-pr-1")
            self.assertNotIn("--label", create_call)

    def test_seal_scope_validation_auto_reseal_and_scope_not_found_halt(self) -> None:
        from forge.config import FactorySettings, ForgeConfig, RepoConfig, TrackerConfig
        from forge.planner import PlanPR
        from forge.verifier import find_missing_sealed_scopes, run_verigate_pass, seal_repo_holdouts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "app"
            repo.mkdir()
            state_dir = root / "state"
            sealed_dir = state_dir / "eval" / "sealed"
            sealed_dir.mkdir(parents=True)
            seal_file = state_dir / "eval_seal.json"
            reseal_log = root / "reseal_calls.jsonl"
            run_dir = root / "run"
            run_dir.mkdir()
            spec_file = root / "spec.md"
            spec_file.write_text("# Spec\n", encoding="utf-8")

            # 1. find_missing_sealed_scopes catches overwritten seal holding only pr-4
            p4 = sealed_dir / "pr4.test.ts"
            p4.write_text("// verigate-scope: pr-4\nit('x', () => {});\n", encoding="utf-8")
            self.assertEqual(
                find_missing_sealed_scopes({"holdoutFiles": [str(p4)]}, ["pr-1", "pr-2", "pr-4"]),
                ["pr-1", "pr-2"],
            )

            # 2. seal_repo_holdouts auto-re-seals when eval-author wrote both pr-1 & pr-2 files but only sealed pr-2
            verigate_bin = _write_exec(
                root / "fake_verigate",
                f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
if args[:2] == ["acceptance", "init"]:
    print(json.dumps({{"ok": True, "path": {str(root / 'brief.md')!r}, "sealedDir": {str(sealed_dir)!r}}}))
elif args[:2] == ["acceptance", "seal"]:
    ho_idx = args.index("--holdout") + 1
    ho_files = []
    for tok in args[ho_idx:]:
        if tok.startswith("--"):
            break
        ho_files.append(tok)
    with Path({str(reseal_log)!r}).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(ho_files) + "\\n")
    Path({str(seal_file)!r}).write_text(json.dumps({{
        "ok": True,
        "holdoutFiles": ho_files,
        "testCommandTemplate": "vitest run {{holdout}}",
    }}), encoding="utf-8")
    print(json.dumps({{"ok": True}}))
elif args[:2] == ["acceptance", "run"]:
    print(json.dumps({{"ok": False, "status": "SCOPE_NOT_FOUND", "reason": "No sealed holdout matched", "trialsPassed": 0, "trialsTotal": 3}}))
elif args[:2] == ["acceptance", "audit-diff"]:
    print(json.dumps({{"ok": True, "violations": []}}))
elif args[:1] == ["report"]:
    if "--markdown" in args:
        print("# Report")
    else:
        print(json.dumps({{"ok": True, "verdict": "VERIGATE PASS", "codeBlockers": [], "vrrStop": {{"decision": "CONTINUE_REPAIR"}}}}))
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                f"""
import json, sys
from pathlib import Path
_ = sys.stdin.read()
sdir = Path({str(sealed_dir)!r})
f1 = sdir / "holdout-pr1.test.ts"
f2 = sdir / "holdout-pr2.test.ts"
f1.write_text("// verigate-scope: pr-1\\nit('1', () => {{}});\\n", encoding="utf-8")
f2.write_text("// verigate-scope: pr-2\\nit('2', () => {{}});\\n", encoding="utf-8")
# Simulate eval-author bug: seal only f2, overwriting f1
Path({str(seal_file)!r}).write_text(json.dumps({{
    "ok": True,
    "holdoutFiles": [str(f2)],
    "testCommandTemplate": "vitest run {{holdout}}",
}}), encoding="utf-8")
print(json.dumps({{"type": "result", "result": "SEALED", "total_cost_usd": 0.05, "num_turns": 1}}))
""",
            )
            repo_cfg = RepoConfig(name="app", path=repo, base_branch="main")
            cfg = ForgeConfig(
                config_path=None,
                factory=FactorySettings(max_repair_passes=2, state_dir=str(state_dir)),
                tracker=TrackerConfig(),
                repos={"app": repo_cfg},
            )
            prs = [
                PlanPR(id="pr-1", repo="app", title="One", scope_tag="pr-1"),
                PlanPR(id="pr-2", repo="app", title="Two", scope_tag="pr-2"),
            ]
            s_res = seal_repo_holdouts(
                repo_cfg=repo_cfg,
                prs_for_repo=prs,
                spec_file=spec_file,
                verigate_bin=str(verigate_bin),
                claude_bin=str(claude_bin),
                cfg=cfg,
                env=dict(os.environ),
                run_dir=run_dir,
                base_ref="main",
            )
            self.assertTrue(s_res["ok"], s_res)
            self.assertTrue(s_res["sealed"])
            self.assertEqual(s_res["missingScopes"], [])
            reseal_calls = [json.loads(l) for l in reseal_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(reseal_calls), 1)
            self.assertEqual(len(reseal_calls[0]), 2)

            # Missing scope with no matching file fails seal cleanly
            prs_missing = [
                PlanPR(id="pr-1", repo="app", title="One", scope_tag="pr-1"),
                PlanPR(id="pr-9", repo="app", title="Nine", scope_tag="pr-9"),
            ]
            s_bad = seal_repo_holdouts(
                repo_cfg=repo_cfg,
                prs_for_repo=prs_missing,
                spec_file=spec_file,
                verigate_bin=str(verigate_bin),
                claude_bin=str(claude_bin),
                cfg=cfg,
                env=dict(os.environ),
                run_dir=run_dir,
                base_ref="main",
            )
            self.assertFalse(s_bad["ok"])
            self.assertFalse(s_bad["sealed"])
            self.assertEqual(s_bad["missingScopes"], ["pr-1", "pr-9"])
            self.assertIn("pr-9", s_bad["error"])

            # 3. run_verigate_pass halts immediately (STOP_STALLED) on SCOPE_NOT_FOUND
            v_res = run_verigate_pass(
                repo,
                pr=prs[0],
                base_branch="main",
                verigate_bin=str(verigate_bin),
                claude_bin=None,
                cfg=cfg,
                repo_cfg=repo_cfg,
                env=dict(os.environ),
                pr_dir=run_dir / "pr-1",
                pass_num=1,
                max_passes=3,
                has_seal=True,
                remaining_cost_usd=5.0,
            )
            self.assertFalse(v_res["ok"])
            self.assertEqual(v_res["vrr_stop"]["decision"], "STOP_STALLED")
            self.assertIn("SCOPE_NOT_FOUND", v_res["code_blockers"][0])

    def test_verbose_mode_streams_agent_and_hook_output_and_json_suppresses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            repo = root / "app"
            bare = root / "app.git"
            _git(root, "init", "--bare", str(bare))
            repo.mkdir(parents=True)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Forge Test")
            (repo / "app.py").write_text("x = 0\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "initial")
            _git(repo, "remote", "add", "origin", str(bare))
            _git(repo, "push", "-u", "origin", "main")

            claude_bin = _write_exec(
                root / "fake_claude",
                """import json, sys
from pathlib import Path
prompt = sys.stdin.read()
print(json.dumps({"type": "assistant", "message": {"id": "m1", "content": [{"type": "tool_use", "id": "t1", "name": "Edit", "input": {"file_path": "app.py"}}]}}), flush=True)
(Path.cwd() / "app.py").write_text("x = 1\\n", encoding="utf-8")
print(json.dumps({"type": "result", "num_turns": 1, "result": "updated app.py", "total_cost_usd": 0.05}), flush=True)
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

[repos.app]
path = "{repo}"
base_branch = "main"
lint_cmd = "echo LINT_STREAM_OK"
test_cmd = "echo TEST_STREAM_OK"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            from forge.planner import PlanPR as _PR, TicketPlan as _TP
            plan = _TP(
                ticket_id="T-VERB",
                title="Verbose check",
                summary="Check live streaming",
                prs=[_PR(id="pr-1", repo="app", title="Update x", target_files=["app.py"])],
            )
            store.upsert_run("T-VERB", status="RUNNING", plan_json=json.dumps(plan.to_dict()))
            store.upsert_pr("T-VERB", "pr-1", repo_name="app", title="Update x", status="PENDING", stage="planned", branch_name="forge/t-verb-pr-1")

            # Verbose ON streams tool calls + lint/test stdout
            verbose_lines: list = []
            eng_v = ForgeEngine(cfg, store, progress_fn=verbose_lines.append, verbose=True)
            res_v = eng_v._execute_dag("T-VERB", plan, "", {})
            self.assertTrue(res_v["ok"], res_v)
            joined_v = "\n".join(verbose_lines)
            self.assertIn("[pr-1:impl]", joined_v)
            self.assertIn("-> Edit app.py", joined_v)
            self.assertIn("[pr-1:lint]", joined_v)
            self.assertIn("LINT_STREAM_OK", joined_v)
            self.assertIn("[pr-1:test]", joined_v)
            self.assertIn("TEST_STREAM_OK", joined_v)

            # Verbose OFF stays concise TLDR only
            _git(repo, "branch", "-D", "forge/t-verb-pr-1")
            store.upsert_pr("T-VERB", "pr-1", status="PENDING", stage="planned", repair_pass=0)
            quiet_lines: list = []
            eng_q = ForgeEngine(cfg, store, progress_fn=quiet_lines.append, verbose=False)
            res_q = eng_q._execute_dag("T-VERB", plan, "", {})
            self.assertTrue(res_q["ok"], res_q)
            joined_q = "\n".join(quiet_lines)
            self.assertNotIn("-> Edit app.py", joined_q)
            self.assertNotIn("LINT_STREAM_OK", joined_q)
            self.assertNotIn("TEST_STREAM_OK", joined_q)


if __name__ == "__main__":
    unittest.main()
