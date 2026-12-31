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
            eng = ForgeEngine(cfg, store)

            # 1. Run -> pauses at PAUSED_APPROVAL
            r_plan = eng.run_ticket("TICKET-420")
            self.assertTrue(r_plan["ok"], r_plan)
            self.assertEqual(r_plan["status"], "PAUSED_APPROVAL")
            self.assertEqual(r_plan["prCount"], 3)
            self.assertTrue(tracker_log.is_file())

            # 2. Approve -> runs pr-1 & pr-3 in parallel, then stacks pr-2 onto pr-1 (with repair pass!)
            r_exec = eng.approve_ticket("TICKET-420", answers="1. Only active+paused count.", skip_seal=True)
            self.assertTrue(r_exec["ok"], r_exec)
            self.assertEqual(r_exec["status"], "COMPLETED")
            self.assertEqual(store.list_slots(), [])  # zero leaked slots!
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


if __name__ == "__main__":
    unittest.main()
