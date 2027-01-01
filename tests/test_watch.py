"""Unit and end-to-end tests for Forge v0.4.0 `forge watch` PR poller & comment handler."""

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
from forge.git_ops import parse_github_owner_repo
from forge.planner import PlanPR, TicketPlan
from forge.store import ForgeStore
from forge.watcher import (
    is_pure_acknowledgment,
    normalize_finding_key,
    parse_owner_repo_from_url,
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


class TestForgeWatch(unittest.TestCase):
    def test_ack_filter_finding_key_and_url_parsers(self) -> None:
        self.assertTrue(is_pure_acknowledgment(""))
        self.assertTrue(is_pure_acknowledgment("LGTM!"))
        self.assertTrue(is_pure_acknowledgment("Thanks 👍"))
        self.assertTrue(is_pure_acknowledgment("looks good"))
        self.assertFalse(is_pure_acknowledgment("Thanks, can you fix line 10?"))
        self.assertFalse(is_pure_acknowledgment("LGTM?"))
        self.assertFalse(is_pure_acknowledgment("Please rename this variable"))
        self.assertFalse(is_pure_acknowledgment("```python\nreturn None\n```"))

        self.assertEqual(
            normalize_finding_key("Reviewer", "app.py", 12, "Handle   empty\ninput"),
            "reviewer:app.py:12:handle empty input",
        )
        self.assertEqual(
            parse_owner_repo_from_url("https://github.com/org/my_app/pull/42"),
            ("org", "my_app"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "r"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "remote", "add", "origin", "git@github.com:acme/service.git")
            self.assertEqual(parse_github_owner_repo(repo), ("acme", "service"))
            _git(repo, "remote", "set-url", "origin", "https://github.com/acme/service.git")
            self.assertEqual(parse_github_owner_repo(repo), ("acme", "service"))

    def _setup_repo_and_plan(self, root: Path, *, max_cycles: int = 5, test_cmd: str = "", stack_policy: str = "all"):
        state_dir = root / "state"
        repo = root / "my_app"
        bare = root / "my_app.git"
        _git(root, "init", "--bare", str(bare))
        repo.mkdir(parents=True)
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "Forge Test")
        (repo / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "initial")
        _git(repo, "remote", "add", "origin", str(bare))
        _git(repo, "push", "-u", "origin", "main")
        _git(bare, "symbolic-ref", "HEAD", "refs/heads/main")
        # Create branch for pr-1
        _git(repo, "checkout", "-b", "forge/ticket-700-pr-1")
        (repo / "app.py").write_text("def run():\n    return 2\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "feat pr-1")
        _git(repo, "push", "-u", "origin", "forge/ticket-700-pr-1")
        _git(repo, "checkout", "main")
        return state_dir, repo, bare

    def test_watch_triages_fixes_replies_escalates_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir, repo, bare = self._setup_repo_and_plan(root)
            events_log = root / "events.jsonl"
            replies_log = root / "replies.jsonl"
            gh_state = root / "gh_state.json"
            gh_state.write_text(
                json.dumps(
                    {
                        "state": "OPEN",
                        "inlineComments": [
                            {"id": 101, "user": {"login": "alice"}, "body": "Handle zero case in run()", "path": "app.py", "line": 2, "created_at": "2027-01-01T00:00:01Z"},
                            {"id": 102, "user": {"login": "bob"}, "body": "This function is missing a semicolon", "path": "app.py", "line": 1, "created_at": "2027-01-01T00:00:02Z"},
                            {"id": 103, "user": {"login": "carol"}, "body": "LGTM 👍", "path": "app.py", "line": 2, "created_at": "2027-01-01T00:00:03Z"},
                            {"id": 104, "user": {"login": "dave"}, "body": "Use a lookup table instead — covers 97% vs 85%.", "path": "app.py", "line": 2, "created_at": "2027-01-01T00:00:04Z"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            gh_bin = _write_exec(
                root / "fake_gh",
                f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
st = json.loads(Path({str(gh_state)!r}).read_text(encoding="utf-8"))
if args[:2] == ["pr", "view"]:
    print(json.dumps({{
        "number": 70,
        "url": "https://github.com/org/my_app/pull/70",
        "state": st["state"],
        "isDraft": False,
        "headRefName": "forge/ticket-700-pr-1",
        "headRefOid": "abc1234",
        "baseRefName": "main",
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN",
        "author": {{"login": "forge-author"}},
        "comments": [],
    }}))
elif args[:2] == ["api", "graphql"]:
    print(json.dumps({{"data": {{"repository": {{"pullRequest": {{"reviewThreads": {{"nodes": []}}}}}}}}}}))
elif args[:1] == ["api"] and "replies" in args[1]:
    with Path({str(replies_log)!r}).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"endpoint": args[1], "body": args[-1]}}) + "\\n")
    print(json.dumps({{"id": 999}}))
elif args[:1] == ["api"] and "/comments" in args[1]:
    print(json.dumps(st["inlineComments"]))
elif args[:2] == ["pr", "checks"]:
    print("[]")
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                f"""
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
argv = sys.argv[1:]
allowed = argv[argv.index("--allowedTools") + 1] if "--allowedTools" in argv else ""
with Path({str(events_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"allowed": allowed, "kind": "triage" if "triaging PR review comments" in prompt else "fix"}}) + "\\n")
def emit(text, cost=0.05):
    print(json.dumps({{"type": "result", "result": text, "total_cost_usd": cost, "num_turns": 1}}), flush=True)
if "triaging PR review comments" in prompt:
    out = {{
        "decisions": [
            {{"comment_id": "101", "verdict": "FIX", "summary": "Handle zero", "rationale": "valid", "fix_instructions": "return 0 when needed", "reply_body": "Fixed zero handling."}},
            {{"comment_id": "102", "verdict": "FALSE_POSITIVE", "summary": "Python needs no semicolons", "rationale": "app.py:1 is Python", "fix_instructions": "", "reply_body": "This is Python; semicolons are not required."}},
            {{"comment_id": "104", "verdict": "BETTER_ALTERNATIVE", "summary": "Lookup table covers more cases", "rationale": "97% vs 85%", "fix_instructions": "", "reply_body": ""}},
        ]
    }}
    emit("```json\\n" + json.dumps(out) + "\\n```")
elif "Apply the validated review-comment fixes" in prompt:
    (Path.cwd() / "app.py").write_text("def run():\\n    return 0\\n", encoding="utf-8")
    emit("applied fix")
else:
    emit("OK")
""",
            )
            cfg_path = root / "forge.toml"
            cfg_path.write_text(
                f"""
[factory]
max_parallel_slots = 1
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"
gh_bin = "{gh_bin}"

[watch]
poll_interval_sec = 5
max_cycles_per_pr = 5
max_cost_per_pr_usd = 5.0

[repos.app]
path = "{repo}"
base_branch = "main"
test_cmd = "true"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)
            plan = TicketPlan(
                ticket_id="TICKET-700",
                title="Watch demo",
                summary="",
                prs=[PlanPR(id="pr-1", repo="app", title="First", scope_tag="pr-1")],
            )
            eng._save_plan("TICKET-700", plan)
            store.upsert_pr(
                "TICKET-700",
                "pr-1",
                status="READY_OPEN",
                pr_number=70,
                pr_url="https://github.com/org/my_app/pull/70",
                branch_name="forge/ticket-700-pr-1",
                base_branch="main",
            )

            # First poll: triages 3 comments (skips pure ack 103 silently), fixes 101, replies 101 & 102, escalates 104
            res1 = eng.watch_ticket("TICKET-700", once=True)
            self.assertTrue(res1["ok"])
            self.assertFalse(res1["allDone"])
            self.assertEqual(res1["openPrs"], 1)

            ev1 = [json.loads(l) for l in events_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([e["kind"] for e in ev1], ["triage", "fix"])
            self.assertEqual(ev1[0]["allowed"], "Read,Grep,Glob")

            replies = [json.loads(l) for l in replies_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(replies), 2)
            self.assertTrue(any("comments/101/replies" in r["endpoint"] for r in replies))
            self.assertTrue(any("comments/102/replies" in r["endpoint"] for r in replies))
            self.assertFalse(any("comments/103/replies" in r["endpoint"] for r in replies))
            self.assertFalse(any("comments/104/replies" in r["endpoint"] for r in replies))

            # Escalation written for BETTER_ALTERNATIVE
            esc_p = store.run_dir("TICKET-700") / "pr-1" / "watch-escalations.md"
            self.assertIn("BETTER_ALTERNATIVE", esc_p.read_text(encoding="utf-8"))
            # Fix pushed to origin
            self.assertIn("return 0", _git(bare, "show", "forge/ticket-700-pr-1:app.py"))

            # Second poll: zero new comments -> 0 LLM calls, 0 new replies
            events_log.write_text("", encoding="utf-8")
            replies_log.write_text("", encoding="utf-8")
            res2 = eng.watch_ticket("TICKET-700", once=True)
            self.assertTrue(res2["ok"])
            self.assertEqual(events_log.read_text(encoding="utf-8").strip(), "")
            self.assertEqual(replies_log.read_text(encoding="utf-8").strip(), "")

    def test_watch_fail_closed_when_fix_breaks_tests_and_budget_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir, repo, bare = self._setup_repo_and_plan(root)
            replies_log = root / "replies.jsonl"
            claude_calls = root / "claude_calls.jsonl"
            gh_bin = _write_exec(
                root / "fake_gh",
                f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
if args[:2] == ["pr", "view"]:
    print(json.dumps({{
        "number": 71,
        "url": "https://github.com/org/my_app/pull/71",
        "state": "OPEN",
        "isDraft": False,
        "headRefName": "forge/ticket-700-pr-1",
        "headRefOid": "abc1234",
        "baseRefName": "main",
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN",
        "author": {{"login": "forge-author"}},
        "comments": [],
    }}))
elif args[:2] == ["api", "graphql"]:
    print(json.dumps({{"data": {{"repository": {{"pullRequest": {{"reviewThreads": {{"nodes": []}}}}}}}}}}))
elif args[:1] == ["api"] and "replies" in args[1]:
    with Path({str(replies_log)!r}).open("a", encoding="utf-8") as fh:
        fh.write("REPLIED\\n")
elif args[:1] == ["api"] and "/comments" in args[1]:
    print(json.dumps([{{"id": 201, "user": {{"login": "alice"}}, "body": "Fix bug", "path": "app.py", "line": 2}}]))
elif args[:2] == ["pr", "checks"]:
    print("[]")
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                f"""
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
with Path({str(claude_calls)!r}).open("a", encoding="utf-8") as fh:
    fh.write("CALL\\n")
def emit(text):
    print(json.dumps({{"type": "result", "result": text, "total_cost_usd": 0.05, "num_turns": 1}}), flush=True)
if "triaging PR review comments" in prompt:
    emit(json.dumps({{"decisions": [{{"comment_id": "201", "verdict": "FIX", "summary": "fix", "rationale": "valid", "fix_instructions": "edit app.py", "reply_body": "Fixed!"}}]}}))
else:
    (Path.cwd() / "app.py").write_text("BROKEN\\n", encoding="utf-8")
    emit("edited")
""",
            )
            cfg_path = root / "forge.toml"
            cfg_path.write_text(
                f"""
[factory]
max_parallel_slots = 1
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"
gh_bin = "{gh_bin}"

[watch]
poll_interval_sec = 5
max_cycles_per_pr = 1
max_cost_per_pr_usd = 5.0

[repos.app]
path = "{repo}"
base_branch = "main"
test_cmd = "false"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)
            eng._save_plan(
                "TICKET-700",
                TicketPlan(ticket_id="TICKET-700", title="Fail closed", summary="", prs=[PlanPR(id="pr-1", repo="app", title="First")]),
            )
            store.upsert_pr(
                "TICKET-700",
                "pr-1",
                status="READY_OPEN",
                pr_number=71,
                pr_url="https://github.com/org/my_app/pull/71",
                branch_name="forge/ticket-700-pr-1",
                base_branch="main",
            )

            res1 = eng.watch_ticket("TICKET-700", once=True)
            self.assertTrue(res1["ok"])
            self.assertTrue(any(e["reason"] == "FIX_VALIDATION_FAILED" for e in res1["escalations"]))
            # Must NOT push broken code or post "Fixed!"
            self.assertFalse(replies_log.exists())
            self.assertNotIn("BROKEN", _git(bare, "show", "forge/ticket-700-pr-1:app.py"))

            # Second poll hits max_cycles_per_pr=1 and stops LLM calls
            claude_calls.write_text("", encoding="utf-8")
            res2 = eng.watch_ticket("TICKET-700", once=True)
            self.assertTrue(any(e["reason"] == "BUDGET_EXHAUSTED" for e in res2["escalations"]))
            self.assertEqual(claude_calls.read_text(encoding="utf-8").strip(), "")

    def test_watch_detects_merge_triggers_sync_and_exits_done(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir, repo, _bare = self._setup_repo_and_plan(root)
            _git(repo, "checkout", "forge/ticket-700-pr-1")
            _git(repo, "checkout", "-b", "forge/ticket-700-pr-2")
            (repo / "app2.py").write_text("def two():\n    return 2\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "feat pr-2")
            _git(repo, "push", "-u", "origin", "forge/ticket-700-pr-2")
            _git(repo, "checkout", "main")

            gh_db = root / "gh_db.json"
            gh_db.write_text(
                json.dumps(
                    {
                        "80": {"number": 80, "state": "MERGED", "isDraft": False, "headRefName": "forge/ticket-700-pr-1", "baseRefName": "main", "url": "https://github.com/org/my_app/pull/80", "body": ""},
                        "81": {"number": 81, "state": "OPEN", "isDraft": True, "headRefName": "forge/ticket-700-pr-2", "baseRefName": "forge/ticket-700-pr-1", "url": "https://github.com/org/my_app/pull/81", "body": ""},
                    }
                ),
                encoding="utf-8",
            )
            gh_bin = _write_exec(
                root / "fake_gh",
                f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
p = Path({str(gh_db)!r})
db = json.loads(p.read_text(encoding="utf-8"))
if args[:2] == ["pr", "view"]:
    row = db[args[2]]
    print(json.dumps({{**row, "headRefOid": "sha", "mergeable": "MERGEABLE", "mergeStateStatus": "CLEAN", "author": {{"login": "a"}}, "comments": []}}))
elif args[:2] == ["pr", "ready"]:
    db[args[2]]["isDraft"] = False
    p.write_text(json.dumps(db), encoding="utf-8")
elif args[:2] == ["pr", "edit"]:
    if "--base" in args:
        db[args[2]]["baseRefName"] = args[args.index("--base") + 1]
    p.write_text(json.dumps(db), encoding="utf-8")
elif args[:2] == ["api", "graphql"]:
    print(json.dumps({{"data": {{"repository": {{"pullRequest": {{"reviewThreads": {{"nodes": []}}}}}}}}}}))
elif args[:1] == ["api"]:
    print("[]")
elif args[:2] == ["pr", "checks"]:
    print("[]")
""",
            )
            cfg_path = root / "forge.toml"
            cfg_path.write_text(
                f"""
[factory]
max_parallel_slots = 1
state_dir = "{state_dir}"
gh_bin = "{gh_bin}"

[delivery]
mark_ready = true
stack_policy = "root_only"

[watch]
poll_interval_sec = 5
auto_sync_on_merge = true

[repos.app]
path = "{repo}"
base_branch = "main"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)
            eng._save_plan(
                "TICKET-700",
                TicketPlan(
                    ticket_id="TICKET-700",
                    title="Sync demo",
                    summary="",
                    prs=[
                        PlanPR(id="pr-1", repo="app", title="First"),
                        PlanPR(id="pr-2", repo="app", title="Second", depends_on=["pr-1"]),
                    ],
                ),
            )
            store.upsert_pr("TICKET-700", "pr-1", status="READY_OPEN", pr_number=80, pr_url="https://github.com/org/my_app/pull/80", branch_name="forge/ticket-700-pr-1", base_branch="main")
            store.upsert_pr("TICKET-700", "pr-2", status="DRAFT_OPEN", pr_number=81, pr_url="https://github.com/org/my_app/pull/81", branch_name="forge/ticket-700-pr-2", base_branch="forge/ticket-700-pr-1")

            res = eng.watch_ticket("TICKET-700", once=True)
            self.assertTrue(res["ok"])
            self.assertEqual(store.get_pr("TICKET-700", "pr-1")["status"], "MERGED")
            self.assertEqual(store.get_pr("TICKET-700", "pr-2")["status"], "READY_OPEN")
            self.assertEqual(store.get_pr("TICKET-700", "pr-2")["base_branch"], "main")
            self.assertTrue(any(a["action"] == "AUTO_SYNC" for a in res["actions"]))

            # Once pr-2 also merges, watch loop exits with allDone=True
            db = json.loads(gh_db.read_text(encoding="utf-8"))
            db["81"]["state"] = "MERGED"
            gh_db.write_text(json.dumps(db), encoding="utf-8")
            done_res = eng.watch_ticket("TICKET-700", once=False, interval_sec=1, max_polls=3)
            self.assertTrue(done_res["allDone"])
            self.assertEqual(done_res["polls"], 1)


if __name__ == "__main__":
    unittest.main()
