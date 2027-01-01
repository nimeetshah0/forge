"""Unit and end-to-end tests for Forge v0.3.0 opt-in mark-ready and review notifications."""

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
from forge.notify import derive_repo_title, finalize_ready_and_notify, format_review_message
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


class TestDeliveryReadyAndNotify(unittest.TestCase):
    def test_derive_repo_title_and_format_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "my_service"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "remote", "add", "origin", "https://github.com/org/my-cool_app.git")
            self.assertEqual(derive_repo_title(repo, "fallback"), "My Cool App")

            _git(repo, "remote", "set-url", "origin", "git@github.com:org/billing_api.git")
            self.assertEqual(derive_repo_title(repo, "fallback"), "Billing Api")

            msg = format_review_message(
                ":github: {repo_title}: <{pr_url}|{pr_title}>",
                repo_title="Billing Api",
                repo_name="billing",
                pr_url="https://github.com/org/billing_api/pull/42",
                pr_number=42,
                pr_title="[T-1] Add quota",
                ticket_id="T-1",
                pr_id="pr-1",
                branch="dev/t-1-pr-1",
                base_branch="main",
                channel="#code-reviews",
            )
            self.assertEqual(msg, ":github: Billing Api: <https://github.com/org/billing_api/pull/42|[T-1] Add quota>")

    def test_mark_ready_and_slack_notify_idempotent_and_root_only_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            repo = root / "my_app"
            bare = root / "my_app.git"
            events_log = root / "events.jsonl"
            gh_db = root / "gh_prs.json"
            fail_notify_flag = root / "fail_notify.flag"
            gh_db.write_text("{}", encoding="utf-8")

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
    print(json.dumps({"id": sys.argv[2], "title": "Notify test", "body": "Two stacked PRs."}))
""",
            )
            notify_bin = _write_exec(
                root / "fake_notify",
                f"""
import json, sys
from pathlib import Path
if Path({str(fail_notify_flag)!r}).exists():
    print("slack outage", file=sys.stderr)
    sys.exit(1)
with Path({str(events_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"kind": "notify", "channel": sys.argv[1], "message": sys.argv[2]}}) + "\\n")
print("sent")
""",
            )
            gh_bin = _write_exec(
                root / "fake_gh",
                f"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
db_p = Path({str(gh_db)!r})
db = json.loads(db_p.read_text(encoding="utf-8"))
ev_p = Path({str(events_log)!r})
def rec(kind, extra=None):
    row = {{"kind": kind}}
    if extra:
        row.update(extra)
    with ev_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\\n")
def save():
    db_p.write_text(json.dumps(db), encoding="utf-8")

if args[:2] == ["pr", "list"]:
    head = args[args.index("--head") + 1]
    items = [v for v in db.values() if v.get("head") == head]
    print(json.dumps(items))
elif args[:2] == ["pr", "create"]:
    num = len(db) + 10
    head = args[args.index("--head") + 1]
    base = args[args.index("--base") + 1]
    body = Path(args[args.index("--body-file") + 1]).read_text(encoding="utf-8")
    url = f"https://github.com/org/my_app/pull/{{num}}"
    db[str(num)] = {{"number": num, "head": head, "baseRefName": base, "url": url, "state": "OPEN", "isDraft": True, "body": body}}
    save()
    rec("pr_create", {{"num": num, "head": head}})
    print(url)
elif args[:2] == ["pr", "ready"]:
    num = args[2]
    db[num]["isDraft"] = False
    save()
    rec("pr_ready", {{"num": int(num)}})
elif args[:2] == ["pr", "edit"]:
    num = args[2]
    if "--body-file" in args:
        db[num]["body"] = Path(args[args.index("--body-file") + 1]).read_text(encoding="utf-8")
        rec("pr_body_edit", {{"num": int(num)}})
    if "--base" in args:
        db[num]["baseRefName"] = args[args.index("--base") + 1]
    save()
elif args[:2] == ["pr", "view"]:
    key = args[2]
    row = db.get(key) or next(v for v in db.values() if v["head"] == key)
    print(json.dumps(row))
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                """
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
def emit(text, cost=0.05):
    print(json.dumps({"type": "result", "result": text, "total_cost_usd": cost, "num_turns": 1}), flush=True)
if "planning a multi-PR implementation" in prompt:
    plan = {
        "ticket_id": "TICKET-500",
        "title": "Notify test",
        "summary": "Two stacked PRs.",
        "prs": [
            {"id": "pr-1", "repo": "app", "title": "First PR", "summary": "first", "depends_on": [], "scope_tag": "pr-1", "target_files": ["app.py"], "acceptance_criteria": ["ok"]},
            {"id": "pr-2", "repo": "app", "title": "Second PR", "summary": "second", "depends_on": ["pr-1"], "scope_tag": "pr-2", "target_files": ["app2.py"], "acceptance_criteria": ["ok2"]},
        ],
        "questions": [],
        "design_markdown": "# Notify",
    }
    emit("```json\\n" + json.dumps(plan) + "\\n```")
elif "implementing **pr-1**" in prompt:
    (Path.cwd() / "app.py").write_text("def ok():\\n    return 1\\n", encoding="utf-8")
    emit("impl 1")
elif "implementing **pr-2**" in prompt:
    (Path.cwd() / "app2.py").write_text("def ok2():\\n    return 2\\n", encoding="utf-8")
    emit("impl 2")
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

[delivery]
mark_ready = true
stack_policy = "root_only"
notify_channel = "#code-reviews"
notify_cmd = "{notify_bin} {{channel}} {{message}}"

[tracker]
fetch_cmd = "{tracker_bin} view {{ticket_id}}"

[repos.app]
path = "{repo}"
base_branch = "main"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            store = ForgeStore(cfg.resolved_state_dir)
            eng = ForgeEngine(cfg, store)

            r_plan = eng.run_ticket("TICKET-500", dry_run=True)
            self.assertTrue(r_plan["ok"])
            r_exec = eng.approve_ticket("TICKET-500", skip_seal=True, no_reconcile=True)
            self.assertTrue(r_exec["ok"], r_exec)

            # pr-1 (root) is READY_OPEN and notified; pr-2 (stacked) stays DRAFT_OPEN under root_only
            self.assertEqual(store.get_pr("TICKET-500", "pr-1")["status"], "READY_OPEN")
            self.assertEqual(store.get_pr("TICKET-500", "pr-2")["status"], "DRAFT_OPEN")

            events = [json.loads(l) for l in events_log.read_text(encoding="utf-8").splitlines() if l.strip()]
            kinds = [e["kind"] for e in events]
            self.assertEqual(kinds, ["pr_create", "pr_ready", "notify", "pr_body_edit", "pr_create"])
            n_ev = next(e for e in events if e["kind"] == "notify")
            self.assertEqual(n_ev["channel"], "#code-reviews")
            self.assertIn(":github: My App: <https://github.com/org/my_app/pull/10|[TICKET-500] First PR>", n_ev["message"])

            # Idempotency: re-running finalize on pr-1 skips duplicate notification
            dup_res = finalize_ready_and_notify(
                repo_cfg=cfg.repos["app"],
                cfg=cfg,
                gh_bin=str(gh_bin),
                pr_number=10,
                pr_url="https://github.com/org/my_app/pull/10",
                pr_title="[TICKET-500] First PR",
                ticket_id="TICKET-500",
                pr_id="pr-1",
                branch="forge/ticket-500-pr-1",
                base_branch="main",
                is_root=True,
            )
            self.assertTrue(dup_res["already_notified"])
            self.assertFalse(dup_res["notified"])
            self.assertEqual(
                sum(1 for l in events_log.read_text(encoding="utf-8").splitlines() if '"kind": "notify"' in l),
                1,
            )

            # Notify failure on pr-2 does NOT append marker
            db = json.loads(gh_db.read_text(encoding="utf-8"))
            db["10"]["state"] = "MERGED"
            gh_db.write_text(json.dumps(db), encoding="utf-8")
            fail_notify_flag.write_text("1", encoding="utf-8")
            s_fail = eng.sync_ticket("TICKET-500")
            self.assertTrue(s_fail["ok"])
            db_after_fail = json.loads(gh_db.read_text(encoding="utf-8"))
            self.assertFalse(db_after_fail["11"]["isDraft"])
            self.assertNotIn(cfg.delivery.posted_marker, db_after_fail["11"]["body"])

            # Retry finalize on pr-2 once Slack recovers -> posts and appends marker
            fail_notify_flag.unlink()
            retry_res = finalize_ready_and_notify(
                repo_cfg=cfg.repos["app"],
                cfg=cfg,
                gh_bin=str(gh_bin),
                pr_number=11,
                pr_url="https://github.com/org/my_app/pull/11",
                pr_title="[TICKET-500] Second PR",
                ticket_id="TICKET-500",
                pr_id="pr-2",
                branch="forge/ticket-500-pr-2",
                base_branch="main",
                is_root=True,
            )
            self.assertTrue(retry_res["notified"])
            db_final = json.loads(gh_db.read_text(encoding="utf-8"))
            self.assertIn(cfg.delivery.posted_marker, db_final["11"]["body"])

    def test_blocked_pr_never_marks_ready_or_notifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            repo = root / "my_app"
            bare = root / "my_app.git"
            events_log = root / "events.jsonl"
            _git(root, "init", "--bare", str(bare))
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Forge Test")
            (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "initial")
            _git(repo, "remote", "add", "origin", str(bare))
            _git(repo, "push", "-u", "origin", "main")
            _git(bare, "symbolic-ref", "HEAD", "refs/heads/main")

            tracker_bin = _write_exec(
                root / "tracker_cli",
                'import json, sys\nprint(json.dumps({"id": sys.argv[2], "title": "Fail PR", "body": ""}))',
            )
            notify_bin = _write_exec(
                root / "fake_notify",
                f'from pathlib import Path\nPath({str(events_log)!r}).write_text("NOTIFY", encoding="utf-8")',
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
    print("https://github.com/org/my_app/pull/55")
elif args[:2] == ["pr", "view"]:
    print(json.dumps({{"number": 55, "url": "https://github.com/org/my_app/pull/55"}}))
elif args[:2] == ["pr", "ready"]:
    Path({str(events_log)!r}).write_text("READY", encoding="utf-8")
""",
            )
            claude_bin = _write_exec(
                root / "fake_claude",
                """
import json, sys
prompt = sys.stdin.read()
if "planning a multi-PR implementation" in prompt:
    plan = {"ticket_id": "TICKET-501", "title": "Fail PR", "summary": "", "prs": [{"id": "pr-1", "repo": "app", "title": "Fail", "summary": "", "depends_on": [], "scope_tag": "pr-1", "target_files": ["app.py"], "acceptance_criteria": []}], "questions": [], "design_markdown": ""}
    print(json.dumps({"type": "result", "result": "```json\\n" + json.dumps(plan) + "\\n```", "total_cost_usd": 0.01, "num_turns": 1}))
else:
    print(json.dumps({"type": "result", "result": "OK", "total_cost_usd": 0.01, "num_turns": 1}))
""",
            )
            cfg_path = root / "forge.toml"
            cfg_path.write_text(
                f"""
[factory]
max_parallel_slots = 1
max_repair_passes = 0
state_dir = "{state_dir}"
claude_bin = "{claude_bin}"
gh_bin = "{gh_bin}"

[delivery]
mark_ready = true
notify_channel = "#code-reviews"
notify_cmd = "{notify_bin} {{channel}} {{message}}"

[tracker]
fetch_cmd = "{tracker_bin} view {{ticket_id}}"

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
            eng.run_ticket("TICKET-501", dry_run=True)
            res = eng.approve_ticket("TICKET-501", skip_seal=True, no_reconcile=True)
            self.assertFalse(res["ok"])
            self.assertEqual(store.get_pr("TICKET-501", "pr-1")["status"], "BLOCKED")
            self.assertFalse(events_log.exists())


if __name__ == "__main__":
    unittest.main()
