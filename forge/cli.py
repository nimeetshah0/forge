"""Forge CLI entry point."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .config import (
    discover_claude_bin,
    discover_gh_bin,
    discover_verigate_bin,
    load_config,
)
from .draft import load_draft_state
from .egm import discover_egm_plugin_dir
from .engine import ForgeEngine
from .sandbox import SandboxManager
from .store import ForgeStore
from .tracker import resolve_ticket_id


_INIT_TEMPLATE = """[factory]
max_parallel_slots = 2
max_cost_per_pr_usd = 10.0
max_turns = 40
max_repair_passes = 2
stacked_mode = "stack"
stall_timeout_sec = 300
job_timeout_sec = 1800
# Branch prefix for created PR branches (e.g. "your-initials" -> your-initials/<ticket>-pr-1)
branch_prefix = "forge"
# Stream live agent tool calls and hook output (also available via -v / --verbose)
verbose = false
# Optional scoped MCP config (defaults to empty so global MCPs never leak in)
# mcp_config = "/path/to/scoped-mcp.json"

[tracker]
# Wrap any internal ticketing CLI — tokens: {ticket_id}, {body_file}, {status}
fetch_cmd = ""
comment_cmd = ""
status_cmd = ""
hydrate_cmd = ""
# Optional regex with (?P<ticket_id>...) or group(1) for custom ticket URL formats
# url_pattern = ""

[egm]
# off | lean (draft + parallel Goldfish + resolve) | full (5-stage uninterrupted)
mode = "lean"
# auto (clarity gate triggers egm-draft on vague tickets) | always | off
auto_draft = "auto"
plugin_dir = ""
reviewers = ["codebase_details", "implementation_readiness", "design_critic"]
spec_reviewers = ["codebase_details", "implementation_readiness"]
drift_report = false

[polish]
# Post-implement, pre-verification cleanup passes
simplify = true
overengineering = true
# model = ""  # optional override for polish passes
max_cost_usd = 1.5

[delivery]
# Opt-in: mark passing PRs ready for review and post to a review channel
mark_ready = false
stack_policy = "all"   # "all" or "root_only" (wait until parent merges to ready/post children)
notify_channel = ""
# notify_cmd = "uv run /path/to/slack_send.py {channel} {message}"
# slack_webhook_url = "$SLACK_WEBHOOK_URL"
notify_message = ":github: {repo_title}: <{pr_url}|{pr_title}>"

[watch]
# Zero-LLM PR poller + two-phase review comment handler (`forge watch <ticket-id>`)
poll_interval_sec = 150
max_cycles_per_pr = 5
max_cost_per_pr_usd = 5.0
handle_ci_failures = true
auto_rebase_on_conflict = false
auto_sync_on_merge = true

[repos.app]
path = "."
base_branch = "main"
# Optional GitHub CLI account to switch to before remote git/gh ops
# gh_user = "work-github-user"
# {slot} is 1..N so parallel worktrees never collide on test DBs or build caches
setup_cmd = ""
autofix_cmd = ""
lint_cmd = ""
test_cmd = ""
teardown_cmd = ""
strip_env = ["PROD_*", "*_PROD_*", "AWS_SECRET_*", "DATABASE_URL_PROD*"]
"""


def _make_engine(args: argparse.Namespace) -> ForgeEngine:
    cfg = load_config(Path(args.config) if args.config else None)
    if args.state_dir:
        cfg.factory.state_dir = args.state_dir
    store = ForgeStore(cfg.resolved_state_dir)
    is_json = bool(getattr(args, "json", False))
    progress_fn = None if is_json else (lambda msg: print(msg, file=sys.stderr, flush=True))
    verbose = (bool(getattr(args, "verbose", False)) or cfg.factory.verbose) and not is_json
    return ForgeEngine(cfg, store, progress_fn=progress_fn, verbose=verbose)


def _cmd_init(args: argparse.Namespace) -> int:
    dest = Path(args.output or "forge.toml").resolve()
    if dest.exists() and not args.force:
        print(f"forge init: {dest} already exists (pass --force to overwrite)", file=sys.stderr)
        return 1
    dest.write_text(_INIT_TEMPLATE, encoding="utf-8")
    if args.json:
        print(json.dumps({"ok": True, "path": str(dest)}))
    else:
        print(f"Created {dest}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config) if args.config else None)
    if args.state_dir:
        cfg.factory.state_dir = args.state_dir
    egm_dir = discover_egm_plugin_dir(cfg.egm.plugin_dir)
    payload: Dict[str, Any] = {
        "ok": True,
        "version": __version__,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "configPath": str(cfg.config_path) if cfg.config_path else None,
        "stateDir": str(cfg.resolved_state_dir),
        "verbose": cfg.factory.verbose,
        "git": shutil.which("git"),
        "gh": discover_gh_bin(cfg.factory),
        "claude": discover_claude_bin(cfg.factory),
        "verigate": discover_verigate_bin(cfg.factory),
        "egm": {
            "mode": cfg.egm.mode,
            "autoDraft": cfg.egm.auto_draft,
            "pluginDir": str(egm_dir) if egm_dir else None,
            "reviewers": list(cfg.egm.reviewers),
            "driftReport": cfg.egm.drift_report,
        },
        "polish": {
            "simplify": cfg.polish.simplify,
            "overengineering": cfg.polish.overengineering,
            "model": cfg.polish.model,
        },
        "delivery": {
            "markReady": cfg.delivery.mark_ready,
            "stackPolicy": cfg.delivery.stack_policy,
            "notifyChannel": cfg.delivery.notify_channel or None,
            "hasNotifier": bool(cfg.delivery.notify_cmd or cfg.delivery.slack_webhook_url),
        },
        "watch": {
            "pollIntervalSec": cfg.watch.poll_interval_sec,
            "maxCyclesPerPr": cfg.watch.max_cycles_per_pr,
            "maxCostPerPrUsd": cfg.watch.max_cost_per_pr_usd,
            "handleCiFailures": cfg.watch.handle_ci_failures,
            "autoSyncOnMerge": cfg.watch.auto_sync_on_merge,
        },
        "repos": sorted(cfg.repos.keys()),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Forge {__version__}")
        print(f"Python:   {payload['python']}")
        print(f"Config:   {payload['configPath'] or '(none found)'}")
        print(f"State:    {payload['stateDir']}")
        print(f"Git:      {payload['git'] or 'NOT FOUND'}")
        print(f"gh:       {payload['gh'] or 'not found'}")
        print(f"claude:   {payload['claude'] or 'not found'}")
        print(f"verigate: {payload['verigate'] or 'not found'}")
        print(f"EGM:      mode={cfg.egm.mode} auto_draft={cfg.egm.auto_draft} plugin={payload['egm']['pluginDir'] or 'built-in fallback'}")
        print(f"Polish:   simplify={cfg.polish.simplify} overengineering={cfg.polish.overengineering}")
        print(f"Delivery: mark_ready={cfg.delivery.mark_ready} stack_policy={cfg.delivery.stack_policy} channel={cfg.delivery.notify_channel or '-'}")
        print(f"Repos:    {', '.join(payload['repos']) or '(none)'}")
    return 0


def _resolve_cli_ticket(eng: ForgeEngine, raw_ticket: Optional[str]) -> Optional[str]:
    if raw_ticket is None:
        return None
    return resolve_ticket_id(raw_ticket, url_pattern=eng.cfg.tracker.url_pattern)


def _cmd_run(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        ticket_id = _resolve_cli_ticket(eng, args.ticket_id) or args.ticket_id
    except ValueError as exc:
        print(f"forge run: error: {exc}", file=sys.stderr)
        return 1
    res = eng.run_ticket(
        args.ticket_id,
        spec_file=Path(args.spec).resolve() if args.spec else None,
        plan_file=Path(args.plan_file).resolve() if args.plan_file else None,
        dry_run=args.dry_run,
        auto_approve=args.auto_approve,
        answers=args.answers or "",
        skip_seal=args.skip_seal,
        egm_mode=args.egm,
        draft=args.draft,
        no_draft=args.no_draft,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    elif res.get("status") == "DRAFTING" and res.get("draftMarkdown"):
        print(res["draftMarkdown"])
        print(f"\nLogs: {eng.store.run_dir(ticket_id)}")
    elif res.get("planMarkdown"):
        print(res["planMarkdown"])
        print(f"\nPlan saved: {res.get('planPath')} | Logs: {eng.store.run_dir(ticket_id)}")
        if res.get("status") == "PAUSED_APPROVAL":
            print(f"[forge] Paused for human sign-off. Run: forge approve {ticket_id} --answers \"...\"")
    elif res.get("summaryMarkdown"):
        print(res["summaryMarkdown"])
    elif res.get("error"):
        print(f"forge run: error: {res['error']}", file=sys.stderr)
    return 0 if res.get("ok") else 1


def _apply_delivery_overrides(eng: ForgeEngine, args: argparse.Namespace) -> None:
    if getattr(args, "mark_ready", False):
        eng.cfg.delivery.mark_ready = True
        for rcfg in eng.cfg.repos.values():
            rcfg.mark_ready = True
    ch = getattr(args, "notify_channel", None)
    if ch is not None:
        eng.cfg.delivery.notify_channel = ch.strip()
        for rcfg in eng.cfg.repos.values():
            rcfg.notify_channel = ch.strip()


def _cmd_draft(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        ticket_id = _resolve_cli_ticket(eng, args.ticket_id) or args.ticket_id
    except ValueError as exc:
        print(f"forge draft: error: {exc}", file=sys.stderr)
        return 1
    res = eng.draft_ticket(
        ticket_id,
        approve=args.approve,
        revise=args.revise or "",
        choose=args.choose or "",
        notes=args.notes or "",
        notes_file=Path(args.notes_file).resolve() if args.notes_file else None,
        finish=args.finish,
        egm_mode=args.egm,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    elif res.get("draftMarkdown"):
        print(res["draftMarkdown"])
    elif res.get("planMarkdown"):
        print(res["planMarkdown"])
        print(f"\nPlan saved: {res.get('planPath')} | Logs: {eng.store.run_dir(ticket_id)}")
        if res.get("status") == "PAUSED_APPROVAL":
            print(f"[forge] Draft finalized. Run: forge approve {ticket_id} --answers \"...\"")
    elif res.get("error"):
        print(f"forge draft: error: {res['error']}", file=sys.stderr)
    return 0 if res.get("ok") else 1


def _cmd_approve(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        ticket_id = _resolve_cli_ticket(eng, args.ticket_id) or args.ticket_id
    except ValueError as exc:
        print(f"forge approve: error: {exc}", file=sys.stderr)
        return 1
    if args.no_polish:
        eng.cfg.polish.simplify = False
        eng.cfg.polish.overengineering = False
    _apply_delivery_overrides(eng, args)
    res = eng.approve_ticket(
        ticket_id,
        answers=args.answers or "",
        answers_file=Path(args.answers_file).resolve() if args.answers_file else None,
        skip_seal=args.skip_seal,
        no_reconcile=args.no_reconcile,
        yes=args.yes,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    elif res.get("status") == "PAUSED_APPROVAL" and res.get("planMarkdown"):
        print(res["planMarkdown"])
        print(f"\n[forge] Scope changed after reconciliation. Confirm with: forge approve {ticket_id} --no-reconcile")
    elif res.get("summaryMarkdown"):
        print(res["summaryMarkdown"])
    elif res.get("error"):
        print(f"forge approve: error: {res['error']}", file=sys.stderr)
    return 0 if res.get("ok") else 1


def _cmd_resume(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        ticket_id = _resolve_cli_ticket(eng, args.ticket_id) or args.ticket_id
    except ValueError as exc:
        print(f"forge resume: error: {exc}", file=sys.stderr)
        return 1
    if args.no_polish:
        eng.cfg.polish.simplify = False
        eng.cfg.polish.overengineering = False
    _apply_delivery_overrides(eng, args)
    res = eng.resume_ticket(ticket_id)
    if args.json:
        print(json.dumps(res, indent=2))
    elif res.get("summaryMarkdown"):
        print(res["summaryMarkdown"])
    elif res.get("error"):
        print(f"forge resume: error: {res['error']}", file=sys.stderr)
    return 0 if res.get("ok") else 1


def _cmd_sync(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        ticket_id = _resolve_cli_ticket(eng, args.ticket_id) or args.ticket_id
    except ValueError as exc:
        print(f"forge sync: error: {exc}", file=sys.stderr)
        return 1
    _apply_delivery_overrides(eng, args)
    res = eng.sync_ticket(ticket_id)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        acts = res.get("actions") or []
        if not acts:
            print(f"[forge] {ticket_id}: nothing to sync.")
        for a in acts:
            print(f"- {a['pr_id']}: {a['action']} {a.get('detail', '')}".strip())
    return 0 if res.get("ok") else 1


def _cmd_watch(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        ticket_id = _resolve_cli_ticket(eng, args.ticket_id) or args.ticket_id
    except ValueError as exc:
        print(f"forge watch: error: {exc}", file=sys.stderr)
        return 1
    res = eng.watch_ticket(
        ticket_id,
        once=args.once,
        interval_sec=args.interval,
        max_polls=args.max_polls,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    elif res.get("error"):
        print(f"forge watch: error: {res['error']}", file=sys.stderr)
    else:
        print(
            f"[forge] {ticket_id}: watch finished (polls={res.get('polls', 1)}, "
            f"open={res.get('openPrs', 0)}, actions={len(res.get('actions') or [])}, "
            f"escalations={len(res.get('escalations') or [])}, cost=${float(res.get('costUsd') or 0.0):.2f})"
        )
    return 0 if res.get("ok") else 1


def _cmd_status(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    if args.ticket_id:
        try:
            ticket_id = _resolve_cli_ticket(eng, args.ticket_id) or args.ticket_id
        except ValueError as exc:
            print(f"forge status: error: {exc}", file=sys.stderr)
            return 1
        run_row = eng.store.get_run(ticket_id)
        if not run_row:
            print(f"forge status: unknown ticket {ticket_id}", file=sys.stderr)
            return 1
        prs = eng.store.list_prs(ticket_id)
        dstate = load_draft_state(eng.store.run_dir(ticket_id))
        payload = {"ok": True, "run": run_row, "prs": prs, "slots": eng.store.list_slots()}
        if dstate is not None and run_row.get("status") == "DRAFTING":
            payload["draftState"] = dstate.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"{run_row['ticket_id']}: {run_row['status']} (${float(run_row['total_cost_usd'] or 0.0):.2f})")
            print(f"  Details: {eng.store.run_dir(ticket_id)}")
            if dstate is not None and run_row.get("status") == "DRAFTING":
                print(f"  Draft: section={dstate.current_section} decisions={len(dstate.decisions)} file={dstate.draft_path}")
            for p in prs:
                print(
                    f"  - {p['pr_id']} [{p['repo_name']}] {p['status']} stage={p['stage']} "
                    f"base={p.get('base_branch') or '-'} verdict={p.get('last_verdict') or '-'}"
                )
                if p["status"] in ("BLOCKED", "FAILED") and p.get("error"):
                    print(f"    error: {str(p['error']).splitlines()[0][:180]}")
        return 0

    runs = eng.store.list_runs()
    slots = eng.store.list_slots()
    if args.json:
        print(json.dumps({"ok": True, "runs": runs, "slots": slots}, indent=2))
    elif not runs:
        print("No forge runs recorded yet.")
    else:
        for r in runs:
            print(f"{r['ticket_id']}: {r['status']} (${float(r['total_cost_usd'] or 0.0):.2f}) updated={r['updated_at']}")
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    try:
        ticket_id = _resolve_cli_ticket(eng, args.ticket_id) or args.ticket_id
    except ValueError as exc:
        print(f"forge logs: error: {exc}", file=sys.stderr)
        return 1
    events = eng.store.list_events(ticket_id, limit=args.limit)
    if args.json:
        print(json.dumps({"ok": True, "ticketId": ticket_id, "events": events}, indent=2))
    else:
        for ev in events:
            pr_part = f" [{ev['pr_id']}]" if ev.get("pr_id") else ""
            cost_part = f" (${ev['cost_usd']:.2f})" if ev.get("cost_usd") else ""
            print(f"{ev['created_at']} {ev['kind'].upper():5s} {ev['stage']}{pr_part}{cost_part}: {ev['message']}")
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    eng = _make_engine(args)
    res = eng.sandboxes.clean_orphans(force=args.force)
    if args.json:
        print(json.dumps({"ok": True, **res}, indent=2))
    else:
        print(f"Cleaned {len(res['cleaned'])} orphan slot(s); kept {len(res['keptActiveSlots'])} active.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forge", description="Local zero-infra multi-PR software factory.")
    p.add_argument("--config", default=None, help="Path to forge.toml / forge.json")
    p.add_argument("--state-dir", default=None, help="Override state directory (default: ~/.local/share/forge)")
    p.add_argument("-v", "--verbose", action="store_true", default=False, help="Stream live agent tool calls and hook output.")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, help="Path to forge.toml / forge.json")
    common.add_argument("--state-dir", default=argparse.SUPPRESS, help="Override state directory (default: ~/.local/share/forge)")
    common.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS, help="Stream live agent tool calls and hook output.")

    sub = p.add_subparsers(dest="command", required=True)

    c_init = sub.add_parser("init", parents=[common], help="Create a starter forge.toml in the current directory.")
    c_init.add_argument("--output", default=None)
    c_init.add_argument("--force", action="store_true")
    c_init.add_argument("--json", action="store_true")

    c_doc = sub.add_parser("doctor", parents=[common], help="Check Python, git, gh, claude, verigate, and config.")
    c_doc.add_argument("--json", action="store_true")

    c_run = sub.add_parser("run", parents=[common], help="Intake ticket, draft multi-PR DAG + edge-case questions, pause for approval.")
    c_run.add_argument("ticket_id", help="Ticket ID or URL.")
    c_run.add_argument("--spec", default=None, help="Optional existing design/spec markdown file.")
    c_run.add_argument("--plan-file", default=None, help="Optional pre-written plan.json (skips planner LLM).")
    c_run.add_argument("--dry-run", action="store_true")
    c_run.add_argument("--auto-approve", action="store_true")
    c_run.add_argument("--answers", default=None)
    c_run.add_argument("--skip-seal", action="store_true")
    c_run.add_argument("--egm", choices=("off", "lean", "full"), default=None, help="Override [egm].mode for this run.")
    c_run.add_argument("--draft", action="store_true", help="Force section-by-section egm-draft mode even if ticket looks clear.")
    c_run.add_argument("--no-draft", action="store_true", help="Skip automatic vagueness clarity gate.")
    c_run.add_argument("--json", action="store_true")

    c_drf = sub.add_parser("draft", parents=[common], help="Inspect, revise, approve, or finish an active egm-draft session.")
    c_drf.add_argument("ticket_id", help="Ticket ID or URL.")
    c_drf.add_argument("--approve", action="store_true", help="Approve current section and advance (or finalize after implementation).")
    c_drf.add_argument("--revise", default=None, help="Revision instructions for the active section.")
    c_drf.add_argument("--choose", default=None, help="Selected option ID(s) for open Rule 13 decision(s), e.g. 'D1=2'.")
    c_drf.add_argument("--notes", default=None, help="Additional author notes applied when advancing or revising.")
    c_drf.add_argument("--notes-file", default=None, help="Path to markdown/text file with author notes.")
    c_drf.add_argument("--finish", action="store_true", help="Draft remaining sections in one pass and finalize into plan.json.")
    c_drf.add_argument("--egm", choices=("off", "lean", "full"), default=None, help="Override [egm].mode when finalizing.")
    c_drf.add_argument("--json", action="store_true")

    c_app = sub.add_parser("approve", parents=[common], help="Approve plan/answers, seal holdouts, and execute PR DAG.")
    c_app.add_argument("ticket_id", help="Ticket ID or URL.")
    c_app.add_argument("--answers", default=None)
    c_app.add_argument("--answers-file", default=None)
    c_app.add_argument("--skip-seal", action="store_true")
    c_app.add_argument("--no-reconcile", action="store_true", help="Skip rewriting plan.json from approval answers before sealing.")
    c_app.add_argument("-y", "--yes", action="store_true", help="Proceed directly even if reconciliation changes PR count or leaves open questions.")
    c_app.add_argument("--no-polish", action="store_true", help="Skip post-implement simplify and over-engineering passes.")
    c_app.add_argument("--mark-ready", action="store_true", help="Mark passing PRs ready for review (overrides [delivery].mark_ready).")
    c_app.add_argument("--notify-channel", default=None, help="Override [delivery].notify_channel for review notifications.")
    c_app.add_argument("--json", action="store_true")

    c_res = sub.add_parser("resume", parents=[common], help="Resume a blocked or interrupted ticket run.")
    c_res.add_argument("ticket_id", help="Ticket ID or URL.")
    c_res.add_argument("--no-polish", action="store_true", help="Skip post-implement simplify and over-engineering passes.")
    c_res.add_argument("--mark-ready", action="store_true", help="Mark passing PRs ready for review (overrides [delivery].mark_ready).")
    c_res.add_argument("--notify-channel", default=None, help="Override [delivery].notify_channel for review notifications.")
    c_res.add_argument("--json", action="store_true")

    c_sync = sub.add_parser("sync", parents=[common], help="Detect merged parent PRs, rebase stacked children, and rebase Verigate seals.")
    c_sync.add_argument("ticket_id", help="Ticket ID or URL.")
    c_sync.add_argument("--mark-ready", action="store_true", help="Mark rebased root PRs ready for review (when stack_policy='root_only').")
    c_sync.add_argument("--notify-channel", default=None, help="Override [delivery].notify_channel for review notifications.")
    c_sync.add_argument("--json", action="store_true")

    c_wat = sub.add_parser("watch", parents=[common], help="Watch open PRs for review comments, CI failures, and merges.")
    c_wat.add_argument("ticket_id", help="Ticket ID or URL.")
    c_wat.add_argument("--once", action="store_true", help="Run a single poll cycle and exit.")
    c_wat.add_argument("--interval", type=int, default=None, help="Override [watch].poll_interval_sec.")
    c_wat.add_argument("--max-polls", type=int, default=0, help="Stop after N polls (0 = until all PRs merge/close).")
    c_wat.add_argument("--json", action="store_true")

    c_st = sub.add_parser("status", parents=[common], help="Show status of all runs or a single ticket.")
    c_st.add_argument("ticket_id", nargs="?", default=None, help="Ticket ID or URL.")
    c_st.add_argument("--json", action="store_true")

    c_log = sub.add_parser("logs", parents=[common], help="Show event log for a ticket run.")
    c_log.add_argument("ticket_id", help="Ticket ID or URL.")
    c_log.add_argument("--limit", type=int, default=200)
    c_log.add_argument("--json", action="store_true")

    c_cln = sub.add_parser("clean", parents=[common], help="Clean orphan worktrees, test DBs, and stale slot locks.")
    c_cln.add_argument("--force", action="store_true")
    c_cln.add_argument("--json", action="store_true")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "init":
        return _cmd_init(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "draft":
        return _cmd_draft(args)
    if args.command == "approve":
        return _cmd_approve(args)
    if args.command == "resume":
        return _cmd_resume(args)
    if args.command == "sync":
        return _cmd_sync(args)
    if args.command == "watch":
        return _cmd_watch(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "logs":
        return _cmd_logs(args)
    if args.command == "clean":
        return _cmd_clean(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
