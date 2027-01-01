"""Zero-LLM PR poller and two-phase review-comment handler (`forge watch`).

Design invariant:
- Polling is pure Python (`gh` / GraphQL / SQLite) with zero LLM spend on idle waits.
- Triage is strictly read-only (`Read`, `Grep`, `Glob`) and validates comments against source.
- Fixes run in an isolated single-writer worktree and only push/reply if lint & tests pass.
- `forge watch` never auto-merges PRs.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import (
    ForgeConfig,
    RepoConfig,
    WatchConfig,
    build_sanitized_env,
    discover_claude_bin,
    discover_gh_bin,
)
from .git_ops import (
    commit_all,
    fetch_pr_watch_snapshot,
    post_pr_comment,
    push_branch,
    rebase_branch_onto,
    reply_to_inline_comment,
)
from .planner import PlanPR, TicketPlan, same_repo_parent
from .runner import extract_json_block, run_claude_headless
from .sandbox import SandboxError, SandboxHandle, run_repo_hook
from .store import ForgeStore


_ACK_PHRASES = {
    "thanks",
    "thank you",
    "thx",
    "ty",
    "lgtm",
    "looks good",
    "looks great",
    "sounds good",
    "sgtm",
    "done",
    "ack",
    "approved",
    "nice",
    "great",
    "cool",
    "ok",
    "okay",
    "ship it",
    "nice catch",
    "good catch",
    "fixed",
}

_DIRECTIVE_WORDS = (
    "please",
    "fix",
    "change",
    "add",
    "remove",
    "delete",
    "update",
    "rename",
    "check",
    "why",
    "should",
    "could",
    "would",
    "need",
    "must",
    "bug",
    "issue",
    "instead",
    "revert",
    "nit",
)

_OPEN_PR_STATUSES = ("DRAFT_OPEN", "READY_OPEN")


def parse_owner_repo_from_url(url: str) -> Optional[Tuple[str, str]]:
    """Parse `(owner, repo)` from a GitHub PR URL like `https://github.com/org/repo/pull/12`."""
    if not url or "/pull/" not in url:
        return None
    prefix = url.split("/pull/", 1)[0].rstrip("/")
    parts = [p for p in prefix.split("/") if p]
    if len(parts) >= 2 and "://" in prefix:
        return parts[-2], parts[-1]
    return None


def is_pure_acknowledgment(body: str) -> bool:
    """Return True when a comment is pure thanks/LGTM/emoji with no actionable ask."""
    text = (body or "").strip()
    if not text:
        return True
    if "?" in text or "```" in text:
        return False
    # Strip punctuation and non-ASCII emojis
    ascii_only = re.sub(r"[^\x00-\x7F]+", " ", text.lower())
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", ascii_only)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return True
    words = cleaned.split()
    if len(words) > 4:
        return False
    if any(w in _DIRECTIVE_WORDS for w in words):
        return False
    return cleaned in _ACK_PHRASES or all(w in _ACK_PHRASES for w in words)


def normalize_finding_key(author: str, path: str, line: Any, body: str) -> str:
    """Deterministic key for semantic duplicate suppression."""
    snippet = re.sub(r"\s+", " ", (body or "").strip().lower())[:80]
    line_str = str(line if line is not None else "")
    return f"{(author or 'unknown').lower()}:{path or 'PR'}:{line_str}:{snippet}"


def _comment_author(item: Dict[str, Any]) -> str:
    if isinstance(item.get("author"), dict):
        return str(item["author"].get("login") or "")
    if isinstance(item.get("user"), dict):
        return str(item["user"].get("login") or "")
    return str(item.get("author") or "")


def _is_ignored(author: str, body: str, cfg: WatchConfig) -> bool:
    low_author = (author or "").strip().lower()
    if low_author and any(low_author == a.strip().lower() for a in cfg.ignore_authors):
        return True
    stripped = (body or "").lstrip()
    if any(stripped.startswith(pref) for pref in cfg.ignore_body_prefixes if pref):
        return True
    return False


def collect_actionable_comments(
    snapshot: Dict[str, Any],
    *,
    ticket_id: str,
    pr_id: str,
    store: ForgeStore,
    cfg: WatchConfig,
) -> Tuple[List[Dict[str, Any]], int]:
    """Filter snapshot into new actionable comments; silently mark pure acks handled."""
    pr_author = str(snapshot.get("author") or "").strip().lower()
    resolved = {str(x) for x in (snapshot.get("resolvedCommentIds") or [])}
    outdated = {str(x) for x in (snapshot.get("outdatedCommentIds") or [])}

    actionable: List[Dict[str, Any]] = []
    ack_skipped = 0

    # 1. Inline review threads (grouped by root comment id)
    threads: Dict[str, List[Dict[str, Any]]] = {}
    for c in snapshot.get("inlineComments") or []:
        cid = str(c.get("id") or "")
        if not cid:
            continue
        root_id = str(c.get("in_reply_to_id") or cid)
        threads.setdefault(root_id, []).append(c)

    for root_id, items in threads.items():
        if root_id in resolved or root_id in outdated:
            continue
        items_sorted = sorted(items, key=lambda x: str(x.get("created_at") or x.get("id") or ""))
        latest = items_sorted[-1]
        latest_id = str(latest.get("id") or "")
        latest_author = _comment_author(latest)
        latest_body = str(latest.get("body") or "")

        if latest_id in resolved or latest_id in outdated:
            continue
        if pr_author and latest_author.lower() == pr_author:
            continue
        if _is_ignored(latest_author, latest_body, cfg):
            continue

        path = str(latest.get("path") or items_sorted[0].get("path") or "")
        line = latest.get("line") if latest.get("line") is not None else latest.get("original_line")
        comment_key = f"inline:{latest_id}"
        finding_key = normalize_finding_key(latest_author, path, line, latest_body)
        if store.is_comment_handled(ticket_id, pr_id, comment_key, finding_key):
            continue
        if is_pure_acknowledgment(latest_body):
            store.mark_comment_handled(
                ticket_id,
                pr_id,
                comment_key,
                finding_key=finding_key,
                verdict="ACK_SKIPPED",
                reply_detail="pure acknowledgment",
            )
            ack_skipped += 1
            continue
        actionable.append(
            {
                "kind": "inline",
                "comment_id": latest_id,
                "reply_target_id": root_id,
                "comment_key": comment_key,
                "finding_key": finding_key,
                "author": latest_author,
                "path": path,
                "line": line,
                "body": latest_body,
                "url": str(latest.get("html_url") or ""),
            }
        )

    # 2. Top-level PR issue comments
    for c in snapshot.get("issueComments") or []:
        cid = str(c.get("id") or "")
        if not cid:
            continue
        author = _comment_author(c)
        body = str(c.get("body") or "")
        if pr_author and author.lower() == pr_author:
            continue
        if _is_ignored(author, body, cfg):
            continue
        comment_key = f"issue:{cid}"
        finding_key = normalize_finding_key(author, "PR", "", body)
        if store.is_comment_handled(ticket_id, pr_id, comment_key, finding_key):
            continue
        if is_pure_acknowledgment(body):
            store.mark_comment_handled(
                ticket_id,
                pr_id,
                comment_key,
                finding_key=finding_key,
                verdict="ACK_SKIPPED",
                reply_detail="pure acknowledgment",
            )
            ack_skipped += 1
            continue
        actionable.append(
            {
                "kind": "issue",
                "comment_id": cid,
                "reply_target_id": cid,
                "comment_key": comment_key,
                "finding_key": finding_key,
                "author": author,
                "path": "",
                "line": None,
                "body": body,
                "url": str(c.get("url") or ""),
            }
        )

    return actionable, ack_skipped


def build_review_triage_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    comments: Sequence[Dict[str, Any]],
    design_md: str = "",
    answers_text: str = "",
) -> str:
    items_json = json.dumps(
        [
            {
                "comment_id": c["comment_id"],
                "kind": c["kind"],
                "author": c["author"],
                "path": c["path"],
                "line": c["line"],
                "body": c["body"][:2500],
            }
            for c in comments
        ],
        indent=2,
    )
    parts = [
        f"You are triaging PR review comments for **{pr.id}: {pr.title}** (`{plan.ticket_id}`).",
        "Strict Read-Only Protocol: use Read, Grep, and Glob only. Do NOT edit files or run shell commands.",
        "Validate EVERY comment's factual premise AND proposed remedy directly against the source code.",
        "Classify each comment into exactly one verdict:",
        "- `FIX`: valid bug, missing edge case, or concrete improvement inside this PR's scope.",
        "- `FALSE_POSITIVE`: factually wrong or already handled — cite exact file/line evidence in `reply_body`.",
        "- `QUESTION`: reviewer asks a clarifying question — answer concisely with source evidence in `reply_body`.",
        "- `BETTER_ALTERNATIVE`: reviewer's remedy beats the current design or contradicts a confirmed decision — do NOT auto-apply; summarize both options for the human.",
        "- `ESCALATE`: ambiguous product/scope/security decision needing human judgment.",
        "",
        "Return ONLY valid JSON matching this shape:",
        "```json",
        json.dumps(
            {
                "decisions": [
                    {
                        "comment_id": "<exact comment_id>",
                        "verdict": "FIX|FALSE_POSITIVE|QUESTION|BETTER_ALTERNATIVE|ESCALATE",
                        "summary": "<1 sentence summary>",
                        "rationale": "<source-backed reasoning>",
                        "fix_instructions": "<concrete code change when verdict == FIX, else empty>",
                        "reply_body": "<concise reply posted to GitHub when verdict is FIX/FALSE_POSITIVE/QUESTION>",
                    }
                ]
            },
            indent=2,
        ),
        "```",
        "",
        "## Review Comments",
        "```json",
        items_json,
        "```",
    ]
    if answers_text.strip():
        parts.extend(["", "## Confirmed Human Decisions (open to re-test)", answers_text.strip()[:4000]])
    if design_md.strip():
        parts.extend(["", "## Design Context", design_md.strip()[:6000]])
    return "\n".join(parts)


def build_review_fix_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    fix_decisions: Sequence[Dict[str, Any]],
    base_branch: str,
) -> str:
    items = "\n".join(
        f"- Comment `{d.get('comment_id')}`: {d.get('summary', '')}\n  Instructions: {d.get('fix_instructions') or d.get('rationale', '')}"
        for d in fix_decisions
    )
    return "\n".join(
        [
            f"Apply the validated review-comment fixes for **{pr.id}: {pr.title}** (`{plan.ticket_id}`).",
            f"Keep changes strictly scoped to this PR (base `{base_branch}`).",
            "Do NOT weaken existing tests, add lint/typecheck suppressions, swallow errors, or run `git commit`/`git push`.",
            "",
            "## Fixes to Apply",
            items,
        ]
    )


def build_ci_fix_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    failed_checks: Sequence[Dict[str, Any]],
    base_branch: str,
) -> str:
    lines = "\n".join(
        f"- **{c.get('name', '?')}** (`{c.get('state') or c.get('bucket') or 'FAIL'}`) {c.get('link') or ''}".strip()
        for c in failed_checks
    )
    return "\n".join(
        [
            f"Investigate and fix the failing required CI check(s) for **{pr.id}: {pr.title}** (`{plan.ticket_id}`).",
            f"Keep changes strictly scoped to this PR (base `{base_branch}`).",
            "Do NOT weaken existing tests, add suppressions, or run `git commit`/`git push`.",
            "",
            "## Failing Required Checks",
            lines,
        ]
    )


def _append_escalation(pr_dir: Path, title: str, lines: Sequence[str]) -> Path:
    pr_dir.mkdir(parents=True, exist_ok=True)
    esc_path = pr_dir / "watch-escalations.md"
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    block = [f"## {title} ({stamp})", *lines, ""]
    with esc_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(block) + "\n")
    return esc_path


def _post_comment_reply(
    repo_cfg: RepoConfig,
    gh_bin: Optional[str],
    pr_number: int,
    comment: Dict[str, Any],
    reply_body: str,
    owner_repo: Optional[Tuple[str, str]],
) -> Tuple[bool, str]:
    if comment["kind"] == "inline":
        return reply_to_inline_comment(
            repo_cfg.path,
            gh_bin,
            pr_number,
            str(comment["reply_target_id"]),
            reply_body,
            owner_repo=owner_repo,
            gh_user=repo_cfg.gh_user,
            gh_hostname=repo_cfg.gh_hostname,
        )
    return post_pr_comment(
        repo_cfg.path,
        gh_bin,
        pr_number,
        reply_body,
        gh_user=repo_cfg.gh_user,
        gh_hostname=repo_cfg.gh_hostname,
    )


def _run_fix_and_validate(
    *,
    engine: Any,
    ticket_id: str,
    pr: PlanPR,
    repo_cfg: RepoConfig,
    branch_name: str,
    base_branch: str,
    prompt: str,
    commit_msg: str,
    transcript_path: Path,
    gh_bin: Optional[str],
    claude_bin: str,
    stage_label: str = "watch-fix",
) -> Dict[str, Any]:
    """Open an isolated single-writer worktree, apply fix, validate, and push only if green."""
    handle: Optional[SandboxHandle] = None
    try:
        handle = engine.sandboxes.open_sandbox(
            ticket_id,
            pr.id,
            repo_cfg,
            branch_name,
            base_branch,
            on_output=engine._stream_cb(
                pr.id, f"{stage_label}:setup", ticket_id=ticket_id, pr_id=pr.id, live_only_when_quiet=False
            ),
        )
        hr = run_claude_headless(
            prompt,
            handle.worktree_path,
            claude_bin=claude_bin,
            model=engine.cfg.factory.model,
            allowed_tools=engine.cfg.factory.allowed_tools,
            mcp_config=repo_cfg.mcp_config,
            max_turns=min(engine.cfg.factory.max_turns, 20),
            max_cost_usd=max(0.5, engine.cfg.watch.max_cost_per_pr_usd or 2.0),
            stall_timeout_sec=engine.cfg.factory.stall_timeout_sec,
            job_timeout_sec=min(engine.cfg.factory.job_timeout_sec, 600),
            context_limit_tokens=engine.cfg.factory.context_limit_tokens,
            env=handle.env,
            transcript_path=transcript_path,
            max_rate_limit_sleep_sec=engine.cfg.factory.max_rate_limit_sleep_sec,
            on_event=engine._stream_cb(pr.id, stage_label, ticket_id=ticket_id, pr_id=pr.id),
        )
        if not hr.ok:
            return {"ok": False, "pushed": False, "cost_usd": hr.cost_usd, "error": f"fix failed ({hr.failure_kind}): {hr.failure_message}"}

        if repo_cfg.autofix_cmd.strip():
            run_repo_hook(
                repo_cfg.autofix_cmd,
                handle,
                timeout=180,
                on_output=engine._stream_cb(
                    pr.id, f"{stage_label}:autofix", ticket_id=ticket_id, pr_id=pr.id, live_only_when_quiet=False
                ),
            )
        committed, sha = commit_all(handle.worktree_path, commit_msg)

        lint_rc, lint_out = 0, ""
        if repo_cfg.lint_cmd.strip():
            lint_rc, lint_out, _ = run_repo_hook(
                repo_cfg.lint_cmd,
                handle,
                timeout=300,
                on_output=engine._stream_cb(
                    pr.id, f"{stage_label}:lint", ticket_id=ticket_id, pr_id=pr.id, live_only_when_quiet=False
                ),
            )
        test_rc, test_out = 0, ""
        if repo_cfg.test_cmd.strip():
            test_rc, test_out, _ = run_repo_hook(
                repo_cfg.test_cmd,
                handle,
                timeout=600,
                on_output=engine._stream_cb(
                    pr.id, f"{stage_label}:test", ticket_id=ticket_id, pr_id=pr.id, live_only_when_quiet=False
                ),
            )

        if lint_rc != 0 or test_rc != 0:
            err_parts: List[str] = []
            if lint_rc != 0:
                err_parts.append(f"lint failed (exit {lint_rc}): {lint_out[-300:]}")
            if test_rc != 0:
                err_parts.append(f"test failed (exit {test_rc}): {test_out[-300:]}")
            return {"ok": False, "pushed": False, "cost_usd": hr.cost_usd, "error": "; ".join(err_parts)}

        if not committed:
            return {"ok": True, "pushed": False, "sha": "", "cost_usd": hr.cost_usd, "error": ""}

        ok_push, push_msg = push_branch(
            repo_cfg.path,
            branch_name,
            local_only=engine.cfg.factory.local_only,
            gh_bin=gh_bin,
            gh_user=repo_cfg.gh_user,
            gh_hostname=repo_cfg.gh_hostname,
        )
        if not ok_push:
            return {"ok": False, "pushed": False, "cost_usd": hr.cost_usd, "error": push_msg}
        return {"ok": True, "pushed": True, "sha": sha, "cost_usd": hr.cost_usd, "error": ""}
    except SandboxError as exc:
        return {"ok": False, "pushed": False, "cost_usd": 0.0, "error": str(exc)}
    finally:
        if handle is not None:
            engine.sandboxes.close_sandbox(handle)


def watch_ticket_once(engine: Any, ticket_id: str) -> Dict[str, Any]:
    """Run one zero-LLM poll cycle across all open PRs for `ticket_id`."""
    plan = engine._load_plan(ticket_id)
    if plan is None:
        return {"ok": False, "ticketId": ticket_id, "error": f"No saved plan for {ticket_id}"}
    by_id = {p.id: p for p in plan.prs}
    gh_bin = discover_gh_bin(engine.cfg.factory)
    claude_bin = discover_claude_bin(engine.cfg.factory)
    rdir = engine.store.run_dir(ticket_id)
    design_path = rdir / "design.md"
    design_md = design_path.read_text(encoding="utf-8") if design_path.is_file() else (plan.design_markdown or "")
    run_row = engine.store.get_run(ticket_id) or {}
    answers_text = str(run_row.get("answers_text") or "")

    actions: List[Dict[str, Any]] = []
    escalations: List[Dict[str, Any]] = []
    cycle_cost = 0.0
    open_count = 0

    for row in engine.store.list_prs(ticket_id):
        pr_id = str(row["pr_id"])
        status = str(row.get("status") or "")
        pr_num = row.get("pr_number")
        if status not in _OPEN_PR_STATUSES or not pr_num:
            continue
        pr = by_id.get(pr_id)
        if pr is None:
            continue
        repo_cfg = engine.cfg.repos.get(pr.repo)
        if repo_cfg is None:
            continue
        open_count += 1
        pr_dir = rdir / pr_id
        pr_dir.mkdir(parents=True, exist_ok=True)
        owner_repo = parse_owner_repo_from_url(str(row.get("pr_url") or ""))

        snap = fetch_pr_watch_snapshot(
            repo_cfg.path,
            gh_bin,
            int(pr_num),
            owner_repo=owner_repo,
            gh_user=repo_cfg.gh_user,
            gh_hostname=repo_cfg.gh_hostname,
        )
        if not snap.get("ok"):
            warn = f"{pr_id} snapshot failed: {snap.get('error')}"
            engine._log(ticket_id, "watch", "warn", warn, pr_id=pr_id)
            actions.append({"pr_id": pr_id, "action": "SNAPSHOT_ERROR", "detail": snap.get("error")})
            continue

        snap_owner_pair = tuple(snap["ownerRepo"]) if snap.get("ownerRepo") else owner_repo
        pr_state = str(snap.get("state") or "").upper()
        if pr_state == "MERGED":
            engine.store.upsert_pr(ticket_id, pr_id, status="MERGED", stage="merged")
            engine._log(ticket_id, "watch", "info", f"PR #{pr_num} merged!", pr_id=pr_id)
            engine._say(pr_id, f"PR #{pr_num} merged!")
            actions.append({"pr_id": pr_id, "action": "MERGED", "pr_number": int(pr_num)})
            open_count = max(0, open_count - 1)
            if engine.cfg.watch.auto_sync_on_merge:
                sync_res = engine.sync_ticket(ticket_id)
                actions.append({"pr_id": pr_id, "action": "AUTO_SYNC", "syncActions": sync_res.get("actions") or []})
            continue
        if pr_state == "CLOSED":
            engine.store.upsert_pr(ticket_id, pr_id, status="CLOSED", stage="closed")
            engine._log(ticket_id, "watch", "info", f"PR #{pr_num} closed without merge", pr_id=pr_id)
            actions.append({"pr_id": pr_id, "action": "CLOSED", "pr_number": int(pr_num)})
            open_count = max(0, open_count - 1)
            continue

        head_sha = str(snap.get("headRefOid") or "")
        base_branch = str(snap.get("baseRefName") or row.get("base_branch") or repo_cfg.base_branch)
        branch_name = str(snap.get("headRefName") or row.get("branch_name") or "")

        # Merge conflict detection
        if snap.get("mergeable") == "CONFLICTING" or snap.get("mergeStateStatus") == "DIRTY":
            if engine.cfg.watch.auto_rebase_on_conflict and branch_name:
                old_up = str(row.get("base_branch") or base_branch)
                ok_rb, rb_msg = rebase_branch_onto(
                    repo_cfg.path,
                    branch_name,
                    base_branch,
                    old_up,
                    engine.store.state_dir,
                    local_only=engine.cfg.factory.local_only,
                    gh_bin=gh_bin,
                    gh_user=repo_cfg.gh_user,
                    gh_hostname=repo_cfg.gh_hostname,
                )
                actions.append({"pr_id": pr_id, "action": "REBASED" if ok_rb else "REBASE_CONFLICT", "detail": rb_msg})
                if not ok_rb:
                    _append_escalation(pr_dir, f"PR #{pr_num} merge conflict", [f"- Auto-rebase failed: {rb_msg}"])
                    escalations.append({"pr_id": pr_id, "reason": "REBASE_CONFLICT", "detail": rb_msg})
            else:
                engine._say(pr_id, f"WARN PR #{pr_num} has merge conflicts (rebase needed)")
                actions.append({"pr_id": pr_id, "action": "MERGE_CONFLICT", "pr_number": int(pr_num)})

        # Collect actionable comments (zero LLM cost for acks & duplicates)
        actionable, ack_skipped = collect_actionable_comments(
            snap,
            ticket_id=ticket_id,
            pr_id=pr_id,
            store=engine.store,
            cfg=engine.cfg.watch,
        )
        if ack_skipped:
            actions.append({"pr_id": pr_id, "action": "ACK_SKIPPED", "count": ack_skipped})

        wstate = engine.store.get_watch_state(ticket_id, pr_id)
        cycles_used = int(wstate.get("llm_cycles") or 0)
        watch_cost = float(wstate.get("watch_cost_usd") or 0.0)
        budget_ok = (
            cycles_used < engine.cfg.watch.max_cycles_per_pr
            and (engine.cfg.watch.max_cost_per_pr_usd <= 0 or watch_cost < engine.cfg.watch.max_cost_per_pr_usd)
        )

        pushed_this_cycle = False
        if actionable:
            if not claude_bin:
                warn = f"{pr_id} has {len(actionable)} comment(s) but claude binary not found"
                engine._log(ticket_id, "watch", "warn", warn, pr_id=pr_id)
                escalations.append({"pr_id": pr_id, "reason": "NO_CLAUDE", "count": len(actionable)})
            elif not budget_ok:
                msg = (
                    f"Watch budget exhausted for {pr_id} (cycles={cycles_used}/{engine.cfg.watch.max_cycles_per_pr}, "
                    f"cost=${watch_cost:.2f}/${engine.cfg.watch.max_cost_per_pr_usd:.2f}); "
                    f"{len(actionable)} comment(s) need human attention."
                )
                _append_escalation(pr_dir, f"Budget exhausted — PR #{pr_num}", [f"- {msg}"])
                engine._log(ticket_id, "watch", "warn", msg, pr_id=pr_id)
                engine._say(pr_id, f"WARN {msg}")
                escalations.append({"pr_id": pr_id, "reason": "BUDGET_EXHAUSTED", "detail": msg})
            else:
                cycle_num = cycles_used + 1
                engine._say(pr_id, f"Triaging {len(actionable)} new review comment(s) on PR #{pr_num} (cycle {cycle_num})...")
                tri_hr = run_claude_headless(
                    build_review_triage_prompt(plan, pr, actionable, design_md=design_md, answers_text=answers_text),
                    repo_cfg.path,
                    claude_bin=claude_bin,
                    model=engine.cfg.factory.model,
                    allowed_tools=["Read", "Grep", "Glob"],
                    mcp_config=None,
                    max_turns=min(engine.cfg.factory.max_turns, 12),
                    max_cost_usd=max(0.3, min(engine.cfg.watch.max_cost_per_pr_usd or 2.0, 2.0)),
                    stall_timeout_sec=engine.cfg.factory.stall_timeout_sec,
                    job_timeout_sec=min(engine.cfg.factory.job_timeout_sec, 420),
                    context_limit_tokens=engine.cfg.factory.context_limit_tokens,
                    env=build_sanitized_env(repo_cfg),
                    transcript_path=pr_dir / f"watch-triage-{cycle_num}.jsonl",
                    max_rate_limit_sleep_sec=engine.cfg.factory.max_rate_limit_sleep_sec,
                    on_event=engine._stream_cb(
                        pr_id, f"watch-triage-{cycle_num}", ticket_id=ticket_id, pr_id=pr_id
                    ),
                )
                cycle_cost += tri_hr.cost_usd
                engine.store.add_cost(ticket_id, pr_id, tri_hr.cost_usd)
                engine.store.update_watch_state(
                    ticket_id,
                    pr_id,
                    add_cycles=1,
                    add_cost_usd=tri_hr.cost_usd,
                    last_head_sha=head_sha,
                )
                cycles_used = cycle_num
                watch_cost += tri_hr.cost_usd

                parsed = extract_json_block(tri_hr.text, expect="dict") if tri_hr.ok else None
                raw_decisions = (parsed.get("decisions") if isinstance(parsed, dict) else None) or []
                by_cid = {str(c["comment_id"]): c for c in actionable}

                fix_decisions: List[Dict[str, Any]] = []
                direct_replies: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                esc_items: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                for dec in raw_decisions:
                    if not isinstance(dec, dict):
                        continue
                    cid = str(dec.get("comment_id") or "")
                    comment = by_cid.get(cid)
                    if comment is None:
                        continue
                    verdict = str(dec.get("verdict") or "ESCALATE").strip().upper()
                    if verdict == "FIX":
                        fix_decisions.append(dec)
                    elif verdict in ("FALSE_POSITIVE", "QUESTION"):
                        direct_replies.append((comment, dec))
                    else:
                        esc_items.append((comment, dec))

                # Phase B: single-writer fix + validate + fail-closed push
                fix_res: Dict[str, Any] = {"ok": False, "pushed": False, "sha": "", "cost_usd": 0.0, "error": ""}
                if fix_decisions:
                    engine._say(pr_id, f"Applying {len(fix_decisions)} validated review fix(es) in isolated worktree...")
                    fix_res = _run_fix_and_validate(
                        engine=engine,
                        ticket_id=ticket_id,
                        pr=pr,
                        repo_cfg=repo_cfg,
                        branch_name=branch_name,
                        base_branch=base_branch,
                        prompt=build_review_fix_prompt(plan, pr, fix_decisions, base_branch),
                        commit_msg=f"fix({ticket_id}): address review feedback on {pr_id}",
                        transcript_path=pr_dir / f"watch-fix-{cycle_num}.jsonl",
                        gh_bin=gh_bin,
                        claude_bin=claude_bin,
                        stage_label=f"watch-fix-{cycle_num}",
                    )
                    f_cost = float(fix_res.get("cost_usd") or 0.0)
                    cycle_cost += f_cost
                    engine.store.add_cost(ticket_id, pr_id, f_cost)
                    engine.store.update_watch_state(ticket_id, pr_id, add_cost_usd=f_cost)
                    watch_cost += f_cost

                    if fix_res.get("pushed"):
                        pushed_this_cycle = True
                        sha_txt = str(fix_res.get("sha") or "")
                        actions.append({"pr_id": pr_id, "action": "REVIEW_FIX_PUSHED", "sha": sha_txt, "count": len(fix_decisions)})
                        for dec in fix_decisions:
                            comment = by_cid[str(dec["comment_id"])]
                            if engine.store.is_comment_handled(ticket_id, pr_id, comment["comment_key"], comment["finding_key"]):
                                continue
                            reply_text = str(dec.get("reply_body") or f"Fixed in `{sha_txt}`: {dec.get('summary') or ''}").strip()
                            if sha_txt and sha_txt not in reply_text:
                                reply_text = f"{reply_text} (commit `{sha_txt}`)"
                            ok_rp, rp_msg = _post_comment_reply(repo_cfg, gh_bin, int(pr_num), comment, reply_text, snap_owner_pair)
                            if ok_rp:
                                engine.store.mark_comment_handled(
                                    ticket_id,
                                    pr_id,
                                    comment["comment_key"],
                                    finding_key=comment["finding_key"],
                                    verdict="FIX",
                                    reply_detail=reply_text,
                                )
                            else:
                                engine._log(ticket_id, "watch", "warn", f"Reply failed for {comment['comment_id']}: {rp_msg}", pr_id=pr_id)
                    else:
                        err_txt = str(fix_res.get("error") or "no changes committed")
                        _append_escalation(
                            pr_dir,
                            f"Review fix validation failed — PR #{pr_num}",
                            [f"- Error: {err_txt}", *(f"- `{d.get('comment_id')}`: {d.get('summary', '')}" for d in fix_decisions)],
                        )
                        engine._say(pr_id, f"WARN Review fix NOT pushed (validation failed): {err_txt}")
                        escalations.append({"pr_id": pr_id, "reason": "FIX_VALIDATION_FAILED", "detail": err_txt})

                # Direct replies for FALSE_POSITIVE / QUESTION
                for comment, dec in direct_replies:
                    if engine.store.is_comment_handled(ticket_id, pr_id, comment["comment_key"], comment["finding_key"]):
                        continue
                    verdict = str(dec.get("verdict") or "QUESTION").upper()
                    reply_text = str(dec.get("reply_body") or dec.get("rationale") or "").strip()
                    if not reply_text:
                        continue
                    ok_rp, rp_msg = _post_comment_reply(repo_cfg, gh_bin, int(pr_num), comment, reply_text, snap_owner_pair)
                    if ok_rp:
                        engine.store.mark_comment_handled(
                            ticket_id,
                            pr_id,
                            comment["comment_key"],
                            finding_key=comment["finding_key"],
                            verdict=verdict,
                            reply_detail=reply_text,
                        )
                        actions.append({"pr_id": pr_id, "action": verdict, "comment_id": comment["comment_id"]})
                    else:
                        engine._log(ticket_id, "watch", "warn", f"Reply failed for {comment['comment_id']}: {rp_msg}", pr_id=pr_id)

                # Human escalations (BETTER_ALTERNATIVE / ESCALATE) — record and stop auto-retrying
                if esc_items:
                    esc_lines: List[str] = []
                    for comment, dec in esc_items:
                        verdict = str(dec.get("verdict") or "ESCALATE").upper()
                        esc_lines.append(
                            f"- **[{verdict}]** `{comment['path'] or 'PR'}` (`{comment['comment_id']}` by {comment['author']}): "
                            f"{dec.get('summary', '')} — {dec.get('rationale', '')}"
                        )
                        engine.store.mark_comment_handled(
                            ticket_id,
                            pr_id,
                            comment["comment_key"],
                            finding_key=comment["finding_key"],
                            verdict=verdict,
                            reply_detail="escalated to watch-escalations.md",
                        )
                        escalations.append({"pr_id": pr_id, "reason": verdict, "comment_id": comment["comment_id"], "summary": dec.get("summary", "")})
                    esc_p = _append_escalation(pr_dir, f"Review escalation — PR #{pr_num}", esc_lines)
                    engine._say(pr_id, f"Escalated {len(esc_items)} comment(s) for human ruling (details: {esc_p})")

        # Required CI failure handling (only if no review fix was pushed this cycle)
        failed_checks = list(snap.get("failedRequiredChecks") or [])
        budget_ok = (
            cycles_used < engine.cfg.watch.max_cycles_per_pr
            and (engine.cfg.watch.max_cost_per_pr_usd <= 0 or watch_cost < engine.cfg.watch.max_cost_per_pr_usd)
        )
        if (
            engine.cfg.watch.handle_ci_failures
            and failed_checks
            and not pushed_this_cycle
            and claude_bin
            and budget_ok
        ):
            ci_fp = f"{head_sha}:" + ",".join(sorted(str(c.get("name") or "") for c in failed_checks))
            if ci_fp != str(wstate.get("last_ci_fingerprint") or ""):
                cycle_num = cycles_used + 1
                engine._say(pr_id, f"Fixing {len(failed_checks)} failing required CI check(s) on PR #{pr_num}...")
                ci_res = _run_fix_and_validate(
                    engine=engine,
                    ticket_id=ticket_id,
                    pr=pr,
                    repo_cfg=repo_cfg,
                    branch_name=branch_name,
                    base_branch=base_branch,
                    prompt=build_ci_fix_prompt(plan, pr, failed_checks, base_branch),
                    commit_msg=f"fix({ticket_id}): fix failing CI checks on {pr_id}",
                    transcript_path=pr_dir / f"watch-ci-fix-{cycle_num}.jsonl",
                    gh_bin=gh_bin,
                    claude_bin=claude_bin,
                    stage_label=f"watch-ci-{cycle_num}",
                )
                c_cost = float(ci_res.get("cost_usd") or 0.0)
                cycle_cost += c_cost
                engine.store.add_cost(ticket_id, pr_id, c_cost)
                engine.store.update_watch_state(
                    ticket_id,
                    pr_id,
                    add_cycles=1,
                    add_cost_usd=c_cost,
                    last_ci_fingerprint=ci_fp,
                    last_head_sha=head_sha,
                )
                if ci_res.get("pushed"):
                    actions.append({"pr_id": pr_id, "action": "CI_FIX_PUSHED", "sha": ci_res.get("sha")})
                else:
                    escalations.append({"pr_id": pr_id, "reason": "CI_FIX_FAILED", "detail": ci_res.get("error")})
                    _append_escalation(pr_dir, f"CI fix failed — PR #{pr_num}", [f"- {ci_res.get('error')}"])

    return {
        "ok": True,
        "ticketId": ticket_id,
        "allDone": open_count == 0,
        "openPrs": open_count,
        "actions": actions,
        "escalations": escalations,
        "costUsd": round(cycle_cost, 4),
    }


def watch_ticket_loop(
    engine: Any,
    ticket_id: str,
    *,
    once: bool = False,
    interval_sec: Optional[int] = None,
    max_polls: int = 0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Poll open PRs for `ticket_id` until merged/closed, `--once`, or `--max-polls`."""
    interval = max(1, int(interval_sec if interval_sec is not None else engine.cfg.watch.poll_interval_sec))
    polls = 0
    total_cost = 0.0
    all_actions: List[Dict[str, Any]] = []
    all_escalations: List[Dict[str, Any]] = []
    last_res: Dict[str, Any] = {"ok": True, "ticketId": ticket_id, "allDone": False, "openPrs": 0}

    try:
        while True:
            polls += 1
            last_res = watch_ticket_once(engine, ticket_id)
            if not last_res.get("ok"):
                return last_res
            total_cost += float(last_res.get("costUsd") or 0.0)
            all_actions.extend(last_res.get("actions") or [])
            all_escalations.extend(last_res.get("escalations") or [])
            if last_res.get("allDone") or once or (max_polls > 0 and polls >= max_polls):
                break
            sleep_fn(interval)
    except KeyboardInterrupt:
        engine._say(ticket_id, "Watch stopped by user.")

    return {
        "ok": True,
        "ticketId": ticket_id,
        "allDone": bool(last_res.get("allDone")),
        "openPrs": int(last_res.get("openPrs") or 0),
        "polls": polls,
        "actions": all_actions,
        "escalations": all_escalations,
        "costUsd": round(total_cost, 4),
    }


__all__ = [
    "build_ci_fix_prompt",
    "build_review_fix_prompt",
    "build_review_triage_prompt",
    "collect_actionable_comments",
    "is_pure_acknowledgment",
    "normalize_finding_key",
    "parse_owner_repo_from_url",
    "watch_ticket_loop",
    "watch_ticket_once",
]
