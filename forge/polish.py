"""Post-implement, pre-verification polish stage: Simplify + Over-Engineering review."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import ForgeConfig, RepoConfig
from .git_ops import commit_all, diff_summary
from .planner import PlanPR, TicketPlan
from .runner import run_claude_headless


def has_overengineering_findings(text: str) -> bool:
    """Return True if the over-engineering review output contains concrete findings."""
    cleaned = re.sub(r"[`*_]", "", (text or "").strip()).strip(" .!\t\r\n").lower()
    if not cleaned:
        return False
    if cleaned in ("no findings", "none", "no over-engineering findings", "no over-engineering"):
        return False
    if cleaned.startswith("no findings") or cleaned.startswith("no over-engineering"):
        return False
    return True


def build_simplify_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    base_ref: str,
    diff_stat: str,
) -> str:
    return "\n".join(
        [
            f"Run a focused code simplification pass on **{pr.id}: {pr.title}** (`{plan.ticket_id}`).",
            f"Scope: strictly the branch diff against `{base_ref}` (`{base_ref}...HEAD`).",
            "",
            "Start by running `git status --short` and `git diff --stat " + f"{base_ref}...HEAD`.",
            "Keep changes strictly behavior-preserving and minimal:",
            "- Clean up dead locals/branches, redundant nesting, duplicated logic within the diff, and readability friction.",
            "- Do NOT change product behavior, public contracts/signatures, migrations, generated files, lockfiles, or unrelated files.",
            "- Do NOT weaken tests, assertions, error handling, or trust-boundary validation.",
            "- If a simplification is risky or requires product judgment, leave the code untouched and note it instead.",
            "- Do NOT run `git commit` or `git push` — `forge` handles git checkpoints deterministically.",
            "- Run at most one focused verification check for touched files if practical.",
            "- Summarize exactly what changed (or reply `No simplification needed.`).",
            "",
            f"## Diff Overview (`{base_ref}...HEAD`)",
            "```",
            diff_stat.strip()[:6000] or "(empty)",
            "```",
        ]
    )


def build_overengineering_review_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    base_ref: str,
    diff_text: str,
) -> str:
    criteria = "\n".join(f"- {c}" for c in pr.acceptance_criteria) or f"- {pr.summary or pr.title}"
    return "\n".join(
        [
            f"Review the branch diff against `{base_ref}` for **over-engineering only** — not correctness or style.",
            "Strict Read-Only Protocol: use Read, Grep, and Glob only. Do NOT edit files or run shell commands.",
            "",
            "Look for code that need not exist:",
            "- New helpers OR inline loops (batching/chunking, concurrency, retries, pagination, provider/DB wrappers) that duplicate an existing shared repo helper — actively Glob/Grep providers/, utils/, lib/, shared/, helpers/, and sibling modules to confirm before finishing.",
            "- Reimplemented standard-library, platform, or framework features.",
            "- New dependencies that a few lines of code would replace.",
            "- Abstractions or wrappers with only a single implementation.",
            "- Config or parameters for values that never vary.",
            "- Handling for cases that cannot occur.",
            "",
            "Do NOT flag:",
            "- Validation at trust boundaries.",
            "- Error handling that prevents data loss.",
            "- Security measures.",
            "- Behavior this PR was explicitly asked to add (listed below) — however, DO flag reinvented loops or wrappers when an existing shared repo helper satisfies the same observable behavior.",
            "",
            f"## Requested Behavior (`{plan.ticket_id}` / `{pr.id}`)",
            criteria,
            "",
            f"## Current Diff (`{base_ref}...HEAD`)",
            "```diff",
            diff_text.strip()[:14000],
            "```",
            "",
            "Return one line per finding — `` `file:line` — what to cut — what replaces it `` — or exact `no findings`.",
        ]
    )


def build_overengineering_apply_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    base_ref: str,
    findings_text: str,
) -> str:
    criteria = "\n".join(f"- {c}" for c in pr.acceptance_criteria) or f"- {pr.summary or pr.title}"
    return "\n".join(
        [
            f"Evaluate and apply safe over-engineering cuts for **{pr.id}: {pr.title}** (`{plan.ticket_id}`).",
            f"Scope: strictly `{base_ref}...HEAD`.",
            "",
            "Rules:",
            "- Apply ONLY safe, behavior-preserving cuts strictly within this PR's diff.",
            "- Replacing an inline loop or local wrapper with an existing shared repo helper that preserves observable behavior is a safe cut.",
            "- Never apply a finding that drops trust-boundary validation, error handling preventing data loss, security measures, or requested behavior.",
            "- Dismiss any unsafe or invalid finding with a one-line reason.",
            "- Do NOT run `git commit` or `git push` — `forge` handles git checkpoints deterministically.",
            "",
            "## Requested Behavior",
            criteria,
            "",
            "## Over-Engineering Findings",
            findings_text.strip()[:8000],
            "",
            "Summarize which findings were applied and which were dismissed (with a one-line reason for each).",
        ]
    )


def run_polish_stage(
    *,
    plan: TicketPlan,
    pr: PlanPR,
    worktree: Path,
    base_ref: str,
    cfg: ForgeConfig,
    repo_cfg: RepoConfig,
    claude_bin: str,
    pr_dir: Path,
    env: Dict[str, str],
    progress: Optional[Callable[[str], None]] = None,
    on_event_factory: Optional[Callable[[str], Optional[Callable[[str], None]]]] = None,
) -> Dict[str, Any]:
    """Run optional Simplify + Over-Engineering passes after implement and before verification."""
    do_simplify = bool(cfg.polish.simplify)
    do_overeng = bool(cfg.polish.overengineering)
    if not do_simplify and not do_overeng:
        return {"ran": False, "cost_usd": 0.0, "warnings": []}

    initial_diff = diff_summary(worktree, base_ref, "HEAD", max_chars=4000)
    if not initial_diff.strip():
        return {"ran": False, "cost_usd": 0.0, "warnings": []}

    def _emit(msg: str) -> None:
        if progress is not None:
            progress(msg)

    model = cfg.polish.model or cfg.factory.model
    total_cost = 0.0
    warnings: List[str] = []
    simplified_committed = False
    had_findings = False
    applied_committed = False
    simplify_path = pr_dir / "simplify.md"
    overeng_path = pr_dir / "overengineering.md"

    # Step 1: Simplify pass (single writer, behavior-preserving)
    if do_simplify:
        simp_log = pr_dir / "simplify.jsonl"
        _emit(f"Polishing: simplifying diff... (details: {simp_log})")
        s_hr = run_claude_headless(
            build_simplify_prompt(plan, pr, base_ref, initial_diff),
            worktree,
            claude_bin=claude_bin,
            model=model,
            allowed_tools=cfg.factory.allowed_tools,
            mcp_config=repo_cfg.mcp_config,
            max_turns=min(cfg.factory.max_turns, 15),
            max_cost_usd=cfg.polish.max_cost_usd,
            stall_timeout_sec=cfg.factory.stall_timeout_sec,
            job_timeout_sec=min(cfg.factory.job_timeout_sec, 360),
            context_limit_tokens=cfg.factory.context_limit_tokens,
            env=env,
            transcript_path=simp_log,
            max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
            on_event=on_event_factory("simplify") if on_event_factory else None,
        )
        total_cost += s_hr.cost_usd
        if s_hr.ok:
            simplify_path.write_text(f"# Simplify — `{pr.id}`\n\n{(s_hr.text or '').strip()}\n", encoding="utf-8")
            committed, _ = commit_all(worktree, f"refactor({plan.ticket_id}): simplify {pr.id}")
            simplified_committed = committed
        else:
            warn = f"simplify failed ({s_hr.failure_kind}): {s_hr.failure_message}"
            warnings.append(warn)
            simplify_path.write_text(f"# Simplify — `{pr.id}`\n\nWARN: {warn}\n", encoding="utf-8")

    # Step 2: Read-only Over-Engineering review on the simplified diff (+ single-writer apply)
    if do_overeng:
        diff_text = diff_summary(worktree, base_ref, "HEAD", max_chars=14000)
        rev_log = pr_dir / "overengineering-review.jsonl"
        _emit(f"Polishing: reviewing for over-engineering... (details: {rev_log})")
        rev_hr = run_claude_headless(
            build_overengineering_review_prompt(plan, pr, base_ref, diff_text),
            worktree,
            claude_bin=claude_bin,
            model=model,
            allowed_tools=["Read", "Grep", "Glob"],
            mcp_config=None,
            max_turns=min(cfg.factory.max_turns, 20),
            max_cost_usd=min(cfg.polish.max_cost_usd, 1.0),
            stall_timeout_sec=cfg.factory.stall_timeout_sec,
            job_timeout_sec=min(cfg.factory.job_timeout_sec, 300),
            context_limit_tokens=cfg.factory.context_limit_tokens,
            env=env,
            transcript_path=rev_log,
            max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
            on_event=on_event_factory("overeng-review") if on_event_factory else None,
        )
        total_cost += rev_hr.cost_usd
        if not rev_hr.ok:
            warn = f"over-engineering review failed ({rev_hr.failure_kind}): {rev_hr.failure_message}"
            warnings.append(warn)
            overeng_path.write_text(f"# Over-Engineering Review — `{pr.id}`\n\nWARN: {warn}\n", encoding="utf-8")
        else:
            findings_txt = (rev_hr.text or "").strip()
            overeng_path.write_text(f"# Over-Engineering Review — `{pr.id}`\n\n{findings_txt}\n", encoding="utf-8")
            if has_overengineering_findings(findings_txt):
                had_findings = True
                app_log = pr_dir / "overengineering-apply.jsonl"
                _emit(f"Polishing: trimming over-engineering... (details: {app_log})")
                app_hr = run_claude_headless(
                    build_overengineering_apply_prompt(plan, pr, base_ref, findings_txt),
                    worktree,
                    claude_bin=claude_bin,
                    model=model,
                    allowed_tools=cfg.factory.allowed_tools,
                    mcp_config=repo_cfg.mcp_config,
                    max_turns=min(cfg.factory.max_turns, 15),
                    max_cost_usd=cfg.polish.max_cost_usd,
                    stall_timeout_sec=cfg.factory.stall_timeout_sec,
                    job_timeout_sec=min(cfg.factory.job_timeout_sec, 360),
                    context_limit_tokens=cfg.factory.context_limit_tokens,
                    env=env,
                    transcript_path=app_log,
                    max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
                    on_event=on_event_factory("overeng-apply") if on_event_factory else None,
                )
                total_cost += app_hr.cost_usd
                if app_hr.ok:
                    with overeng_path.open("a", encoding="utf-8") as fh:
                        fh.write(f"\n## Resolution\n\n{(app_hr.text or '').strip()}\n")
                    committed, _ = commit_all(
                        worktree,
                        f"refactor({plan.ticket_id}): remove over-engineering in {pr.id}",
                    )
                    applied_committed = committed
                else:
                    warn = f"over-engineering apply failed ({app_hr.failure_kind}): {app_hr.failure_message}"
                    warnings.append(warn)

    return {
        "ran": True,
        "simplified": simplified_committed,
        "overeng_findings": had_findings,
        "overeng_applied": applied_committed,
        "cost_usd": round(total_cost, 4),
        "warnings": warnings,
        "simplify_path": str(simplify_path) if do_simplify else "",
        "overeng_path": str(overeng_path) if do_overeng else "",
    }


__all__ = [
    "build_overengineering_apply_prompt",
    "build_overengineering_review_prompt",
    "build_simplify_prompt",
    "has_overengineering_findings",
    "run_polish_stage",
]
