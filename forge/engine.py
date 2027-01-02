"""Deterministic Blueprint state-machine engine for 1-ticket -> multi-PR Forge runs."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import (
    ForgeConfig,
    RepoConfig,
    build_sanitized_env,
    discover_claude_bin,
    discover_gh_bin,
    discover_verigate_bin,
)
from .draft import (
    DRAFT_SECTIONS,
    DraftRound,
    DraftState,
    assess_ticket_clarity,
    format_draft_gate_markdown,
    load_draft_state,
    next_section,
    run_draft_section,
    save_draft_state,
)
from .egm import (
    discover_egm_plugin_dir,
    load_draft_template,
    run_egm_drift_check,
    run_egm_review_and_resolve,
)
from .notify import finalize_ready_and_notify
from .git_ops import (
    branch_exists,
    commit_all,
    create_or_update_draft_pr,
    delete_local_branch,
    diff_summary,
    fetch_base_branch,
    get_pr_state,
    has_origin_remote,
    is_ancestor,
    push_branch,
    rebase_branch_onto,
    retarget_pr_base,
)
from .planner import (
    PlanPR,
    TicketPlan,
    build_implement_prompt,
    build_plan_prompt,
    build_reconcile_plan_prompt,
    build_repair_prompt,
    ready_prs,
    resolve_base_branch,
    same_repo_parent,
    validate_plan,
)
from .polish import run_polish_stage
from .runner import extract_json_block, run_claude_headless
from .sandbox import SandboxError, SandboxHandle, SandboxManager, run_repo_hook
from .store import ForgeStore, safe_slug
from .tracker import TrackerAdapter, is_ticket_url, resolve_ticket_id
from .verifier import rebase_repo_seal, run_verigate_pass, seal_repo_holdouts


_OPEN_PR_STATUSES = ("DRAFT_OPEN", "READY_OPEN")


_DELIVERY_BLOCKER_PREFIXES = (
    "git push failed:",
    "gh auth switch",
    "gh pr",
)


def _is_delivery_only_retry(pr_row: Dict[str, Any], repo_cfg: Optional[RepoConfig]) -> bool:
    """Return True when a PR already passed verification and only failed git push / gh pr."""
    if repo_cfg is None:
        return False
    if pr_row.get("status") not in ("BLOCKED", "FAILED"):
        return False
    if pr_row.get("stage") not in ("blocked", "deliver", "deliver_retry"):
        return False
    if pr_row.get("last_verdict") not in ("VERIGATE PASS", "SKIPPED_NO_VERIGATE"):
        return False
    try:
        blockers = json.loads(pr_row.get("blockers_json") or "[]")
    except json.JSONDecodeError:
        return False
    if not isinstance(blockers, list):
        return False
    if blockers:
        for b in blockers:
            bs = str(b).strip()
            if not bs.startswith(_DELIVERY_BLOCKER_PREFIXES):
                return False
    elif pr_row.get("pr_number") is not None:
        return False
    branch_name = str(pr_row.get("branch_name") or "").strip()
    return bool(branch_name) and branch_exists(repo_cfg.path, branch_name)


def _load_latest_verigate_md(pr_dir: Path) -> str:
    if not pr_dir.is_dir():
        return ""
    best_num = -1
    best_path: Optional[Path] = None
    for p in pr_dir.glob("verigate-pass-*.md"):
        suffix = p.stem.replace("verigate-pass-", "", 1)
        try:
            num = int(suffix)
        except ValueError:
            num = 0
        if num >= best_num:
            best_num = num
            best_path = p
    if best_path is None:
        return ""
    try:
        return best_path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _format_plan_markdown(plan: TicketPlan) -> str:
    lines: List[str] = [
        f"## Forge Plan — `{plan.ticket_id}`: {plan.title}",
        "",
        plan.summary or "",
        "",
        "### PR DAG",
    ]
    by_id = {p.id: p for p in plan.prs}
    for pr in plan.prs:
        parent = same_repo_parent(pr, plan)
        base_note = f"stacked on `{parent.id}`" if parent is not None else "base: default branch"
        deps = f" (depends_on: {', '.join(pr.depends_on)})" if pr.depends_on else ""
        lines.append(f"- **`{pr.id}`** [`{pr.repo}`] {pr.title} — {base_note}{deps}")
    if plan.questions:
        lines.extend(["", "### Open Edge-Case Questions (Please Confirm)"])
        for idx, q in enumerate(plan.questions, start=1):
            lines.append(f"{idx}. {q}")
    return "\n".join(lines).strip()


def _format_pr_body(
    plan: TicketPlan,
    pr: PlanPR,
    base_branch: str,
    *,
    status: str,
    verdict: str,
    code_blockers: Sequence[str],
    majors: Sequence[Dict[str, Any]],
    verigate_md: str,
    cost_usd: float,
    elapsed_sec: float,
    repair_passes: int,
    drift_md: str = "",
) -> str:
    lines: List[str] = [
        f"## {plan.ticket_id} / {pr.id}: {pr.title}",
        "",
        f"- **Status:** `{status}` | **Verigate:** `{verdict}` | **Base:** `{base_branch}`",
        f"- **Repair passes:** {repair_passes} | **Cost:** `${cost_usd:.2f}` | **Elapsed:** `{elapsed_sec:.1f}s`",
        "",
        pr.summary or "",
    ]
    if pr.acceptance_criteria:
        lines.extend(["", "### Acceptance Criteria"])
        for c in pr.acceptance_criteria:
            lines.append(f"- {c}")
    if code_blockers:
        lines.extend(["", "### Remaining Code Blockers (Needs Human)"])
        for b in code_blockers:
            lines.append(f"- {b}")
    if majors:
        lines.extend(["", "### Verified Majors (Surface for Reviewer)"])
        for m in majors:
            lines.append(f"- `{m.get('path', '?')}:{m.get('line', '?')}` — {m.get('summary', '')}")
    if drift_md.strip():
        lines.extend(["", "### Design Drift Check (EGM)", drift_md.strip()])
    if verigate_md:
        lines.extend(["", "<details><summary>Verigate Report</summary>", "", verigate_md, "", "</details>"])
    lines.extend(["", "_Opened automatically by `forge` as a Draft PR. Human review required before merge._"])
    return "\n".join(lines).strip() + "\n"


def _branch_name_for(ticket_id: str, pr_id: str, *, prefix: Optional[str] = "forge") -> str:
    slug = f"{safe_slug(ticket_id).lower()}-{safe_slug(pr_id).lower()}"
    clean_prefix = (prefix or "").strip().strip("/")
    return f"{clean_prefix}/{slug}" if clean_prefix else slug


def _classify_stream_kind(line: str) -> str:
    s = (line or "").lstrip()
    if s.startswith("-> "):
        return "tool"
    if s.startswith("<- "):
        return "tool_result"
    if s.startswith("thinking:"):
        return "thinking"
    if s.startswith("agent:"):
        return "agent"
    if s.startswith("done:"):
        return "result"
    if s.startswith("$ "):
        return "hook_cmd"
    if s.startswith("[stderr]"):
        return "stderr"
    if s.startswith("rate limited") or s.startswith("retry "):
        return "retry"
    return "output"


class ForgeEngine:
    def __init__(
        self,
        cfg: ForgeConfig,
        store: ForgeStore,
        *,
        progress_fn: Optional[Callable[[str], None]] = None,
        verbose: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.tracker = TrackerAdapter(cfg.tracker)
        self.sandboxes = SandboxManager(store, cfg)
        self._progress_fn = progress_fn
        self.verbose = bool(cfg.factory.verbose if verbose is None else verbose)
        self._progress_lock = threading.Lock()

    def _say(self, prefix: str, message: str) -> None:
        if self._progress_fn is None:
            return
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] [{prefix}] {message}"
        with self._progress_lock:
            self._progress_fn(line)

    def _emit_live(
        self,
        ticket_id: str,
        *,
        stage: str,
        kind: str,
        text: str,
        pr_id: Optional[str] = None,
        cost_usd: float = 0.0,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not ticket_id:
            return
        rec: Dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ticket_id": ticket_id,
            "pr_id": pr_id,
            "stage": stage,
            "kind": kind,
            "text": text,
            "cost_usd": round(float(cost_usd), 6),
        }
        if data is not None:
            rec["data"] = data
        try:
            live_path = self.store.run_dir(ticket_id) / "live.jsonl"
            with self._progress_lock:
                with live_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
        except OSError:
            pass

    def _stream_cb(
        self,
        prefix: str,
        stage_label: str = "",
        *,
        ticket_id: Optional[str] = None,
        pr_id: Optional[str] = None,
        live_only_when_quiet: bool = True,
    ) -> Optional[Callable[[str], None]]:
        want_terminal = bool(self.verbose and self._progress_fn is not None)
        want_live = bool(ticket_id and (live_only_when_quiet or want_terminal))
        if not want_terminal and not want_live:
            return None
        tag = f"{prefix}:{stage_label}" if stage_label else prefix

        def _cb(line: str) -> None:
            if want_live and ticket_id:
                self._emit_live(
                    ticket_id,
                    stage=stage_label or prefix,
                    kind=_classify_stream_kind(line),
                    text=line,
                    pr_id=pr_id,
                )
            if want_terminal:
                self._say(tag, f"  {line}")

        return _cb

    def _log(
        self,
        ticket_id: str,
        stage: str,
        kind: str,
        message: str,
        *,
        pr_id: Optional[str] = None,
        cost_usd: float = 0.0,
    ) -> None:
        self.store.add_event(ticket_id, stage, kind, message, pr_id=pr_id, cost_usd=cost_usd)
        self._emit_live(ticket_id, stage=stage, kind=kind, text=message, pr_id=pr_id, cost_usd=cost_usd)

    def _resolve_ticket(self, raw_ticket: str) -> Tuple[str, str]:
        cleaned = (raw_ticket or "").strip()
        source_url = cleaned if is_ticket_url(cleaned) else ""
        ticket_id = resolve_ticket_id(cleaned, url_pattern=self.cfg.tracker.url_pattern)
        return ticket_id, source_url

    def _load_plan(self, ticket_id: str) -> Optional[TicketPlan]:
        run_row = self.store.get_run(ticket_id)
        if not run_row or not run_row.get("plan_json"):
            return None
        try:
            raw = json.loads(run_row["plan_json"])
            return TicketPlan.from_dict(raw, fallback_ticket_id=ticket_id)
        except json.JSONDecodeError:
            return None

    def _resolve_fresh_base_ref(
        self,
        ticket_id: str,
        repo_cfg: RepoConfig,
        base_branch: str,
        *,
        pr_id: Optional[str] = None,
        is_root: bool = True,
    ) -> str:
        """Fetch latest `origin/<base_branch>` for root PRs without mutating main checkout."""
        if not is_root:
            return base_branch
        gh_bin = discover_gh_bin(self.cfg.factory)
        ok_f, resolved_ref, f_msg = fetch_base_branch(
            repo_cfg.path,
            base_branch,
            local_only=self.cfg.factory.local_only,
            gh_bin=gh_bin,
            gh_user=repo_cfg.gh_user,
            gh_hostname=repo_cfg.gh_hostname,
        )
        if ok_f:
            return resolved_ref
        self._log(ticket_id, "fetch", "warn", f"Could not fetch {base_branch}: {f_msg}", pr_id=pr_id)
        self._say(pr_id or ticket_id, f"WARN fetch origin/{base_branch} failed (falling back to local ref): {f_msg}")
        return base_branch

    def _save_plan(self, ticket_id: str, plan: TicketPlan, *, update_pending: bool = False) -> Path:
        rdir = self.store.run_dir(ticket_id)
        plan_path = rdir / "plan.json"
        plan_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8")
        design_md = plan.design_markdown.strip() or _format_plan_markdown(plan)
        (rdir / "design.md").write_text(design_md + "\n", encoding="utf-8")
        self.store.upsert_run(ticket_id, plan_json=json.dumps(plan.to_dict()))
        if update_pending:
            # Clear stale local branches for non-opened/non-merged PRs so reconciled runs start fresh
            for old_row in self.store.list_prs(ticket_id):
                if old_row.get("status") in ("PENDING", "BLOCKED", "FAILED"):
                    old_branch = str(old_row.get("branch_name") or "").strip()
                    old_repo = self.cfg.repos.get(str(old_row.get("repo_name") or ""))
                    if old_branch and old_repo is not None:
                        delete_local_branch(old_repo.path, old_branch)
        for pr in plan.prs:
            existing = self.store.get_pr(ticket_id, pr.id)
            if existing is None or (update_pending and existing.get("status") in ("PENDING", "BLOCKED", "FAILED")):
                self.store.upsert_pr(
                    ticket_id,
                    pr.id,
                    repo_name=pr.repo,
                    title=pr.title,
                    depends_on=pr.depends_on,
                    scope_tag=pr.scope_tag or pr.id,
                    target_files=pr.target_files,
                    summary=pr.summary,
                    branch_name=_branch_name_for(
                        ticket_id,
                        pr.id,
                        prefix=(
                            self.cfg.repos[pr.repo].branch_prefix
                            if self.cfg.repos[pr.repo].branch_prefix is not None
                            else self.cfg.factory.branch_prefix
                        ),
                    ),
                    status="PENDING",
                    stage="planned",
                    last_verdict=None,
                    blockers=[],
                    majors=[],
                    error="",
                )
        if update_pending:
            self.store.prune_pending_prs(ticket_id, [p.id for p in plan.prs])
        return plan_path

    # ------------------------------------------------------------------
    # Phase 1: Intake & Plan (pauses at PAUSED_APPROVAL)
    # ------------------------------------------------------------------

    def run_ticket(
        self,
        ticket_id: str,
        *,
        spec_file: Optional[Path] = None,
        plan_file: Optional[Path] = None,
        dry_run: bool = False,
        auto_approve: bool = False,
        answers: str = "",
        skip_seal: bool = False,
        egm_mode: Optional[str] = None,
        draft: bool = False,
        no_draft: bool = False,
    ) -> Dict[str, Any]:
        if not self.cfg.repos:
            raise ValueError("No [repos.<name>] configured in forge.toml.")

        ticket_id, source_url = self._resolve_ticket(ticket_id)

        eff_egm_mode = (egm_mode or self.cfg.egm.mode or "off").strip().lower()
        if eff_egm_mode not in ("off", "lean", "full"):
            raise ValueError(f"Invalid egm mode: {eff_egm_mode!r} (expected 'off', 'lean', or 'full')")

        self.store.upsert_run(
            ticket_id,
            status="PLANNING",
            config_path=str(self.cfg.config_path or ""),
            spec_path=str(spec_file.resolve()) if spec_file else None,
            error="",
        )
        if source_url:
            self._log(ticket_id, "intake", "info", f"Resolved URL -> {ticket_id}")
            self._say(ticket_id, f"Resolved ticket URL -> {ticket_id}")
        self._log(ticket_id, "intake", "info", f"Starting forge intake for {ticket_id}")
        self._say(ticket_id, f"Fetching ticket {ticket_id}...")

        ticket = self.tracker.fetch(ticket_id)
        if source_url and not ticket.get("url"):
            ticket["url"] = source_url
        rdir = self.store.run_dir(ticket_id)
        (rdir / "ticket.json").write_text(json.dumps(ticket, indent=2) + "\n", encoding="utf-8")

        hydrated = self.tracker.hydrate(ticket_id, work_dir=next(iter(self.cfg.repos.values())).path)
        spec_text = ""
        if spec_file is not None:
            spec_text = spec_file.read_text(encoding="utf-8")

        claude_bin: Optional[str] = None
        if plan_file is not None:
            plan_data = json.loads(plan_file.read_text(encoding="utf-8"))
            plan = TicketPlan.from_dict(plan_data, fallback_ticket_id=ticket_id)
            plan_cost = 0.0
            self._say(ticket_id, f"Loaded plan from {plan_file}")
        else:
            claude_bin = discover_claude_bin(self.cfg.factory)
            first_repo = next(iter(self.cfg.repos.values()))
            extra_dirs = [r.path for r in list(self.cfg.repos.values())[1:] if r.path.is_dir()]
            env = build_sanitized_env(first_repo)

            # Automatic vagueness detection -> enter section-by-section `egm-draft`
            if spec_file is None and not auto_approve:
                trigger_draft = False
                clarity_gaps: List[str] = []
                clarity_cost = 0.0
                if draft:
                    trigger_draft = True
                    clarity_gaps = ["Explicit --draft requested."]
                elif not no_draft and self.cfg.egm.auto_draft == "always":
                    trigger_draft = True
                    clarity_gaps = ["Configured [egm].auto_draft = 'always'."]
                elif not no_draft and self.cfg.egm.auto_draft == "auto" and claude_bin:
                    self._say(ticket_id, f"Checking ticket clarity... (details: {rdir / 'clarity.jsonl'})")
                    cl_res = assess_ticket_clarity(
                        ticket=ticket,
                        repos=self.cfg.repos,
                        hydrated_context=hydrated,
                        cfg=self.cfg,
                        claude_bin=claude_bin,
                        run_dir=rdir,
                        env=env,
                        on_event=self._stream_cb(ticket_id, "clarity", ticket_id=ticket_id),
                    )
                    clarity_cost = float(cl_res.get("cost_usd") or 0.0)
                    self.store.add_cost(ticket_id, None, clarity_cost)
                    self._log(
                        ticket_id,
                        "clarity",
                        "info",
                        f"Clarity gate: {cl_res['clarity']} ({cl_res.get('rationale') or ''})",
                        cost_usd=clarity_cost,
                    )
                    if cl_res.get("warning"):
                        self._say(ticket_id, f"WARN {cl_res['warning']}")
                    if cl_res["clarity"] == "VAGUE":
                        trigger_draft = True
                        clarity_gaps = list(cl_res.get("gaps") or []) + list(cl_res.get("architectural_forks") or [])

                if trigger_draft and claude_bin:
                    d_state = DraftState(
                        ticket_id=ticket_id,
                        ticket_title=str(ticket.get("title") or ticket_id),
                        status="DRAFTING",
                        current_section="overview",
                        clarity_gaps=clarity_gaps,
                        draft_path=str(rdir / "design_draft.md"),
                        egm_mode=eff_egm_mode,
                        dry_run=dry_run,
                        total_cost_usd=clarity_cost,
                    )
                    self._say(ticket_id, f"Ticket needs alignment — starting egm-draft (section: overview)...")
                    d_res = run_draft_section(
                        state=d_state,
                        ticket=ticket,
                        repos=self.cfg.repos,
                        section="overview",
                        hydrated_context=hydrated,
                        cfg=self.cfg,
                        claude_bin=claude_bin,
                        run_dir=rdir,
                        env=env,
                        on_event=self._stream_cb(ticket_id, "draft:overview", ticket_id=ticket_id),
                    )
                    d_cost = float(d_res.get("cost_usd") or 0.0)
                    self.store.add_cost(ticket_id, None, d_cost)
                    if not d_res["ok"]:
                        err_msg = str(d_res.get("error") or "egm-draft failed")
                        self.store.upsert_run(ticket_id, status="FAILED", error=err_msg)
                        self._log(ticket_id, "draft", "error", err_msg, cost_usd=d_cost)
                        return {"ok": False, "ticketId": ticket_id, "status": "FAILED", "error": err_msg}
                    d_state.history.append(
                        DraftRound(round_num=1, section="overview", action="initial", user_input="")
                    )
                    save_draft_state(rdir, d_state)
                    self.store.upsert_run(ticket_id, status="DRAFTING", error="")
                    self._log(ticket_id, "draft", "info", "Started egm-draft; paused at section 'overview'", cost_usd=d_cost)
                    if not dry_run:
                        self.tracker.set_status(ticket_id, "forge-drafting")
                    return {
                        "ok": True,
                        "ticketId": ticket_id,
                        "status": "DRAFTING",
                        "section": d_state.current_section,
                        "draftPath": d_state.draft_path,
                        "draftState": d_state.to_dict(),
                        "draftMarkdown": format_draft_gate_markdown(d_state),
                        "costUsd": round(d_state.total_cost_usd, 4),
                    }

            egm_template = ""
            if eff_egm_mode != "off" and not spec_text.strip():
                plugin_dir = discover_egm_plugin_dir(self.cfg.egm.plugin_dir)
                egm_template = load_draft_template(plugin_dir)
            prompt = build_plan_prompt(
                ticket,
                self.cfg.repos,
                hydrated_context=hydrated,
                spec_text=spec_text,
                egm_template=egm_template,
            )
            if eff_egm_mode != "off":
                msg = (
                    f"Slicing existing spec into multi-PR plan... (details: {rdir / 'plan.jsonl'})"
                    if spec_text.strip()
                    else f"Drafting EGM design doc & multi-PR plan... (details: {rdir / 'plan.jsonl'})"
                )
            else:
                msg = f"Drafting multi-PR plan... (details: {rdir / 'plan.jsonl'})"
            self._say(ticket_id, msg)
            hr = run_claude_headless(
                prompt,
                first_repo.path,
                claude_bin=claude_bin,
                model=self.cfg.factory.model,
                allowed_tools=["Read", "Grep", "Glob"],
                add_dirs=extra_dirs,
                mcp_config=first_repo.mcp_config,
                max_turns=min(self.cfg.factory.max_turns, 20),
                max_cost_usd=self.cfg.factory.max_cost_per_pr_usd,
                stall_timeout_sec=self.cfg.factory.stall_timeout_sec,
                job_timeout_sec=min(self.cfg.factory.job_timeout_sec, 600),
                context_limit_tokens=self.cfg.factory.context_limit_tokens,
                env=env,
                transcript_path=rdir / "plan.jsonl",
                max_rate_limit_sleep_sec=self.cfg.factory.max_rate_limit_sleep_sec,
                on_event=self._stream_cb(ticket_id, "plan", ticket_id=ticket_id),
            )
            plan_cost = hr.cost_usd
            self.store.add_cost(ticket_id, None, plan_cost)
            if not hr.ok:
                err_msg = f"Planner failed ({hr.failure_kind}): {hr.failure_message}"
                self.store.upsert_run(ticket_id, status="FAILED", error=err_msg)
                self._log(ticket_id, "plan", "error", err_msg, cost_usd=plan_cost)
                return {"ok": False, "ticketId": ticket_id, "status": "FAILED", "error": err_msg}
            parsed = extract_json_block(hr.text, expect="dict")
            if not isinstance(parsed, dict):
                err_msg = "Planner did not return valid JSON plan object."
                self.store.upsert_run(ticket_id, status="FAILED", error=err_msg)
                self._log(ticket_id, "plan", "error", err_msg, cost_usd=plan_cost)
                return {"ok": False, "ticketId": ticket_id, "status": "FAILED", "error": err_msg}
            plan = TicketPlan.from_dict(parsed, fallback_ticket_id=ticket_id)

        errors = validate_plan(plan, self.cfg.repos)
        if errors:
            err_msg = "Invalid PR DAG: " + "; ".join(errors)
            self.store.upsert_run(ticket_id, status="FAILED", error=err_msg)
            self._log(ticket_id, "plan", "error", err_msg)
            return {"ok": False, "ticketId": ticket_id, "status": "FAILED", "error": err_msg, "errors": errors}

        egm_summary: Optional[Dict[str, Any]] = None
        if plan_file is None and eff_egm_mode != "off" and claude_bin:
            first_repo = next(iter(self.cfg.repos.values()))
            egm_res = run_egm_review_and_resolve(
                ticket_id=ticket_id,
                plan=plan,
                cfg=self.cfg,
                claude_bin=claude_bin,
                run_dir=rdir,
                used_spec_file=bool(spec_text.strip()),
                env=build_sanitized_env(first_repo),
                mode_override=eff_egm_mode,
                progress_fn=lambda m: self._say(ticket_id, m),
                on_event_factory=lambda lbl: self._stream_cb(ticket_id, f"egm:{lbl}", ticket_id=ticket_id),
            )
            e_cost = float(egm_res.get("cost_usd") or 0.0)
            plan_cost += e_cost
            self.store.add_cost(ticket_id, None, e_cost)
            plan = egm_res["plan"]
            egm_summary = {
                "mode": egm_res.get("mode"),
                "pluginDir": egm_res.get("plugin_dir") or None,
                "reviewCount": egm_res.get("review_count", 0),
                "fixesApplied": egm_res.get("fixes_applied", 0),
                "escalatedCount": egm_res.get("escalated_count", 0),
                "contestedCount": egm_res.get("contested_count", 0),
                "summaryPath": egm_res.get("summary_path"),
                "resolvePath": egm_res.get("resolve_path"),
                "costUsd": e_cost,
                "warnings": egm_res.get("warnings") or [],
            }
            self._log(
                ticket_id,
                "egm_review",
                "info",
                f"EGM {eff_egm_mode}: {egm_summary['reviewCount']} review(s), "
                f"{egm_summary['fixesApplied']} fix(es), {egm_summary['escalatedCount']} escalated, "
                f"{egm_summary['contestedCount']} contested",
                cost_usd=e_cost,
            )
            self._say(
                ticket_id,
                f"EGM {eff_egm_mode} complete: {egm_summary['fixesApplied']} fix(es), "
                f"{egm_summary['escalatedCount']} escalated (${e_cost:.2f}, details: {egm_summary['resolvePath']})",
            )

        plan_path = self._save_plan(ticket_id, plan)
        plan_md = _format_plan_markdown(plan)
        if not dry_run:
            self.tracker.comment(ticket_id, plan_md)
            self.tracker.set_status(ticket_id, "forge-awaiting-approval")

        self.store.upsert_run(ticket_id, status="PAUSED_APPROVAL", error="")
        self._log(ticket_id, "plan", "info", f"Drafted {len(plan.prs)}-PR plan; paused for human approval")
        self._say(
            ticket_id,
            f"Drafted {len(plan.prs)}-PR plan (${plan_cost:.2f}) — saved to {plan_path} (design: {rdir / 'design.md'})",
        )

        if dry_run or not auto_approve:
            result: Dict[str, Any] = {
                "ok": True,
                "ticketId": ticket_id,
                "status": "PAUSED_APPROVAL",
                "planPath": str(plan_path),
                "planMarkdown": plan_md,
                "prCount": len(plan.prs),
                "questions": plan.questions,
                "costUsd": round(plan_cost, 4),
            }
            if egm_summary is not None:
                result["egm"] = egm_summary
            return result
        return self.approve_ticket(ticket_id, answers=answers, skip_seal=skip_seal)

    # ------------------------------------------------------------------
    # Phase 1b: Section-by-section EGM Draft (`forge draft <ticket-id>`)
    # ------------------------------------------------------------------

    def _finalize_draft_to_plan(
        self,
        ticket_id: str,
        state: DraftState,
        ticket: Dict[str, Any],
        hydrated: str,
        *,
        claude_bin: str,
        egm_mode_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        rdir = self.store.run_dir(ticket_id)
        draft_path = Path(state.draft_path) if state.draft_path else (rdir / "design_draft.md")
        final_draft_md = draft_path.read_text(encoding="utf-8") if draft_path.is_file() else ""
        if not final_draft_md.strip():
            return {"ok": False, "ticketId": ticket_id, "status": "DRAFTING", "error": "design_draft.md is empty."}
        (rdir / "design.md").write_text(final_draft_md.rstrip() + "\n", encoding="utf-8")

        first_repo = next(iter(self.cfg.repos.values()))
        extra_dirs = [r.path for r in list(self.cfg.repos.values())[1:] if r.path.is_dir()]
        env = build_sanitized_env(first_repo)
        eff_egm_mode = (egm_mode_override or state.egm_mode or self.cfg.egm.mode or "off").strip().lower()
        if eff_egm_mode not in ("off", "lean", "full"):
            eff_egm_mode = "lean"

        self._say(ticket_id, f"Slicing approved draft into multi-PR plan... (details: {rdir / 'plan.jsonl'})")
        prompt = build_plan_prompt(
            ticket,
            self.cfg.repos,
            hydrated_context=hydrated,
            spec_text=final_draft_md,
            egm_template="",
        )
        hr = run_claude_headless(
            prompt,
            first_repo.path,
            claude_bin=claude_bin,
            model=self.cfg.factory.model,
            allowed_tools=["Read", "Grep", "Glob"],
            add_dirs=extra_dirs,
            mcp_config=first_repo.mcp_config,
            max_turns=min(self.cfg.factory.max_turns, 20),
            max_cost_usd=self.cfg.factory.max_cost_per_pr_usd,
            stall_timeout_sec=self.cfg.factory.stall_timeout_sec,
            job_timeout_sec=min(self.cfg.factory.job_timeout_sec, 600),
            context_limit_tokens=self.cfg.factory.context_limit_tokens,
            env=env,
            transcript_path=rdir / "plan.jsonl",
            max_rate_limit_sleep_sec=self.cfg.factory.max_rate_limit_sleep_sec,
            on_event=self._stream_cb(ticket_id, "plan", ticket_id=ticket_id),
        )
        plan_cost = hr.cost_usd
        state.total_cost_usd = round(state.total_cost_usd + plan_cost, 6)
        self.store.add_cost(ticket_id, None, plan_cost)
        if not hr.ok:
            err_msg = f"Planner failed after draft ({hr.failure_kind}): {hr.failure_message}"
            self.store.upsert_run(ticket_id, status="FAILED", error=err_msg)
            self._log(ticket_id, "plan", "error", err_msg, cost_usd=plan_cost)
            return {"ok": False, "ticketId": ticket_id, "status": "FAILED", "error": err_msg}
        parsed = extract_json_block(hr.text, expect="dict")
        if not isinstance(parsed, dict):
            err_msg = "Planner did not return valid JSON plan object after draft."
            self.store.upsert_run(ticket_id, status="FAILED", error=err_msg)
            self._log(ticket_id, "plan", "error", err_msg, cost_usd=plan_cost)
            return {"ok": False, "ticketId": ticket_id, "status": "FAILED", "error": err_msg}
        plan = TicketPlan.from_dict(parsed, fallback_ticket_id=ticket_id)
        if not plan.design_markdown.strip():
            plan.design_markdown = final_draft_md
        errors = validate_plan(plan, self.cfg.repos)
        if errors:
            err_msg = "Invalid PR DAG: " + "; ".join(errors)
            self.store.upsert_run(ticket_id, status="FAILED", error=err_msg)
            self._log(ticket_id, "plan", "error", err_msg)
            return {"ok": False, "ticketId": ticket_id, "status": "FAILED", "error": err_msg, "errors": errors}

        egm_summary: Optional[Dict[str, Any]] = None
        if eff_egm_mode != "off":
            egm_res = run_egm_review_and_resolve(
                ticket_id=ticket_id,
                plan=plan,
                cfg=self.cfg,
                claude_bin=claude_bin,
                run_dir=rdir,
                used_spec_file=True,
                env=env,
                mode_override=eff_egm_mode,
                progress_fn=lambda m: self._say(ticket_id, m),
                on_event_factory=lambda lbl: self._stream_cb(ticket_id, f"egm:{lbl}", ticket_id=ticket_id),
            )
            e_cost = float(egm_res.get("cost_usd") or 0.0)
            plan_cost += e_cost
            state.total_cost_usd = round(state.total_cost_usd + e_cost, 6)
            self.store.add_cost(ticket_id, None, e_cost)
            plan = egm_res["plan"]
            egm_summary = {
                "mode": egm_res.get("mode"),
                "pluginDir": egm_res.get("plugin_dir") or None,
                "reviewCount": egm_res.get("review_count", 0),
                "fixesApplied": egm_res.get("fixes_applied", 0),
                "escalatedCount": egm_res.get("escalated_count", 0),
                "contestedCount": egm_res.get("contested_count", 0),
                "summaryPath": egm_res.get("summary_path"),
                "resolvePath": egm_res.get("resolve_path"),
                "costUsd": e_cost,
                "warnings": egm_res.get("warnings") or [],
            }
            self._log(
                ticket_id,
                "egm_review",
                "info",
                f"EGM {eff_egm_mode}: {egm_summary['reviewCount']} review(s), "
                f"{egm_summary['fixesApplied']} fix(es), {egm_summary['escalatedCount']} escalated",
                cost_usd=e_cost,
            )

        state.status = "COMPLETED"
        state.completed_sections = list(DRAFT_SECTIONS)
        save_draft_state(rdir, state)
        plan_path = self._save_plan(ticket_id, plan)
        plan_md = _format_plan_markdown(plan)
        if not state.dry_run:
            self.tracker.comment(ticket_id, plan_md)
            self.tracker.set_status(ticket_id, "forge-awaiting-approval")
        self.store.upsert_run(ticket_id, status="PAUSED_APPROVAL", spec_path=str(rdir / "design.md"), error="")
        self._log(ticket_id, "plan", "info", f"Finalized egm-draft into {len(plan.prs)}-PR plan; paused for approval")
        self._say(ticket_id, f"Draft finalized into {len(plan.prs)}-PR plan — saved to {plan_path}")
        res: Dict[str, Any] = {
            "ok": True,
            "ticketId": ticket_id,
            "status": "PAUSED_APPROVAL",
            "planPath": str(plan_path),
            "planMarkdown": plan_md,
            "prCount": len(plan.prs),
            "questions": plan.questions,
            "draftPath": state.draft_path,
            "costUsd": round(state.total_cost_usd, 4),
        }
        if egm_summary is not None:
            res["egm"] = egm_summary
        return res

    def draft_ticket(
        self,
        ticket_id: str,
        *,
        approve: bool = False,
        revise: str = "",
        choose: str = "",
        notes: str = "",
        notes_file: Optional[Path] = None,
        finish: bool = False,
        egm_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        ticket_id, _ = self._resolve_ticket(ticket_id)
        rdir = self.store.run_dir(ticket_id)
        state = load_draft_state(rdir)
        if state is None:
            return {"ok": False, "ticketId": ticket_id, "error": f"No active draft found for {ticket_id}."}

        # Inspect mode
        if not (approve or revise.strip() or choose.strip() or finish):
            return {
                "ok": True,
                "ticketId": ticket_id,
                "status": state.status,
                "section": state.current_section,
                "draftPath": state.draft_path,
                "draftState": state.to_dict(),
                "draftMarkdown": format_draft_gate_markdown(state),
                "costUsd": round(state.total_cost_usd, 4),
            }

        if state.status == "COMPLETED":
            return {"ok": False, "ticketId": ticket_id, "status": "COMPLETED", "error": f"Draft for {ticket_id} is already finalized."}

        claude_bin = discover_claude_bin(self.cfg.factory)
        if not claude_bin:
            return {"ok": False, "ticketId": ticket_id, "error": "`claude` CLI not found."}

        ticket_path = rdir / "ticket.json"
        if ticket_path.is_file():
            ticket = json.loads(ticket_path.read_text(encoding="utf-8"))
        else:
            ticket = self.tracker.fetch(ticket_id)
        first_repo = next(iter(self.cfg.repos.values()))
        env = build_sanitized_env(first_repo)
        hydrated = self.tracker.hydrate(ticket_id, work_dir=first_repo.path)

        feedback_parts: List[str] = []
        if choose.strip():
            feedback_parts.append(f"Selected option(s): {choose.strip()}")
        if revise.strip():
            feedback_parts.append(revise.strip())
        if notes.strip():
            feedback_parts.append(notes.strip())
        if notes_file is not None and notes_file.is_file():
            nf_txt = notes_file.read_text(encoding="utf-8").strip()
            if nf_txt:
                feedback_parts.append(nf_txt)
        combined_feedback = "\n\n".join(feedback_parts).strip()

        if finish:
            state.history.append(
                DraftRound(round_num=len(state.history) + 1, section=state.current_section, action="finish", user_input=combined_feedback)
            )
            self._say(ticket_id, f"Finishing remaining egm-draft sections from '{state.current_section}'...")
            d_res = run_draft_section(
                state=state,
                ticket=ticket,
                repos=self.cfg.repos,
                section=state.current_section,
                hydrated_context=hydrated,
                cfg=self.cfg,
                claude_bin=claude_bin,
                run_dir=rdir,
                env=env,
                revision_feedback=combined_feedback,
                finish_remaining=True,
                on_event=self._stream_cb(ticket_id, "draft:finish", ticket_id=ticket_id),
            )
            d_cost = float(d_res.get("cost_usd") or 0.0)
            self.store.add_cost(ticket_id, None, d_cost)
            if not d_res["ok"]:
                return {"ok": False, "ticketId": ticket_id, "status": "DRAFTING", "error": d_res.get("error")}
            return self._finalize_draft_to_plan(
                ticket_id, state, ticket, hydrated, claude_bin=claude_bin, egm_mode_override=egm_mode
            )

        if revise.strip() or (choose.strip() and not approve):
            state.history.append(
                DraftRound(round_num=len(state.history) + 1, section=state.current_section, action="revise", user_input=combined_feedback)
            )
            self._say(ticket_id, f"Revising egm-draft section '{state.current_section}'...")
            d_res = run_draft_section(
                state=state,
                ticket=ticket,
                repos=self.cfg.repos,
                section=state.current_section,
                hydrated_context=hydrated,
                cfg=self.cfg,
                claude_bin=claude_bin,
                run_dir=rdir,
                env=env,
                revision_feedback=combined_feedback,
                on_event=self._stream_cb(ticket_id, f"draft:{state.current_section}", ticket_id=ticket_id),
            )
            d_cost = float(d_res.get("cost_usd") or 0.0)
            self.store.add_cost(ticket_id, None, d_cost)
            if not d_res["ok"]:
                return {"ok": False, "ticketId": ticket_id, "status": "DRAFTING", "error": d_res.get("error")}
            self._log(ticket_id, "draft", "info", f"Revised section '{state.current_section}'", cost_usd=d_cost)
            return {
                "ok": True,
                "ticketId": ticket_id,
                "status": "DRAFTING",
                "section": state.current_section,
                "draftPath": state.draft_path,
                "draftState": state.to_dict(),
                "draftMarkdown": format_draft_gate_markdown(state),
                "costUsd": round(state.total_cost_usd, 4),
            }

        # Approve current section and advance (or finalize after `implementation`)
        approved_sec = state.current_section
        if approved_sec not in state.completed_sections:
            state.completed_sections.append(approved_sec)
        state.history.append(
            DraftRound(round_num=len(state.history) + 1, section=approved_sec, action="approve", user_input=combined_feedback)
        )
        nxt = next_section(approved_sec)
        if nxt is None:
            save_draft_state(rdir, state)
            self._log(ticket_id, "draft", "info", f"Approved final section '{approved_sec}'; slicing plan")
            return self._finalize_draft_to_plan(
                ticket_id, state, ticket, hydrated, claude_bin=claude_bin, egm_mode_override=egm_mode
            )

        state.current_section = nxt
        self._say(ticket_id, f"Approved '{approved_sec}' — drafting '{nxt}'...")
        d_res = run_draft_section(
            state=state,
            ticket=ticket,
            repos=self.cfg.repos,
            section=nxt,
            hydrated_context=hydrated,
            cfg=self.cfg,
            claude_bin=claude_bin,
            run_dir=rdir,
            env=env,
            revision_feedback=combined_feedback,
            on_event=self._stream_cb(ticket_id, f"draft:{nxt}", ticket_id=ticket_id),
        )
        d_cost = float(d_res.get("cost_usd") or 0.0)
        self.store.add_cost(ticket_id, None, d_cost)
        if not d_res["ok"]:
            return {"ok": False, "ticketId": ticket_id, "status": "DRAFTING", "error": d_res.get("error")}
        self._log(ticket_id, "draft", "info", f"Approved '{approved_sec}', paused at '{nxt}'", cost_usd=d_cost)
        return {
            "ok": True,
            "ticketId": ticket_id,
            "status": "DRAFTING",
            "section": state.current_section,
            "draftPath": state.draft_path,
            "draftState": state.to_dict(),
            "draftMarkdown": format_draft_gate_markdown(state),
            "costUsd": round(state.total_cost_usd, 4),
        }

    # ------------------------------------------------------------------
    # Phase 2: Approve -> Seal Holdouts -> Parallel Multi-PR Execution
    # ------------------------------------------------------------------

    def approve_ticket(
        self,
        ticket_id: str,
        *,
        answers: str = "",
        answers_file: Optional[Path] = None,
        skip_seal: bool = False,
        no_reconcile: bool = False,
        yes: bool = False,
    ) -> Dict[str, Any]:
        ticket_id, _ = self._resolve_ticket(ticket_id)
        run_row = self.store.get_run(ticket_id)
        if run_row is None:
            return {"ok": False, "ticketId": ticket_id, "error": f"Unknown ticket run: {ticket_id}"}
        if run_row.get("status") == "DRAFTING":
            return {
                "ok": False,
                "ticketId": ticket_id,
                "status": "DRAFTING",
                "error": (
                    f"Ticket {ticket_id} is still in EGM draft mode. "
                    f"Complete drafting with `forge draft {ticket_id} --approve` (or `--finish`) first."
                ),
            }
        rdir = self.store.run_dir(ticket_id)
        plan_path = rdir / "plan.json"
        if plan_path.is_file():
            # Allow user to have edited plan.json on disk while paused
            plan = TicketPlan.from_dict(json.loads(plan_path.read_text(encoding="utf-8")), fallback_ticket_id=ticket_id)
            errs = validate_plan(plan, self.cfg.repos)
            if errs:
                return {"ok": False, "ticketId": ticket_id, "status": "FAILED", "error": "; ".join(errs)}
            self._save_plan(ticket_id, plan)
        else:
            plan = self._load_plan(ticket_id)
            if plan is None:
                return {"ok": False, "ticketId": ticket_id, "error": "No saved plan found."}

        eff_answers = answers.strip()
        if answers_file is not None and answers_file.is_file():
            file_txt = answers_file.read_text(encoding="utf-8").strip()
            eff_answers = (eff_answers + "\n\n" + file_txt).strip() if eff_answers else file_txt
        if eff_answers:
            (rdir / "answers.md").write_text(eff_answers + "\n", encoding="utf-8")

        verigate_bin = discover_verigate_bin(self.cfg.factory)
        claude_bin = discover_claude_bin(self.cfg.factory)

        # Reconcile plan.json & design.md against human answers before sealing/coding
        old_pr_ids = [p.id for p in plan.prs]
        old_targets = {f for p in plan.prs for f in p.target_files}
        if eff_answers and not no_reconcile and claude_bin:
            self.store.upsert_run(ticket_id, status="RECONCILING", answers_text=eff_answers, error="")
            self._log(ticket_id, "reconcile", "info", "Reconciling plan with human answers")
            reconcile_log = rdir / "reconcile-plan.jsonl"
            self._say(ticket_id, f"Reconciling plan with your answers... (details: {reconcile_log})")
            first_repo = next(iter(self.cfg.repos.values()))
            extra_dirs = [r.path for r in list(self.cfg.repos.values())[1:] if r.path.is_dir()]
            rec_hr = run_claude_headless(
                build_reconcile_plan_prompt(plan, eff_answers, self.cfg.repos),
                first_repo.path,
                claude_bin=claude_bin,
                model=self.cfg.factory.model,
                allowed_tools=["Read", "Grep", "Glob"],
                add_dirs=extra_dirs,
                mcp_config=first_repo.mcp_config,
                max_turns=min(self.cfg.factory.max_turns, 12),
                max_cost_usd=min(self.cfg.factory.max_cost_per_pr_usd, 3.0),
                stall_timeout_sec=self.cfg.factory.stall_timeout_sec,
                job_timeout_sec=min(self.cfg.factory.job_timeout_sec, 600),
                context_limit_tokens=self.cfg.factory.context_limit_tokens,
                env=build_sanitized_env(first_repo),
                transcript_path=reconcile_log,
                max_rate_limit_sleep_sec=self.cfg.factory.max_rate_limit_sleep_sec,
                on_event=self._stream_cb(ticket_id, "reconcile", ticket_id=ticket_id),
            )
            self.store.add_cost(ticket_id, None, rec_hr.cost_usd)
            reconciled = False
            if rec_hr.ok:
                parsed = extract_json_block(rec_hr.text, expect="dict")
                if isinstance(parsed, dict):
                    cand_plan = TicketPlan.from_dict(parsed, fallback_ticket_id=ticket_id)
                    cand_errs = validate_plan(cand_plan, self.cfg.repos)
                    if not cand_errs:
                        plan = cand_plan
                        self._save_plan(ticket_id, plan, update_pending=True)
                        reconciled = True
                        pr_list = ", ".join(f"{p.id} ({p.repo})" for p in plan.prs)
                        self._log(
                            ticket_id,
                            "reconcile",
                            "info",
                            f"Reconciled plan: {len(plan.prs)} PR(s) [{pr_list}]",
                            cost_usd=rec_hr.cost_usd,
                        )
                        self._say(
                            ticket_id,
                            f"Plan reconciled: {len(plan.prs)} PR(s) [{pr_list}] (${rec_hr.cost_usd:.2f}, details: {rdir / 'plan.json'})",
                        )
            if reconciled:
                new_targets = {f for p in plan.prs for f in p.target_files}
                added_scope = ([p.id for p in plan.prs] != old_pr_ids) or bool(new_targets - old_targets)
                if added_scope and self.cfg.egm.mode != "off" and claude_bin:
                    first_repo = next(iter(self.cfg.repos.values()))
                    egm_rec = run_egm_review_and_resolve(
                        ticket_id=ticket_id,
                        plan=plan,
                        cfg=self.cfg,
                        claude_bin=claude_bin,
                        run_dir=rdir,
                        used_spec_file=True,
                        env=build_sanitized_env(first_repo),
                        mode_override="lean",
                        reviewers_override=("codebase_details", "zoom_out"),
                        artifact_prefix="egm-reconcile",
                        progress_fn=lambda m: self._say(ticket_id, m),
                        on_event_factory=lambda lbl: self._stream_cb(
                            ticket_id, f"egm-reconcile:{lbl}", ticket_id=ticket_id
                        ),
                    )
                    er_cost = float(egm_rec.get("cost_usd") or 0.0)
                    self.store.add_cost(ticket_id, None, er_cost)
                    plan = egm_rec["plan"]
                    self._save_plan(ticket_id, plan, update_pending=True)
                    self._log(
                        ticket_id,
                        "egm_reconcile",
                        "info",
                        f"Post-reconcile reuse audit: {egm_rec.get('review_count', 0)} review(s), "
                        f"{egm_rec.get('fixes_applied', 0)} fix(es), {egm_rec.get('escalated_count', 0)} escalated",
                        cost_usd=er_cost,
                    )
                    self._say(
                        ticket_id,
                        f"Post-reconcile reuse audit complete: {egm_rec.get('fixes_applied', 0)} fix(es) "
                        f"(${er_cost:.2f}, details: {egm_rec.get('resolve_path')})",
                    )
                scope_changed = ([p.id for p in plan.prs] != old_pr_ids) or bool(plan.questions)
                if scope_changed and not yes:
                    self.store.upsert_run(ticket_id, status="PAUSED_APPROVAL", answers_text=eff_answers, error="")
                    self._log(
                        ticket_id,
                        "reconcile",
                        "info",
                        f"Scope changed ({len(old_pr_ids)} -> {len(plan.prs)} PR(s)); paused for confirmation before sealing",
                    )
                    self._say(
                        ticket_id,
                        f"Reconciled plan changed scope ({len(old_pr_ids)} -> {len(plan.prs)} PR(s)); pausing for confirmation before sealing.",
                    )
                    return {
                        "ok": True,
                        "ticketId": ticket_id,
                        "status": "PAUSED_APPROVAL",
                        "scopeChanged": True,
                        "planPath": str(rdir / "plan.json"),
                        "planMarkdown": _format_plan_markdown(plan),
                        "prCount": len(plan.prs),
                        "questions": plan.questions,
                    }
            else:
                self._log(
                    ticket_id,
                    "reconcile",
                    "warn",
                    f"Plan reconciliation skipped/fallback (keeping draft plan): {rec_hr.failure_message or 'invalid JSON/DAG'}",
                    cost_usd=rec_hr.cost_usd,
                )
                self._say(
                    ticket_id,
                    f"WARN Plan reconciliation fell back to draft plan (details: {reconcile_log})",
                )

        # Seal holdouts once per repo in the plan (unless skipped)
        seal_status: Dict[str, bool] = {}
        self.store.upsert_run(ticket_id, status="SEALING", answers_text=eff_answers, error="")
        self.tracker.set_status(ticket_id, "forge-running")
        if not skip_seal and verigate_bin and claude_bin:
            spec_for_seal = rdir / "design_with_answers.md"
            design_body = plan.design_markdown.strip() or _format_plan_markdown(plan)
            if eff_answers:
                design_body += "\n\n## Confirmed Human Decisions\n" + eff_answers
            spec_for_seal.write_text(design_body + "\n", encoding="utf-8")

            prs_by_repo: Dict[str, List[PlanPR]] = {}
            for p in plan.prs:
                prs_by_repo.setdefault(p.repo, []).append(p)
            for rname, r_prs in prs_by_repo.items():
                rcfg = self.cfg.repos[rname]
                seal_base_ref = self._resolve_fresh_base_ref(ticket_id, rcfg, rcfg.base_branch, is_root=True)
                seal_log = rdir / f"seal-{rname}.jsonl"
                self._log(ticket_id, "seal", "info", f"Starting holdout seal for {rname} (base={seal_base_ref})")
                self._say(ticket_id, f"Sealing Verigate holdouts for {rname}... (details: {seal_log})")
                s_res = seal_repo_holdouts(
                    repo_cfg=rcfg,
                    prs_for_repo=r_prs,
                    spec_file=spec_for_seal,
                    verigate_bin=verigate_bin,
                    claude_bin=claude_bin,
                    cfg=self.cfg,
                    env=build_sanitized_env(rcfg),
                    run_dir=rdir,
                    base_ref=seal_base_ref,
                    on_event=self._stream_cb(ticket_id, f"seal:{rname}", ticket_id=ticket_id),
                )
                s_cost = float(s_res.get("cost_usd") or 0.0)
                self.store.add_cost(ticket_id, None, s_cost)
                seal_status[rname] = bool(s_res.get("sealed"))
                self._log(
                    ticket_id,
                    "seal",
                    "info" if s_res.get("ok") else "warn",
                    f"Holdout seal for `{rname}`: sealed={seal_status[rname]} {s_res.get('error', '')}".strip(),
                    cost_usd=s_cost,
                )
                if seal_status[rname]:
                    self._say(ticket_id, f"Holdouts sealed for {rname} (${s_cost:.2f})")
                else:
                    self._say(
                        ticket_id,
                        f"WARN Holdout seal failed for {rname}: {s_res.get('error') or 'unsealed'} (details: {seal_log})",
                    )
            (rdir / "seals.json").write_text(json.dumps(seal_status, indent=2) + "\n", encoding="utf-8")
        else:
            self._log(ticket_id, "seal", "info", "Skipped holdout sealing (skip_seal or missing binary)")

        self.store.upsert_run(ticket_id, status="RUNNING", answers_text=eff_answers, error="")
        return self._execute_dag(ticket_id, plan, eff_answers, seal_status)

    def resume_ticket(self, ticket_id: str) -> Dict[str, Any]:
        ticket_id, _ = self._resolve_ticket(ticket_id)
        run_row = self.store.get_run(ticket_id)
        if run_row is None:
            return {"ok": False, "ticketId": ticket_id, "error": f"Unknown ticket run: {ticket_id}"}
        if run_row.get("status") == "PAUSED_APPROVAL":
            return {
                "ok": False,
                "ticketId": ticket_id,
                "status": "PAUSED_APPROVAL",
                "error": f"Run is awaiting approval. Use `forge approve {ticket_id}` first.",
            }
        plan = self._load_plan(ticket_id)
        if plan is None:
            return {"ok": False, "ticketId": ticket_id, "error": "No saved plan found."}
        rdir = self.store.run_dir(ticket_id)
        seal_status: Dict[str, bool] = {}
        seals_p = rdir / "seals.json"
        if seals_p.is_file():
            try:
                seal_status = json.loads(seals_p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                seal_status = {}
        for pr_row in self.store.list_prs(ticket_id):
            repo_cfg = self.cfg.repos.get(str(pr_row.get("repo_name") or ""))
            if _is_delivery_only_retry(pr_row, repo_cfg):
                self.store.upsert_pr(ticket_id, pr_row["pr_id"], status="PENDING", stage="deliver_retry", error="")
            elif pr_row["status"] in ("BLOCKED", "FAILED", "RUNNING"):
                self.store.upsert_pr(ticket_id, pr_row["pr_id"], status="PENDING", stage="queued", error="")
        self.store.upsert_run(ticket_id, status="RUNNING", error="")
        return self._execute_dag(ticket_id, plan, str(run_row.get("answers_text") or ""), seal_status)

    def _execute_dag(
        self,
        ticket_id: str,
        plan: TicketPlan,
        answers_text: str,
        seal_status: Dict[str, bool],
    ) -> Dict[str, Any]:
        max_workers = max(1, self.cfg.factory.max_parallel_slots)
        in_flight: Dict[Future[Dict[str, Any]], str] = {}

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while True:
                pr_rows = {r["pr_id"]: r for r in self.store.list_prs(ticket_id)}
                statuses = {pid: str(r["status"]) for pid, r in pr_rows.items()}
                branch_map = {pid: str(r["branch_name"]) for pid, r in pr_rows.items() if r.get("branch_name")}

                launchable = ready_prs(plan, statuses, stacked_mode=self.cfg.factory.stacked_mode)
                for pr in launchable:
                    if pr.id in in_flight.values():
                        continue
                    if len(in_flight) >= max_workers:
                        break
                    base_branch = resolve_base_branch(pr, plan, self.cfg.repos, branch_map)
                    existing_row = pr_rows.get(pr.id) or {}
                    delivery_only = existing_row.get("stage") == "deliver_retry"
                    self.store.upsert_pr(
                        ticket_id,
                        pr.id,
                        status="RUNNING",
                        stage="deliver" if delivery_only else "sandbox_up",
                        base_branch=base_branch,
                    )
                    fut = pool.submit(
                        self._execute_single_pr,
                        ticket_id,
                        plan,
                        pr,
                        base_branch,
                        answers_text,
                        bool(seal_status.get(pr.repo, False)),
                        delivery_only,
                        existing_row,
                    )
                    in_flight[fut] = pr.id

                if not in_flight:
                    break
                done, _pending = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    pid = in_flight.pop(fut)
                    try:
                        fut.result()
                    except Exception as exc:
                        self.store.upsert_pr(ticket_id, pid, status="FAILED", stage="error", error=str(exc))
                        self._log(ticket_id, "error", "error", f"{pid} crashed: {exc}", pr_id=pid)

        final_rows = self.store.list_prs(ticket_id)
        all_ok = all(r["status"] in ("DRAFT_OPEN", "READY_OPEN", "MERGED") for r in final_rows)
        any_blocked = any(r["status"] in ("BLOCKED", "FAILED") for r in final_rows)
        run_status = "COMPLETED" if all_ok else ("BLOCKED" if any_blocked else "PAUSED_APPROVAL")
        run_row = self.store.upsert_run(ticket_id, status=run_status, error="")
        total_cost = float(run_row.get("total_cost_usd") or 0.0)

        summary_lines = [
            f"[forge] {ticket_id} {run_status.lower()} — {len(final_rows)} PR(s) (${total_cost:.2f} total):",
        ]
        for r in final_rows:
            pr_ref = f"PR #{r['pr_number']}" if r.get("pr_number") else (r.get("branch_name") or r["pr_id"])
            majors_cnt = len(json.loads(r.get("majors_json") or "[]"))
            summary_lines.append(
                f"- `{r['pr_id']}` [{r['repo_name']}]: {pr_ref} (base: `{r.get('base_branch') or '?'}`) "
                f"| `{r['status']}` | `{r.get('last_verdict') or '-'}` | {majors_cnt} Major(s) | ${float(r.get('cost_usd') or 0.0):.2f}"
            )
        rdir = self.store.run_dir(ticket_id)
        summary_lines.append(f"Details & logs: {rdir} (or run: forge logs {ticket_id})")
        summary_md = "\n".join(summary_lines)
        self.tracker.comment(ticket_id, summary_md)
        self.tracker.set_status(ticket_id, "forge-done" if all_ok else "forge-needs-human")
        return {
            "ok": all_ok,
            "ticketId": ticket_id,
            "status": run_status,
            "totalCostUsd": round(total_cost, 4),
            "runDir": str(rdir),
            "prs": final_rows,
            "summaryMarkdown": summary_md,
        }

    def _execute_single_pr(
        self,
        ticket_id: str,
        plan: TicketPlan,
        pr: PlanPR,
        base_branch: str,
        answers_text: str,
        has_seal: bool,
        delivery_only: bool = False,
        prior_row: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        repo_cfg = self.cfg.repos[pr.repo]
        eff_prefix = (
            repo_cfg.branch_prefix
            if repo_cfg.branch_prefix is not None
            else self.cfg.factory.branch_prefix
        )
        prior_branch = str((prior_row or {}).get("branch_name") or "").strip()
        if delivery_only and prior_branch:
            branch_name = prior_branch
        else:
            branch_name = _branch_name_for(ticket_id, pr.id, prefix=eff_prefix)
            self.store.upsert_pr(ticket_id, pr.id, branch_name=branch_name)
        pr_dir = self.store.run_dir(ticket_id) / pr.id
        pr_dir.mkdir(parents=True, exist_ok=True)
        claude_bin = discover_claude_bin(self.cfg.factory)
        verigate_bin = discover_verigate_bin(self.cfg.factory)
        gh_bin = discover_gh_bin(self.cfg.factory)
        pr_cost = 0.0

        handle: Optional[SandboxHandle] = None
        try:
            if delivery_only:
                final_verdict = str((prior_row or {}).get("last_verdict") or "VERIGATE PASS")
                try:
                    final_majors = list(json.loads((prior_row or {}).get("majors_json") or "[]"))
                except json.JSONDecodeError:
                    final_majors = []
                repairs_used = int((prior_row or {}).get("repair_pass") or 0)
                final_md = _load_latest_verigate_md(pr_dir)
                final_blockers: List[str] = []
                passed_all = True
                self._log(
                    ticket_id,
                    "deliver",
                    "info",
                    f"Already verified ({final_verdict}); retrying push & Draft PR for {branch_name}",
                    pr_id=pr.id,
                )
                self._say(pr.id, f"Already verified ({final_verdict}); retrying push & Draft PR for {branch_name}...")
            else:
                is_root = same_repo_parent(pr, plan) is None
                base_ref = self._resolve_fresh_base_ref(ticket_id, repo_cfg, base_branch, pr_id=pr.id, is_root=is_root)
                handle = self.sandboxes.open_sandbox(
                    ticket_id,
                    pr.id,
                    repo_cfg,
                    branch_name,
                    base_branch,
                    base_ref=base_ref,
                    on_output=self._stream_cb(
                        pr.id, "setup", ticket_id=ticket_id, pr_id=pr.id, live_only_when_quiet=False
                    ),
                )
                self._log(ticket_id, "sandbox_up", "info", f"Opened slot-{handle.slot_id} ({branch_name} off {base_ref})", pr_id=pr.id)
                self._say(pr.id, f"Opening worktree {branch_name} off {base_ref} (slot-{handle.slot_id})")

                parent_diff = ""
                if not is_root:
                    parent_base = repo_cfg.base_branch
                    parent_diff = diff_summary(repo_cfg.path, parent_base, base_branch)

                # 1. Implement node (agentic, bounded)
                impl_log = pr_dir / "implement.jsonl"
                self.store.upsert_pr(ticket_id, pr.id, stage="implement")
                self._log(ticket_id, "implement", "info", f"Starting implementation for {pr.id}", pr_id=pr.id)
                self._say(pr.id, f"Implementing... (details: {impl_log})")
                impl_hr = run_claude_headless(
                    build_implement_prompt(plan, pr, answers_text, base_branch, parent_diff=parent_diff),
                    handle.worktree_path,
                    claude_bin=claude_bin,
                    model=self.cfg.factory.model,
                    allowed_tools=self.cfg.factory.allowed_tools,
                    mcp_config=repo_cfg.mcp_config,
                    max_turns=self.cfg.factory.max_turns,
                    max_cost_usd=self.cfg.factory.max_cost_per_pr_usd,
                    stall_timeout_sec=self.cfg.factory.stall_timeout_sec,
                    job_timeout_sec=self.cfg.factory.job_timeout_sec,
                    context_limit_tokens=self.cfg.factory.context_limit_tokens,
                    env=handle.env,
                    transcript_path=impl_log,
                    max_rate_limit_sleep_sec=self.cfg.factory.max_rate_limit_sleep_sec,
                    on_event=self._stream_cb(pr.id, "impl", ticket_id=ticket_id, pr_id=pr.id),
                )
                pr_cost += impl_hr.cost_usd
                self.store.add_cost(ticket_id, pr.id, impl_hr.cost_usd)
                if not impl_hr.ok:
                    err_msg = f"Implement failed ({impl_hr.failure_kind}): {impl_hr.failure_message}"
                    self.store.upsert_pr(ticket_id, pr.id, status="BLOCKED", stage="implement", error=err_msg, last_verdict="IMPLEMENT_FAILED")
                    self._log(ticket_id, "implement", "error", err_msg, pr_id=pr.id, cost_usd=impl_hr.cost_usd)
                    self._say(pr.id, f"BLOCKED during implement: {err_msg} (details: {impl_log})")
                    return {"ok": False, "pr_id": pr.id, "status": "BLOCKED", "error": err_msg}
                self._say(pr.id, f"Implemented (${impl_hr.cost_usd:.2f})")

                # 1b. Optional post-implement polish (Simplify + Over-Engineering) before verification
                commit_all(handle.worktree_path, f"feat({ticket_id}): {pr.id} {pr.title}")
                if (self.cfg.polish.simplify or self.cfg.polish.overengineering) and claude_bin:
                    self.store.upsert_pr(ticket_id, pr.id, stage="polish")
                    pol_res = run_polish_stage(
                        plan=plan,
                        pr=pr,
                        worktree=handle.worktree_path,
                        base_ref=base_ref,
                        cfg=self.cfg,
                        repo_cfg=repo_cfg,
                        claude_bin=claude_bin,
                        pr_dir=pr_dir,
                        env=handle.env,
                        progress=lambda m, _pid=pr.id: self._say(_pid, m),
                        on_event_factory=lambda step, _pid=pr.id: self._stream_cb(
                            _pid, step, ticket_id=ticket_id, pr_id=_pid
                        ),
                    )
                    p_cost = float(pol_res.get("cost_usd") or 0.0)
                    pr_cost += p_cost
                    self.store.add_cost(ticket_id, pr.id, p_cost)
                    self._log(
                        ticket_id,
                        "polish",
                        "info",
                        f"{pr.id} polish: simplified={pol_res.get('simplified', False)}, "
                        f"overeng_findings={pol_res.get('overeng_findings', False)}, "
                        f"overeng_applied={pol_res.get('overeng_applied', False)}",
                        pr_id=pr.id,
                        cost_usd=p_cost,
                    )
                    if pol_res.get("ran"):
                        self._say(
                            pr.id,
                            f"Polish done: simplified={pol_res.get('simplified', False)}, "
                            f"over-engineering trimmed={pol_res.get('overeng_applied', False)} (${p_cost:.2f})",
                        )

                # 2. Deterministic autofix -> lint -> test -> Verigate -> bounded repair loop
                max_repairs = max(0, self.cfg.factory.max_repair_passes)
                total_passes = max_repairs + 1
                final_verdict = "UNKNOWN"
                final_blockers = []
                final_majors = []
                final_md = ""
                repairs_used = 0
                passed_all = False

                for pass_idx in range(1, total_passes + 1):
                    self._say(pr.id, f"Pass {pass_idx}/{total_passes}: running autofix -> lint -> tests...")
                    # Stripe #4: mechanical autofix before spending LLM turns on style/formatting
                    self.store.upsert_pr(ticket_id, pr.id, stage="autofix")
                    if repo_cfg.autofix_cmd.strip():
                        run_repo_hook(
                            repo_cfg.autofix_cmd,
                            handle,
                            timeout=180,
                            on_output=self._stream_cb(
                                pr.id, "autofix", ticket_id=ticket_id, pr_id=pr.id, live_only_when_quiet=False
                            ),
                        )

                    # Deterministic commit checkpoint so diff against base_branch reflects current work
                    commit_all(handle.worktree_path, f"feat({ticket_id}): {pr.id} {pr.title}")

                    # Stripe #5: deterministic lint & test execution
                    lint_rc, lint_out = 0, ""
                    if repo_cfg.lint_cmd.strip():
                        self.store.upsert_pr(ticket_id, pr.id, stage="lint")
                        lint_rc, lint_out, _ = run_repo_hook(
                            repo_cfg.lint_cmd,
                            handle,
                            timeout=300,
                            on_output=self._stream_cb(
                                pr.id, "lint", ticket_id=ticket_id, pr_id=pr.id, live_only_when_quiet=False
                            ),
                        )
                        if lint_rc != 0:
                            lint_log = pr_dir / f"lint-pass-{pass_idx}.log"
                            lint_log.write_text(lint_out + "\n", encoding="utf-8")
                            self._say(pr.id, f"Pass {pass_idx}/{total_passes}: lint failed (exit {lint_rc}) (details: {lint_log})")

                    test_rc, test_out = 0, ""
                    if repo_cfg.test_cmd.strip():
                        self.store.upsert_pr(ticket_id, pr.id, stage="test")
                        test_rc, test_out, _ = run_repo_hook(
                            repo_cfg.test_cmd,
                            handle,
                            timeout=600,
                            on_output=self._stream_cb(
                                pr.id, "test", ticket_id=ticket_id, pr_id=pr.id, live_only_when_quiet=False
                            ),
                        )
                        if test_rc != 0:
                            test_log = pr_dir / f"test-pass-{pass_idx}.log"
                            test_log.write_text(test_out + "\n", encoding="utf-8")
                            self._say(pr.id, f"Pass {pass_idx}/{total_passes}: tests failed (exit {test_rc}) (details: {test_log})")

                    code_blockers: List[str] = []
                    if lint_rc != 0:
                        code_blockers.append(f"lint_cmd failed (exit {lint_rc})")
                    if test_rc != 0:
                        code_blockers.append(f"test_cmd failed (exit {test_rc})")

                    ver_res: Dict[str, Any] = {
                        "ok": True,
                        "verdict": "SKIPPED_NO_VERIGATE",
                        "vrr_stop": {"decision": "STOP_PASS"},
                        "code_blockers": [],
                        "majors": [],
                        "report_markdown": "",
                        "redacted_holdout_output": "",
                        "catch_findings": "",
                        "pass_report_path": "",
                        "cost_usd": 0.0,
                    }
                    if verigate_bin and lint_rc == 0 and test_rc == 0:
                        self.store.upsert_pr(ticket_id, pr.id, stage="verigate")
                        self._log(ticket_id, "verigate", "info", f"Starting verify pass {pass_idx}/{total_passes}", pr_id=pr.id)
                        rem_cost = max(0.0, self.cfg.factory.max_cost_per_pr_usd - pr_cost)
                        ver_res = run_verigate_pass(
                            handle.worktree_path,
                            pr=pr,
                            base_branch=base_ref,
                            verigate_bin=verigate_bin,
                            claude_bin=claude_bin,
                            cfg=self.cfg,
                            repo_cfg=repo_cfg,
                            env=handle.env,
                            pr_dir=pr_dir,
                            pass_num=pass_idx,
                            max_passes=total_passes,
                            has_seal=has_seal,
                            remaining_cost_usd=rem_cost,
                            progress=lambda m, _pid=pr.id, _pi=pass_idx, _tp=total_passes: self._say(_pid, f"Pass {_pi}/{_tp}: {m}"),
                            on_event_factory=lambda step, _pid=pr.id: self._stream_cb(
                                _pid, step, ticket_id=ticket_id, pr_id=_pid
                            ),
                        )
                        v_cost = float(ver_res.get("cost_usd") or 0.0)
                        pr_cost += v_cost
                        self.store.add_cost(ticket_id, pr.id, v_cost)
                        code_blockers.extend(ver_res.get("code_blockers") or [])
                        pass_rpt = str(ver_res.get("pass_report_path") or pr_dir)
                        self._say(
                            pr.id,
                            f"Pass {pass_idx}/{total_passes}: {ver_res.get('verdict')} — "
                            f"{len(code_blockers)} blocker(s), {len(ver_res.get('majors') or [])} Major(s) "
                            f"(${v_cost:.2f}, details: {pass_rpt})",
                        )

                    final_verdict = str(ver_res.get("verdict") or "UNKNOWN")
                    final_blockers = code_blockers
                    final_majors = list(ver_res.get("majors") or [])
                    final_md = str(ver_res.get("report_markdown") or "")

                    if not code_blockers:
                        passed_all = True
                        break

                    # Enforce hard repair cap + VRR-Stop
                    vrr_dec = str((ver_res.get("vrr_stop") or {}).get("decision") or "")
                    if pass_idx > max_repairs:
                        self._log(ticket_id, "verify", "warn", f"{pr.id} hit max_repair_passes ({max_repairs})", pr_id=pr.id)
                        self._say(pr.id, f"Hit max_repair_passes ({max_repairs}) — stopping (details: {pr_dir})")
                        break
                    if vrr_dec in ("STOP_STALLED", "STOP_REGRESSING", "STOP_CAP"):
                        self._log(ticket_id, "verify", "warn", f"{pr.id} halted by VRR-Stop: {vrr_dec}", pr_id=pr.id)
                        self._say(pr.id, f"Halted by VRR-Stop: {vrr_dec} (details: {pr_dir})")
                        break
                    if self.cfg.factory.max_cost_per_pr_usd > 0 and pr_cost >= self.cfg.factory.max_cost_per_pr_usd:
                        self._log(ticket_id, "verify", "warn", f"{pr.id} hit cost cap (${pr_cost:.2f})", pr_id=pr.id)
                        self._say(pr.id, f"Hit cost cap (${pr_cost:.2f}) — stopping (details: {pr_dir})")
                        break

                    # Bounded repair turn
                    repairs_used += 1
                    repair_log = pr_dir / f"repair-{repairs_used}.jsonl"
                    self.store.upsert_pr(ticket_id, pr.id, stage=f"repair-{repairs_used}", repair_pass=repairs_used)
                    self._log(ticket_id, "repair", "info", f"Starting repair {repairs_used}/{max_repairs}", pr_id=pr.id)
                    self._say(pr.id, f"Repair {repairs_used}/{max_repairs}: fixing {len(code_blockers)} blocker(s)... (details: {repair_log})")
                    rep_hr = run_claude_headless(
                        build_repair_prompt(
                            plan,
                            pr,
                            pass_num=repairs_used,
                            max_passes=max_repairs,
                            code_blockers=code_blockers,
                            lint_output=lint_out if lint_rc != 0 else "",
                            test_output=test_out if test_rc != 0 else "",
                            verigate_summary=final_md,
                            redacted_holdout_output=str(ver_res.get("redacted_holdout_output") or ""),
                            catch_findings=str(ver_res.get("catch_findings") or ""),
                        ),
                        handle.worktree_path,
                        claude_bin=claude_bin,
                        model=self.cfg.factory.model,
                        allowed_tools=self.cfg.factory.allowed_tools,
                        mcp_config=repo_cfg.mcp_config,
                        max_turns=min(self.cfg.factory.max_turns, 25),
                        max_cost_usd=max(0.5, self.cfg.factory.max_cost_per_pr_usd - pr_cost),
                        stall_timeout_sec=self.cfg.factory.stall_timeout_sec,
                        job_timeout_sec=self.cfg.factory.job_timeout_sec,
                        context_limit_tokens=self.cfg.factory.context_limit_tokens,
                        env=handle.env,
                        transcript_path=repair_log,
                        max_rate_limit_sleep_sec=self.cfg.factory.max_rate_limit_sleep_sec,
                        on_event=self._stream_cb(pr.id, f"repair-{repairs_used}", ticket_id=ticket_id, pr_id=pr.id),
                    )
                    pr_cost += rep_hr.cost_usd
                    self.store.add_cost(ticket_id, pr.id, rep_hr.cost_usd)
                    if not rep_hr.ok:
                        final_blockers.append(f"Repair failed ({rep_hr.failure_kind}): {rep_hr.failure_message}")
                        self._say(pr.id, f"Repair {repairs_used}/{max_repairs} failed: {rep_hr.failure_kind} (details: {repair_log})")
                        break
                    self._say(pr.id, f"Repair {repairs_used}/{max_repairs} done (${rep_hr.cost_usd:.2f})")

            # 3. Deterministic commit, optional EGM drift check, push & Draft PR creation (remote ops run from repo_cfg.path)
            if handle is not None:
                commit_all(handle.worktree_path, f"feat({ticket_id}): {pr.id} {pr.title}")

            drift_md = ""
            if (
                self.cfg.egm.drift_report
                and passed_all
                and not delivery_only
                and handle is not None
                and claude_bin
            ):
                design_path = self.store.run_dir(ticket_id) / "design.md"
                design_txt = (
                    design_path.read_text(encoding="utf-8")
                    if design_path.is_file()
                    else (plan.design_markdown or "")
                )
                pr_diff = diff_summary(handle.worktree_path, base_ref, "HEAD", max_chars=14000)
                if design_txt.strip() and pr_diff.strip():
                    self._say(pr.id, f"Running EGM drift check... (details: {pr_dir / 'egm-drift.md'})")
                    drift_res = run_egm_drift_check(
                        plan=plan,
                        pr=pr,
                        design_md=design_txt,
                        worktree_path=handle.worktree_path,
                        base_branch=base_branch,
                        diff_text=pr_diff,
                        cfg=self.cfg,
                        claude_bin=claude_bin,
                        pr_dir=pr_dir,
                        env=handle.env,
                        on_event=self._stream_cb(pr.id, "egm-drift", ticket_id=ticket_id, pr_id=pr.id),
                    )
                    d_cost = float(drift_res.get("cost_usd") or 0.0)
                    pr_cost += d_cost
                    self.store.add_cost(ticket_id, pr.id, d_cost)
                    drift_md = str(drift_res.get("report") or "")
                    self._log(
                        ticket_id,
                        "egm_drift",
                        "info",
                        f"{pr.id} drift check: has_drift={drift_res.get('has_drift')}",
                        pr_id=pr.id,
                        cost_usd=d_cost,
                    )

            ok_push, push_msg = push_branch(
                repo_cfg.path,
                branch_name,
                local_only=self.cfg.factory.local_only,
                gh_bin=gh_bin,
                gh_user=repo_cfg.gh_user,
                gh_hostname=repo_cfg.gh_hostname,
            )
            if not ok_push:
                final_blockers.append(push_msg)
                pr_res: Dict[str, Any] = {
                    "ok": False,
                    "skipped": True,
                    "pr_number": None,
                    "pr_url": None,
                    "base": base_branch,
                    "error": push_msg,
                }
            else:
                elapsed = round(time.monotonic() - t0, 2)
                pr_body = _format_pr_body(
                    plan,
                    pr,
                    base_branch,
                    status="DRAFT_OPEN" if passed_all else "BLOCKED",
                    verdict=final_verdict,
                    code_blockers=final_blockers,
                    majors=final_majors,
                    verigate_md=final_md,
                    cost_usd=pr_cost,
                    elapsed_sec=elapsed,
                    repair_passes=repairs_used,
                    drift_md=drift_md,
                )
                pr_res = create_or_update_draft_pr(
                    repo_cfg.path,
                    gh_bin=gh_bin,
                    base_branch=base_branch,
                    head_branch=branch_name,
                    title=f"[{ticket_id}] {pr.title}",
                    body=pr_body,
                    local_only=self.cfg.factory.local_only,
                    gh_user=repo_cfg.gh_user,
                    gh_hostname=repo_cfg.gh_hostname,
                )
                if not pr_res.get("ok"):
                    final_blockers.append(f"gh pr failed: {pr_res.get('error') or 'unknown error'}")

            pr_ok = passed_all and ok_push and bool(pr_res.get("ok") or pr_res.get("skipped"))
            pr_status = "DRAFT_OPEN" if pr_ok else "BLOCKED"
            if pr_ok and not pr_res.get("skipped") and pr_res.get("pr_number"):
                is_root = same_repo_parent(pr, plan) is None
                fin = finalize_ready_and_notify(
                    repo_cfg=repo_cfg,
                    cfg=self.cfg,
                    gh_bin=gh_bin,
                    pr_number=pr_res.get("pr_number"),
                    pr_url=str(pr_res.get("pr_url") or ""),
                    pr_title=f"[{ticket_id}] {pr.title}",
                    ticket_id=ticket_id,
                    pr_id=pr.id,
                    branch=branch_name,
                    base_branch=base_branch,
                    is_root=is_root,
                    env=handle.env if handle is not None else build_sanitized_env(repo_cfg),
                )
                if fin.get("ready"):
                    pr_status = "READY_OPEN"
                    self._log(
                        ticket_id,
                        "ready",
                        "info",
                        f"Marked PR #{pr_res['pr_number']} ready for review",
                        pr_id=pr.id,
                    )
                    self._say(pr.id, f"Marked PR #{pr_res['pr_number']} ready for review")
                if fin.get("notified"):
                    ch_label = fin.get("channel") or "review channel"
                    self._log(
                        ticket_id,
                        "notify",
                        "info",
                        f"Posted PR #{pr_res['pr_number']} to {ch_label}",
                        pr_id=pr.id,
                    )
                    self._say(pr.id, f"Posted PR #{pr_res['pr_number']} to {ch_label}")
                for warn in fin.get("warnings") or []:
                    self._log(ticket_id, "notify", "warn", warn, pr_id=pr.id)
                    self._say(pr.id, f"WARN {warn}")

            is_open_ok = pr_status in _OPEN_PR_STATUSES
            self.store.upsert_pr(
                ticket_id,
                pr.id,
                status=pr_status,
                stage="delivered" if is_open_ok else "blocked",
                base_branch=base_branch,
                pr_number=pr_res.get("pr_number"),
                pr_url=pr_res.get("pr_url"),
                pr_base=base_branch,
                repair_pass=repairs_used,
                last_verdict=final_verdict,
                blockers=final_blockers,
                majors=final_majors,
                error="; ".join(final_blockers) if final_blockers else "",
            )
            self._log(
                ticket_id,
                "deliver",
                "info" if is_open_ok else "warn",
                f"{pr.id} -> {pr_status} ({final_verdict}, push={push_msg}, cost=${pr_cost:.2f})",
                pr_id=pr.id,
            )
            pr_ref = f"PR #{pr_res['pr_number']}" if pr_res.get("pr_number") else branch_name
            tail = f" (details: {pr_dir})" if pr_status == "BLOCKED" else ""
            self._say(
                pr.id,
                f"Delivered {pr_status} ({pr_ref}, {final_verdict}, ${pr_cost:.2f}, {repairs_used} repair(s)){tail}",
            )
            return {"ok": is_open_ok, "pr_id": pr.id, "status": pr_status, "verdict": final_verdict}
        except SandboxError as exc:
            self.store.upsert_pr(ticket_id, pr.id, status="FAILED", stage="sandbox_up", error=str(exc))
            self._log(ticket_id, "sandbox_up", "error", str(exc), pr_id=pr.id)
            return {"ok": False, "pr_id": pr.id, "status": "FAILED", "error": str(exc)}
        finally:
            if handle is not None:
                warns = self.sandboxes.close_sandbox(handle)
                for w in warns:
                    self._log(ticket_id, "teardown", "warn", w, pr_id=pr.id)

    # ------------------------------------------------------------------
    # Phase 3: Squash-merge stack sync & Verigate rebase-seal
    # ------------------------------------------------------------------

    def sync_ticket(self, ticket_id: str) -> Dict[str, Any]:
        ticket_id, _ = self._resolve_ticket(ticket_id)
        plan = self._load_plan(ticket_id)
        if plan is None:
            return {"ok": False, "ticketId": ticket_id, "error": f"No saved plan for {ticket_id}"}
        gh_bin = discover_gh_bin(self.cfg.factory)
        verigate_bin = discover_verigate_bin(self.cfg.factory)
        pr_rows = {r["pr_id"]: r for r in self.store.list_prs(ticket_id)}
        actions: List[Dict[str, Any]] = []

        # Detect merged parent PRs
        for pr in plan.prs:
            row = pr_rows.get(pr.id)
            if not row or row["status"] not in _OPEN_PR_STATUSES:
                continue
            repo_cfg = self.cfg.repos[pr.repo]
            state = get_pr_state(
                repo_cfg.path,
                gh_bin,
                row.get("pr_number"),
                gh_user=repo_cfg.gh_user,
                gh_hostname=repo_cfg.gh_hostname,
            )
            if state == "MERGED" or (
                self.cfg.factory.local_only
                and row.get("branch_name")
                and is_ancestor(repo_cfg.path, str(row["branch_name"]), repo_cfg.base_branch)
            ):
                self.store.upsert_pr(ticket_id, pr.id, status="MERGED", stage="merged")
                pr_rows[pr.id]["status"] = "MERGED"
                actions.append({"pr_id": pr.id, "action": "MARKED_MERGED"})

        # Rebase stacked children whose same-repo parent is now MERGED
        for pr in plan.prs:
            row = pr_rows.get(pr.id)
            parent = same_repo_parent(pr, plan)
            if not row or parent is None:
                continue
            parent_row = pr_rows.get(parent.id)
            if not parent_row or parent_row["status"] != "MERGED":
                continue
            repo_cfg = self.cfg.repos[pr.repo]
            if row.get("base_branch") == repo_cfg.base_branch:
                continue
            old_up = str(row.get("base_branch") or parent_row.get("branch_name") or "")
            ok_rb, rb_msg = rebase_branch_onto(
                repo_cfg.path,
                str(row["branch_name"]),
                repo_cfg.base_branch,
                old_up,
                self.store.state_dir,
                local_only=self.cfg.factory.local_only,
                gh_bin=gh_bin,
                gh_user=repo_cfg.gh_user,
                gh_hostname=repo_cfg.gh_hostname,
            )
            if not ok_rb:
                actions.append({"pr_id": pr.id, "action": "REBASE_FAILED", "detail": rb_msg})
                self._log(ticket_id, "sync", "error", f"{pr.id} rebase failed: {rb_msg}", pr_id=pr.id)
                continue
            retarget_pr_base(
                repo_cfg.path,
                gh_bin,
                row.get("pr_number"),
                repo_cfg.base_branch,
                gh_user=repo_cfg.gh_user,
                gh_hostname=repo_cfg.gh_hostname,
            )
            seal_base = (
                f"origin/{repo_cfg.base_branch}"
                if not self.cfg.factory.local_only and has_origin_remote(repo_cfg.path)
                else repo_cfg.base_branch
            )
            seal_ok, seal_msg = rebase_repo_seal(repo_cfg.path, seal_base, verigate_bin)
            new_status = str(row["status"])
            notified_flag = False
            if (
                row["status"] == "DRAFT_OPEN"
                and self.cfg.delivery.stack_policy == "root_only"
                and (repo_cfg.mark_ready if repo_cfg.mark_ready is not None else self.cfg.delivery.mark_ready)
                and row.get("pr_number")
            ):
                fin = finalize_ready_and_notify(
                    repo_cfg=repo_cfg,
                    cfg=self.cfg,
                    gh_bin=gh_bin,
                    pr_number=row.get("pr_number"),
                    pr_url=str(row.get("pr_url") or ""),
                    pr_title=f"[{ticket_id}] {pr.title}",
                    ticket_id=ticket_id,
                    pr_id=pr.id,
                    branch=str(row.get("branch_name") or ""),
                    base_branch=repo_cfg.base_branch,
                    is_root=True,
                    env=build_sanitized_env(repo_cfg),
                )
                if fin.get("ready"):
                    new_status = "READY_OPEN"
                notified_flag = bool(fin.get("notified"))
                for warn in fin.get("warnings") or []:
                    self._log(ticket_id, "notify", "warn", warn, pr_id=pr.id)
            self.store.upsert_pr(
                ticket_id,
                pr.id,
                status=new_status,
                base_branch=repo_cfg.base_branch,
                pr_base=repo_cfg.base_branch,
            )
            action_item: Dict[str, Any] = {
                "pr_id": pr.id,
                "action": "REBASED",
                "newBase": repo_cfg.base_branch,
                "detail": rb_msg,
                "seal": seal_msg if seal_ok else f"warn: {seal_msg}",
            }
            if new_status == "READY_OPEN":
                action_item["markedReady"] = True
                action_item["notified"] = notified_flag
            actions.append(action_item)
            self._log(ticket_id, "sync", "info", f"{pr.id} rebased onto {repo_cfg.base_branch} ({rb_msg})", pr_id=pr.id)

        return {"ok": True, "ticketId": ticket_id, "actions": actions}

    def watch_ticket(
        self,
        ticket_id: str,
        *,
        once: bool = False,
        interval_sec: Optional[int] = None,
        max_polls: int = 0,
    ) -> Dict[str, Any]:
        from .watcher import watch_ticket_loop

        ticket_id, _ = self._resolve_ticket(ticket_id)
        return watch_ticket_loop(
            self,
            ticket_id,
            once=once,
            interval_sec=interval_sec,
            max_polls=max_polls,
        )
