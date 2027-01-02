"""Elephant-Goldfish Model (EGM) integration for Forge planning and drift checks.

Loads upstream markdown templates, reviewer personas, and document standards
directly from an installed `google/elephant-goldfish-model` plugin directory
(falling back to concise built-in prompts if no local plugin is found).
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import (
    DEFAULT_EGM_LEAN_REVIEWERS,
    DEFAULT_EGM_SPEC_REVIEWERS,
    ForgeConfig,
    RepoConfig,
    discover_binary,
    normalize_egm_reviewer,
)
from .planner import PlanPR, TicketPlan, validate_plan
from .runner import extract_json_block, run_claude_headless


EGM_FULL_STAGES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("stage5_zoom_out", ("zoom_out", "inventive_catalyst")),
    ("stage6_comprehension", ("comprehension",)),
    ("stage7_critic", ("design_critic", "structural", "style")),
    ("stage8_intermediate_zoom_out", ("zoom_out",)),
    ("stage9_implementation_readiness", ("implementation_readiness", "codebase_details", "style")),
)


_FALLBACK_DRAFT_TEMPLATE = """# [Feature/Project Name]

## Overview
## The Problem
## Goals
## Non-Goals
## Open Questions
## Critical User Journeys (CUJs)
- Given / When / Then for each end-to-end journey.
## Technical Plan (Architecture)
## Alternatives Considered
## Non-Functional Requirements
## Detailed Implementation Plan
### Target Files to Create/Modify
- Mark every file explicitly as Create, Modify, or Delete with exact API/schema/behavior changes (NO code blocks).
### Verification Plan
"""

_FALLBACK_DRIFT_INSTRUCTIONS = """Compare the implemented PR changes against the design document.
Look specifically for:
- Missing Features: logic described in the design doc but absent in the code.
- Incomplete Models: structs/types/DTOs missing fields specified in the design.
- Logic Shortcuts: hardcoded values where dynamic logic was planned.
- Architectural Divergence: different patterns or libraries than proposed.
Report ONLY differences as a bulleted list. If the diff matches the design, reply with exactly: No drift detected."""

_REVIEWER_SPECS: Dict[str, Dict[str, Any]] = {
    "codebase_details": {
        "agent_file": "agents/codebase_details.md",
        "standard_file": "resources/document_standards/implementation-readiness-standard.md",
        "fallback_persona": (
            "You are Codebase Details Goldfish (read-only). Verify that every referenced file, symbol, "
            "schema, error code, and existing helper actually exists and matches the codebase. Flag "
            "missing logic detail, unstated assumptions, undocumented edge cases, and contradictions as "
            "[Blocker | Major | Nit]."
        ),
        "fallback_standard": (
            "Every existing reference must match real source code, and proposed files must be marked "
            "Create, Modify, or Delete."
        ),
    },
    "implementation_readiness": {
        "agent_file": "agents/implementation_readiness.md",
        "standard_file": "resources/document_standards/implementation-readiness-standard.md",
        "fallback_persona": (
            "You are Implementation Readiness Goldfish (read-only). Verify the plan leaves zero design "
            "decisions to the implementer: exact file list, function/type contracts, error handling, "
            "status/enum value handling, and concrete test assertions."
        ),
        "fallback_standard": (
            "A fresh implementer must be able to execute every PR on the first try without guessing."
        ),
    },
    "design_critic": {
        "agent_file": "agents/design_critic.md",
        "standard_file": "resources/document_standards/feature-spec-standard.md",
        "fallback_persona": (
            "You are Design Critic Goldfish (read-only). Stress-test architecture, failure modes, "
            "security, concurrency, status/enum edge cases, and alternatives considered."
        ),
        "fallback_standard": (
            "Must cover problem statement, goals/non-goals, alternatives considered, and concrete risks/mitigations."
        ),
    },
    "zoom_out": {
        "agent_file": "agents/zoom_out.md",
        "standard_file": "resources/document_standards/zoom-out-standard.md",
        "fallback_persona": (
            "You are Skeptical Architect (Zoom Out Goldfish, read-only). Check root problem focus, "
            "simplicity, YAGNI, codebase reuse, and altitude control."
        ),
        "fallback_standard": "Solve the root problem in the simplest way, reusing existing utilities.",
    },
    "comprehension": {
        "agent_file": "agents/comprehension.md",
        "standard_file": None,
        "fallback_persona": (
            "You are Comprehension Goldfish (read-only). Start with two paraphrase headings: "
            "'What this proposes' and 'How the existing system works, per this document' (2-5 sentences each), "
            "then flag undefined project-specific terms, unstated prerequisites, or vague explanations."
        ),
        "fallback_standard": "",
    },
    "structural": {
        "agent_file": "agents/structural.md",
        "standard_file": "resources/document_standards/feature-spec-standard.md",
        "fallback_persona": (
            "You are Structural Goldfish (read-only). Check document layout, heading hierarchy, symmetry, "
            "and completeness against the feature specification standard."
        ),
        "fallback_standard": "Consistent section structure matching the feature specification standard.",
    },
    "style": {
        "agent_file": "agents/style.md",
        "standard_file": None,
        "fallback_persona": (
            "You are Style Goldfish (read-only). Flag unclear, ambiguous, overly verbose, or contradictory prose."
        ),
        "fallback_standard": "",
    },
    "inventive_catalyst": {
        "agent_file": "agents/inventive_catalyst.md",
        "standard_file": "resources/document_standards/zoom-out-standard.md",
        "fallback_persona": (
            "You are Inventive Catalyst Goldfish (read-only). Identify system-level contradictions or "
            "unnecessary compromises in the proposed design."
        ),
        "fallback_standard": "Look for simpler designs that eliminate trade-offs without added complexity.",
    },
}


def _strip_frontmatter(md: str) -> str:
    text = md or ""
    if text.startswith("---\n"):
        m = re.match(r"^---\n.*?\n---\n?", text, flags=re.DOTALL)
        if m:
            return text[m.end() :].strip()
    return text.strip()


def _is_valid_plugin_dir(path: Path) -> bool:
    return path.is_dir() and (path / "agents").is_dir() and (path / "skills").is_dir()


def discover_egm_plugin_dir(explicit: Optional[str] = None) -> Optional[Path]:
    """Locate an installed `google/elephant-goldfish-model` plugin directory."""
    candidates: List[Path] = []
    if explicit and explicit.strip():
        p = Path(explicit).expanduser().resolve()
        if _is_valid_plugin_dir(p):
            return p
    env_dir = os.environ.get("FORGE_EGM_PLUGIN_DIR")
    if env_dir and env_dir.strip():
        p = Path(env_dir).expanduser().resolve()
        if _is_valid_plugin_dir(p):
            return p

    home = Path.home()
    # Claude Code plugin cache: pick highest sorted version directory
    cache_root = home / ".claude" / "plugins" / "cache"
    if cache_root.is_dir():
        for pattern in ("egm/egm/*", "*/egm/*"):
            matches = sorted(cache_root.glob(pattern), reverse=True)
            candidates.extend(matches)

    candidates.extend(
        [
            home / ".gemini" / "config" / "plugins" / "egm",
            home / "Developer" / "elephant-goldfish-model",
            home / "src" / "elephant-goldfish-model",
            home / ".local" / "share" / "egm",
        ]
    )
    for cand in candidates:
        if _is_valid_plugin_dir(cand):
            return cand.resolve()
    return None


def load_draft_template(plugin_dir: Optional[Path]) -> str:
    if plugin_dir is not None:
        tpl_path = plugin_dir / "skills" / "egm-draft" / "references" / "design_doc.md"
        if tpl_path.is_file():
            try:
                return _strip_frontmatter(tpl_path.read_text(encoding="utf-8"))
            except OSError:
                pass
    return _FALLBACK_DRAFT_TEMPLATE


def load_reviewer_persona(shortname: str, plugin_dir: Optional[Path]) -> Tuple[str, str]:
    canon = normalize_egm_reviewer(shortname)
    spec = _REVIEWER_SPECS[canon]
    persona = str(spec["fallback_persona"])
    standard = str(spec["fallback_standard"])
    if plugin_dir is not None:
        agent_p = plugin_dir / str(spec["agent_file"])
        if agent_p.is_file():
            try:
                persona = _strip_frontmatter(agent_p.read_text(encoding="utf-8"))
            except OSError:
                pass
        std_rel = spec.get("standard_file")
        if std_rel:
            std_p = plugin_dir / str(std_rel)
            if std_p.is_file():
                try:
                    standard = _strip_frontmatter(std_p.read_text(encoding="utf-8"))
                except OSError:
                    pass
        else:
            standard = ""
    return persona, standard


def load_drift_instructions(plugin_dir: Optional[Path]) -> str:
    if plugin_dir is not None:
        drift_p = plugin_dir / "skills" / "egm-drift-report" / "SKILL.md"
        if drift_p.is_file():
            try:
                return _strip_frontmatter(drift_p.read_text(encoding="utf-8"))
            except OSError:
                pass
    return _FALLBACK_DRIFT_INSTRUCTIONS


def build_goldfish_review_prompt(
    shortname: str,
    *,
    design_md: str,
    plan_json: str,
    design_path: Path,
    plan_path: Path,
    repos: Dict[str, RepoConfig],
    plugin_dir: Optional[Path],
    prior_stage_notes: str = "",
) -> str:
    canon = normalize_egm_reviewer(shortname)
    persona, standard = load_reviewer_persona(canon, plugin_dir)
    repo_list = "\n".join(
        f"- `{name}`: path=`{r.path}`, base_branch=`{r.base_branch}`"
        for name, r in repos.items()
    )
    parts = [
        f"Mode: REVIEW (Forge headless Goldfish review — `{canon}`).",
        "Strict Read-Only Protocol: use Read, Grep, and Glob only. Do NOT edit files or run shell commands.",
        "Evaluate the target design document and PR DAG with fresh eyes (zero prior chat context).",
        "Verify referenced existing files, symbols, schemas, helpers, and error codes directly in the configured repos.",
        "",
        "## Reviewer Persona",
        persona,
    ]
    if standard.strip() and canon != "comprehension":
        parts.extend(["", "## Target Standard", standard])
    if canon in ("codebase_details", "zoom_out"):
        parts.extend(
            [
                "",
                "## Helper Reuse & Contract Hygiene Checklist",
                "- `Glob`/`Grep` `providers/`, `utils/`, `lib/`, `shared/`, `helpers/`, and sibling modules for existing batching/chunking, pagination, caching, retry, concurrency, auth/scope, or provider/DB helpers that replace newly proposed loops or wrappers.",
                "- Flag over-constrained `acceptance_criteria` that pin internal bind/placeholder syntax (e.g. `IN (?)` vs `IN (?, ?)`) or manual loop shapes instead of observable behavior.",
            ]
        )
    parts.extend(["", "## Configured Repos", repo_list])
    if prior_stage_notes.strip():
        parts.extend(["", "## Prior Review Stage Findings (for context)", prior_stage_notes.strip()[:8000]])
    parts.extend(
        [
            "",
            f"## Target Design Document (`{design_path}`)",
            design_md.strip()[:24000],
            "",
            f"## Target PR DAG (`{plan_path}`)",
            "```json",
            plan_json.strip()[:16000],
            "```",
            "",
            "## Output Format",
        ]
    )
    if canon == "comprehension":
        parts.append(
            "Start with **What this proposes** and **How the existing system works, per this document** (2-5 sentences each), then list any findings as **[Blocker | Major | Nit]** with affected scope and rationale."
        )
    else:
        parts.append(
            "Report concrete findings only, grouped or labeled as **[Blocker | Major | Nit]** with affected file/section and clear technical rationale. If there are no issues, reply with `NO FINDINGS`."
        )
    return "\n".join(parts)


def build_egm_resolve_prompt(
    plan: TicketPlan,
    design_md: str,
    review_reports: Sequence[Tuple[str, str]],
    repos: Dict[str, RepoConfig],
) -> str:
    repo_list = "\n".join(
        f"- `{name}`: path=`{r.path}`, base_branch=`{r.base_branch}`"
        for name, r in repos.items()
    )
    findings_blocks = "\n\n".join(
        f"### Reviewer: `{name}`\n{body.strip()[:6000]}"
        for name, body in review_reports
        if body.strip()
    )
    return "\n".join(
        [
            "You are running headless `egm-resolve` in the Elephant context for Forge.",
            "Inspect the codebase read-only (Read, Grep, Glob) to verify findings — do NOT edit any files.",
            "Triage EVERY substantive finding from the Goldfish reviewers into one of four actions:",
            "- `PROPOSE_FIX`: real technical gap or inaccuracy that does not require a product decision — apply the fix directly to `design_markdown` and `prs`.",
            "- `CONTEST`: factually wrong finding refuted by codebase evidence — cite the exact file/symbol/line in `rationale` and leave the design intact.",
            "- `ESCALATE`: genuinely ambiguous product/UX/trade-off decision requiring human judgment — add a clear, concise question to `questions` (preserving and deduplicating existing `questions`).",
            "- `DECLINE`: low-value nit or out-of-scope suggestion.",
            "Keep the PR DAG valid (acyclic, known repos, at most 1 same-repo parent per PR). Do NOT put implementation code blocks inside `design_markdown`.",
            "",
            "Return ONLY valid JSON matching this shape:",
            "```json",
            json.dumps(
                {
                    "ticket_id": plan.ticket_id,
                    "title": plan.title,
                    "summary": plan.summary,
                    "prs": [p.to_dict() for p in plan.prs],
                    "questions": list(plan.questions),
                    "design_markdown": "<updated EGM design markdown>",
                    "resolution_notes": [
                        {
                            "reviewer": "codebase_details",
                            "severity": "Major",
                            "action": "PROPOSE_FIX|CONTEST|ESCALATE|DECLINE",
                            "summary": "<short finding summary>",
                            "rationale": "<why this action was chosen>",
                        }
                    ],
                },
                indent=2,
            ),
            "```",
            "",
            "## Configured Repos",
            repo_list,
            "",
            "## Current Design Document",
            design_md.strip()[:24000],
            "",
            "## Goldfish Review Reports",
            findings_blocks or "(no findings)",
        ]
    )


def build_drift_report_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    design_md: str,
    base_branch: str,
    diff_text: str,
    plugin_dir: Optional[Path],
) -> str:
    instructions = load_drift_instructions(plugin_dir)
    return "\n".join(
        [
            f"Run an EGM drift check for **{pr.id}: {pr.title}** (`{plan.ticket_id}`) against the approved design document.",
            "Strict Read-Only Protocol: do NOT edit or write any files. Output the markdown report directly to stdout.",
            "",
            "## Drift Check Instructions",
            instructions[:4000],
            "",
            "## Approved Design Document",
            design_md.strip()[:16000],
            "",
            f"## PR `{pr.id}` Diff vs `{base_branch}`",
            "```diff",
            diff_text.strip()[:14000],
            "```",
            "",
            "Return ONLY a bulleted list of concrete divergences for this PR, or exact text: `No drift detected.`",
        ]
    )


def _merge_questions(existing: Sequence[str], updated: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for q in list(updated) + list(existing):
        qs = str(q or "").strip()
        if not qs:
            continue
        key = re.sub(r"\s+", " ", qs.lower())
        if key not in seen:
            seen.add(key)
            out.append(qs)
    return out


def _render_resolve_markdown(
    notes: Sequence[Dict[str, Any]],
    warnings: Sequence[str],
    used_updated_plan: bool,
) -> str:
    counts = {"PROPOSE_FIX": 0, "CONTEST": 0, "ESCALATE": 0, "DECLINE": 0}
    for n in notes:
        act = str(n.get("action") or "").strip().upper()
        if act in counts:
            counts[act] += 1
    lines: List[str] = [
        "# EGM Resolution Summary",
        "",
        f"- **Updated plan applied:** `{used_updated_plan}`",
        f"- **Actions:** {counts['PROPOSE_FIX']} fix(es), {counts['ESCALATE']} escalated, {counts['CONTEST']} contested, {counts['DECLINE']} declined",
    ]
    if warnings:
        lines.extend(["", "## Warnings"])
        for w in warnings:
            lines.append(f"- {w}")
    if notes:
        lines.extend(
            [
                "",
                "| Reviewer | Severity | Action | Summary | Rationale |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for n in notes:
            def _cell(val: Any) -> str:
                return str(val or "").replace("|", "\\|").replace("\n", " ").strip()
            lines.append(
                f"| {_cell(n.get('reviewer'))} | {_cell(n.get('severity'))} | {_cell(n.get('action'))} "
                f"| {_cell(n.get('summary'))} | {_cell(n.get('rationale'))} |"
            )
    else:
        lines.extend(["", "No resolution items recorded."])
    return "\n".join(lines).strip() + "\n"


def _run_single_goldfish(
    label: str,
    shortname: str,
    *,
    design_md: str,
    plan_json: str,
    design_path: Path,
    plan_path: Path,
    cfg: ForgeConfig,
    claude_bin: str,
    run_dir: Path,
    env: Dict[str, str],
    first_repo: RepoConfig,
    extra_dirs: Sequence[Path],
    prior_stage_notes: str,
    max_cost_usd: float,
    on_event: Optional[Callable[[str], None]] = None,
    artifact_prefix: str = "egm",
) -> Tuple[str, str, float, Optional[str]]:
    prompt = build_goldfish_review_prompt(
        shortname,
        design_md=design_md,
        plan_json=plan_json,
        design_path=design_path,
        plan_path=plan_path,
        repos=cfg.repos,
        plugin_dir=discover_egm_plugin_dir(cfg.egm.plugin_dir),
        prior_stage_notes=prior_stage_notes,
    )
    transcript = run_dir / f"{artifact_prefix}-review-{label}.jsonl"
    report_path = run_dir / f"{artifact_prefix}-review-{label}.md"
    hr = run_claude_headless(
        prompt,
        first_repo.path,
        claude_bin=claude_bin,
        model=cfg.factory.model,
        allowed_tools=["Read", "Grep", "Glob"],
        add_dirs=extra_dirs,
        mcp_config=first_repo.mcp_config,
        max_turns=min(cfg.factory.max_turns, 12),
        max_cost_usd=max(0.25, max_cost_usd),
        stall_timeout_sec=cfg.factory.stall_timeout_sec,
        job_timeout_sec=min(cfg.factory.job_timeout_sec, 420),
        context_limit_tokens=cfg.factory.context_limit_tokens,
        env=env,
        transcript_path=transcript,
        max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
        on_event=on_event,
    )
    if not hr.ok:
        warn = f"{label} failed ({hr.failure_kind}): {hr.failure_message}"
        report_path.write_text(f"# EGM Review: {label}\n\nWARN: {warn}\n", encoding="utf-8")
        return label, "", hr.cost_usd, warn
    body = (hr.text or "").strip()
    report_path.write_text(f"# EGM Review: {label}\n\n{body}\n", encoding="utf-8")
    return label, body, hr.cost_usd, None


def run_egm_review_and_resolve(
    *,
    ticket_id: str,
    plan: TicketPlan,
    cfg: ForgeConfig,
    claude_bin: str,
    run_dir: Path,
    used_spec_file: bool,
    env: Dict[str, str],
    mode_override: Optional[str] = None,
    progress_fn: Optional[Callable[[str], None]] = None,
    on_event_factory: Optional[Callable[[str], Optional[Callable[[str], None]]]] = None,
    reviewers_override: Optional[Sequence[str]] = None,
    artifact_prefix: str = "egm",
) -> Dict[str, Any]:
    """Run headless EGM Goldfish review (`lean` or `full`) followed by Elephant `egm-resolve`."""
    mode = (mode_override or cfg.egm.mode or "off").strip().lower()
    if mode == "off":
        return {"ran": False, "mode": "off", "plan": plan, "cost_usd": 0.0, "warnings": []}

    plugin_dir = discover_egm_plugin_dir(cfg.egm.plugin_dir)
    first_repo = next(iter(cfg.repos.values()))
    extra_dirs = [r.path for r in list(cfg.repos.values())[1:] if r.path.is_dir()]
    run_dir.mkdir(parents=True, exist_ok=True)
    design_md = plan.design_markdown.strip() or f"# {ticket_id}: {plan.title}\n\n{plan.summary}"
    plan_json = json.dumps(plan.to_dict(), indent=2)
    design_path = run_dir / "design.md"
    plan_path = run_dir / "plan.json"
    design_path.write_text(design_md + "\n", encoding="utf-8")
    plan_path.write_text(plan_json + "\n", encoding="utf-8")

    review_reports: List[Tuple[str, str]] = []
    warnings: List[str] = []
    total_cost = 0.0
    per_reviewer_cap = max(0.3, min(cfg.egm.max_review_cost_usd, 1.5))

    def _emit(msg: str) -> None:
        if progress_fn is not None:
            progress_fn(msg)

    summary_path = run_dir / f"{artifact_prefix}-review-summary.md"
    resolve_log = run_dir / f"{artifact_prefix}-resolve.jsonl"
    resolve_path = run_dir / f"{artifact_prefix}-resolve.md"

    if mode == "lean":
        if reviewers_override is not None:
            selected = [normalize_egm_reviewer(r) for r in reviewers_override if str(r).strip()]
        else:
            selected = list(
                cfg.egm.spec_reviewers if used_spec_file else cfg.egm.reviewers
            ) or list(DEFAULT_EGM_SPEC_REVIEWERS if used_spec_file else DEFAULT_EGM_LEAN_REVIEWERS)
        _emit(
            f"Running EGM lean review ({', '.join(selected)})... (details: {summary_path})"
        )
        with ThreadPoolExecutor(max_workers=max(1, len(selected))) as pool:
            futs = [
                pool.submit(
                    _run_single_goldfish,
                    name,
                    name,
                    design_md=design_md,
                    plan_json=plan_json,
                    design_path=design_path,
                    plan_path=plan_path,
                    cfg=cfg,
                    claude_bin=claude_bin,
                    run_dir=run_dir,
                    env=env,
                    first_repo=first_repo,
                    extra_dirs=extra_dirs,
                    prior_stage_notes="",
                    max_cost_usd=per_reviewer_cap,
                    on_event=on_event_factory(name) if on_event_factory else None,
                    artifact_prefix=artifact_prefix,
                )
                for name in selected
            ]
            for fut in as_completed(futs):
                lbl, body, cost, warn = fut.result()
                total_cost += cost
                if warn:
                    warnings.append(warn)
                if body:
                    review_reports.append((lbl, body))
    else:
        _emit(
            f"Running EGM full 5-stage review... (details: {summary_path})"
        )
        prior_notes_parts: List[str] = []
        for stage_name, reviewers in EGM_FULL_STAGES:
            stage_prior = "\n\n".join(prior_notes_parts) if stage_name == "stage8_intermediate_zoom_out" else ""
            with ThreadPoolExecutor(max_workers=max(1, len(reviewers))) as pool:
                futs = [
                    pool.submit(
                        _run_single_goldfish,
                        f"{stage_name}-{name}",
                        name,
                        design_md=design_md,
                        plan_json=plan_json,
                        design_path=design_path,
                        plan_path=plan_path,
                        cfg=cfg,
                        claude_bin=claude_bin,
                        run_dir=run_dir,
                        env=env,
                        first_repo=first_repo,
                        extra_dirs=extra_dirs,
                        prior_stage_notes=stage_prior,
                        max_cost_usd=per_reviewer_cap,
                        on_event=on_event_factory(f"{stage_name}-{name}") if on_event_factory else None,
                        artifact_prefix=artifact_prefix,
                    )
                    for name in reviewers
                ]
                for fut in as_completed(futs):
                    lbl, body, cost, warn = fut.result()
                    total_cost += cost
                    if warn:
                        warnings.append(warn)
                    if body:
                        review_reports.append((lbl, body))
                        if stage_name in ("stage5_zoom_out", "stage6_comprehension", "stage7_critic"):
                            prior_notes_parts.append(f"### {lbl}\n{body[:2500]}")

    review_reports.sort(key=lambda item: item[0])
    summary_lines = [
        f"# EGM Review Summary (`{mode}`)",
        "",
        f"- **Plugin source:** `{plugin_dir if plugin_dir else 'built-in fallback'}`",
        f"- **Reviewers completed:** {len(review_reports)}",
    ]
    if warnings:
        summary_lines.append(f"- **Warnings:** {len(warnings)}")
    for lbl, body in review_reports:
        summary_lines.extend(["", f"## `{lbl}`", body])
    summary_path.write_text("\n".join(summary_lines).strip() + "\n", encoding="utf-8")

    # Headless Elephant `egm-resolve`
    final_plan = plan
    resolution_notes: List[Dict[str, Any]] = []
    used_updated = False
    _emit(f"Resolving EGM findings... (details: {resolve_path})")
    res_hr = run_claude_headless(
        build_egm_resolve_prompt(plan, design_md, review_reports, cfg.repos),
        first_repo.path,
        claude_bin=claude_bin,
        model=cfg.factory.model,
        allowed_tools=["Read", "Grep", "Glob"],
        add_dirs=extra_dirs,
        mcp_config=first_repo.mcp_config,
        max_turns=min(cfg.factory.max_turns, 12),
        max_cost_usd=max(0.5, min(cfg.egm.max_review_cost_usd, 2.0)),
        stall_timeout_sec=cfg.factory.stall_timeout_sec,
        job_timeout_sec=min(cfg.factory.job_timeout_sec, 480),
        context_limit_tokens=cfg.factory.context_limit_tokens,
        env=env,
        transcript_path=resolve_log,
        max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
        on_event=on_event_factory("resolve") if on_event_factory else None,
    )
    total_cost += res_hr.cost_usd
    if res_hr.ok:
        parsed = extract_json_block(res_hr.text, expect="dict")
        if isinstance(parsed, dict):
            raw_notes = parsed.get("resolution_notes")
            if isinstance(raw_notes, list):
                resolution_notes = [n for n in raw_notes if isinstance(n, dict)]
            cand_plan = TicketPlan.from_dict(parsed, fallback_ticket_id=ticket_id)
            if not cand_plan.design_markdown.strip():
                cand_plan.design_markdown = plan.design_markdown
            cand_plan.questions = _merge_questions(plan.questions, cand_plan.questions)
            errs = validate_plan(cand_plan, cfg.repos)
            if not errs:
                final_plan = cand_plan
                used_updated = True
            else:
                warnings.append("egm-resolve returned invalid PR DAG (kept draft plan): " + "; ".join(errs))
        else:
            warnings.append("egm-resolve did not return valid JSON (kept draft plan).")
    else:
        warnings.append(f"egm-resolve failed ({res_hr.failure_kind}): {res_hr.failure_message}")

    resolve_path.write_text(
        _render_resolve_markdown(resolution_notes, warnings, used_updated),
        encoding="utf-8",
    )

    fixes_applied = sum(1 for n in resolution_notes if str(n.get("action") or "").upper() == "PROPOSE_FIX")
    escalated_count = sum(1 for n in resolution_notes if str(n.get("action") or "").upper() == "ESCALATE")
    contested_count = sum(1 for n in resolution_notes if str(n.get("action") or "").upper() == "CONTEST")
    return {
        "ran": True,
        "mode": mode,
        "plugin_dir": str(plugin_dir or ""),
        "plan": final_plan,
        "review_count": len(review_reports),
        "fixes_applied": fixes_applied,
        "escalated_count": escalated_count,
        "contested_count": contested_count,
        "summary_path": str(summary_path),
        "resolve_path": str(resolve_path),
        "cost_usd": round(total_cost, 4),
        "warnings": warnings,
    }


def run_egm_drift_check(
    *,
    plan: TicketPlan,
    pr: PlanPR,
    design_md: str,
    worktree_path: Path,
    base_branch: str,
    diff_text: str,
    cfg: ForgeConfig,
    claude_bin: str,
    pr_dir: Path,
    env: Dict[str, str],
    on_event: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run an optional post-PR EGM drift check comparing the diff against `design.md`."""
    plugin_dir = discover_egm_plugin_dir(cfg.egm.plugin_dir)
    drift_log = pr_dir / "egm-drift.jsonl"
    drift_md_path = pr_dir / "egm-drift.md"
    hr = run_claude_headless(
        build_drift_report_prompt(plan, pr, design_md, base_branch, diff_text, plugin_dir),
        worktree_path,
        claude_bin=claude_bin,
        model=cfg.factory.model,
        allowed_tools=["Read", "Grep", "Glob"],
        max_turns=min(cfg.factory.max_turns, 8),
        max_cost_usd=1.0,
        stall_timeout_sec=cfg.factory.stall_timeout_sec,
        job_timeout_sec=min(cfg.factory.job_timeout_sec, 300),
        context_limit_tokens=cfg.factory.context_limit_tokens,
        env=env,
        transcript_path=drift_log,
        max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
        on_event=on_event,
    )
    text = (hr.text or "").strip() if hr.ok else f"Drift check failed ({hr.failure_kind}): {hr.failure_message}"
    drift_md_path.write_text(f"# EGM Drift Check — `{pr.id}`\n\n{text}\n", encoding="utf-8")
    return {
        "ok": hr.ok,
        "report": text,
        "has_drift": hr.ok and ("no drift detected" not in text.lower()),
        "report_path": str(drift_md_path),
        "cost_usd": hr.cost_usd,
    }


def egm_binary_available(cfg: ForgeConfig) -> Optional[str]:
    """Expose discovered EGM plugin path as string for `forge doctor`."""
    p = discover_egm_plugin_dir(cfg.egm.plugin_dir)
    return str(p) if p is not None else None


# Keep mypy/linters happy if caller checks discover_binary from this module
__all__ = [
    "DEFAULT_EGM_LEAN_REVIEWERS",
    "DEFAULT_EGM_SPEC_REVIEWERS",
    "EGM_FULL_STAGES",
    "build_drift_report_prompt",
    "build_egm_resolve_prompt",
    "build_goldfish_review_prompt",
    "discover_egm_plugin_dir",
    "egm_binary_available",
    "load_draft_template",
    "load_drift_instructions",
    "load_reviewer_persona",
    "normalize_egm_reviewer",
    "run_egm_drift_check",
    "run_egm_review_and_resolve",
]
