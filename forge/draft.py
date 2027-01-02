"""Automatic ticket vagueness clarity gate and section-by-section EGM-draft state machine."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .config import ForgeConfig, RepoConfig
from .egm import discover_egm_plugin_dir, load_draft_template
from .runner import extract_json_block, run_claude_headless


DRAFT_SECTIONS = ("overview", "technical_plan", "alternatives", "implementation")

SECTION_TITLES: Dict[str, str] = {
    "overview": "Overview, Problem, Goals & Non-Goals",
    "technical_plan": "Technical Plan",
    "alternatives": "Alternatives Considered",
    "implementation": "Detailed Implementation Plan",
}


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def next_section(section: str) -> Optional[str]:
    try:
        idx = DRAFT_SECTIONS.index(section)
    except ValueError:
        return None
    if idx + 1 < len(DRAFT_SECTIONS):
        return DRAFT_SECTIONS[idx + 1]
    return None


@dataclass
class DecisionOption:
    id: str
    title: str
    mechanism: str = ""
    tradeoffs: str = ""
    failure_modes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "mechanism": self.mechanism,
            "tradeoffs": self.tradeoffs,
            "failure_modes": self.failure_modes,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any], idx: int = 1) -> "DecisionOption":
        return DecisionOption(
            id=str(data.get("id") or idx).strip(),
            title=str(data.get("title") or data.get("label") or f"Option {idx}").strip(),
            mechanism=str(data.get("mechanism") or "").strip(),
            tradeoffs=str(data.get("tradeoffs") or data.get("trade_offs") or "").strip(),
            failure_modes=str(data.get("failure_modes") or data.get("fails_when") or "").strip(),
        )


@dataclass
class DraftDecision:
    id: str
    question: str
    why: str = ""
    options: List[DecisionOption] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "why": self.why,
            "options": [o.to_dict() for o in self.options],
        }

    @staticmethod
    def from_dict(data: Dict[str, Any], idx: int = 1) -> "DraftDecision":
        raw_opts = data.get("options") if isinstance(data.get("options"), list) else []
        opts = [
            DecisionOption.from_dict(o, idx=i)
            for i, o in enumerate(raw_opts, start=1)
            if isinstance(o, dict)
        ]
        return DraftDecision(
            id=str(data.get("id") or f"D{idx}").strip(),
            question=str(data.get("question") or "").strip(),
            why=str(data.get("why") or "").strip(),
            options=opts,
        )


@dataclass
class DraftRound:
    round_num: int
    section: str
    action: str
    user_input: str = ""
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_num": self.round_num,
            "section": self.section,
            "action": self.action,
            "user_input": self.user_input,
            "created_at": self.created_at,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "DraftRound":
        return DraftRound(
            round_num=int(data.get("round_num") or 1),
            section=str(data.get("section") or "overview"),
            action=str(data.get("action") or "initial"),
            user_input=str(data.get("user_input") or ""),
            created_at=str(data.get("created_at") or _utc_now()),
        )


@dataclass
class DraftState:
    ticket_id: str
    ticket_title: str = ""
    status: str = "DRAFTING"
    current_section: str = "overview"
    completed_sections: List[str] = field(default_factory=list)
    clarity_gaps: List[str] = field(default_factory=list)
    summary: str = ""
    decisions: List[DraftDecision] = field(default_factory=list)
    draft_path: str = ""
    egm_mode: str = "lean"
    dry_run: bool = False
    history: List[DraftRound] = field(default_factory=list)
    total_cost_usd: float = 0.0
    updated_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "ticket_title": self.ticket_title,
            "status": self.status,
            "current_section": self.current_section,
            "completed_sections": list(self.completed_sections),
            "clarity_gaps": list(self.clarity_gaps),
            "summary": self.summary,
            "decisions": [d.to_dict() for d in self.decisions],
            "draft_path": self.draft_path,
            "egm_mode": self.egm_mode,
            "dry_run": self.dry_run,
            "history": [r.to_dict() for r in self.history],
            "total_cost_usd": round(float(self.total_cost_usd), 6),
            "updated_at": self.updated_at,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "DraftState":
        raw_decs = data.get("decisions") if isinstance(data.get("decisions"), list) else []
        raw_hist = data.get("history") if isinstance(data.get("history"), list) else []
        cur = str(data.get("current_section") or "overview").strip()
        if cur not in DRAFT_SECTIONS:
            cur = "overview"
        return DraftState(
            ticket_id=str(data.get("ticket_id") or "").strip(),
            ticket_title=str(data.get("ticket_title") or "").strip(),
            status=str(data.get("status") or "DRAFTING").strip(),
            current_section=cur,
            completed_sections=[
                str(s).strip()
                for s in (data.get("completed_sections") or [])
                if str(s).strip() in DRAFT_SECTIONS
            ],
            clarity_gaps=[str(g).strip() for g in (data.get("clarity_gaps") or []) if str(g).strip()],
            summary=str(data.get("summary") or "").strip(),
            decisions=[
                DraftDecision.from_dict(d, idx=i)
                for i, d in enumerate(raw_decs, start=1)
                if isinstance(d, dict)
            ],
            draft_path=str(data.get("draft_path") or "").strip(),
            egm_mode=str(data.get("egm_mode") or "lean").strip().lower(),
            dry_run=bool(data.get("dry_run", False)),
            history=[DraftRound.from_dict(r) for r in raw_hist if isinstance(r, dict)],
            total_cost_usd=float(data.get("total_cost_usd") or 0.0),
            updated_at=str(data.get("updated_at") or _utc_now()),
        )


def save_draft_state(run_dir: Path, state: DraftState) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    state.updated_at = _utc_now()
    target = run_dir / "draft_state.json"
    tmp = run_dir / "draft_state.json.tmp"
    tmp.write_text(json.dumps(state.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def load_draft_state(run_dir: Path) -> Optional[DraftState]:
    target = run_dir / "draft_state.json"
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return DraftState.from_dict(raw) if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Clarity gate (automatic vagueness detection)
# ---------------------------------------------------------------------------

_CONCRETE_SIGNAL_PAT = re.compile(
    r"(?:acceptance criteria|/api/|\.(?:py|ts|tsx|js|jsx|ex|exs|sql|go|rs)\b|endpoint|route|schema|migration|table\b)",
    re.IGNORECASE,
)


def heuristic_vagueness_signals(ticket: Dict[str, Any], hydrated_context: str = "") -> List[str]:
    """Return lightweight advisory signals suggesting a ticket may be underspecified."""
    signals: List[str] = []
    body = str(ticket.get("body") or "").strip()
    hydrated = (hydrated_context or "").strip()
    combined = f"{body}\n{hydrated}".strip()
    if len(body) < 80 and not hydrated:
        signals.append("Ticket body is very short (<80 chars) with no hydrated context.")
    if combined and not _CONCRETE_SIGNAL_PAT.search(combined):
        signals.append("No acceptance criteria, files, routes, or schemas mentioned.")
    return signals


def build_clarity_check_prompt(
    ticket: Dict[str, Any],
    repos: Dict[str, RepoConfig],
    hydrated_context: str = "",
    hints: Sequence[str] = (),
) -> str:
    repo_list = "\n".join(
        f"- `{name}`: path=`{r.path}`, base_branch=`{r.base_branch}`"
        for name, r in repos.items()
    )
    parts = [
        "You are assessing whether a software ticket is concrete enough to slice into a PR DAG right away (`CLEAR`) or needs interactive `egm-draft` design alignment first (`VAGUE`).",
        "Inspect the repository briefly (read-only — do NOT edit files).",
        "Calibration rule:",
        "- Return `VAGUE` ONLY when product behavior, entry points, scope/non-goals, or data rules are genuinely missing OR there is a multi-option architectural fork where guessing would risk building the wrong thing.",
        "- Return `CLEAR` for well-scoped bugfixes, tickets with clear acceptance criteria, or small mechanical changes.",
        "",
        "Return ONLY valid JSON matching:",
        "```json",
        json.dumps(
            {
                "clarity": "CLEAR",
                "confidence": "HIGH",
                "gaps": ["<missing product/scope/status-enum detail if VAGUE>"],
                "architectural_forks": ["<decision with >1 defensible approach if VAGUE>"],
                "rationale": "<1-2 sentence explanation>",
            },
            indent=2,
        ),
        "```",
        "",
        f"## Configured Repos\n{repo_list}",
        "",
        f"## Ticket `{ticket.get('id', '')}` — {ticket.get('title', '')}\n{ticket.get('body', '')}",
    ]
    if hydrated_context.strip():
        parts.extend(["", "## Hydrated Context", hydrated_context.strip()[:10000]])
    if hints:
        parts.extend(["", "## Advisory Signals", *(f"- {h}" for h in hints)])
    return "\n".join(parts)


def assess_ticket_clarity(
    *,
    ticket: Dict[str, Any],
    repos: Dict[str, RepoConfig],
    hydrated_context: str,
    cfg: ForgeConfig,
    claude_bin: str,
    run_dir: Path,
    env: Dict[str, str],
    on_event: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run read-only clarity gate; fail safe to CLEAR if LLM output is unreadable."""
    hints = heuristic_vagueness_signals(ticket, hydrated_context)
    first_repo = next(iter(repos.values()))
    extra_dirs = [r.path for r in list(repos.values())[1:] if r.path.is_dir()]
    prompt = build_clarity_check_prompt(ticket, repos, hydrated_context=hydrated_context, hints=hints)
    hr = run_claude_headless(
        prompt,
        first_repo.path,
        claude_bin=claude_bin,
        model=cfg.factory.model,
        allowed_tools=["Read", "Grep", "Glob"],
        add_dirs=extra_dirs,
        mcp_config=first_repo.mcp_config,
        max_turns=min(cfg.factory.max_turns, 12),
        max_cost_usd=min(cfg.factory.max_cost_per_pr_usd, 0.75),
        stall_timeout_sec=cfg.factory.stall_timeout_sec,
        job_timeout_sec=min(cfg.factory.job_timeout_sec, 240),
        context_limit_tokens=cfg.factory.context_limit_tokens,
        env=env,
        transcript_path=run_dir / "clarity.jsonl",
        max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
        on_event=on_event,
    )
    parsed = extract_json_block(hr.text, expect="dict") if hr.ok else None
    if not isinstance(parsed, dict):
        warn = (
            f"Clarity gate failed ({hr.failure_kind}): {hr.failure_message}"
            if not hr.ok
            else "Clarity gate returned unreadable JSON; defaulting to CLEAR."
        )
        out = {
            "clarity": "CLEAR",
            "confidence": "LOW",
            "gaps": [],
            "architectural_forks": [],
            "rationale": warn,
            "cost_usd": hr.cost_usd,
            "warning": warn,
        }
        (run_dir / "clarity.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out

    clarity = str(parsed.get("clarity") or "CLEAR").strip().upper()
    if clarity not in ("CLEAR", "VAGUE"):
        clarity = "CLEAR"
    out = {
        "clarity": clarity,
        "confidence": str(parsed.get("confidence") or "MEDIUM").strip().upper(),
        "gaps": [str(x).strip() for x in (parsed.get("gaps") or []) if str(x).strip()],
        "architectural_forks": [
            str(x).strip() for x in (parsed.get("architectural_forks") or []) if str(x).strip()
        ],
        "rationale": str(parsed.get("rationale") or "").strip(),
        "cost_usd": hr.cost_usd,
        "warning": "",
    }
    (run_dir / "clarity.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Section-by-section EGM-draft execution
# ---------------------------------------------------------------------------

_SECTION_INSTRUCTIONS: Dict[str, str] = {
    "overview": (
        "Draft the header plus **The Problem**, **Overview**, **Goals**, and **Non-Goals** sections. "
        "Focus strictly on *why*, user-visible behavior, scope boundaries, and every status/enum value touched by the feature. "
        "Flag missing product decisions as structured `decisions` items."
    ),
    "technical_plan": (
        "Draft the **Technical Plan** section covering architecture, components, API/schema contracts, data flow, and edge-case handling (including terminal statuses like closed/canceled/archived/deleted). "
        "Before proposing new loops or wrappers (batching/chunking, pagination, caching, retries, concurrency, auth/scope, provider/DB queries), `Glob`/`Grep` `providers/`, `utils/`, `lib/`, `shared/`, `helpers/`, and sibling modules to reuse existing shared helpers. "
        "Keep contracts strictly behavioral — avoid pinning internal SQL/SOQL bind placeholder formatting (`IN (?)` vs `IN (?, ?)`) unless a wire contract requires it. "
        "Include text-based ASCII/Mermaid diagrams where useful. "
        "Do NOT pick between competing architectural approaches yourself — surface them as structured `decisions` items with 2-3 unranked options."
    ),
    "alternatives": (
        "Draft the **Alternatives Considered** section detailing rejected approaches and concrete technical trade-offs. "
        "Honor choices already recorded in Draft History (`Rejected by author: ...`)."
    ),
    "implementation": (
        "Draft the **Detailed Implementation Plan** listing EVERY file to Create/Modify/Delete with rationale, exact behavioral interfaces/contracts, reused shared repo helpers (checked in `providers/`, `utils/`, `lib/`, `shared/`, `helpers/`), and test coverage notes. "
        "NO implementation code blocks — pseudocode, schemas, and signatures only."
    ),
}


def build_draft_section_prompt(
    *,
    ticket: Dict[str, Any],
    repos: Dict[str, RepoConfig],
    section: str,
    current_draft_md: str = "",
    clarity_gaps: Sequence[str] = (),
    history: Sequence[DraftRound] = (),
    hydrated_context: str = "",
    revision_feedback: str = "",
    finish_remaining: bool = False,
    egm_template: str = "",
) -> str:
    repo_list = "\n".join(
        f"- `{name}`: path=`{r.path}`, base_branch=`{r.base_branch}`"
        for name, r in repos.items()
    )
    if finish_remaining:
        idx = DRAFT_SECTIONS.index(section) if section in DRAFT_SECTIONS else 0
        targets = DRAFT_SECTIONS[idx:]
        sec_guide = "\n".join(f"- **{s}**: {_SECTION_INSTRUCTIONS[s]}" for s in targets)
        task_line = f"Complete ALL remaining section(s) in one pass: {', '.join(targets)}."
    else:
        sec_guide = f"- **{section}**: {_SECTION_INSTRUCTIONS.get(section, _SECTION_INSTRUCTIONS['overview'])}"
        task_line = f"Draft or revise ONLY the `{section}` section ({SECTION_TITLES.get(section, section)})."

    parts = [
        "You are running headless `egm-draft` inside `forge` to turn an underspecified ticket into a precise design document.",
        "Inspect the repository read-only as needed (do NOT edit any repository files).",
        "Core EGM rules:",
        "- Plain, direct English; avoid filler, buzzwords, or promotional adjectives.",
        "- Stress-test assumptions and expose missing edge cases or blind spots first.",
        "- NO implementation code blocks (interfaces, schemas, pseudocode, and file lists only).",
        "- **Author Decides Architecture (Rule 13):** Whenever >1 defensible approach exists, present 2-3 options in `decisions` with `mechanism`, `tradeoffs`, and `failure_modes`. Do NOT rank options, mark a default, or write `(Recommended)`.",
        "- Preserve already-approved sections in `## Current Draft` verbatim unless directly affected by revision feedback or selected options.",
        "",
        f"## Active Task\n{task_line}",
        sec_guide,
        "",
        "Return ONLY valid JSON matching this exact shape:",
        "```json",
        json.dumps(
            {
                "draft_markdown": "<full updated design_draft.md markdown>",
                "section_summary": "<2-3 concise bullet points summarizing key additions/decisions>",
                "decisions": [
                    {
                        "id": "D1",
                        "question": "<single concrete decision needed from the author>",
                        "why": "<1 sentence explaining what breaks or differs>",
                        "options": [
                            {
                                "id": "1",
                                "title": "<short option label>",
                                "mechanism": "<how it works>",
                                "tradeoffs": "<pros/cons>",
                                "failure_modes": "<when this fails or hurts>",
                            }
                        ],
                    }
                ],
            },
            indent=2,
        ),
        "```",
        "",
        f"## Configured Repos\n{repo_list}",
        "",
        f"## Ticket `{ticket.get('id', '')}` — {ticket.get('title', '')}\n{ticket.get('body', '')}",
    ]
    if hydrated_context.strip():
        parts.extend(["", "## Hydrated Context", hydrated_context.strip()[:10000]])
    if clarity_gaps:
        parts.extend(["", "## Detected Clarity Gaps", *(f"- {g}" for g in clarity_gaps)])
    if history:
        hist_lines = [
            f"- r{r.round_num} [{r.section}] `{r.action}`: {r.user_input or '(approved as drafted)'}"
            for r in history[-12:]
        ]
        parts.extend(["", "## Draft Decision History", *hist_lines])
    if revision_feedback.strip():
        parts.extend(["", "## Author Feedback / Selection to Apply", revision_feedback.strip()])
    if current_draft_md.strip():
        parts.extend(["", "## Current Draft (`design_draft.md`)", current_draft_md.strip()[:20000]])
    elif egm_template.strip():
        parts.extend(["", "## EGM Design Document Template", egm_template.strip()[:8000]])
    return "\n".join(parts)


def run_draft_section(
    *,
    state: DraftState,
    ticket: Dict[str, Any],
    repos: Dict[str, RepoConfig],
    section: str,
    hydrated_context: str,
    cfg: ForgeConfig,
    claude_bin: str,
    run_dir: Path,
    env: Dict[str, str],
    revision_feedback: str = "",
    finish_remaining: bool = False,
    on_event: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Execute one section (or remaining sections) of headless `egm-draft`."""
    draft_path = Path(state.draft_path) if state.draft_path else (run_dir / "design_draft.md")
    current_draft_md = ""
    if draft_path.is_file():
        try:
            current_draft_md = draft_path.read_text(encoding="utf-8")
        except OSError:
            current_draft_md = ""

    egm_template = load_draft_template(discover_egm_plugin_dir(cfg.egm.plugin_dir))
    first_repo = next(iter(repos.values()))
    extra_dirs = [r.path for r in list(repos.values())[1:] if r.path.is_dir()]
    prompt = build_draft_section_prompt(
        ticket=ticket,
        repos=repos,
        section=section,
        current_draft_md=current_draft_md,
        clarity_gaps=state.clarity_gaps,
        history=state.history,
        hydrated_context=hydrated_context,
        revision_feedback=revision_feedback,
        finish_remaining=finish_remaining,
        egm_template=egm_template,
    )
    round_tag = len(state.history) + 1
    log_name = f"draft-{'finish' if finish_remaining else section}-r{round_tag}.jsonl"
    hr = run_claude_headless(
        prompt,
        first_repo.path,
        claude_bin=claude_bin,
        model=cfg.factory.model,
        allowed_tools=["Read", "Grep", "Glob"],
        add_dirs=extra_dirs,
        mcp_config=first_repo.mcp_config,
        max_turns=min(cfg.factory.max_turns, 24),
        max_cost_usd=min(cfg.factory.max_cost_per_pr_usd, 2.0),
        stall_timeout_sec=cfg.factory.stall_timeout_sec,
        job_timeout_sec=min(cfg.factory.job_timeout_sec, 480),
        context_limit_tokens=cfg.factory.context_limit_tokens,
        env=env,
        transcript_path=run_dir / log_name,
        max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
        on_event=on_event,
    )
    state.total_cost_usd = round(state.total_cost_usd + hr.cost_usd, 6)
    if not hr.ok:
        save_draft_state(run_dir, state)
        return {
            "ok": False,
            "state": state,
            "cost_usd": hr.cost_usd,
            "error": f"Draft failed ({hr.failure_kind}): {hr.failure_message}",
        }
    parsed = extract_json_block(hr.text, expect="dict")
    draft_md = str((parsed or {}).get("draft_markdown") or "").strip() if isinstance(parsed, dict) else ""
    if not draft_md:
        save_draft_state(run_dir, state)
        return {
            "ok": False,
            "state": state,
            "cost_usd": hr.cost_usd,
            "error": "egm-draft did not return valid JSON with non-empty `draft_markdown`.",
        }

    draft_path.parent.mkdir(parents=True, exist_ok=True)
    draft_path.write_text(draft_md + "\n", encoding="utf-8")
    state.draft_path = str(draft_path)
    state.summary = str(parsed.get("section_summary") or "").strip()
    raw_decs = parsed.get("decisions") if isinstance(parsed.get("decisions"), list) else []
    state.decisions = [
        DraftDecision.from_dict(d, idx=i)
        for i, d in enumerate(raw_decs, start=1)
        if isinstance(d, dict)
    ]
    save_draft_state(run_dir, state)
    return {
        "ok": True,
        "state": state,
        "cost_usd": hr.cost_usd,
        "error": "",
    }


def format_draft_gate_markdown(state: DraftState) -> str:
    """Render concise CLI gate summary for the active `egm-draft` section."""
    step_parts: List[str] = []
    for sec in DRAFT_SECTIONS:
        if sec in state.completed_sections:
            step_parts.append(f"{sec} ✓")
        elif sec == state.current_section and state.status == "DRAFTING":
            step_parts.append(f"{sec} ●")
        else:
            step_parts.append(f"{sec} ○")

    title_part = f": {state.ticket_title}" if state.ticket_title else ""
    lines: List[str] = [
        f"## EGM Draft — `{state.ticket_id}`{title_part}",
        f"**Progress:** {' -> '.join(step_parts)}",
        f"**Active section:** `{state.current_section}` ({SECTION_TITLES.get(state.current_section, state.current_section)}) | **Cost:** `${state.total_cost_usd:.2f}`",
        f"**Draft file (editable):** `{state.draft_path}`",
    ]
    if state.clarity_gaps and state.current_section == "overview":
        lines.extend(["", "### Why `egm-draft` Triggered", *(f"- {g}" for g in state.clarity_gaps)])
    if state.summary:
        lines.extend(["", "### Section Summary", state.summary])
    if state.decisions:
        lines.extend(["", "### Open Decisions (Author Decides)"])
        for dec in state.decisions:
            why_part = f" — _{dec.why}_" if dec.why else ""
            lines.append(f"- **`{dec.id}`**: {dec.question}{why_part}")
            for opt in dec.options:
                details: List[str] = []
                if opt.mechanism:
                    details.append(f"how: {opt.mechanism}")
                if opt.tradeoffs:
                    details.append(f"trade-offs: {opt.tradeoffs}")
                if opt.failure_modes:
                    details.append(f"fails when: {opt.failure_modes}")
                tail = f" ({'; '.join(details)})" if details else ""
                lines.append(f"  - `[{opt.id}]` **{opt.title}**{tail}")
    if state.status == "DRAFTING":
        lines.extend(
            [
                "",
                "### Next Step",
                f"- Approve & continue: `forge draft {state.ticket_id} --approve` (optional `--choose \"...\"` / `--notes \"...\"`)",
                f"- Revise this section: `forge draft {state.ticket_id} --revise \"...\"`",
                f"- Finish remaining sections in one pass: `forge draft {state.ticket_id} --finish`",
            ]
        )
    return "\n".join(lines).strip()
