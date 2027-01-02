"""PR DAG planner models, validation, scheduling, and lean Active-context prompt builders."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .config import RepoConfig


@dataclass
class PlanPR:
    id: str
    repo: str
    title: str
    summary: str = ""
    depends_on: List[str] = field(default_factory=list)
    scope_tag: str = ""
    target_files: List[str] = field(default_factory=list)
    acceptance_criteria: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "repo": self.repo,
            "title": self.title,
            "summary": self.summary,
            "depends_on": list(self.depends_on),
            "scope_tag": self.scope_tag or self.id,
            "target_files": list(self.target_files),
            "acceptance_criteria": list(self.acceptance_criteria),
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "PlanPR":
        pid = str(data.get("id") or "").strip()
        return PlanPR(
            id=pid,
            repo=str(data.get("repo") or "").strip(),
            title=str(data.get("title") or pid).strip(),
            summary=str(data.get("summary") or "").strip(),
            depends_on=[str(d).strip() for d in (data.get("depends_on") or []) if str(d).strip()],
            scope_tag=str(data.get("scope_tag") or pid).strip(),
            target_files=[str(f).strip() for f in (data.get("target_files") or []) if str(f).strip()],
            acceptance_criteria=[str(c).strip() for c in (data.get("acceptance_criteria") or []) if str(c).strip()],
        )


@dataclass
class TicketPlan:
    ticket_id: str
    title: str
    summary: str
    prs: List[PlanPR]
    questions: List[str] = field(default_factory=list)
    design_markdown: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "title": self.title,
            "summary": self.summary,
            "prs": [p.to_dict() for p in self.prs],
            "questions": list(self.questions),
            "design_markdown": self.design_markdown,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any], fallback_ticket_id: str = "") -> "TicketPlan":
        prs = [PlanPR.from_dict(x) for x in (data.get("prs") or []) if isinstance(x, dict)]
        return TicketPlan(
            ticket_id=str(data.get("ticket_id") or fallback_ticket_id).strip(),
            title=str(data.get("title") or fallback_ticket_id).strip(),
            summary=str(data.get("summary") or "").strip(),
            prs=prs,
            questions=[str(q).strip() for q in (data.get("questions") or []) if str(q).strip()],
            design_markdown=str(data.get("design_markdown") or "").strip(),
        )


def validate_plan(plan: TicketPlan, repos: Dict[str, RepoConfig]) -> List[str]:
    """Validate PR DAG: non-empty, unique IDs, known repos, acyclic, max 1 same-repo parent."""
    errors: List[str] = []
    if not plan.prs:
        return ["Plan must contain at least one PR."]
    by_id: Dict[str, PlanPR] = {}
    for pr in plan.prs:
        if not pr.id:
            errors.append("Every PR must have a non-empty 'id'.")
            continue
        if pr.id in by_id:
            errors.append(f"Duplicate PR id: {pr.id}")
            continue
        by_id[pr.id] = pr
        if pr.repo not in repos:
            errors.append(f"PR '{pr.id}' references unknown repo '{pr.repo}' (configured: {sorted(repos.keys())}).")

    if errors:
        return errors

    indeg: Dict[str, int] = {pid: 0 for pid in by_id}
    children: Dict[str, List[str]] = {pid: [] for pid in by_id}
    for pr in plan.prs:
        same_repo_parents: List[str] = []
        for dep in pr.depends_on:
            if dep == pr.id:
                errors.append(f"PR '{pr.id}' cannot depend on itself.")
                continue
            if dep not in by_id:
                errors.append(f"PR '{pr.id}' depends on unknown PR '{dep}'.")
                continue
            indeg[pr.id] += 1
            children[dep].append(pr.id)
            if by_id[dep].repo == pr.repo:
                same_repo_parents.append(dep)
        if len(same_repo_parents) > 1:
            errors.append(
                f"PR '{pr.id}' has multiple same-repo parents ({same_repo_parents}); "
                "use a single linear parent for stacked git branches."
            )

    if errors:
        return errors

    # Kahn's algorithm for cycle detection
    q: deque = deque(pid for pid, d in indeg.items() if d == 0)
    visited = 0
    while q:
        cur = q.popleft()
        visited += 1
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if visited != len(by_id):
        errors.append("PR dependency graph contains a cycle.")
    return errors


def same_repo_parent(pr: PlanPR, plan: TicketPlan) -> Optional[PlanPR]:
    by_id = {p.id: p for p in plan.prs}
    for dep in pr.depends_on:
        parent = by_id.get(dep)
        if parent is not None and parent.repo == pr.repo:
            return parent
    return None


def resolve_base_branch(
    pr: PlanPR,
    plan: TicketPlan,
    repos: Dict[str, RepoConfig],
    pr_branch_map: Dict[str, str],
) -> str:
    parent = same_repo_parent(pr, plan)
    if parent is not None and parent.id in pr_branch_map:
        return pr_branch_map[parent.id]
    return repos[pr.repo].base_branch


def ready_prs(
    plan: TicketPlan,
    pr_statuses: Dict[str, str],
    stacked_mode: str = "stack",
) -> List[PlanPR]:
    done_states = {"DRAFT_OPEN", "READY_OPEN", "MERGED"} if stacked_mode == "stack" else {"MERGED"}
    out: List[PlanPR] = []
    for pr in plan.prs:
        if pr_statuses.get(pr.id, "PENDING") != "PENDING":
            continue
        if all(pr_statuses.get(dep) in done_states for dep in pr.depends_on):
            out.append(pr)
    return out


# ---------------------------------------------------------------------------
# Lean Active-context prompt builders (Memory Is Not Enough principle)
# ---------------------------------------------------------------------------

def build_plan_prompt(
    ticket: Dict[str, Any],
    repos: Dict[str, RepoConfig],
    hydrated_context: str = "",
    spec_text: str = "",
    egm_template: str = "",
) -> str:
    repo_list = "\n".join(
        f"- `{name}`: path=`{r.path}`, base_branch=`{r.base_branch}`"
        for name, r in repos.items()
    )
    parts = [
        "You are planning a multi-PR implementation for a software factory (`forge`).",
        "Inspect the repository schemas/types as needed (read-only — do NOT edit files).",
        "Split the ticket into minimal, reviewable PRs in a valid DAG (`depends_on`).",
        "PRs in the same repo with a `depends_on` link will be **stacked immediately** as separate draft PRs.",
        "IMPORTANT: For every status/state/enum field touched by this feature, list **every value** (especially terminal states like `closed`, `canceled`, `archived`, `deleted`) and ask which values count in writes vs. reads/load.",
        "IMPORTANT (Helper Reuse Inventory): Before proposing any new batching/chunking, pagination, caching, retry, concurrency, auth/scope, or provider/DB query wrapper, `Glob`/`Grep` `providers/`, `utils/`, `lib/`, `shared/`, `helpers/`, and sibling modules to discover and reuse existing repo helpers (cite reused helpers in `design_markdown` and `summary`).",
        "IMPORTANT (Behavioral Contracts Only): Write `acceptance_criteria` strictly as **observable behavior & boundary contracts** (inputs, outputs, limits, deduplication, ordering, error/status semantics, security invariants) — NEVER pin internal implementation mechanics like SQL/SOQL bind placeholder formatting (`IN (?)` vs `IN (?, ?)`) or manual loop shapes unless a public wire contract genuinely requires it.",
        "Batch parallel Read/Grep/Glob calls and wrap up repo inspection quickly so you leave plenty of turns to emit the final JSON plan.",
    ]
    if egm_template.strip() and not spec_text.strip():
        parts.extend(
            [
                "Structure `design_markdown` using the EGM Design Document Template below (Overview, The Problem, Goals, Non-Goals, Open Questions, Critical User Journeys, Technical Plan, Alternatives Considered, Non-Functional Requirements, Detailed Implementation Plan listing every target file marked `Create`/`Modify`/`Delete` with exact behavior/contracts, and Verification Plan).",
                "Do NOT put implementation code blocks inside `design_markdown` — specify interfaces, schemas, contracts, and file boundaries only.",
            ]
        )
    elif spec_text.strip():
        parts.append(
            "Treat `## Existing Spec / Design Doc` below as authoritative: preserve its architecture and decisions in `design_markdown` without contradicting them, and slice it cleanly into the PR DAG."
        )
    parts.extend(
        [
            "",
            "Return ONLY valid JSON matching this exact shape:",
            "```json",
            json.dumps(
                {
                    "ticket_id": ticket.get("id", ""),
                    "title": ticket.get("title", ""),
                    "summary": "<1-2 sentence plan summary>",
                    "prs": [
                        {
                            "id": "pr-1",
                            "repo": next(iter(repos.keys()), "backend"),
                            "title": "<short PR title>",
                            "summary": "<focused slice scope>",
                            "depends_on": [],
                            "scope_tag": "pr-1",
                            "target_files": ["rel/path/to/file"],
                            "acceptance_criteria": ["<concrete behavioral requirement>"],
                        }
                    ],
                    "questions": [
                        "<2-5 genuinely ambiguous edge-case or status-enum questions for human sign-off>"
                    ],
                    "design_markdown": "<concise technical design covering each PR>",
                },
                indent=2,
            ),
            "```",
            "",
            f"## Configured Repos\n{repo_list}",
            "",
            f"## Ticket `{ticket.get('id', '')}` — {ticket.get('title', '')}\n{ticket.get('body', '')}",
        ]
    )
    if hydrated_context.strip():
        parts.extend(["", "## Hydrated Context", hydrated_context.strip()[:12000]])
    if spec_text.strip():
        parts.extend(["", "## Existing Spec / Design Doc", spec_text.strip()[:16000]])
    elif egm_template.strip():
        parts.extend(["", "## EGM Design Document Template", egm_template.strip()[:12000]])
    return "\n".join(parts)


def build_reconcile_plan_prompt(
    plan: TicketPlan,
    answers_text: str,
    repos: Dict[str, RepoConfig],
) -> str:
    repo_list = "\n".join(
        f"- `{name}`: path=`{r.path}`, base_branch=`{r.base_branch}`"
        for name, r in repos.items()
    )
    return "\n".join(
        [
            "You are reconciling an existing `forge` multi-PR plan with confirmed human decisions.",
            "Inspect the repository read-only as needed (do NOT edit any files).",
            "Rewrite `prs` and `design_markdown` so every PR's `title`, `summary`, `target_files`, `acceptance_criteria`, and `design_markdown` are 100% consistent with the Confirmed Human Decisions below.",
            "Remove or overwrite any draft assumption contradicted by the human decisions.",
            "Preserve existing EGM section headings in `design_markdown`, remove answered items from `Open Questions`, and update `Detailed Implementation Plan` to match the confirmed decisions.",
            "If the human decisions expand scope (for example, adding a new UI tab or a batch presence endpoint), split or add stacked PRs keeping a valid acyclic DAG with at most 1 same-repo parent per PR.",
            "Whenever human answers introduce new capabilities (batch lookups, pagination, retries, new routes/tabs), `Glob`/`Grep` `providers/`, `utils/`, `lib/`, `shared/`, `helpers/`, and sibling modules FIRST and reuse existing shared helpers instead of proposing manual loops or duplicate wrappers.",
            "Specify exact module/function return-type contracts in `acceptance_criteria` as **observable behavior** (camelCase DTOs vs raw payloads, error codes, null/empty/dedupe/ordering behavior) — do NOT pin internal SQL/SOQL bind placeholder formatting (`IN (?)` vs `IN (?, ?)`) or manual loop mechanics unless a public wire contract genuinely requires it.",
            "Batch parallel Read/Grep/Glob calls and wrap up repo inspection quickly so you leave plenty of turns to emit the final JSON plan.",
            "",
            "Return ONLY valid JSON matching the `TicketPlan` schema (`\"questions\": []`).",
            "",
            f"## Configured Repos\n{repo_list}",
            "",
            "## Current Draft Plan JSON",
            "```json",
            json.dumps(plan.to_dict(), indent=2),
            "```",
            "",
            "## Confirmed Human Decisions",
            answers_text.strip(),
        ]
    )


def build_eval_author_prompt(
    brief_path: str,
    sealed_dir: str,
    repo_name: str,
    prs_for_repo: Sequence[PlanPR],
    base_branch: str,
    *,
    verigate_bin: str = "verigate",
) -> str:
    scope_lines = "\n".join(
        f"- `{p.scope_tag}` ({p.id}): {p.title}"
        for p in prs_for_repo
    )
    return "\n".join(
        [
            "You are the clean-room `verigate-eval-author` Goldfish.",
            f"Read ONLY `{brief_path}` and minimal test-runner config (do NOT read production implementation bodies).",
            f"Write black-box sealed acceptance holdout test file(s) strictly inside `{sealed_dir}` for repo `{repo_name}`.",
            "If that directory already contains holdout files from an unrelated earlier ticket, pass ONLY the newly written holdout file(s) to `acceptance seal` (and use a dedicated runner script if needed).",
            "Tag each holdout test file (or test block) with the matching scope tag so each PR runs its own slice:",
            scope_lines,
            "Use `# verigate-scope: <tag>` (Python/Elixir) or `// verigate-scope: <tag>` (TS/JS). Every scope tag listed above must appear in at least one sealed file.",
            "When mocking internal modules in JS/TS (e.g. Vitest/Jest `vi.mock`), preserve constants and non-function exports via `...(await vi.importActual(...))` (or export all referenced constants) so routes importing module constants do not fail on mock proxies.",
            "Test observable behavior and query semantics rather than brittle internal SQL/SOQL placeholder formatting (accept semantically equivalent single-array vs per-element parameter binds unless the contract explicitly mandates the wire representation).",
            f"IMPORTANT: `verigate acceptance seal` overwrites `eval_seal.json` on every invocation — do NOT run it once per PR. Pass ALL newly written holdout files together in ONE single command: `{verigate_bin} acceptance seal --repo . --base {base_branch} --holdout <sealed_file_1> <sealed_file_2> ... --test-cmd \"... {{holdout}}\" --strict --json`",
            "Never modify production files or pre-existing tests. Reply with seal status, assertion count, and category summary ONLY (never paste holdout source code).",
        ]
    )


def build_implement_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    answers_text: str,
    base_branch: str,
    parent_diff: str = "",
) -> str:
    criteria = "\n".join(f"- {c}" for c in pr.acceptance_criteria) or f"- Implement: {pr.summary or pr.title}"
    targets = "\n".join(f"- `{f}`" for f in pr.target_files) or "- (determine minimal files needed)"
    parts = [
        f"You are implementing **{pr.id}** of ticket `{plan.ticket_id}`: **{pr.title}**.",
        f"Keep changes strictly scoped to this PR (branched off `{base_branch}`).",
        "Do NOT run `git commit`, `git push`, or `gh pr create` — `forge` handles git & PR delivery deterministically.",
        "Do NOT weaken existing tests, add lint/typecheck suppressions, or swallow errors.",
        "Before writing any new batching/chunking, retry, concurrency, pagination, or provider/DB wrapper loop, search `providers/`, `utils/`, `lib/`, `shared/`, `helpers/`, and sibling modules for an existing shared helper and reuse it whenever behaviorally equivalent.",
        "",
        f"## Active PR Slice\n{pr.summary or pr.title}",
        "",
        f"## Target Files\n{targets}",
        "",
        f"## Acceptance Criteria\n{criteria}",
    ]
    if answers_text.strip():
        parts.extend(["", "## Confirmed Human Decisions & Edge Cases", answers_text.strip()])
    if parent_diff.strip():
        parts.extend(["", f"## Parent Stacked PR Context (`{base_branch}`)\n```diff\n{parent_diff[:8000]}\n```"])
    return "\n".join(parts)


def build_skeptic_prompt(brief_path: str) -> str:
    return "\n".join(
        [
            "You are the isolated white-box `verigate-skeptic` Goldfish reviewer.",
            f"Use the Read tool (never Bash/cat) to read `{brief_path}` first, then inspect referenced untouched callers/files using Read/Grep/Glob only (read-only).",
            "Do NOT edit any files. Apply strict severity calibration:",
            "- `BLOCKER`: confirmed logic bug, data corruption/duplication, wrong error contract, crash on valid input, auth/security bug, or stuck state.",
            "- `MAJOR`: real non-blocking risk or partial regression with a concrete trigger.",
            "- `NIT`: concrete minor issue only.",
            "Reply with ONLY JSONL (one JSON object per line) matching:",
            '{"path":"rel/file","line":42,"severity":"BLOCKER|MAJOR|NIT","summary":"...","quote":"exact verbatim code","executionTrace":"trigger -> failure","caller_guard_checked":true}',
            "If no concrete bug exists, reply with literal `NO FINDINGS`.",
        ]
    )


def build_catch_candidates_prompt(pr: PlanPR, base_branch: str, out_path: str) -> str:
    return "\n".join(
        [
            "You are writing adversarial catching JiTTests (read-only — do NOT edit repo source files).",
            f"Inspect the git diff against `{base_branch}` and related callers for **{pr.id}: {pr.title}**.",
            f"Write up to 6 targeted tests designed to PASS on `{base_branch}` and FAIL on the PR (or crash on brand-new code).",
            "Prefer repo path aliases (e.g. `~/` or configured package paths) over fragile relative imports (`../...`) since catching scratch tests run from repo root or `test/`/`tests/`.",
            "In JS/TS Vitest repos, explicitly import `describe, it, expect, vi` from `vitest`, preserve module constants via `...(await vi.importActual(...))` when mocking modules, and use JSX only when testing UI components.",
            "Keep every candidate fast and self-contained (mock external I/O so tests do not hit runner timeouts).",
            f"Output ONLY a JSON object (no prose) that will be saved to `{out_path}`:",
            '{"candidates":[{"id":"C1","target_file":"rel/path","is_new_code":false,"summary":"<1 sentence>","code":"<complete runnable test file>"}]}',
            "If the diff has no testable code changes, return `{\"candidates\":[]}`.",
        ]
    )


def build_repair_prompt(
    plan: TicketPlan,
    pr: PlanPR,
    pass_num: int,
    max_passes: int,
    code_blockers: Sequence[str],
    lint_output: str = "",
    test_output: str = "",
    verigate_summary: str = "",
    redacted_holdout_output: str = "",
    catch_findings: str = "",
) -> str:
    blockers_txt = "\n".join(f"- {b}" for b in code_blockers) or "- (see lint/test failures below)"
    parts = [
        f"## Repair Pass {pass_num}/{max_passes} — {pr.id} (`{plan.ticket_id}`)",
        "Fix ONLY the concrete failures listed below cleanly at their root cause.",
        "Do NOT weaken existing tests, add suppressions, swallow errors, or run `git commit`/`git push`.",
        "",
        f"## Code Blockers\n{blockers_txt}",
    ]
    if lint_output.strip():
        parts.extend(["", f"## Lint Failure\n```\n{lint_output[-2500:]}\n```"])
    if test_output.strip():
        parts.extend(["", f"## Test Failure\n```\n{test_output[-3000:]}\n```"])
    if redacted_holdout_output.strip():
        parts.extend(["", f"## Redacted Holdout Failure Output (Firewall-Safe)\n```\n{redacted_holdout_output[-3000:]}\n```"])
    if catch_findings.strip():
        parts.extend(["", f"## Catch Findings & Unverified PR Failures\n{catch_findings[-2500:]}"])
    if verigate_summary.strip():
        parts.extend(["", f"## Verigate Summary (Holdouts Redacted)\n{verigate_summary[-3500:]}"])
    return "\n".join(parts)
