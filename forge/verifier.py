"""Deterministic Python bridge to Verigate CLI (sealed holdouts, skeptic, catch, report)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import ForgeConfig, RepoConfig
from .planner import PlanPR, build_catch_candidates_prompt, build_eval_author_prompt, build_skeptic_prompt
from .runner import extract_json_block, run_claude_headless


def _run_verigate(
    verigate_bin: str,
    args: Sequence[str],
    cwd: Path,
    *,
    env: Optional[Dict[str, str]] = None,
    stdin_text: Optional[str] = None,
    timeout: int = 300,
) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            [verigate_bin, *args],
            cwd=str(cwd),
            env=env,
            input=stdin_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def seal_repo_holdouts(
    *,
    repo_cfg: RepoConfig,
    prs_for_repo: Sequence[PlanPR],
    spec_file: Path,
    verigate_bin: str,
    claude_bin: Optional[str],
    cfg: ForgeConfig,
    env: Dict[str, str],
    run_dir: Path,
    base_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Initialize eval brief once per repo and invoke clean-room eval-author to seal holdouts."""
    eff_base = base_ref or repo_cfg.base_branch
    target_files: List[str] = []
    seen = set()
    for p in prs_for_repo:
        for tf in p.target_files:
            if tf not in seen:
                seen.add(tf)
                target_files.append(tf)

    init_args = [
        "acceptance", "init",
        "--repo", str(repo_cfg.path),
        "--requirements-file", str(spec_file),
        "--base", eff_base,
        "--json",
    ]
    if target_files:
        init_args.extend(["--target-files", *target_files])

    rc, out, err = _run_verigate(verigate_bin, init_args, repo_cfg.path, env=env, timeout=120)
    if rc != 0:
        return {"ok": False, "error": f"verigate acceptance init failed: {(err or out)[-400:]}", "cost_usd": 0.0}
    try:
        meta = json.loads(out)
    except json.JSONDecodeError:
        return {"ok": False, "error": f"Invalid acceptance init JSON: {out[:200]}", "cost_usd": 0.0}

    brief_path = str(meta.get("path") or "")
    sealed_dir = str(meta.get("sealedDir") or "")
    if not brief_path or not sealed_dir:
        return {"ok": False, "error": "acceptance init did not return brief path/sealedDir", "cost_usd": 0.0}

    prompt = build_eval_author_prompt(
        brief_path,
        sealed_dir,
        repo_cfg.name,
        prs_for_repo,
        eff_base,
        verigate_bin=verigate_bin,
    )
    hr = run_claude_headless(
        prompt,
        repo_cfg.path,
        claude_bin=claude_bin,
        model=cfg.factory.model,
        allowed_tools=["Read", "Write", "Bash", "Grep", "Glob"],
        mcp_config=repo_cfg.mcp_config,
        max_turns=min(cfg.factory.max_turns, 30),
        max_cost_usd=cfg.factory.max_cost_per_pr_usd,
        stall_timeout_sec=cfg.factory.stall_timeout_sec,
        job_timeout_sec=cfg.factory.job_timeout_sec,
        context_limit_tokens=cfg.factory.context_limit_tokens,
        env=env,
        transcript_path=run_dir / f"seal-{repo_cfg.name}.jsonl",
        max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
    )
    seal_path = Path(sealed_dir).parent.parent / "eval_seal.json"
    sealed_ok = False
    if seal_path.is_file():
        try:
            seal_data = json.loads(seal_path.read_text(encoding="utf-8"))
            sealed_ok = bool(seal_data.get("ok"))
        except (OSError, json.JSONDecodeError):
            sealed_ok = False
    return {
        "ok": hr.ok and sealed_ok,
        "sealed": sealed_ok,
        "briefPath": brief_path,
        "sealedDir": sealed_dir,
        "cost_usd": hr.cost_usd,
        "summary": hr.text[:600],
        "error": "" if (hr.ok and sealed_ok) else (hr.failure_message or "Holdout seal not created/verified"),
    }


def _safe_json_dict(raw: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _format_anti_cheat_lines(violations: Sequence[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    for v in violations[:15]:
        if not isinstance(v, dict):
            continue
        loc = f"{v.get('path') or v.get('file') or '?'}:{v.get('line') or '?'}"
        rule = str(v.get("rule") or v.get("kind") or "anti-cheat")
        msg = str(v.get("message") or v.get("summary") or v.get("detail") or "")
        lines.append(f"- `{loc}` — **{rule}**: {msg}".strip())
    return lines


def run_verigate_pass(
    worktree: Path,
    *,
    pr: PlanPR,
    base_branch: str,
    verigate_bin: str,
    claude_bin: Optional[str],
    cfg: ForgeConfig,
    repo_cfg: RepoConfig,
    env: Dict[str, str],
    pr_dir: Path,
    pass_num: int,
    max_passes: int,
    has_seal: bool,
    remaining_cost_usd: float,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Execute one full lean Verigate verification pass against the current PR worktree."""
    def _emit(msg: str) -> None:
        if progress is not None:
            progress(msg)

    total_cost = 0.0
    majors: List[Dict[str, Any]] = []
    anti_cheat_violations: List[Dict[str, Any]] = []
    redacted_chunks: List[str] = []
    catch_lines: List[str] = []
    holdout_ok = True
    holdout_summary = "skipped (no seal)"
    holdout_reason = ""

    # 1. Anti-cheat diff audit
    rc_ad, out_ad, err_ad = _run_verigate(
        verigate_bin,
        ["acceptance", "audit-diff", "--repo", str(worktree), "--base", base_branch, "--strict", "--json"],
        worktree,
        env=env,
        timeout=60,
    )
    ad_data = _safe_json_dict(out_ad)
    audit_ok = bool(ad_data["ok"]) if "ok" in ad_data else (rc_ad == 0)
    if isinstance(ad_data.get("violations"), list):
        anti_cheat_violations = list(ad_data["violations"])

    # 2. Sealed pre-coding holdouts (when active for this ticket/repo)
    if has_seal:
        _emit("running sealed holdouts...")
        rc_acc, out_acc, err_acc = _run_verigate(
            verigate_bin,
            [
                "acceptance", "run",
                "--repo", str(worktree),
                "--base", base_branch,
                "--scope", pr.scope_tag or pr.id,
                "--trials", "3",
                "--redact-holdout",
                "--fail-fast",
                "--strict",
                "--json",
            ],
            worktree,
            env=env,
            timeout=300,
        )
        acc_data = _safe_json_dict(out_acc)
        holdout_ok = bool(acc_data["ok"]) if "ok" in acc_data else (rc_acc == 0)
        holdout_status = str(acc_data.get("status") or ("PASS" if holdout_ok else "HOLDOUT_FAILED"))
        holdout_reason = str(acc_data.get("reason") or (err_acc or out_acc).strip()[:300])
        trials_passed = int(acc_data.get("trialsPassed") or 0)
        trials_total = int(acc_data.get("trialsTotal") or 0)
        if trials_total > 0:
            holdout_summary = f"{holdout_status} ({trials_passed}/{trials_total})"
        else:
            holdout_summary = holdout_status

        for t in acc_data.get("trials") or []:
            if isinstance(t, dict) and not t.get("ok") and str(t.get("output") or "").strip():
                redacted_chunks.append(f"[trial {t.get('trial', '?')}]\n{str(t['output']).strip()}")
        if acc_data.get("p2pRequired") and not acc_data.get("p2pOk") and str(acc_data.get("p2pOutput") or "").strip():
            redacted_chunks.append(f"[regression]\n{str(acc_data['p2pOutput']).strip()}")
        if not anti_cheat_violations and isinstance((acc_data.get("antiCheat") or {}).get("violations"), list):
            anti_cheat_violations = list(acc_data["antiCheat"]["violations"])

        if holdout_ok:
            _emit(f"holdouts PASSED ({trials_passed}/{trials_total})" if trials_total else "holdouts PASSED")
        else:
            _emit(
                f"holdouts FAILED ({holdout_summary}) — skipping skeptic/catch until holdouts pass"
            )

    fast_fail = (not audit_ok) or (has_seal and not holdout_ok)
    if fast_fail and not audit_ok:
        _emit(
            f"anti-cheat violations found ({len(anti_cheat_violations)}) — skipping skeptic/catch until resolved"
        )

    # 3. White-box cross-module skeptic review (isolated read-only)
    if not fast_fail:
        rc_sb, out_sb, _ = _run_verigate(
            verigate_bin,
            ["skeptic", "brief", "--repo", str(worktree), "--base", base_branch, "--json"],
            worktree,
            env=env,
            timeout=90,
        )
        if rc_sb == 0 and claude_bin:
            sb_meta = _safe_json_dict(out_sb)
            brief_path = str(sb_meta.get("path") or "")
            if brief_path:
                _emit(f"running skeptic... (details: {pr_dir / f'skeptic-pass-{pass_num}.jsonl'})")
                s_hr = run_claude_headless(
                    build_skeptic_prompt(brief_path),
                    worktree,
                    claude_bin=claude_bin,
                    model=cfg.factory.model,
                    allowed_tools=["Read", "Grep", "Glob"],
                    mcp_config=None,
                    max_turns=20,
                    max_cost_usd=max(0.5, remaining_cost_usd),
                    stall_timeout_sec=cfg.factory.stall_timeout_sec,
                    job_timeout_sec=min(cfg.factory.job_timeout_sec, 600),
                    context_limit_tokens=cfg.factory.context_limit_tokens,
                    env=env,
                    transcript_path=pr_dir / f"skeptic-pass-{pass_num}.jsonl",
                    max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
                )
                total_cost += s_hr.cost_usd
                if s_hr.ok and s_hr.text.strip():
                    _rc_sv, out_sv, _ = _run_verigate(
                        verigate_bin,
                        ["skeptic", "verify", "--repo", str(worktree), "--base", base_branch, "--strict", "--json"],
                        worktree,
                        env=env,
                        stdin_text=s_hr.text,
                        timeout=60,
                    )
                    sv_data = _safe_json_dict(out_sv)
                    for item in sv_data.get("accepted") or []:
                        if str(item.get("severity") or "").upper() == "MAJOR":
                            majors.append(item)

    # 4. Executable catching JiTTests via read-only candidate writer
    if not fast_fail and claude_bin and (cfg.factory.max_cost_per_pr_usd <= 0 or (remaining_cost_usd - total_cost) > 0.2):
        cands_path = pr_dir / f"catch_candidates_pass_{pass_num}.json"
        _emit(f"running catch... (details: {pr_dir / f'catch-writer-pass-{pass_num}.jsonl'})")
        c_hr = run_claude_headless(
            build_catch_candidates_prompt(pr, base_branch, str(cands_path)),
            worktree,
            claude_bin=claude_bin,
            model=cfg.factory.model,
            allowed_tools=["Read", "Grep", "Glob"],
            mcp_config=None,
            max_turns=20,
            max_cost_usd=max(0.5, remaining_cost_usd - total_cost),
            stall_timeout_sec=cfg.factory.stall_timeout_sec,
            job_timeout_sec=min(cfg.factory.job_timeout_sec, 600),
            context_limit_tokens=cfg.factory.context_limit_tokens,
            env=env,
            transcript_path=pr_dir / f"catch-writer-pass-{pass_num}.jsonl",
            max_rate_limit_sleep_sec=cfg.factory.max_rate_limit_sleep_sec,
        )
        total_cost += c_hr.cost_usd
        parsed_cands = extract_json_block(c_hr.text, expect="any") if c_hr.ok else None
        if isinstance(parsed_cands, list):
            parsed_cands = {"candidates": parsed_cands}
        if isinstance(parsed_cands, dict) and isinstance(parsed_cands.get("candidates"), list):
            cands_path.write_text(json.dumps(parsed_cands, indent=2) + "\n", encoding="utf-8")
            catch_args = [
                "catch",
                "--repo", str(worktree),
                "--base", base_branch,
                "--candidates-file", str(cands_path),
                "--intent", f"{pr.title}: {pr.summary}",
                "--strict",
                "--json",
            ]
            _rc_catch, out_catch, _err_catch = _run_verigate(verigate_bin, catch_args, worktree, env=env, timeout=300)
            catch_data = _safe_json_dict(out_catch)
            for b in catch_data.get("confirmedBugs") or []:
                if isinstance(b, dict):
                    catch_lines.append(
                        f"- **[BLOCKER] {b.get('id', '?')}** `{b.get('targetFile') or '?'}` — {b.get('summary', '')}"
                    )
            for d in catch_data.get("droppedCandidates") or []:
                if isinstance(d, dict) and d.get("failedOnPr"):
                    catch_lines.append(
                        f"- **[UNVERIFIED_PR_FAILURE] {d.get('id', '?')}** `{d.get('targetFile') or '?'}` — {d.get('summary', '')}"
                    )

    # 5. Unified tamper-evident report + VRR-Stop
    rc_rep, out_rep, err_rep = _run_verigate(
        verigate_bin,
        [
            "report",
            "--repo", str(worktree),
            "--base", base_branch,
            "--profile", "auto",
            "--record-pass",
            "--max-passes", str(max(1, max_passes)),
            "--strict",
            "--json",
        ],
        worktree,
        env=env,
        timeout=90,
    )
    if "unrecognized arguments" in (err_rep or ""):
        rc_rep, out_rep, err_rep = _run_verigate(
            verigate_bin,
            [
                "report",
                "--repo", str(worktree),
                "--base", base_branch,
                "--strict",
                "--json",
            ],
            worktree,
            env=env,
            timeout=90,
        )
    _rc_md, out_md, _ = _run_verigate(
        verigate_bin,
        [
            "report",
            "--repo", str(worktree),
            "--base", base_branch,
            "--profile", "auto",
            "--markdown",
        ],
        worktree,
        env=env,
        timeout=60,
    )
    try:
        rep_data = json.loads(out_rep)
    except json.JSONDecodeError:
        rep_data = {
            "ok": rc_rep == 0,
            "verdict": "VERIGATE BLOCKED" if rc_rep != 0 else "VERIGATE PASS",
            "codeBlockers": [err_rep.strip()[:300] or "Failed to parse verigate report JSON"],
            "processGaps": [],
            "warnings": [],
            "vrrStop": {"decision": "STOP_CAP" if pass_num >= max_passes else "CONTINUE_REPAIR"},
        }

    code_blockers = list(rep_data.get("codeBlockers") or [])
    process_gaps = list(rep_data.get("processGaps") or [])
    warnings = list(rep_data.get("warnings") or [])
    vrr_stop = rep_data.get("vrrStop") if isinstance(rep_data.get("vrrStop"), dict) else {}

    # Fail-closed guard when fast_fail triggered and report returned no blocker line
    if fast_fail and not code_blockers:
        if has_seal and not holdout_ok:
            code_blockers.append(holdout_reason or "Sealed holdout acceptance failed")
        if not audit_ok:
            code_blockers.append("Anti-cheat violations detected in diff")

    anti_cheat_lines = _format_anti_cheat_lines(anti_cheat_violations)
    redacted_holdout_output = "\n\n".join(redacted_chunks).strip()
    if anti_cheat_lines and "anti-cheat" not in redacted_holdout_output.lower():
        ac_block = "Anti-cheat violations:\n" + "\n".join(anti_cheat_lines)
        redacted_holdout_output = (redacted_holdout_output + "\n\n" + ac_block).strip() if redacted_holdout_output else ac_block
    catch_findings = "\n".join(catch_lines).strip()

    verdict_str = str(rep_data.get("verdict") or ("VERIGATE BLOCKED" if code_blockers else "VERIGATE PASS"))
    if fast_fail and verdict_str == "VERIGATE PASS":
        verdict_str = "VERIGATE BLOCKED"

    # Persist human-readable pass TLDR files
    pass_md_path = pr_dir / f"verigate-pass-{pass_num}.md"
    pass_json_path = pr_dir / f"verigate-pass-{pass_num}.json"
    md_parts = [
        f"# Verigate Pass {pass_num}/{max_passes} — {pr.id}",
        "",
        f"- **Verdict:** `{verdict_str}`",
        f"- **Fast-fail:** `{fast_fail}` | **Holdouts:** `{holdout_summary}` | **Audit OK:** `{audit_ok}`",
        f"- **Code Blockers:** {len(code_blockers)} | **Verified Majors:** {len(majors)} | **Cost:** `${total_cost:.2f}`",
    ]
    if code_blockers:
        md_parts.extend(["", "## Code Blockers", *(f"- {b}" for b in code_blockers)])
    if anti_cheat_lines:
        md_parts.extend(["", "## Anti-Cheat Violations", *anti_cheat_lines])
    if redacted_holdout_output:
        md_parts.extend(["", "## Redacted Holdout Failure Output", "```", redacted_holdout_output, "```"])
    if majors:
        md_parts.extend(["", "## Verified Majors", *(f"- `{m.get('path', '?')}:{m.get('line', '?')}` — {m.get('summary', '')}" for m in majors)])
    if catch_findings:
        md_parts.extend(["", "## Catch Findings & Unverified PR Failures", catch_findings])
    if out_md.strip():
        md_parts.extend(["", "## Unified Verigate Report", out_md.strip()])

    result: Dict[str, Any] = {
        "ok": len(code_blockers) == 0,
        "verdict": verdict_str,
        "vrr_stop": vrr_stop,
        "code_blockers": code_blockers,
        "process_gaps": process_gaps,
        "warnings": warnings,
        "majors": majors,
        "report_markdown": out_md.strip(),
        "redacted_holdout_output": redacted_holdout_output,
        "catch_findings": catch_findings,
        "fast_failed": fast_fail,
        "holdout_summary": holdout_summary,
        "pass_report_path": str(pass_md_path),
        "cost_usd": round(total_cost, 6),
    }
    pr_dir.mkdir(parents=True, exist_ok=True)
    pass_md_path.write_text("\n".join(md_parts).strip() + "\n", encoding="utf-8")
    pass_json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def rebase_repo_seal(main_repo: Path, new_base: str, verigate_bin: Optional[str]) -> Tuple[bool, str]:
    if not verigate_bin:
        return True, "skipped (verigate not found)"
    rc, out, err = _run_verigate(
        verigate_bin,
        ["acceptance", "rebase-seal", "--repo", str(main_repo), "--base", new_base, "--strict", "--json"],
        main_repo,
        timeout=180,
    )
    if rc == 0:
        return True, "seal rebased"
    txt = (err or out).strip()
    if "NO_SEAL" in txt:
        return True, "no active seal"
    return False, txt[-300:]
