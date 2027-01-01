"""Isolated per-slot git worktree sandbox manager with guaranteed setup/teardown hooks."""

from __future__ import annotations

import os
import re
import select
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import ForgeConfig, RepoConfig, build_sanitized_env
from .store import ForgeStore, safe_slug

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _clip_hook_line(line: str, limit: int = 200) -> str:
    clean = _ANSI_RE.sub("", line or "").rstrip()
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 3)].rstrip() + "..."


class SandboxError(RuntimeError):
    """Raised when sandbox provisioning or slot acquisition fails."""


@dataclass
class SandboxHandle:
    slot_id: int
    ticket_id: str
    pr_id: str
    repo_cfg: RepoConfig
    worktree_path: Path
    branch_name: str
    base_branch: str
    env: Dict[str, str]


def _git(cwd: Path, *args: str, timeout: int = 60) -> Tuple[int, str, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _branch_exists(repo_path: Path, branch: str) -> bool:
    rc, _, _ = _git(repo_path, "rev-parse", "--verify", f"refs/heads/{branch}")
    return rc == 0


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def format_hook_cmd(template: str, handle: SandboxHandle) -> str:
    tokens = {
        "{slot}": str(handle.slot_id),
        "{worktree}": str(handle.worktree_path),
        "{main_repo}": str(handle.repo_cfg.path),
        "{branch}": handle.branch_name,
        "{base_branch}": handle.base_branch,
        "{ticket_id}": handle.ticket_id,
        "{pr_id}": handle.pr_id,
    }
    out = template
    for key, val in tokens.items():
        if key in out:
            out = out.replace(key, val)
    return out


def run_repo_hook(
    cmd_template: str,
    handle: SandboxHandle,
    timeout: int = 600,
    *,
    on_output: Optional[Callable[[str], None]] = None,
) -> Tuple[int, str, float]:
    """Run a deterministic repo hook (setup, autofix, lint, test, teardown) inside the sandbox."""
    if not cmd_template or not cmd_template.strip():
        return 0, "", 0.0
    cmd = format_hook_cmd(cmd_template, handle)
    cwd = str(handle.worktree_path if handle.worktree_path.is_dir() else handle.repo_cfg.path)
    t0 = time.monotonic()
    if on_output is None:
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=cwd,
                env=handle.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return proc.returncode, out, round(time.monotonic() - t0, 2)
        except subprocess.TimeoutExpired:
            return 124, f"Hook timed out after {timeout}s: {cmd}", round(time.monotonic() - t0, 2)
        except OSError as exc:
            return 127, f"Hook OS error: {exc}", round(time.monotonic() - t0, 2)

    on_output(f"$ {cmd}")
    deadline = t0 + max(1, int(timeout))
    collected: List[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=cwd,
            env=handle.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        return 127, f"Hook OS error: {exc}", round(time.monotonic() - t0, 2)

    fd = proc.stdout.fileno() if proc.stdout is not None else -1
    buf = b""
    open_fds = [fd] if fd >= 0 else []
    timed_out = False
    while open_fds:
        now = time.monotonic()
        if now >= deadline:
            timed_out = True
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            break
        wait_s = min(0.5, max(0.05, deadline - now))
        rlist, _, _ = select.select(open_fds, [], [], wait_s)
        if not rlist:
            continue
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            chunk = b""
        if not chunk:
            open_fds.clear()
            break
        buf += chunk
        while b"\n" in buf:
            raw_ln, buf = buf.split(b"\n", 1)
            line_s = raw_ln.decode("utf-8", errors="replace").rstrip("\r")
            collected.append(line_s)
            if line_s.strip():
                on_output(_clip_hook_line(line_s, 200))

    if buf.strip():
        tail_s = buf.decode("utf-8", errors="replace").rstrip("\r")
        collected.append(tail_s)
        on_output(_clip_hook_line(tail_s, 200))

    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except OSError:
            pass

    if timed_out:
        return 124, f"Hook timed out after {timeout}s: {cmd}", round(time.monotonic() - t0, 2)
    try:
        rc = proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        rc = proc.returncode if proc.returncode is not None else -9
    return rc, "\n".join(collected).strip(), round(time.monotonic() - t0, 2)


class SandboxManager:
    def __init__(self, store: ForgeStore, cfg: ForgeConfig) -> None:
        self.store = store
        self.cfg = cfg

    def open_sandbox(
        self,
        ticket_id: str,
        pr_id: str,
        repo_cfg: RepoConfig,
        branch_name: str,
        base_branch: str,
        *,
        base_ref: Optional[str] = None,
        on_output: Optional[Callable[[str], None]] = None,
    ) -> SandboxHandle:
        if not repo_cfg.path.is_dir():
            raise SandboxError(f"Repo path does not exist: {repo_cfg.path}")
        wt_root = self.store.state_dir / "worktrees"
        wt_root.mkdir(parents=True, exist_ok=True)
        slot_id = self.store.claim_slot(
            self.cfg.factory.max_parallel_slots,
            ticket_id,
            pr_id,
            repo_cfg.name,
            "",
        )
        if slot_id is None:
            raise SandboxError(f"No free slots available (max_parallel_slots={self.cfg.factory.max_parallel_slots})")

        wt_path = wt_root / f"slot-{slot_id}-{safe_slug(branch_name)}"
        self.store.update_slot_worktree(slot_id, str(wt_path))
        env = build_sanitized_env(
            repo_cfg,
            extra={
                "FORGE_SLOT": str(slot_id),
                "FORGE_TICKET_ID": ticket_id,
                "FORGE_PR_ID": pr_id,
            },
        )
        handle = SandboxHandle(
            slot_id=slot_id,
            ticket_id=ticket_id,
            pr_id=pr_id,
            repo_cfg=repo_cfg,
            worktree_path=wt_path,
            branch_name=branch_name,
            base_branch=base_branch,
            env=env,
        )
        try:
            # Clean stale directory if left over from an abrupt crash
            if wt_path.exists():
                _git(repo_cfg.path, "worktree", "remove", "--force", str(wt_path))
                shutil.rmtree(wt_path, ignore_errors=True)
            _git(repo_cfg.path, "worktree", "prune")

            if _branch_exists(repo_cfg.path, branch_name):
                rc, out, err = _git(repo_cfg.path, "worktree", "add", str(wt_path), branch_name)
            else:
                start_ref = base_ref or base_branch
                rc, out, err = _git(repo_cfg.path, "worktree", "add", "-b", branch_name, str(wt_path), start_ref)
            if rc != 0:
                raise SandboxError(f"git worktree add failed: {err or out}")

            if repo_cfg.setup_cmd.strip():
                src, sout, _ = run_repo_hook(repo_cfg.setup_cmd, handle, timeout=600, on_output=on_output)
                if src != 0:
                    raise SandboxError(f"setup_cmd failed (exit {src}): {sout[-600:]}")
            return handle
        except Exception:
            self.close_sandbox(handle)
            raise

    def close_sandbox(self, handle: SandboxHandle) -> List[str]:
        warnings: List[str] = []
        if handle.repo_cfg.teardown_cmd.strip():
            rc, out, _ = run_repo_hook(handle.repo_cfg.teardown_cmd, handle, timeout=180)
            if rc != 0:
                warnings.append(f"teardown_cmd exited {rc}: {out[-200:]}")
        if handle.repo_cfg.path.is_dir():
            rc, _, err = _git(handle.repo_cfg.path, "worktree", "remove", "--force", str(handle.worktree_path))
            if rc != 0 and handle.worktree_path.exists():
                warnings.append(f"git worktree remove fallback: {err[:120]}")
        if handle.worktree_path.exists():
            shutil.rmtree(handle.worktree_path, ignore_errors=True)
        if handle.repo_cfg.path.is_dir():
            _git(handle.repo_cfg.path, "worktree", "prune")
        self.store.release_slot(handle.slot_id)
        return warnings

    def clean_orphans(self, force: bool = False) -> Dict[str, Any]:
        cleaned: List[Dict[str, Any]] = []
        kept: List[int] = []
        for row in self.store.list_slots():
            sid = int(row["slot_id"])
            pid = int(row.get("pid") or 0)
            if not force and _pid_alive(pid):
                kept.append(sid)
                continue
            rname = str(row["repo_name"])
            rcfg = self.cfg.repos.get(rname)
            wt_p = Path(str(row["worktree_path"]))
            if rcfg is not None:
                handle = SandboxHandle(
                    slot_id=sid,
                    ticket_id=str(row["ticket_id"]),
                    pr_id=str(row["pr_id"]),
                    repo_cfg=rcfg,
                    worktree_path=wt_p,
                    branch_name="",
                    base_branch=rcfg.base_branch,
                    env=build_sanitized_env(rcfg, extra={"FORGE_SLOT": str(sid)}),
                )
                warns = self.close_sandbox(handle)
            else:
                if wt_p.exists():
                    shutil.rmtree(wt_p, ignore_errors=True)
                self.store.release_slot(sid)
                warns = [f"Repo '{rname}' not in current config; removed directory only"]
            cleaned.append({"slotId": sid, "ticketId": row["ticket_id"], "prId": row["pr_id"], "warnings": warns})
        return {"cleaned": cleaned, "keptActiveSlots": kept}
