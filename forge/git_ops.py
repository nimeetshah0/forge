"""Deterministic git & GitHub CLI (gh) operations owned by Forge (never by the LLM)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple


_REMOTE_AUTH_LOCK = threading.RLock()


def _run_git(cwd: Path, *args: str, timeout: int = 60) -> Tuple[int, str, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def has_origin_remote(repo_path: Path) -> bool:
    rc, out, _ = _run_git(repo_path, "remote")
    return rc == 0 and "origin" in out.splitlines()


def get_origin_url(repo_path: Path) -> str:
    rc, out, _ = _run_git(repo_path, "remote", "get-url", "origin")
    return out.strip() if rc == 0 else ""


def parse_github_owner_repo(repo_path: Path) -> Optional[Tuple[str, str]]:
    """Parse `(owner, repo)` from a GitHub HTTPS or SSH `origin` URL."""
    url = get_origin_url(repo_path)
    if not url:
        return None
    tail = url.rstrip("/")
    if tail.endswith(".git"):
        tail = tail[:-4]
    if "://" in tail:
        parts = tail.split("/", 3)
        if len(parts) < 4:
            return None
        path_part = parts[3]
    elif ":" in tail:
        path_part = tail.split(":", 1)[1]
    else:
        return None
    segs = [s for s in path_part.split("/") if s]
    if len(segs) >= 2:
        return segs[-2], segs[-1]
    return None


def branch_exists(repo_path: Path, branch: str) -> bool:
    rc, _, _ = _run_git(repo_path, "rev-parse", "--verify", f"refs/heads/{branch}")
    return rc == 0


def delete_local_branch(repo_path: Path, branch: str) -> Tuple[bool, str]:
    """Delete a local branch if present and not currently checked out."""
    if not branch_exists(repo_path, branch):
        return True, "not present"
    rc_cur, cur, _ = _run_git(repo_path, "symbolic-ref", "--short", "HEAD")
    if rc_cur == 0 and cur == branch:
        return False, f"branch '{branch}' is currently checked out"
    rc, out, err = _run_git(repo_path, "branch", "-D", branch)
    if rc != 0:
        return False, f"git branch -D {branch} failed: {err or out}"
    return True, "deleted"


def fetch_base_branch(
    repo_path: Path,
    base_branch: str,
    *,
    local_only: bool = False,
    gh_bin: Optional[str] = None,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str, str]:
    """Fetch `origin/<base_branch>` without mutating the checked-out working tree.

    Returns `(ok, resolved_ref, detail)`. When origin is fetched, returns
    `origin/<base_branch>` so worktrees, diffs, and Verigate seals anchor on
    the latest upstream commit rather than a stale local branch.
    """
    if local_only or not has_origin_remote(repo_path):
        return True, base_branch, "using local base branch"
    with _REMOTE_AUTH_LOCK:
        ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
        if not ok_auth:
            return False, base_branch, auth_msg
        rc, out, err = _run_git(repo_path, "fetch", "origin", base_branch, timeout=120)
        if rc != 0:
            return False, base_branch, f"git fetch origin {base_branch} failed: {err or out}"
        rc_ref, _, _ = _run_git(repo_path, "rev-parse", "--verify", f"refs/remotes/origin/{base_branch}")
        if rc_ref != 0:
            return True, base_branch, "fetched origin (no remote tracking ref)"
        # Safely fast-forward local base branch ONLY if not checked out / diverged
        _run_git(repo_path, "fetch", "origin", f"{base_branch}:{base_branch}", timeout=60)
        return True, f"origin/{base_branch}", f"fetched origin/{base_branch}"


def switch_gh_auth(
    gh_bin: Optional[str],
    gh_user: Optional[str],
    *,
    gh_hostname: Optional[str] = None,
    cwd: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Switch active `gh` CLI account before remote git/gh calls."""
    if not gh_user:
        return True, "no gh_user configured"
    if not gh_bin:
        return False, f"gh auth switch failed: gh binary not found for gh_user '{gh_user}'"
    cmd = [gh_bin, "auth", "switch", "--user", gh_user]
    if gh_hostname:
        cmd.extend(["--hostname", gh_hostname])
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return False, f"gh auth switch --user {gh_user} failed: {err}"
    return True, f"switched gh auth to {gh_user}"


def commit_all(worktree: Path, message: str) -> Tuple[bool, str]:
    """Stage all changes and commit deterministically; returns (committed, detail)."""
    rc_st, st_out, _ = _run_git(worktree, "status", "--porcelain")
    if rc_st != 0:
        return False, f"git status failed"
    if not st_out.strip():
        return False, "clean (nothing to commit)"
    rc_add, _, err_add = _run_git(worktree, "add", "-A")
    if rc_add != 0:
        return False, f"git add failed: {err_add}"
    rc_c, out_c, err_c = _run_git(worktree, "commit", "--no-gpg-sign", "-m", message)
    if rc_c != 0:
        return False, f"git commit failed: {err_c or out_c}"
    rc_sha, sha, _ = _run_git(worktree, "rev-parse", "--short", "HEAD")
    return True, sha if rc_sha == 0 else "committed"


def push_branch(
    repo_or_worktree: Path,
    branch: str,
    *,
    local_only: bool = False,
    force_with_lease: bool = False,
    gh_bin: Optional[str] = None,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str]:
    if local_only:
        return True, "skipped (local_only)"
    if not has_origin_remote(repo_or_worktree):
        return True, "skipped (no origin remote)"
    args = ["push", "-u", "origin", branch]
    if force_with_lease:
        args.insert(1, "--force-with-lease")
    with _REMOTE_AUTH_LOCK:
        ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_or_worktree)
        if not ok_auth:
            return False, auth_msg
        rc, out, err = _run_git(repo_or_worktree, *args, timeout=120)
    if rc != 0:
        return False, f"git push failed: {err or out}"
    return True, "pushed"


def diff_summary(repo_path: Path, base_ref: str, head_ref: str, max_chars: int = 8000) -> str:
    rc, out, _ = _run_git(repo_path, "diff", "--stat", f"{base_ref}...{head_ref}")
    rc2, patch, _ = _run_git(repo_path, "diff", "-U2", f"{base_ref}...{head_ref}")
    parts = []
    if rc == 0 and out:
        parts.append(out)
    if rc2 == 0 and patch:
        parts.append(patch)
    joined = "\n\n".join(parts)
    if len(joined) > max_chars:
        return joined[:max_chars] + "\n... [diff truncated] ..."
    return joined


def is_ancestor(repo_path: Path, ancestor_ref: str, desc_ref: str) -> bool:
    rc, _, _ = _run_git(repo_path, "merge-base", "--is-ancestor", ancestor_ref, desc_ref)
    return rc == 0


def _run_gh(cwd: Path, gh_bin: str, args: Sequence[str], timeout: int = 60) -> Tuple[int, str, str]:
    proc = subprocess.run(
        [gh_bin, *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def create_or_update_draft_pr(
    repo_or_worktree: Path,
    *,
    gh_bin: Optional[str],
    base_branch: str,
    head_branch: str,
    title: str,
    body: str,
    local_only: bool = False,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically open or update a Draft PR via `gh`."""
    if local_only or not gh_bin or not has_origin_remote(repo_or_worktree):
        return {
            "ok": True,
            "skipped": True,
            "pr_number": None,
            "pr_url": None,
            "base": base_branch,
            "reason": "local_only or gh/origin unavailable",
        }

    tmp_body: Optional[Path] = None
    try:
        fd, raw_p = tempfile.mkstemp(prefix="forge-pr-body-", suffix=".md")
        tmp_body = Path(raw_p)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)

        with _REMOTE_AUTH_LOCK:
            ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_or_worktree)
            if not ok_auth:
                return {
                    "ok": False,
                    "skipped": False,
                    "pr_number": None,
                    "pr_url": None,
                    "base": base_branch,
                    "error": auth_msg,
                }

            # Check if PR already exists for this head branch
            rc_ls, out_ls, _ = _run_gh(
                repo_or_worktree,
                gh_bin,
                ["pr", "list", "--head", head_branch, "--state", "all", "--json", "number,url,state,baseRefName"],
            )
            existing: Optional[Dict[str, Any]] = None
            if rc_ls == 0 and out_ls.startswith("["):
                try:
                    items = json.loads(out_ls)
                    if items and isinstance(items[0], dict):
                        existing = items[0]
                except json.JSONDecodeError:
                    pass

            if existing is not None and existing.get("state") == "OPEN":
                num = int(existing["number"])
                edit_args = ["pr", "edit", str(num), "--title", title, "--body-file", str(tmp_body), "--base", base_branch]
                rc_ed, _, err_ed = _run_gh(repo_or_worktree, gh_bin, edit_args)
                return {
                    "ok": rc_ed == 0,
                    "skipped": False,
                    "updated": True,
                    "pr_number": num,
                    "pr_url": str(existing.get("url") or ""),
                    "base": base_branch,
                    "error": err_ed if rc_ed != 0 else "",
                }

            create_args = [
                "pr", "create",
                "--draft",
                "--base", base_branch,
                "--head", head_branch,
                "--title", title,
                "--body-file", str(tmp_body),
            ]
            rc_cr, out_cr, err_cr = _run_gh(repo_or_worktree, gh_bin, create_args, timeout=90)
            if rc_cr != 0:
                return {"ok": False, "skipped": False, "pr_number": None, "pr_url": None, "base": base_branch, "error": err_cr or out_cr}
            pr_url = out_cr.splitlines()[-1].strip() if out_cr else ""
            pr_num: Optional[int] = None
            rc_vw, out_vw, _ = _run_gh(repo_or_worktree, gh_bin, ["pr", "view", head_branch, "--json", "number,url"])
            if rc_vw == 0 and out_vw.startswith("{"):
                try:
                    vobj = json.loads(out_vw)
                    if isinstance(vobj.get("number"), int):
                        pr_num = vobj["number"]
                    if vobj.get("url"):
                        pr_url = str(vobj["url"])
                except json.JSONDecodeError:
                    pass
            return {
                "ok": True,
                "skipped": False,
                "updated": False,
                "pr_number": pr_num,
                "pr_url": pr_url,
                "base": base_branch,
                "error": "",
            }
    finally:
        if tmp_body is not None and tmp_body.exists():
            try:
                tmp_body.unlink()
            except OSError:
                pass


def get_pr_state(
    repo_path: Path,
    gh_bin: Optional[str],
    pr_number: Optional[int],
    *,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> str:
    if not gh_bin or not pr_number:
        return "UNKNOWN"
    with _REMOTE_AUTH_LOCK:
        ok_auth, _ = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
        if not ok_auth:
            return "UNKNOWN"
        rc, out, _ = _run_gh(repo_path, gh_bin, ["pr", "view", str(pr_number), "--json", "state"])
    if rc == 0 and out.startswith("{"):
        try:
            return str(json.loads(out).get("state") or "UNKNOWN").upper()
        except json.JSONDecodeError:
            pass
    return "UNKNOWN"


def retarget_pr_base(
    repo_path: Path,
    gh_bin: Optional[str],
    pr_number: Optional[int],
    new_base: str,
    *,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str]:
    if not gh_bin or not pr_number:
        return True, "skipped (no gh/pr_number)"
    with _REMOTE_AUTH_LOCK:
        ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
        if not ok_auth:
            return False, auth_msg
        rc, out, err = _run_gh(repo_path, gh_bin, ["pr", "edit", str(pr_number), "--base", new_base])
    return rc == 0, err or out


def mark_pr_ready(
    repo_path: Path,
    gh_bin: Optional[str],
    pr_number: Optional[int],
    *,
    local_only: bool = False,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str]:
    """Mark a Draft PR ready for human review via `gh pr ready`."""
    if local_only or not gh_bin or not pr_number:
        return False, "skipped (local_only or missing gh/pr_number)"
    with _REMOTE_AUTH_LOCK:
        ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
        if not ok_auth:
            return False, auth_msg
        rc, out, err = _run_gh(repo_path, gh_bin, ["pr", "ready", str(pr_number)], timeout=60)
    if rc != 0:
        return False, f"gh pr ready failed: {err or out}"
    return True, "marked ready"


def get_pr_body(
    repo_path: Path,
    gh_bin: Optional[str],
    pr_number: Optional[int],
    *,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str]:
    """Fetch a PR's current markdown body via `gh pr view --json body`."""
    if not gh_bin or not pr_number:
        return False, ""
    with _REMOTE_AUTH_LOCK:
        ok_auth, _ = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
        if not ok_auth:
            return False, ""
        rc, out, _ = _run_gh(repo_path, gh_bin, ["pr", "view", str(pr_number), "--json", "body"])
    if rc == 0 and out.startswith("{"):
        try:
            return True, str(json.loads(out).get("body") or "")
        except json.JSONDecodeError:
            pass
    return False, ""


def append_pr_body_marker(
    repo_path: Path,
    gh_bin: Optional[str],
    pr_number: Optional[int],
    marker: str,
    *,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str]:
    """Idempotently append an HTML marker line to a PR body via `gh pr edit`."""
    if not marker or not gh_bin or not pr_number:
        return True, "skipped"
    ok_get, body = get_pr_body(
        repo_path,
        gh_bin,
        pr_number,
        gh_user=gh_user,
        gh_hostname=gh_hostname,
    )
    if not ok_get:
        return False, "could not read PR body to append marker"
    if marker in body:
        return True, "marker already present"
    updated = (body.rstrip() + "\n\n" + marker + "\n") if body.strip() else (marker + "\n")
    tmp_body: Optional[Path] = None
    try:
        fd, raw_p = tempfile.mkstemp(prefix="forge-pr-marker-", suffix=".md")
        tmp_body = Path(raw_p)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(updated)
        with _REMOTE_AUTH_LOCK:
            ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
            if not ok_auth:
                return False, auth_msg
            rc, out, err = _run_gh(
                repo_path,
                gh_bin,
                ["pr", "edit", str(pr_number), "--body-file", str(tmp_body)],
                timeout=60,
            )
        if rc != 0:
            return False, f"gh pr edit marker failed: {err or out}"
        return True, "marker appended"
    finally:
        if tmp_body is not None and tmp_body.exists():
            try:
                tmp_body.unlink()
            except OSError:
                pass


def _parse_pr_owner_repo_from_url(url: str) -> Optional[Tuple[str, str]]:
    if not url or "/pull/" not in url:
        return None
    prefix = url.split("/pull/", 1)[0].rstrip("/")
    parts = [p for p in prefix.split("/") if p]
    if len(parts) >= 2 and "://" in prefix:
        return parts[-2], parts[-1]
    return None


def fetch_pr_watch_snapshot(
    repo_path: Path,
    gh_bin: Optional[str],
    pr_number: int,
    *,
    owner_repo: Optional[Tuple[str, str]] = None,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch PR state, issue comments, inline comments, thread flags, and required CI checks."""
    if not gh_bin or not pr_number:
        return {"ok": False, "error": "gh binary or pr_number missing"}

    with _REMOTE_AUTH_LOCK:
        ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
        if not ok_auth:
            return {"ok": False, "error": auth_msg}

        rc_vw, out_vw, err_vw = _run_gh(
            repo_path,
            gh_bin,
            [
                "pr", "view", str(pr_number), "--json",
                "number,url,state,isDraft,headRefName,headRefOid,baseRefName,mergeable,mergeStateStatus,author,comments",
            ],
            timeout=60,
        )
        if rc_vw != 0 or not out_vw.startswith("{"):
            return {"ok": False, "error": f"gh pr view failed: {err_vw or out_vw}"}
        try:
            view = json.loads(out_vw)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"invalid gh pr view JSON: {exc}"}

        pr_url = str(view.get("url") or "")
        repo_pair = owner_repo or parse_github_owner_repo(repo_path) or _parse_pr_owner_repo_from_url(pr_url)

        inline_comments: List[Dict[str, Any]] = []
        resolved_ids: List[str] = []
        outdated_ids: List[str] = []

        if repo_pair is not None:
            owner, repo_name = repo_pair
            rc_ic, out_ic, _ = _run_gh(
                repo_path,
                gh_bin,
                ["api", f"repos/{owner}/{repo_name}/pulls/{pr_number}/comments"],
                timeout=60,
            )
            if rc_ic == 0 and out_ic.startswith("["):
                try:
                    raw_ic = json.loads(out_ic)
                    if isinstance(raw_ic, list):
                        inline_comments = [c for c in raw_ic if isinstance(c, dict)]
                except json.JSONDecodeError:
                    pass

            gql_query = (
                "query($owner:String!,$name:String!,$number:Int!){"
                "repository(owner:$owner,name:$name){"
                "pullRequest(number:$number){"
                "reviewThreads(first:100){nodes{isResolved isOutdated comments(first:50){nodes{databaseId}}}}"
                "}}}"
            )
            rc_gq, out_gq, _ = _run_gh(
                repo_path,
                gh_bin,
                [
                    "api", "graphql",
                    "-f", f"owner={owner}",
                    "-f", f"name={repo_name}",
                    "-F", f"number={pr_number}",
                    "-f", f"query={gql_query}",
                ],
                timeout=60,
            )
            if rc_gq == 0 and out_gq.startswith("{"):
                try:
                    gdata = json.loads(out_gq)
                    threads = (
                        ((gdata.get("data") or {}).get("repository") or {}).get("pullRequest") or {}
                    ).get("reviewThreads", {}).get("nodes") or []
                    for th in threads:
                        if not isinstance(th, dict):
                            continue
                        is_res = bool(th.get("isResolved"))
                        is_out = bool(th.get("isOutdated"))
                        if not is_res and not is_out:
                            continue
                        for cnode in ((th.get("comments") or {}).get("nodes") or []):
                            if isinstance(cnode, dict) and cnode.get("databaseId") is not None:
                                cid = str(cnode["databaseId"])
                                if is_res:
                                    resolved_ids.append(cid)
                                if is_out:
                                    outdated_ids.append(cid)
                except json.JSONDecodeError:
                    pass

        failed_checks: List[Dict[str, Any]] = []
        pending_checks: List[Dict[str, Any]] = []
        rc_ck, out_ck, _ = _run_gh(
            repo_path,
            gh_bin,
            ["pr", "checks", str(pr_number), "--required", "--json", "name,state,bucket,link"],
            timeout=60,
        )
        if rc_ck in (0, 1, 8) and out_ck.startswith("["):
            try:
                checks = json.loads(out_ck)
                if isinstance(checks, list):
                    for ck in checks:
                        if not isinstance(ck, dict):
                            continue
                        bucket = str(ck.get("bucket") or "").lower()
                        state = str(ck.get("state") or "").upper()
                        if bucket == "fail" or state in ("FAILURE", "ERROR", "CANCELLED", "TIMED_OUT"):
                            failed_checks.append(ck)
                        elif bucket == "pending" or state in ("PENDING", "IN_PROGRESS", "QUEUED", "WAITING"):
                            pending_checks.append(ck)
            except json.JSONDecodeError:
                pass

    author_obj = view.get("author")
    author_login = str(author_obj.get("login") or "") if isinstance(author_obj, dict) else ""
    issue_comments = [c for c in (view.get("comments") or []) if isinstance(c, dict)]

    return {
        "ok": True,
        "error": "",
        "number": int(view.get("number") or pr_number),
        "url": pr_url,
        "state": str(view.get("state") or "").upper(),
        "isDraft": bool(view.get("isDraft")),
        "headRefName": str(view.get("headRefName") or ""),
        "headRefOid": str(view.get("headRefOid") or ""),
        "baseRefName": str(view.get("baseRefName") or ""),
        "mergeable": str(view.get("mergeable") or "").upper(),
        "mergeStateStatus": str(view.get("mergeStateStatus") or "").upper(),
        "author": author_login,
        "ownerRepo": list(repo_pair) if repo_pair is not None else None,
        "issueComments": issue_comments,
        "inlineComments": inline_comments,
        "resolvedCommentIds": sorted(set(resolved_ids)),
        "outdatedCommentIds": sorted(set(outdated_ids)),
        "failedRequiredChecks": failed_checks,
        "pendingRequiredChecks": pending_checks,
    }


def reply_to_inline_comment(
    repo_path: Path,
    gh_bin: Optional[str],
    pr_number: int,
    comment_id: str,
    body: str,
    *,
    owner_repo: Optional[Tuple[str, str]] = None,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str]:
    if not gh_bin or not pr_number or not comment_id:
        return False, "missing gh/pr_number/comment_id"
    repo_pair = owner_repo or parse_github_owner_repo(repo_path)
    if repo_pair is None:
        return False, "could not resolve GitHub owner/repo for inline reply"
    owner, repo_name = repo_pair
    with _REMOTE_AUTH_LOCK:
        ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
        if not ok_auth:
            return False, auth_msg
        rc, out, err = _run_gh(
            repo_path,
            gh_bin,
            [
                "api",
                f"repos/{owner}/{repo_name}/pulls/{pr_number}/comments/{comment_id}/replies",
                "-f",
                f"body={body}",
            ],
            timeout=60,
        )
    if rc != 0:
        return False, f"inline reply failed: {err or out}"
    return True, "replied"


def post_pr_comment(
    repo_path: Path,
    gh_bin: Optional[str],
    pr_number: int,
    body: str,
    *,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str]:
    if not gh_bin or not pr_number:
        return False, "missing gh/pr_number"
    tmp_body: Optional[Path] = None
    try:
        fd, raw_p = tempfile.mkstemp(prefix="forge-pr-comment-", suffix=".md")
        tmp_body = Path(raw_p)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
        with _REMOTE_AUTH_LOCK:
            ok_auth, auth_msg = switch_gh_auth(gh_bin, gh_user, gh_hostname=gh_hostname, cwd=repo_path)
            if not ok_auth:
                return False, auth_msg
            rc, out, err = _run_gh(
                repo_path,
                gh_bin,
                ["pr", "comment", str(pr_number), "--body-file", str(tmp_body)],
                timeout=60,
            )
        if rc != 0:
            return False, f"gh pr comment failed: {err or out}"
        return True, "commented"
    finally:
        if tmp_body is not None and tmp_body.exists():
            try:
                tmp_body.unlink()
            except OSError:
                pass


def rebase_branch_onto(
    main_repo: Path,
    branch: str,
    new_base: str,
    old_upstream: str,
    state_dir: Path,
    local_only: bool = False,
    *,
    gh_bin: Optional[str] = None,
    gh_user: Optional[str] = None,
    gh_hostname: Optional[str] = None,
) -> Tuple[bool, str]:
    """Rebase a stacked child branch cleanly in an ephemeral worktree."""
    ok_f, target_ref, f_msg = fetch_base_branch(
        main_repo,
        new_base,
        local_only=local_only,
        gh_bin=gh_bin,
        gh_user=gh_user,
        gh_hostname=gh_hostname,
    )
    if not ok_f:
        return False, f_msg
    wt_dir = state_dir / "worktrees" / f"sync-{branch.replace('/', '-')}"
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    if wt_dir.exists():
        _run_git(main_repo, "worktree", "remove", "--force", str(wt_dir))
        shutil.rmtree(wt_dir, ignore_errors=True)
    _run_git(main_repo, "worktree", "prune")

    rc_add, out_add, err_add = _run_git(main_repo, "worktree", "add", str(wt_dir), branch)
    if rc_add != 0:
        return False, f"git worktree add failed: {err_add or out_add}"
    try:
        rc_rb, out_rb, err_rb = _run_git(wt_dir, "rebase", "--onto", target_ref, old_upstream, branch)
        if rc_rb != 0:
            _run_git(wt_dir, "rebase", "--abort")
            return False, f"rebase conflict: {err_rb or out_rb}"
        ok_push, push_msg = push_branch(
            wt_dir,
            branch,
            local_only=local_only,
            force_with_lease=True,
            gh_bin=gh_bin,
            gh_user=gh_user,
            gh_hostname=gh_hostname,
        )
        if not ok_push:
            return False, push_msg
        return True, f"rebased onto {target_ref} ({push_msg})"
    finally:
        _run_git(main_repo, "worktree", "remove", "--force", str(wt_dir))
        if wt_dir.exists():
            shutil.rmtree(wt_dir, ignore_errors=True)
        _run_git(main_repo, "worktree", "prune")
