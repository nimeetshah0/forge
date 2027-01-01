"""Opt-in PR ready-for-review transition and idempotent Slack/CLI notification."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import ForgeConfig, RepoConfig
from .git_ops import append_pr_body_marker, get_origin_url, get_pr_body, mark_pr_ready


def _titleize_repo_name(raw_name: str) -> str:
    cleaned = re.sub(r"[_-]+", " ", (raw_name or "").strip()).strip()
    if not cleaned:
        return "Repository"
    return " ".join(w[:1].upper() + w[1:] for w in cleaned.split())


def derive_repo_title(repo_path: Path, fallback_name: str) -> str:
    """Derive a human-friendly repo title from `origin` URL (falling back to config name)."""
    url = get_origin_url(repo_path)
    if url:
        tail = url.rstrip("/")
        if tail.endswith(".git"):
            tail = tail[:-4]
        name = tail.replace(":", "/").rsplit("/", 1)[-1].strip()
        if name:
            return _titleize_repo_name(name)
    return _titleize_repo_name(fallback_name)


def format_review_message(
    template: str,
    *,
    repo_title: str,
    repo_name: str,
    pr_url: str,
    pr_number: int,
    pr_title: str,
    ticket_id: str,
    pr_id: str,
    branch: str,
    base_branch: str,
    channel: str,
) -> str:
    tokens = {
        "{repo_title}": repo_title,
        "{repo}": repo_name,
        "{pr_url}": pr_url,
        "{pr_number}": str(pr_number),
        "{pr_title}": pr_title,
        "{ticket_id}": ticket_id,
        "{pr_id}": pr_id,
        "{branch}": branch,
        "{base_branch}": base_branch,
        "{channel}": channel,
    }
    out = template
    for key, val in tokens.items():
        if key in out:
            out = out.replace(key, val)
    return out


def post_review_notification(
    *,
    notify_cmd: str,
    slack_webhook_url: str,
    channel: str,
    message: str,
    pr_url: str,
    pr_number: int,
    pr_title: str,
    repo_name: str,
    repo_title: str,
    ticket_id: str,
    pr_id: str,
    branch: str,
    base_branch: str,
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[bool, str]:
    """Send a PR review notification via `notify_cmd` (preferred) or Slack webhook URL."""
    if notify_cmd.strip():
        tokens = {
            "{channel}": shlex.quote(channel),
            "{message}": shlex.quote(message),
            "{pr_url}": shlex.quote(pr_url),
            "{pr_number}": shlex.quote(str(pr_number)),
            "{pr_title}": shlex.quote(pr_title),
            "{repo}": shlex.quote(repo_name),
            "{repo_title}": shlex.quote(repo_title),
            "{ticket_id}": shlex.quote(ticket_id),
            "{pr_id}": shlex.quote(pr_id),
            "{branch}": shlex.quote(branch),
            "{base_branch}": shlex.quote(base_branch),
        }
        cmd = notify_cmd
        for key, val in tokens.items():
            if key in cmd:
                cmd = cmd.replace(key, val)
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"notify_cmd error: {exc}"
        detail = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        if proc.returncode != 0:
            return False, detail or f"notify_cmd exited {proc.returncode}"
        return True, detail or "notified via notify_cmd"

    if slack_webhook_url.strip():
        url = slack_webhook_url.strip()
        if url.startswith("$"):
            var_name = url[1:].strip()
            resolved = os.environ.get(var_name, "").strip()
            if not resolved:
                return False, f"env var {var_name!r} for slack_webhook_url is not set"
            url = resolved
        payload: Dict[str, Any] = {"text": message}
        if channel:
            payload["channel"] = channel
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                status = int(getattr(resp, "status", 200))
                if 200 <= status < 300:
                    return True, f"notified via webhook (HTTP {status})"
                return False, f"webhook returned HTTP {status}"
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return False, f"webhook failed: {exc}"

    return True, "skipped (no notify_cmd or slack_webhook_url configured)"


def finalize_ready_and_notify(
    *,
    repo_cfg: RepoConfig,
    cfg: ForgeConfig,
    gh_bin: Optional[str],
    pr_number: Optional[int],
    pr_url: str,
    pr_title: str,
    ticket_id: str,
    pr_id: str,
    branch: str,
    base_branch: str,
    is_root: bool,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Optionally mark a passing PR ready for review and post a deduplicated notification."""
    want_ready = repo_cfg.mark_ready if repo_cfg.mark_ready is not None else cfg.delivery.mark_ready
    if not want_ready:
        return {"ready": False, "notified": False, "warnings": [], "skipped_reason": "mark_ready disabled"}
    if cfg.factory.local_only or not gh_bin or not pr_number:
        return {"ready": False, "notified": False, "warnings": [], "skipped_reason": "local_only or missing gh/pr_number"}
    if cfg.delivery.stack_policy == "root_only" and not is_root:
        return {
            "ready": False,
            "notified": False,
            "warnings": [],
            "skipped_reason": "stacked child (stack_policy=root_only)",
        }

    warnings: List[str] = []
    ok_ready, ready_msg = mark_pr_ready(
        repo_cfg.path,
        gh_bin,
        pr_number,
        local_only=cfg.factory.local_only,
        gh_user=repo_cfg.gh_user,
        gh_hostname=repo_cfg.gh_hostname,
    )
    if not ok_ready:
        return {"ready": False, "notified": False, "warnings": [ready_msg]}

    channel = (
        repo_cfg.notify_channel
        if repo_cfg.notify_channel is not None
        else cfg.delivery.notify_channel
    ).strip()
    has_notifier = bool(cfg.delivery.notify_cmd.strip() or cfg.delivery.slack_webhook_url.strip())
    if not has_notifier:
        return {"ready": True, "notified": False, "channel": channel, "message": "", "warnings": warnings}

    marker = cfg.delivery.posted_marker
    if marker:
        ok_body, body = get_pr_body(
            repo_cfg.path,
            gh_bin,
            pr_number,
            gh_user=repo_cfg.gh_user,
            gh_hostname=repo_cfg.gh_hostname,
        )
        if ok_body and marker in body:
            return {
                "ready": True,
                "notified": False,
                "already_notified": True,
                "channel": channel,
                "message": "",
                "warnings": warnings,
            }

    repo_title = derive_repo_title(repo_cfg.path, repo_cfg.name)
    message = format_review_message(
        cfg.delivery.notify_message,
        repo_title=repo_title,
        repo_name=repo_cfg.name,
        pr_url=pr_url,
        pr_number=pr_number,
        pr_title=pr_title,
        ticket_id=ticket_id,
        pr_id=pr_id,
        branch=branch,
        base_branch=base_branch,
        channel=channel,
    )
    ok_notify, notify_msg = post_review_notification(
        notify_cmd=cfg.delivery.notify_cmd,
        slack_webhook_url=cfg.delivery.slack_webhook_url,
        channel=channel,
        message=message,
        pr_url=pr_url,
        pr_number=pr_number,
        pr_title=pr_title,
        repo_name=repo_cfg.name,
        repo_title=repo_title,
        ticket_id=ticket_id,
        pr_id=pr_id,
        branch=branch,
        base_branch=base_branch,
        cwd=repo_cfg.path,
        env=env,
    )
    if not ok_notify:
        warnings.append(f"review notification failed: {notify_msg}")
        return {
            "ready": True,
            "notified": False,
            "channel": channel,
            "message": message,
            "warnings": warnings,
        }

    if marker:
        ok_mk, mk_msg = append_pr_body_marker(
            repo_cfg.path,
            gh_bin,
            pr_number,
            marker,
            gh_user=repo_cfg.gh_user,
            gh_hostname=repo_cfg.gh_hostname,
        )
        if not ok_mk:
            warnings.append(mk_msg)

    return {
        "ready": True,
        "notified": True,
        "channel": channel,
        "message": message,
        "warnings": warnings,
    }


__all__ = [
    "derive_repo_title",
    "finalize_ready_and_notify",
    "format_review_message",
    "post_review_notification",
]
