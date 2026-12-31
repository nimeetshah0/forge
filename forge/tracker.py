"""Config-driven internal ticketing CLI adapter (zero vendor lock-in)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .config import TrackerConfig


def _render_cmd(template: str, tokens: Dict[str, str]) -> str:
    rendered = template
    for key, val in tokens.items():
        placeholder = "{" + key + "}"
        if placeholder in rendered:
            rendered = rendered.replace(placeholder, shlex.quote(val))
    return rendered


class TrackerAdapter:
    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg

    def fetch(self, ticket_id: str, timeout: int = 60) -> Dict[str, Any]:
        """Fetch ticket details via tracker.fetch_cmd (JSON object preferred, plain text fallback)."""
        if not self.cfg.fetch_cmd.strip():
            return {
                "id": ticket_id,
                "title": ticket_id,
                "body": "",
                "comments": [],
                "source": "no_tracker_configured",
            }
        cmd = _render_cmd(self.cfg.fetch_cmd, {"ticket_id": ticket_id})
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"tracker.fetch_cmd failed for {ticket_id}: {exc}") from exc
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise RuntimeError(f"tracker.fetch_cmd exited {proc.returncode} for {ticket_id}: {err_tail}")
        raw = (proc.stdout or "").strip()
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    inner = next(
                        (parsed[k] for k in ("task", "issue", "ticket", "data") if isinstance(parsed.get(k), dict)),
                        parsed,
                    )
                    title = str(inner.get("title") or inner.get("summary") or inner.get("name") or ticket_id)
                    body = str(inner.get("body") or inner.get("description") or inner.get("details") or "")
                    if not body:
                        body = json.dumps(parsed, indent=2)
                    comments = inner.get("comments") or inner.get("notes") or parsed.get("comments") or []
                    return {
                        "id": str(inner.get("id") or inner.get("task_id") or ticket_id),
                        "title": title,
                        "body": body,
                        "comments": comments if isinstance(comments, list) else [],
                        "raw": parsed,
                    }
            except json.JSONDecodeError:
                pass
        return {"id": ticket_id, "title": ticket_id, "body": raw, "comments": []}

    def hydrate(self, ticket_id: str, work_dir: Optional[Path] = None, timeout: int = 60) -> str:
        """Optional deterministic context hydration hook (linked docs, logs, schemas)."""
        if not self.cfg.hydrate_cmd.strip():
            return ""
        tokens = {"ticket_id": ticket_id, "repo_path": str(work_dir or Path.cwd())}
        cmd = _render_cmd(self.cfg.hydrate_cmd, tokens)
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(work_dir) if work_dir else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            if proc.returncode == 0:
                return (proc.stdout or "").strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return ""

    def comment(self, ticket_id: str, body: str, timeout: int = 60) -> Tuple[bool, str]:
        """Post a comment on the ticket via tracker.comment_cmd using a temporary {body_file}."""
        if not self.cfg.comment_cmd.strip():
            return True, "skipped (no comment_cmd configured)"
        tmp_path: Optional[Path] = None
        try:
            fd, raw_p = tempfile.mkstemp(prefix="forge-comment-", suffix=".md")
            tmp_path = Path(raw_p)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
            cmd = _render_cmd(
                self.cfg.comment_cmd,
                {"ticket_id": ticket_id, "body_file": str(tmp_path), "body": body},
            )
            proc = subprocess.run(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                return False, (proc.stderr or proc.stdout or "").strip()[-400:]
            return True, (proc.stdout or "").strip()[:200]
        except (OSError, subprocess.SubprocessError) as exc:
            return False, str(exc)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def set_status(self, ticket_id: str, status: str, timeout: int = 60) -> Tuple[bool, str]:
        if not self.cfg.status_cmd.strip():
            return True, "skipped (no status_cmd configured)"
        cmd = _render_cmd(
            self.cfg.status_cmd,
            {"ticket_id": ticket_id, "status": status},
        )
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                return False, (proc.stderr or proc.stdout or "").strip()[-400:]
            return True, (proc.stdout or "").strip()[:200]
        except (OSError, subprocess.SubprocessError) as exc:
            return False, str(exc)
