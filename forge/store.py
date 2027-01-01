"""Thread-safe SQLite checkpoint store for Forge runs, PR DAG state, slots, and events."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", (text or "").strip()).strip("-")
    return cleaned or "ticket"


class ForgeStore:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir.expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "state.db"
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        ticket_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        config_path TEXT,
                        spec_path TEXT,
                        plan_json TEXT,
                        answers_text TEXT,
                        total_cost_usd REAL NOT NULL DEFAULT 0.0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        error TEXT
                    );
                    CREATE TABLE IF NOT EXISTS prs (
                        ticket_id TEXT NOT NULL,
                        pr_id TEXT NOT NULL,
                        repo_name TEXT NOT NULL,
                        title TEXT NOT NULL,
                        depends_on_json TEXT NOT NULL,
                        scope_tag TEXT NOT NULL,
                        target_files_json TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        base_branch TEXT,
                        branch_name TEXT,
                        status TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        pr_number INTEGER,
                        pr_url TEXT,
                        pr_base TEXT,
                        cost_usd REAL NOT NULL DEFAULT 0.0,
                        repair_pass INTEGER NOT NULL DEFAULT 0,
                        last_verdict TEXT,
                        blockers_json TEXT NOT NULL DEFAULT '[]',
                        majors_json TEXT NOT NULL DEFAULT '[]',
                        error TEXT,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (ticket_id, pr_id)
                    );
                    CREATE TABLE IF NOT EXISTS slots (
                        slot_id INTEGER PRIMARY KEY,
                        ticket_id TEXT NOT NULL,
                        pr_id TEXT NOT NULL,
                        repo_name TEXT NOT NULL,
                        worktree_path TEXT NOT NULL,
                        pid INTEGER NOT NULL,
                        acquired_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticket_id TEXT NOT NULL,
                        pr_id TEXT,
                        stage TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        message TEXT NOT NULL,
                        cost_usd REAL NOT NULL DEFAULT 0.0,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS handled_comments (
                        ticket_id TEXT NOT NULL,
                        pr_id TEXT NOT NULL,
                        comment_key TEXT NOT NULL,
                        finding_key TEXT NOT NULL DEFAULT '',
                        verdict TEXT NOT NULL,
                        reply_detail TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (ticket_id, pr_id, comment_key)
                    );
                    CREATE TABLE IF NOT EXISTS pr_watch_state (
                        ticket_id TEXT NOT NULL,
                        pr_id TEXT NOT NULL,
                        llm_cycles INTEGER NOT NULL DEFAULT 0,
                        watch_cost_usd REAL NOT NULL DEFAULT 0.0,
                        last_ci_fingerprint TEXT NOT NULL DEFAULT '',
                        last_head_sha TEXT NOT NULL DEFAULT '',
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (ticket_id, pr_id)
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def run_dir(self, ticket_id: str) -> Path:
        p = self.state_dir / "runs" / safe_slug(ticket_id)
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def upsert_run(
        self,
        ticket_id: str,
        *,
        status: Optional[str] = None,
        config_path: Optional[str] = None,
        spec_path: Optional[str] = None,
        plan_json: Optional[str] = None,
        answers_text: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("SELECT * FROM runs WHERE ticket_id = ?", (ticket_id,)).fetchone()
                if cur is None:
                    conn.execute(
                        """
                        INSERT INTO runs (ticket_id, status, config_path, spec_path, plan_json, answers_text, total_cost_usd, created_at, updated_at, error)
                        VALUES (?, ?, ?, ?, ?, ?, 0.0, ?, ?, ?)
                        """,
                        (ticket_id, status or "INIT", config_path, spec_path, plan_json, answers_text, now, now, error),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE runs
                        SET status = COALESCE(?, status),
                            config_path = COALESCE(?, config_path),
                            spec_path = COALESCE(?, spec_path),
                            plan_json = COALESCE(?, plan_json),
                            answers_text = COALESCE(?, answers_text),
                            error = ?,
                            updated_at = ?
                        WHERE ticket_id = ?
                        """,
                        (status, config_path, spec_path, plan_json, answers_text, error if error is not None else cur["error"], now, ticket_id),
                    )
                conn.commit()
                row = conn.execute("SELECT * FROM runs WHERE ticket_id = ?", (ticket_id,)).fetchone()
                return dict(row) if row is not None else {}
            finally:
                conn.close()

    def get_run(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM runs WHERE ticket_id = ?", (ticket_id,)).fetchone()
                return dict(row) if row is not None else None
            finally:
                conn.close()

    def list_runs(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM runs ORDER BY updated_at DESC").fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # PRs
    # ------------------------------------------------------------------

    def upsert_pr(self, ticket_id: str, pr_id: str, **fields: Any) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "SELECT * FROM prs WHERE ticket_id = ? AND pr_id = ?",
                    (ticket_id, pr_id),
                ).fetchone()
                if cur is None:
                    conn.execute(
                        """
                        INSERT INTO prs (
                            ticket_id, pr_id, repo_name, title, depends_on_json, scope_tag,
                            target_files_json, summary, base_branch, branch_name, status, stage,
                            pr_number, pr_url, pr_base, cost_usd, repair_pass, last_verdict,
                            blockers_json, majors_json, error, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ticket_id,
                            pr_id,
                            str(fields.get("repo_name") or ""),
                            str(fields.get("title") or pr_id),
                            json.dumps(fields.get("depends_on") or []) if "depends_on" in fields else str(fields.get("depends_on_json") or "[]"),
                            str(fields.get("scope_tag") or pr_id),
                            json.dumps(fields.get("target_files") or []) if "target_files" in fields else str(fields.get("target_files_json") or "[]"),
                            str(fields.get("summary") or ""),
                            fields.get("base_branch"),
                            fields.get("branch_name"),
                            str(fields.get("status") or "PENDING"),
                            str(fields.get("stage") or "pending"),
                            fields.get("pr_number"),
                            fields.get("pr_url"),
                            fields.get("pr_base"),
                            float(fields.get("cost_usd") or 0.0),
                            int(fields.get("repair_pass") or 0),
                            fields.get("last_verdict"),
                            json.dumps(fields.get("blockers") or []) if "blockers" in fields else str(fields.get("blockers_json") or "[]"),
                            json.dumps(fields.get("majors") or []) if "majors" in fields else str(fields.get("majors_json") or "[]"),
                            fields.get("error"),
                            now,
                        ),
                    )
                else:
                    updates: Dict[str, Any] = {"updated_at": now}
                    mapping = {
                        "depends_on": "depends_on_json",
                        "target_files": "target_files_json",
                        "blockers": "blockers_json",
                        "majors": "majors_json",
                    }
                    allowed = {
                        "repo_name", "title", "depends_on_json", "scope_tag", "target_files_json",
                        "summary", "base_branch", "branch_name", "status", "stage",
                        "pr_number", "pr_url", "pr_base", "cost_usd", "repair_pass",
                        "last_verdict", "blockers_json", "majors_json", "error",
                    }
                    for k, v in fields.items():
                        if k in mapping:
                            updates[mapping[k]] = json.dumps(v)
                        elif k in allowed:
                            updates[k] = v
                    cols = ", ".join(f"{col} = ?" for col in updates.keys())
                    vals = list(updates.values()) + [ticket_id, pr_id]
                    conn.execute(f"UPDATE prs SET {cols} WHERE ticket_id = ? AND pr_id = ?", vals)
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM prs WHERE ticket_id = ? AND pr_id = ?",
                    (ticket_id, pr_id),
                ).fetchone()
                return dict(row) if row is not None else {}
            finally:
                conn.close()

    def get_pr(self, ticket_id: str, pr_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM prs WHERE ticket_id = ? AND pr_id = ?",
                    (ticket_id, pr_id),
                ).fetchone()
                return dict(row) if row is not None else None
            finally:
                conn.close()

    def list_prs(self, ticket_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM prs WHERE ticket_id = ? ORDER BY pr_id ASC",
                    (ticket_id,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def prune_pending_prs(self, ticket_id: str, keep_pr_ids: Sequence[str]) -> None:
        keep = [str(p) for p in keep_pr_ids]
        with self._lock:
            conn = self._connect()
            try:
                if keep:
                    placeholders = ", ".join("?" for _ in keep)
                    conn.execute(
                        f"DELETE FROM prs WHERE ticket_id = ? AND status IN ('PENDING', 'BLOCKED', 'FAILED') AND pr_id NOT IN ({placeholders})",
                        [ticket_id, *keep],
                    )
                else:
                    conn.execute(
                        "DELETE FROM prs WHERE ticket_id = ? AND status IN ('PENDING', 'BLOCKED', 'FAILED')",
                        (ticket_id,),
                    )
                conn.commit()
            finally:
                conn.close()

    def add_cost(self, ticket_id: str, pr_id: Optional[str], delta_usd: float) -> None:
        if delta_usd <= 0:
            return
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE runs SET total_cost_usd = total_cost_usd + ?, updated_at = ? WHERE ticket_id = ?",
                    (float(delta_usd), now, ticket_id),
                )
                if pr_id:
                    conn.execute(
                        "UPDATE prs SET cost_usd = cost_usd + ?, updated_at = ? WHERE ticket_id = ? AND pr_id = ?",
                        (float(delta_usd), now, ticket_id, pr_id),
                    )
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def claim_slot(
        self,
        max_slots: int,
        ticket_id: str,
        pr_id: str,
        repo_name: str,
        worktree_path: str,
    ) -> Optional[int]:
        now = _utc_now()
        pid = os.getpid()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                rows = conn.execute("SELECT slot_id FROM slots").fetchall()
                used = {int(r["slot_id"]) for r in rows}
                chosen: Optional[int] = None
                for sid in range(1, max(1, max_slots) + 1):
                    if sid not in used:
                        chosen = sid
                        break
                if chosen is None:
                    conn.rollback()
                    return None
                conn.execute(
                    """
                    INSERT INTO slots (slot_id, ticket_id, pr_id, repo_name, worktree_path, pid, acquired_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (chosen, ticket_id, pr_id, repo_name, worktree_path, pid, now),
                )
                conn.commit()
                return chosen
            except sqlite3.Error:
                conn.rollback()
                raise
            finally:
                conn.close()

    def update_slot_worktree(self, slot_id: int, worktree_path: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("UPDATE slots SET worktree_path = ? WHERE slot_id = ?", (worktree_path, slot_id))
                conn.commit()
            finally:
                conn.close()

    def release_slot(self, slot_id: int) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM slots WHERE slot_id = ?", (slot_id,))
                conn.commit()
            finally:
                conn.close()

    def list_slots(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM slots ORDER BY slot_id ASC").fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def add_event(
        self,
        ticket_id: str,
        stage: str,
        kind: str,
        message: str,
        *,
        pr_id: Optional[str] = None,
        cost_usd: float = 0.0,
    ) -> None:
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO events (ticket_id, pr_id, stage, kind, message, cost_usd, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ticket_id, pr_id, stage, kind, str(message)[:2000], float(cost_usd), now),
                )
                conn.commit()
            finally:
                conn.close()

    def list_events(self, ticket_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM events WHERE ticket_id = ? ORDER BY id DESC LIMIT ?",
                    (ticket_id, int(limit)),
                ).fetchall()
                return [dict(r) for r in reversed(rows)]
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Watch state & deduplicated review-comment tracking
    # ------------------------------------------------------------------

    def is_comment_handled(
        self,
        ticket_id: str,
        pr_id: str,
        comment_key: str,
        finding_key: str = "",
    ) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT 1 FROM handled_comments WHERE ticket_id = ? AND pr_id = ? AND comment_key = ? LIMIT 1",
                    (ticket_id, pr_id, str(comment_key)),
                ).fetchone()
                if row is not None:
                    return True
                if finding_key:
                    row2 = conn.execute(
                        "SELECT 1 FROM handled_comments WHERE ticket_id = ? AND pr_id = ? AND finding_key = ? LIMIT 1",
                        (ticket_id, pr_id, str(finding_key)),
                    ).fetchone()
                    if row2 is not None:
                        return True
                return False
            finally:
                conn.close()

    def mark_comment_handled(
        self,
        ticket_id: str,
        pr_id: str,
        comment_key: str,
        *,
        finding_key: str = "",
        verdict: str = "HANDLED",
        reply_detail: str = "",
    ) -> None:
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO handled_comments
                        (ticket_id, pr_id, comment_key, finding_key, verdict, reply_detail, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket_id,
                        pr_id,
                        str(comment_key),
                        str(finding_key or ""),
                        str(verdict),
                        str(reply_detail or "")[:1000],
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def list_handled_comments(self, ticket_id: str, pr_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM handled_comments WHERE ticket_id = ? AND pr_id = ? ORDER BY created_at ASC",
                    (ticket_id, pr_id),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_watch_state(self, ticket_id: str, pr_id: str) -> Dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM pr_watch_state WHERE ticket_id = ? AND pr_id = ?",
                    (ticket_id, pr_id),
                ).fetchone()
                if row is not None:
                    return dict(row)
                return {
                    "ticket_id": ticket_id,
                    "pr_id": pr_id,
                    "llm_cycles": 0,
                    "watch_cost_usd": 0.0,
                    "last_ci_fingerprint": "",
                    "last_head_sha": "",
                    "updated_at": "",
                }
            finally:
                conn.close()

    def update_watch_state(
        self,
        ticket_id: str,
        pr_id: str,
        *,
        add_cycles: int = 0,
        add_cost_usd: float = 0.0,
        last_ci_fingerprint: Optional[str] = None,
        last_head_sha: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "SELECT * FROM pr_watch_state WHERE ticket_id = ? AND pr_id = ?",
                    (ticket_id, pr_id),
                ).fetchone()
                if cur is None:
                    conn.execute(
                        """
                        INSERT INTO pr_watch_state
                            (ticket_id, pr_id, llm_cycles, watch_cost_usd, last_ci_fingerprint, last_head_sha, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ticket_id,
                            pr_id,
                            max(0, int(add_cycles)),
                            max(0.0, float(add_cost_usd)),
                            last_ci_fingerprint or "",
                            last_head_sha or "",
                            now,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE pr_watch_state
                        SET llm_cycles = llm_cycles + ?,
                            watch_cost_usd = watch_cost_usd + ?,
                            last_ci_fingerprint = COALESCE(?, last_ci_fingerprint),
                            last_head_sha = COALESCE(?, last_head_sha),
                            updated_at = ?
                        WHERE ticket_id = ? AND pr_id = ?
                        """,
                        (
                            int(add_cycles),
                            float(add_cost_usd),
                            last_ci_fingerprint,
                            last_head_sha,
                            now,
                            ticket_id,
                            pr_id,
                        ),
                    )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM pr_watch_state WHERE ticket_id = ? AND pr_id = ?",
                    (ticket_id, pr_id),
                ).fetchone()
                return dict(row) if row is not None else {}
            finally:
                conn.close()
