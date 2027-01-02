"""Isolated headless CLI harness runner with stream parsing and cause-aware retries."""

from __future__ import annotations

import json
import os
import re
import select
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set


_RATE_LIMIT_PAT = re.compile(
    r"(?:rate[_ -]?limit|429\b|too many requests|quota exceeded|overloaded)",
    re.IGNORECASE,
)
_RETRY_AFTER_PAT = re.compile(r"(?:retry[-_ ]?after|resets?\s+in)[^\d]{0,12}(\d+)", re.IGNORECASE)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _compact_line(text: str, limit: int = 160) -> str:
    clean = _ANSI_RE.sub("", text or "")
    collapsed = " ".join(clean.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(1, limit - 3)].rstrip() + "..."


def _rel_path(path_str: str, workdir: Optional[Path]) -> str:
    raw = str(path_str or "").strip()
    if not raw or workdir is None:
        return raw
    try:
        wd = str(workdir.resolve())
        p = str(Path(raw).resolve())
        if p == wd:
            return "."
        if p.startswith(wd + os.sep):
            return p[len(wd) + 1 :]
    except OSError:
        pass
    wd_raw = str(workdir)
    if raw.startswith(wd_raw + os.sep):
        return raw[len(wd_raw) + 1 :]
    return raw


def _first_meaningful_line(text: str) -> str:
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s or s.startswith("```"):
            continue
        return s
    return ""


def _last_meaningful_line(text: str) -> str:
    for ln in reversed((text or "").splitlines()):
        s = _ANSI_RE.sub("", ln).strip()
        if not s or re.match(r"^[-=]{4,}$", s):
            continue
        return s
    return ""


def format_stream_event(
    ev: Dict[str, Any],
    tool_names: Optional[Dict[str, str]] = None,
    *,
    workdir: Optional[Path] = None,
) -> List[str]:
    """Format a Claude stream-json event into concise live terminal lines (firewall-safe)."""
    if not isinstance(ev, dict):
        return []
    lines: List[str] = []
    ev_type = str(ev.get("type") or "").lower()

    if ev_type == "rate_limit" or ev.get("error") == "rate_limit":
        msg = _compact_line(str(ev.get("message") or ev.get("error") or "Rate limited"), 160)
        lines.append(f"rate limited: {msg}")
        return lines

    if ev_type == "assistant":
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        content = msg.get("content")
        if isinstance(content, str):
            trimmed = content.strip()
            if trimmed:
                if (trimmed.startswith("{") or trimmed.startswith("[")) and len(trimmed) > 120:
                    lines.append(f"agent: <JSON payload, {len(trimmed)} chars>")
                else:
                    first = _first_meaningful_line(trimmed)
                    if first:
                        lines.append(f"agent: {_compact_line(first, 180)}")
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = str(block.get("type") or "").lower()
                if btype == "tool_use":
                    name = str(block.get("name") or "tool")
                    bid = str(block.get("id") or "")
                    if tool_names is not None and bid:
                        tool_names[bid] = name
                    inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                    if name == "Read":
                        fp = _rel_path(str(inp.get("file_path") or inp.get("path") or ""), workdir)
                        off = inp.get("offset")
                        lim = inp.get("limit")
                        rng = ""
                        if off is not None or lim is not None:
                            rng = f":{off or 1}+{lim or ''}"
                        lines.append(f"-> Read {fp}{rng}".rstrip())
                    elif name in ("Edit", "MultiEdit"):
                        fp = _rel_path(str(inp.get("file_path") or inp.get("path") or ""), workdir)
                        lines.append(f"-> Edit {fp}".rstrip())
                    elif name == "Write":
                        # Never print file contents (preserves holdout firewall & keeps output readable)
                        fp = _rel_path(str(inp.get("file_path") or inp.get("path") or ""), workdir)
                        lines.append(f"-> Write {fp}".rstrip())
                    elif name == "Bash":
                        cmd_txt = str(inp.get("command") or "")
                        first_cmd = _first_meaningful_line(cmd_txt)
                        lines.append(f"-> Bash: {_compact_line(first_cmd, 140)}")
                    elif name in ("Grep", "Glob"):
                        pat = str(inp.get("pattern") or "")
                        in_p = str(inp.get("path") or "")
                        suffix = f" in {_rel_path(in_p, workdir)}" if in_p else ""
                        lines.append(f'-> {name} "{_compact_line(pat, 80)}"{suffix}')
                    else:
                        kv_parts: List[str] = []
                        for k, v in inp.items():
                            if k in ("content", "new_string", "old_string"):
                                continue
                            kv_parts.append(f"{k}={_compact_line(str(v), 40)}")
                            if len(kv_parts) >= 3:
                                break
                        summary = _compact_line(" ".join(kv_parts), 120)
                        lines.append(f"-> {name} {summary}".rstrip())
                elif btype == "thinking":
                    th = _first_meaningful_line(str(block.get("thinking") or ""))
                    if th:
                        lines.append(f"thinking: {_compact_line(th, 140)}")
                elif btype == "text":
                    trimmed = str(block.get("text") or "").strip()
                    if not trimmed:
                        continue
                    if (trimmed.startswith("{") or trimmed.startswith("[")) and len(trimmed) > 120:
                        lines.append(f"agent: <JSON payload, {len(trimmed)} chars>")
                    else:
                        first = _first_meaningful_line(trimmed)
                        if first:
                            lines.append(f"agent: {_compact_line(first, 180)}")
        return lines

    if ev_type == "user":
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or str(block.get("type") or "").lower() != "tool_result":
                    continue
                tuid = str(block.get("tool_use_id") or "")
                tname = (tool_names or {}).get(tuid, "")
                rc_val = block.get("content")
                if isinstance(rc_val, str):
                    res_text = rc_val
                elif isinstance(rc_val, list):
                    res_text = "\n".join(
                        str(item.get("text") or "")
                        for item in rc_val
                        if isinstance(item, dict) and str(item.get("type") or "").lower() == "text"
                    )
                else:
                    res_text = ""
                if block.get("is_error"):
                    first_err = _first_meaningful_line(_ANSI_RE.sub("", res_text)) or "error"
                    lines.append(f"<- {tname or 'tool'} error: {_compact_line(first_err, 160)}")
                elif tname == "Bash" and res_text.strip():
                    last_ln = _last_meaningful_line(res_text)
                    if last_ln:
                        lines.append(f"<- Bash: {_compact_line(last_ln, 160)}")
        return lines

    if ev_type == "result":
        turns = ev.get("num_turns")
        turns_txt = f"{turns} turn(s)" if isinstance(turns, int) else "done"
        c_val = ev.get("total_cost_usd")
        if c_val is None:
            c_val = ev.get("cost_usd")
        cost_txt = f", ${float(c_val):.2f}" if isinstance(c_val, (int, float)) else ""
        subtype = str(ev.get("subtype") or "").strip()
        if ev.get("is_error") or subtype.lower().startswith("error"):
            err_msg = _compact_line(str(ev.get("result") or ev.get("error") or subtype or "error"), 140)
            lines.append(f"done: {turns_txt}{cost_txt} — ERROR: {err_msg}")
        else:
            lines.append(f"done: {turns_txt}{cost_txt}")
        return lines

    return lines


@dataclass
class HarnessResult:
    ok: bool
    text: str = ""
    session_id: Optional[str] = None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    duration_sec: float = 0.0
    failure_kind: str = ""
    failure_message: str = ""
    retry_after_sec: Optional[float] = None
    raw_events_path: Optional[str] = None


def extract_json_block(text: str, expect: str = "any") -> Any:
    """Brace-safe JSON extractor supporting raw, fenced, or prose-wrapped JSON."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", cleaned, re.DOTALL | re.IGNORECASE)
    candidates = [cleaned]
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            val = json.loads(cand)
            if expect == "dict" and isinstance(val, dict):
                return val
            if expect == "list" and isinstance(val, list):
                return val
            if expect == "any" and isinstance(val, (dict, list)):
                return val
        except ValueError:
            pass
        targets = ("{",) if expect == "dict" else ("[",) if expect == "list" else ("{", "[")
        for idx, ch in enumerate(cand):
            if ch not in targets:
                continue
            try:
                obj, _end = decoder.raw_decode(cand[idx:])
            except ValueError:
                continue
            if expect == "dict" and isinstance(obj, dict):
                return obj
            if expect == "list" and isinstance(obj, list):
                return obj
            if expect == "any" and isinstance(obj, (dict, list)):
                return obj
    return None


def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _parse_single_attempt(
    cmd: List[str],
    prompt: str,
    workdir: Path,
    env: Dict[str, str],
    *,
    stall_timeout_sec: int,
    job_timeout_sec: int,
    context_limit_tokens: int,
    max_cost_usd: float,
    transcript_file: Optional[Path],
    on_event: Optional[Callable[[str], None]] = None,
) -> HarnessResult:
    t0 = time.monotonic()
    last_activity = t0
    deadline = t0 + max(1, int(job_timeout_sec))

    session_id: Optional[str] = None
    turns = 0
    seen_msg_ids: Set[str] = set()
    tool_names: Dict[str, str] = {}
    current_context_tokens = 0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cost_usd = 0.0
    final_text = ""
    assistant_chunks: List[str] = []
    error_lines: List[str] = []
    failure_kind = ""
    failure_message = ""
    retry_after_sec: Optional[float] = None
    got_result_event = False
    is_result_error = False

    fh = None
    if transcript_file is not None:
        transcript_file.parent.mkdir(parents=True, exist_ok=True)
        fh = transcript_file.open("a", encoding="utf-8")

    try:
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(workdir),
                env=env,
            )
        except OSError as exc:
            return HarnessResult(
                ok=False,
                failure_kind="BINARY_MISSING",
                failure_message=f"Failed to launch harness: {exc}",
                duration_sec=round(time.monotonic() - t0, 2),
                raw_events_path=str(transcript_file) if transcript_file else None,
            )

        try:
            if proc.stdin is not None:
                proc.stdin.write(prompt.encode("utf-8"))
                proc.stdin.close()
        except OSError:
            pass

        stdout_fd = proc.stdout.fileno() if proc.stdout is not None else -1
        stderr_fd = proc.stderr.fileno() if proc.stderr is not None else -1
        open_fds = [fd for fd in (stdout_fd, stderr_fd) if fd >= 0]
        stdout_buf = b""
        stderr_buf = b""

        def _handle_stdout_line(line: str) -> None:
            nonlocal session_id, turns, current_context_tokens, input_tokens, output_tokens, cache_read_tokens
            nonlocal cost_usd, final_text, failure_kind, failure_message, retry_after_sec
            nonlocal got_result_event, is_result_error
            if fh is not None:
                fh.write(line + "\n")
                fh.flush()
            s = line.strip()
            if not s:
                return
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                assistant_chunks.append(s)
                if on_event is not None:
                    on_event(_compact_line(s, 180))
                if _RATE_LIMIT_PAT.search(s):
                    failure_kind = "RATE_LIMITED"
                    failure_message = s[:300]
                return
            if not isinstance(ev, dict):
                return
            if on_event is not None:
                for fmt_ln in format_stream_event(ev, tool_names, workdir=workdir):
                    on_event(fmt_ln)
            ev_type = str(ev.get("type") or "").lower()
            if ev.get("session_id"):
                session_id = str(ev["session_id"])
            if ev_type == "rate_limit" or ev.get("error") == "rate_limit":
                failure_kind = "RATE_LIMITED"
                failure_message = str(ev.get("message") or ev.get("error") or "Rate limited")[:300]
                ra = ev.get("retry_after_sec") or ev.get("resets_in_sec")
                if isinstance(ra, (int, float)):
                    retry_after_sec = float(ra)
                return
            if ev_type == "assistant":
                msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
                msg_id = str(msg.get("id") or "").strip()
                usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else (ev.get("usage") if isinstance(ev.get("usage"), dict) else {})
                in_t = 0
                cc_t = 0
                out_t = 0
                cr_t = 0
                if usage:
                    in_t = int(usage.get("input_tokens") or 0)
                    cc_t = int(usage.get("cache_creation_input_tokens") or 0)
                    out_t = int(usage.get("output_tokens") or 0)
                    cr_t = int(usage.get("cache_read_input_tokens") or usage.get("cache_read_tokens") or 0)
                    turn_ctx = in_t + cc_t + cr_t
                    if turn_ctx > 0:
                        current_context_tokens = turn_ctx
                if not msg_id or msg_id not in seen_msg_ids:
                    turns += 1
                    if msg_id:
                        seen_msg_ids.add(msg_id)
                    if usage:
                        input_tokens += in_t
                        output_tokens += out_t
                        cache_read_tokens += cr_t
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    assistant_chunks.append(content.strip())
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                            if block["text"].strip():
                                assistant_chunks.append(block["text"].strip())
                if isinstance(ev.get("cost_usd"), (int, float)):
                    cost_usd = max(cost_usd, float(ev["cost_usd"]))
            elif ev_type == "result":
                got_result_event = True
                subtype = str(ev.get("subtype") or "").strip().lower()
                is_result_error = bool(ev.get("is_error")) or subtype.startswith("error")
                if isinstance(ev.get("result"), str):
                    final_text = ev["result"].strip()
                if isinstance(ev.get("num_turns"), int) and ev["num_turns"] > turns:
                    turns = ev["num_turns"]
                c_val = ev.get("total_cost_usd")
                if c_val is None:
                    c_val = ev.get("cost_usd")
                if isinstance(c_val, (int, float)):
                    cost_usd = max(cost_usd, float(c_val))
                usage = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}
                if usage:
                    input_tokens = max(input_tokens, int(usage.get("input_tokens") or 0))
                    output_tokens = max(output_tokens, int(usage.get("output_tokens") or 0))
                    cache_read_tokens = max(cache_read_tokens, int(usage.get("cache_read_input_tokens") or usage.get("cache_read_tokens") or 0))
                if is_result_error:
                    err_txt = str(ev.get("result") or ev.get("error") or subtype or "Harness returned error")
                    if subtype == "error_max_turns" or "error_max_turns" in err_txt.lower():
                        failure_kind = "MAX_TURNS"
                        failure_message = f"Reached max_turns limit ({turns} turn(s)) before producing final output"
                    elif subtype == "error_max_budget_usd":
                        failure_kind = "COST_CAP"
                        failure_message = f"Reached harness max budget (${cost_usd:.2f})"
                    elif _RATE_LIMIT_PAT.search(err_txt):
                        failure_kind = "RATE_LIMITED"
                        m_ra = _RETRY_AFTER_PAT.search(err_txt)
                        if m_ra:
                            retry_after_sec = float(m_ra.group(1))
                        failure_message = err_txt[:400]
                    else:
                        failure_kind = "PROVIDER_ERROR"
                        failure_message = err_txt[:400]

        while open_fds:
            now = time.monotonic()
            if now >= deadline:
                _terminate_proc(proc)
                failure_kind = "TIMEOUT"
                failure_message = f"Exceeded job_timeout_sec ({job_timeout_sec}s)"
                break
            stall_rem = stall_timeout_sec - (now - last_activity)
            if stall_rem <= 0:
                _terminate_proc(proc)
                failure_kind = "STALLED"
                failure_message = f"No output for {stall_timeout_sec}s"
                break
            wait_s = min(0.5, stall_rem, deadline - now)
            rlist, _, _ = select.select(open_fds, [], [], max(0.05, wait_s))
            if not rlist:
                continue
            for fd in rlist:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    open_fds.remove(fd)
                    continue
                last_activity = time.monotonic()
                if fd == stdout_fd:
                    stdout_buf += chunk
                    while b"\n" in stdout_buf:
                        raw_ln, stdout_buf = stdout_buf.split(b"\n", 1)
                        _handle_stdout_line(raw_ln.decode("utf-8", errors="replace"))
                        if failure_kind == "RATE_LIMITED":
                            _terminate_proc(proc)
                            open_fds.clear()
                            break
                        if not got_result_event and context_limit_tokens > 0 and current_context_tokens > context_limit_tokens:
                            failure_kind = "CONTEXT_PRESSURE"
                            failure_message = f"Context window {current_context_tokens} tokens exceeded limit {context_limit_tokens}"
                            _terminate_proc(proc)
                            open_fds.clear()
                            break
                        if max_cost_usd > 0 and cost_usd > max_cost_usd:
                            failure_kind = "COST_CAP"
                            failure_message = f"Spend ${cost_usd:.2f} exceeded cap ${max_cost_usd:.2f}"
                            _terminate_proc(proc)
                            open_fds.clear()
                            break
                else:
                    stderr_buf += chunk
                    while b"\n" in stderr_buf:
                        raw_err, stderr_buf = stderr_buf.split(b"\n", 1)
                        err_s = raw_err.decode("utf-8", errors="replace").strip()
                        if err_s:
                            error_lines.append(err_s)
                            if on_event is not None:
                                on_event(f"[stderr] {_compact_line(err_s, 180)}")
                            if fh is not None:
                                fh.write(f"[stderr] {err_s}\n")
                                fh.flush()

        if stdout_buf.strip() and not failure_kind:
            _handle_stdout_line(stdout_buf.decode("utf-8", errors="replace"))
        if stderr_buf.strip():
            error_lines.append(stderr_buf.decode("utf-8", errors="replace").strip())

        try:
            rc = proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            _terminate_proc(proc)
            rc = proc.returncode if proc.returncode is not None else -9

        for stream in (proc.stdout, proc.stderr):
            try:
                if stream and not stream.closed:
                    stream.close()
            except OSError:
                pass

        text_out = final_text or "\n".join(assistant_chunks).strip()
        if not failure_kind and rc != 0:
            joined_err = " | ".join(error_lines[-5:]) or text_out[-300:] or f"Exited with code {rc}"
            if _RATE_LIMIT_PAT.search(joined_err):
                failure_kind = "RATE_LIMITED"
                m_ra = _RETRY_AFTER_PAT.search(joined_err)
                if m_ra:
                    retry_after_sec = float(m_ra.group(1))
            else:
                failure_kind = "PROVIDER_ERROR"
            failure_message = joined_err[:400]

        ok = (not failure_kind) and (rc == 0 or (got_result_event and not is_result_error))
        return HarnessResult(
            ok=ok,
            text=text_out,
            session_id=session_id,
            turns=turns,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cost_usd=round(cost_usd, 6),
            duration_sec=round(time.monotonic() - t0, 2),
            failure_kind=failure_kind,
            failure_message=failure_message,
            retry_after_sec=retry_after_sec,
            raw_events_path=str(transcript_file) if transcript_file else None,
        )
    finally:
        if fh is not None:
            fh.close()


def run_claude_headless(
    prompt: str,
    workdir: Path,
    *,
    claude_bin: Optional[str],
    model: Optional[str] = None,
    allowed_tools: Optional[Sequence[str]] = None,
    add_dirs: Optional[Sequence[Path]] = None,
    mcp_config: Optional[str] = None,
    max_turns: int = 40,
    max_cost_usd: float = 10.0,
    stall_timeout_sec: int = 300,
    job_timeout_sec: int = 1800,
    context_limit_tokens: int = 160000,
    env: Optional[Dict[str, str]] = None,
    transcript_path: Optional[Path] = None,
    max_retries: int = 2,
    max_rate_limit_sleep_sec: int = 900,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_event: Optional[Callable[[str], None]] = None,
) -> HarnessResult:
    """Execute an isolated headless `claude -p` run with cause-aware retries."""
    if not claude_bin:
        return HarnessResult(
            ok=False,
            failure_kind="BINARY_MISSING",
            failure_message="`claude` CLI not found. Install Claude Code or set `factory.claude_bin`.",
        )

    eff_env = dict(os.environ if env is None else env)
    eff_env.pop("CLAUDECODE", None)

    temp_mcp_path: Optional[Path] = None
    try:
        if mcp_config:
            eff_mcp_path = str(Path(mcp_config).expanduser().resolve())
        else:
            fd, raw_mcp = tempfile.mkstemp(prefix="forge-empty-mcp-", suffix=".json")
            temp_mcp_path = Path(raw_mcp)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write('{"mcpServers":{}}\n')
            eff_mcp_path = str(temp_mcp_path)

        cmd: List[str] = [
            claude_bin,
            "-p",
            "--output-format", "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--mcp-config", eff_mcp_path,
            "--max-turns", str(max(1, int(max_turns))),
        ]
        if model:
            cmd.extend(["--model", model])
        if allowed_tools is not None:
            tools_list = [t for t in allowed_tools if t.strip()]
            if tools_list:
                cmd.extend(["--allowedTools", ",".join(tools_list)])
            else:
                cmd.extend(["--tools", ""])
        if add_dirs:
            workdir_res = workdir.resolve()
            seen_dirs: Set[Path] = set()
            for d in add_dirs:
                d_res = Path(d).expanduser().resolve()
                if d_res.is_dir() and d_res != workdir_res and d_res not in seen_dirs:
                    seen_dirs.add(d_res)
                    cmd.extend(["--add-dir", str(d_res)])

        total_cost = 0.0
        total_turns = 0
        total_in = 0
        total_out = 0
        total_cr = 0
        total_dur = 0.0
        cur_prompt = prompt
        continued_ctx = False
        remaining_cost = max_cost_usd

        for attempt in range(max_retries + 1):
            res = _parse_single_attempt(
                cmd,
                cur_prompt,
                workdir,
                eff_env,
                stall_timeout_sec=stall_timeout_sec,
                job_timeout_sec=job_timeout_sec,
                context_limit_tokens=context_limit_tokens,
                max_cost_usd=remaining_cost,
                transcript_file=transcript_path,
                on_event=on_event,
            )
            total_cost += res.cost_usd
            total_turns += res.turns
            total_in += res.input_tokens
            total_out += res.output_tokens
            total_cr += res.cache_read_tokens
            total_dur += res.duration_sec
            if max_cost_usd > 0:
                remaining_cost = max(0.0, max_cost_usd - total_cost)

            if res.ok or res.failure_kind in ("COST_CAP", "BINARY_MISSING", "MAX_TURNS"):
                return HarnessResult(
                    ok=res.ok,
                    text=res.text,
                    session_id=res.session_id,
                    turns=total_turns,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    cache_read_tokens=total_cr,
                    cost_usd=round(total_cost, 6),
                    duration_sec=round(total_dur, 2),
                    failure_kind=res.failure_kind,
                    failure_message=res.failure_message,
                    retry_after_sec=res.retry_after_sec,
                    raw_events_path=res.raw_events_path,
                )

            if attempt >= max_retries:
                return HarnessResult(
                    ok=False,
                    text=res.text,
                    session_id=res.session_id,
                    turns=total_turns,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    cache_read_tokens=total_cr,
                    cost_usd=round(total_cost, 6),
                    duration_sec=round(total_dur, 2),
                    failure_kind=res.failure_kind,
                    failure_message=res.failure_message,
                    retry_after_sec=res.retry_after_sec,
                    raw_events_path=res.raw_events_path,
                )

            if res.failure_kind == "RATE_LIMITED":
                wait_s = min(max(1.0, res.retry_after_sec or 30.0), float(max_rate_limit_sleep_sec))
                if on_event is not None:
                    on_event(f"retry {attempt + 1}/{max_retries}: rate limited, sleeping {wait_s:.0f}s")
                sleep_fn(wait_s)
            elif res.failure_kind == "CONTEXT_PRESSURE" and not continued_ctx:
                continued_ctx = True
                if on_event is not None:
                    on_event(f"retry {attempt + 1}/{max_retries}: context limit hit, continuing in fresh session")
                is_readonly = allowed_tools is not None and not any(
                    t in ("Edit", "Write", "Bash", "NotebookEdit") for t in allowed_tools
                )
                if is_readonly:
                    cur_prompt = (
                        "## Continuation (Fresh Read-Only Session)\n"
                        "The previous read-only session hit the context window limit before finishing. "
                        "Read only the minimal remaining files needed and immediately output the requested JSON.\n\n"
                        + prompt
                    )
                else:
                    cur_prompt = (
                        "## Continuation (Fresh Session)\n"
                        "The previous session hit the context limit mid-task. "
                        "Inspect `git status` and `git diff` first, avoid redoing completed work, "
                        "and finish the remaining task below.\n\n"
                        + prompt
                    )
            else:
                backoff = min(2.0 * (attempt + 1), 10.0)
                if on_event is not None:
                    on_event(f"retry {attempt + 1}/{max_retries}: {res.failure_kind}, sleeping {backoff:.0f}s")
                sleep_fn(backoff)

        return HarnessResult(ok=False, failure_kind="PROVIDER_ERROR", failure_message="Exhausted retries")
    finally:
        if temp_mcp_path is not None and temp_mcp_path.exists():
            try:
                temp_mcp_path.unlink()
            except OSError:
                pass
