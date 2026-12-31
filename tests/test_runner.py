"""Unit tests for forge.runner stream parsing, cause-aware retries, and caps."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List

from forge.runner import extract_json_block, run_claude_headless


def _write_fake_claude(path: Path, body: str) -> str:
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


class TestRunner(unittest.TestCase):
    def test_extract_json_block_handles_fences_and_prose(self) -> None:
        txt = 'Sure, here is the plan:\n```json\n{"prs": [{"id": "pr-1"}]}\n```\nHope that helps!'
        self.assertEqual(extract_json_block(txt, expect="dict"), {"prs": [{"id": "pr-1"}]})

    def test_rate_limit_retries_and_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            counter = d / "count.txt"
            counter.write_text("0", encoding="utf-8")
            bin_p = _write_fake_claude(
                d / "claude",
                f"""
import json, sys
from pathlib import Path
p = Path({str(counter)!r})
n = int(p.read_text()) + 1
p.write_text(str(n))
if n == 1:
    print(json.dumps({{"type": "rate_limit", "retry_after_sec": 7, "message": "429 slow down"}}), flush=True)
    sys.exit(1)
print(json.dumps({{"type": "assistant", "message": {{"content": [{{"type": "text", "text": "ok"}}], "usage": {{"input_tokens": 10, "output_tokens": 5}}}}}}), flush=True)
print(json.dumps({{"type": "result", "result": "finished ok", "total_cost_usd": 0.12, "num_turns": 1}}), flush=True)
""",
            )
            sleeps: List[float] = []
            res = run_claude_headless(
                "do thing",
                d,
                claude_bin=bin_p,
                transcript_path=d / "transcript.jsonl",
                sleep_fn=sleeps.append,
                max_retries=2,
            )
            self.assertTrue(res.ok, res)
            self.assertEqual(res.text, "finished ok")
            self.assertAlmostEqual(res.cost_usd, 0.12)
            self.assertEqual(sleeps, [7.0])
            self.assertTrue((d / "transcript.jsonl").is_file())

    def test_cost_cap_stops_without_retrying(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            counter = d / "count.txt"
            counter.write_text("0", encoding="utf-8")
            bin_p = _write_fake_claude(
                d / "claude",
                f"""
import json
from pathlib import Path
p = Path({str(counter)!r})
p.write_text(str(int(p.read_text()) + 1))
print(json.dumps({{"type": "assistant", "cost_usd": 25.0, "message": {{"content": "working"}}}}), flush=True)
""",
            )
            res = run_claude_headless("big task", d, claude_bin=bin_p, max_cost_usd=5.0, max_retries=2)
            self.assertFalse(res.ok)
            self.assertEqual(res.failure_kind, "COST_CAP")
            self.assertEqual(counter.read_text(), "1")

    def test_context_pressure_continues_in_fresh_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            seen = d / "seen.txt"
            counter = d / "count.txt"
            counter.write_text("0", encoding="utf-8")
            bin_p = _write_fake_claude(
                d / "claude",
                f"""
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
Path({str(seen)!r}).write_text(prompt)
p = Path({str(counter)!r})
n = int(p.read_text()) + 1
p.write_text(str(n))
if n == 1:
    print(json.dumps({{"type": "assistant", "message": {{"content": "big", "usage": {{"input_tokens": 200000, "output_tokens": 50}}}}}}), flush=True)
else:
    print(json.dumps({{"type": "result", "result": "resumed clean", "total_cost_usd": 0.25}}), flush=True)
""",
            )
            res = run_claude_headless("original prompt", d, claude_bin=bin_p, context_limit_tokens=10000, max_retries=2)
            self.assertTrue(res.ok, res)
            self.assertEqual(res.text, "resumed clean")
            self.assertIn("Continuation (Fresh Session)", seen.read_text())

    def test_stall_timeout_kills_hung_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            bin_p = _write_fake_claude(d / "claude", "import time\ntime.sleep(30)\n")
            res = run_claude_headless("hang", d, claude_bin=bin_p, stall_timeout_sec=1, job_timeout_sec=5, max_retries=0)
            self.assertFalse(res.ok)
            self.assertEqual(res.failure_kind, "STALLED")

    def test_multiturn_per_turn_context_does_not_false_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            bin_p = _write_fake_claude(
                d / "claude",
                """
import json
for i in range(6):
    ev = {
        "type": "assistant",
        "message": {
            "id": f"msg_{i}",
            "content": f"turn {i}",
            "usage": {"input_tokens": 100, "cache_read_input_tokens": 40000, "output_tokens": 10},
        },
    }
    print(json.dumps(ev), flush=True)
    if i == 2:
        # Duplicate message.id event should not double-count turns
        print(json.dumps(ev), flush=True)
print(json.dumps({
    "type": "result",
    "result": "done cleanly",
    "total_cost_usd": 0.42,
    "usage": {"input_tokens": 600, "cache_read_input_tokens": 240000, "output_tokens": 60},
}), flush=True)
""",
            )
            res = run_claude_headless(
                "multi turn",
                d,
                claude_bin=bin_p,
                context_limit_tokens=100000,
                max_retries=0,
            )
            self.assertTrue(res.ok, res)
            self.assertEqual(res.text, "done cleanly")
            self.assertEqual(res.turns, 6)

    def test_single_turn_context_pressure_uses_readonly_continuation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            seen = d / "seen.txt"
            counter = d / "count.txt"
            counter.write_text("0", encoding="utf-8")
            bin_p = _write_fake_claude(
                d / "claude",
                f"""
import json, sys
from pathlib import Path
prompt = sys.stdin.read()
Path({str(seen)!r}).write_text(prompt)
p = Path({str(counter)!r})
n = int(p.read_text()) + 1
p.write_text(str(n))
if n == 1:
    print(json.dumps({{
        "type": "assistant",
        "message": {{
            "id": "m1",
            "content": "reading",
            "usage": {{"input_tokens": 10000, "cache_creation_input_tokens": 50000, "cache_read_input_tokens": 60000, "output_tokens": 20}},
        }},
    }}), flush=True)
else:
    print(json.dumps({{"type": "result", "result": "ok", "total_cost_usd": 0.1}}), flush=True)
""",
            )
            res = run_claude_headless(
                "plan prompt",
                d,
                claude_bin=bin_p,
                allowed_tools=["Read", "Grep", "Glob"],
                context_limit_tokens=100000,
                max_retries=2,
            )
            self.assertTrue(res.ok, res)
            prompt_text = seen.read_text()
            self.assertIn("Continuation (Fresh Read-Only Session)", prompt_text)
            self.assertNotIn("git status", prompt_text)

    def test_add_dirs_passes_extra_directories_and_skips_workdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work = base / "repo1"
            extra = base / "repo2"
            missing = base / "missing"
            work.mkdir()
            extra.mkdir()
            argv_log = base / "argv.json"
            bin_p = _write_fake_claude(
                base / "claude",
                f"""
import json, sys
from pathlib import Path
Path({str(argv_log)!r}).write_text(json.dumps(sys.argv[1:]))
print(json.dumps({{"type": "result", "result": "ok", "total_cost_usd": 0.01}}), flush=True)
""",
            )
            res = run_claude_headless(
                "inspect",
                work,
                claude_bin=bin_p,
                add_dirs=[work, extra, extra, missing],
                max_retries=0,
            )
            self.assertTrue(res.ok, res)
            argv = json.loads(argv_log.read_text())
            add_dir_vals = [argv[i + 1] for i, a in enumerate(argv) if a == "--add-dir"]
            self.assertEqual(add_dir_vals, [str(extra.resolve())])


if __name__ == "__main__":
    unittest.main()
