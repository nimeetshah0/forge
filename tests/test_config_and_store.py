"""Unit tests for forge.config and forge.store."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forge.cli import build_parser
from forge.config import RepoConfig, TrackerConfig, build_sanitized_env, load_config, parse_toml
from forge.store import ForgeStore
from forge.tracker import TrackerAdapter


class TestConfigAndStore(unittest.TestCase):
    def test_parse_examples_forge_toml(self) -> None:
        ex_path = Path(__file__).resolve().parent.parent / "examples" / "forge.toml"
        data = parse_toml(ex_path.read_text(encoding="utf-8"))
        self.assertEqual(data["factory"]["max_parallel_slots"], 2)
        self.assertEqual(data["factory"]["stacked_mode"], "stack")
        self.assertIn("backend", data["repos"])
        self.assertIn("frontend", data["repos"])

        cfg = load_config(ex_path)
        self.assertEqual(cfg.factory.max_repair_passes, 2)
        self.assertEqual(sorted(cfg.repos.keys()), ["backend", "frontend"])
        self.assertTrue(cfg.repos["backend"].path.is_absolute())
        self.assertEqual(cfg.egm.mode, "lean")
        self.assertEqual(
            cfg.egm.reviewers,
            ["codebase_details", "implementation_readiness", "design_critic"],
        )
        self.assertTrue(cfg.polish.simplify)
        self.assertTrue(cfg.polish.overengineering)

    def test_build_sanitized_env_strips_secrets_and_claudecode(self) -> None:
        repo = RepoConfig(name="app", path=Path("."), strip_env=["PROD_*", "AWS_SECRET_*"])
        old_prod = os.environ.get("PROD_TOKEN")
        old_aws = os.environ.get("AWS_SECRET_KEY")
        old_cc = os.environ.get("CLAUDECODE")
        os.environ["PROD_TOKEN"] = "secret1"
        os.environ["AWS_SECRET_KEY"] = "secret2"
        os.environ["CLAUDECODE"] = "1"
        try:
            env = build_sanitized_env(repo, extra={"FORGE_SLOT": "1"})
            self.assertNotIn("PROD_TOKEN", env)
            self.assertNotIn("AWS_SECRET_KEY", env)
            self.assertNotIn("CLAUDECODE", env)
            self.assertEqual(env["FORGE_SLOT"], "1")
        finally:
            for k, v in (("PROD_TOKEN", old_prod), ("AWS_SECRET_KEY", old_aws), ("CLAUDECODE", old_cc)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_store_concurrent_slot_claims_are_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ForgeStore(Path(tmp))
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(store.claim_slot, 3, "T-1", f"pr-{i}", "app", f"/wt/{i}") for i in range(8)]
                results = [f.result() for f in futs]
            claimed = sorted(r for r in results if r is not None)
            self.assertEqual(claimed, [1, 2, 3])
            self.assertEqual(results.count(None), 5)
            store.release_slot(2)
            self.assertEqual(store.claim_slot(3, "T-1", "pr-new", "app", "/wt/new"), 2)

    def test_store_cost_and_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ForgeStore(Path(tmp))
            store.upsert_run("T-42", status="RUNNING")
            store.upsert_pr("T-42", "pr-1", repo_name="app", title="First")
            store.add_cost("T-42", "pr-1", 1.25)
            store.add_cost("T-42", None, 0.50)
            store.add_event("T-42", "implement", "info", "done", pr_id="pr-1", cost_usd=1.25)
            self.assertAlmostEqual(store.get_run("T-42")["total_cost_usd"], 1.75)
            self.assertAlmostEqual(store.get_pr("T-42", "pr-1")["cost_usd"], 1.25)
            self.assertEqual(len(store.list_events("T-42")), 1)

    def test_tracker_unwraps_nested_json_and_supports_body_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            out_log = d / "comment.txt"
            cli_p = d / "fake_tracker"
            cli_p.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                "from pathlib import Path\n"
                "if sys.argv[1] == 'get':\n"
                "    print(json.dumps({'task': {'id': sys.argv[2], 'name': 'Nested task', 'details': 'Check enum states', 'notes': ['n1']}}))\n"
                "elif sys.argv[1] == 'note':\n"
                f"    Path({str(out_log)!r}).write_text(sys.argv[3], encoding='utf-8')\n",
                encoding="utf-8",
            )
            cli_p.chmod(cli_p.stat().st_mode | stat.S_IEXEC)
            adapter = TrackerAdapter(
                TrackerConfig(
                    fetch_cmd=f"{cli_p} get {{ticket_id}}",
                    comment_cmd=f"{cli_p} note {{ticket_id}} {{body}}",
                )
            )
            ticket = adapter.fetch("ENG-7")
            self.assertEqual(ticket["id"], "ENG-7")
            self.assertEqual(ticket["title"], "Nested task")
            self.assertEqual(ticket["body"], "Check enum states")
            self.assertEqual(ticket["comments"], ["n1"])
            self.assertIn("task", ticket["raw"])

            ok, _ = adapter.comment("ENG-7", "line1\nline2 'quoted'")
            self.assertTrue(ok)
            self.assertEqual(out_log.read_text(encoding="utf-8"), "line1\nline2 'quoted'")

    def test_cli_config_and_state_dir_work_before_and_after_subcommand(self) -> None:
        parser = build_parser()
        a_before = parser.parse_args(["--config", "forge.toml", "--state-dir", "/tmp/s", "doctor"])
        a_after = parser.parse_args(["doctor", "--config", "forge.toml", "--state-dir", "/tmp/s"])
        self.assertEqual(a_before.config, "forge.toml")
        self.assertEqual(a_after.config, "forge.toml")
        self.assertEqual(a_before.state_dir, "/tmp/s")
        self.assertEqual(a_after.state_dir, "/tmp/s")

    def test_context_limit_tokens_zero_disables_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "forge.toml"
            cfg_p.write_text("[factory]\ncontext_limit_tokens = 0\n", encoding="utf-8")
            cfg = load_config(cfg_p)
            self.assertEqual(cfg.factory.context_limit_tokens, 0)

    def test_gh_user_inheritance_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "forge.toml"
            cfg_p.write_text(
                """
[factory]
gh_user = "default-work-user"
gh_hostname = "github.com"

[repos.api]
path = "./api"

[repos.web]
path = "./web"
gh_user = "custom-web-user"
gh_hostname = "ghe.example.com"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_p)
            self.assertEqual(cfg.factory.gh_user, "default-work-user")
            self.assertEqual(cfg.factory.gh_hostname, "github.com")
            self.assertEqual(cfg.repos["api"].gh_user, "default-work-user")
            self.assertEqual(cfg.repos["api"].gh_hostname, "github.com")
            self.assertEqual(cfg.repos["web"].gh_user, "custom-web-user")
            self.assertEqual(cfg.repos["web"].gh_hostname, "ghe.example.com")

    def test_egm_config_aliases_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "forge.toml"
            cfg_p.write_text(
                """
[egm]
mode = "full"
reviewers = ["egm-codebase-details", "egm-design", "egm-zoom-out"]
spec_reviewers = ["egm-implementation-readiness"]
drift_report = true
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_p)
            self.assertEqual(cfg.egm.mode, "full")
            self.assertEqual(cfg.egm.reviewers, ["codebase_details", "design_critic", "zoom_out"])
            self.assertEqual(cfg.egm.spec_reviewers, ["implementation_readiness"])
            self.assertTrue(cfg.egm.drift_report)

            bad_mode = Path(tmp) / "bad_mode.toml"
            bad_mode.write_text('[egm]\nmode = "bogus"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_mode)

            bad_rev = Path(tmp) / "bad_rev.toml"
            bad_rev.write_text('[egm]\nmode = "lean"\nreviewers = ["not-a-reviewer"]\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_rev)

    def test_polish_config_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "forge.toml"
            cfg_p.write_text(
                """
[polish]
simplify = true
overengineering = false
model = "custom-polish-model"
max_cost_usd = 2.25
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_p)
            self.assertTrue(cfg.polish.simplify)
            self.assertFalse(cfg.polish.overengineering)
            self.assertEqual(cfg.polish.model, "custom-polish-model")
            self.assertAlmostEqual(cfg.polish.max_cost_usd, 2.25)

            empty_p = Path(tmp) / "empty.toml"
            empty_p.write_text("[factory]\nmax_parallel_slots = 1\n", encoding="utf-8")
            empty_cfg = load_config(empty_p)
            self.assertFalse(empty_cfg.polish.simplify)
            self.assertFalse(empty_cfg.polish.overengineering)

    def test_branch_prefix_inheritance_override_and_formatting(self) -> None:
        from forge.engine import _branch_name_for

        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "forge.toml"
            cfg_p.write_text(
                """
[factory]
branch_prefix = "dev/"

[repos.api]
path = "./api"

[repos.web]
path = "./web"
branch_prefix = "team"

[repos.bare]
path = "./bare"
branch_prefix = ""
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_p)
            self.assertEqual(cfg.factory.branch_prefix, "dev")
            self.assertEqual(cfg.repos["api"].branch_prefix, "dev")
            self.assertEqual(cfg.repos["web"].branch_prefix, "team")
            self.assertEqual(cfg.repos["bare"].branch_prefix, "")

            self.assertEqual(_branch_name_for("ENG-42", "pr-1"), "forge/eng-42-pr-1")
            self.assertEqual(_branch_name_for("ENG-42", "pr-1", prefix=cfg.repos["api"].branch_prefix), "dev/eng-42-pr-1")
            self.assertEqual(_branch_name_for("ENG-42", "pr-2", prefix=cfg.repos["web"].branch_prefix), "team/eng-42-pr-2")
            self.assertEqual(_branch_name_for("ENG-42", "pr-3", prefix=cfg.repos["bare"].branch_prefix), "eng-42-pr-3")

    def test_delivery_config_parsing_and_repo_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "forge.toml"
            cfg_p.write_text(
                """
[delivery]
mark_ready = true
stack_policy = "root_only"
notify_channel = "#code-reviews"
notify_cmd = "echo {channel} {message}"

[repos.api]
path = "./api"

[repos.web]
path = "./web"
mark_ready = false
notify_channel = "#web-reviews"
""",
                encoding="utf-8",
            )
            cfg = load_config(cfg_p)
            self.assertTrue(cfg.delivery.mark_ready)
            self.assertEqual(cfg.delivery.stack_policy, "root_only")
            self.assertEqual(cfg.delivery.notify_channel, "#code-reviews")
            self.assertTrue(cfg.repos["api"].mark_ready)
            self.assertEqual(cfg.repos["api"].notify_channel, "#code-reviews")
            self.assertFalse(cfg.repos["web"].mark_ready)
            self.assertEqual(cfg.repos["web"].notify_channel, "#web-reviews")

            bad_p = Path(tmp) / "bad.toml"
            bad_p.write_text('[delivery]\nstack_policy = "invalid"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_p)


if __name__ == "__main__":
    unittest.main()
