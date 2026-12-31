"""Unit tests for forge.config and forge.store."""

from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forge.config import RepoConfig, build_sanitized_env, load_config, parse_toml
from forge.store import ForgeStore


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


if __name__ == "__main__":
    unittest.main()
