"""Unit tests for forge.planner DAG validation, stacking, and scheduling."""

from __future__ import annotations

import unittest
from pathlib import Path

from forge.config import RepoConfig
from forge.planner import PlanPR, TicketPlan, ready_prs, resolve_base_branch, validate_plan


class TestPlannerAndDAG(unittest.TestCase):
    def setUp(self) -> None:
        self.repos = {
            "backend": RepoConfig(name="backend", path=Path("/tmp/be"), base_branch="main"),
            "frontend": RepoConfig(name="frontend", path=Path("/tmp/fe"), base_branch="main"),
        }

    def test_valid_multi_repo_stacked_and_parallel_dag(self) -> None:
        plan = TicketPlan(
            ticket_id="T-10",
            title="Quotas",
            summary="Add quotas",
            prs=[
                PlanPR(id="pr-1", repo="backend", title="Schema"),
                PlanPR(id="pr-2", repo="backend", title="Enforce", depends_on=["pr-1"]),
                PlanPR(id="pr-3", repo="frontend", title="UI"),
            ],
        )
        self.assertEqual(validate_plan(plan, self.repos), [])
        self.assertEqual([p.id for p in ready_prs(plan, {}, "stack")], ["pr-1", "pr-3"])

        # In stack mode, pr-2 unlocks as soon as pr-1 is DRAFT_OPEN
        statuses = {"pr-1": "DRAFT_OPEN", "pr-2": "PENDING", "pr-3": "DRAFT_OPEN"}
        self.assertEqual([p.id for p in ready_prs(plan, statuses, "stack")], ["pr-2"])
        self.assertEqual(ready_prs(plan, statuses, "wait_merge"), [])

        # Base branch resolves to parent PR branch in same repo
        base = resolve_base_branch(plan.prs[1], plan, self.repos, {"pr-1": "forge/t-10-pr-1"})
        self.assertEqual(base, "forge/t-10-pr-1")

    def test_detects_cycles_unknown_repo_and_multiple_same_repo_parents(self) -> None:
        cyc = TicketPlan(
            ticket_id="T-1",
            title="C",
            summary="",
            prs=[
                PlanPR(id="a", repo="backend", title="A", depends_on=["b"]),
                PlanPR(id="b", repo="backend", title="B", depends_on=["a"]),
            ],
        )
        self.assertTrue(any("cycle" in e.lower() for e in validate_plan(cyc, self.repos)))

        bad_repo = TicketPlan(
            ticket_id="T-2",
            title="R",
            summary="",
            prs=[PlanPR(id="a", repo="mobile", title="A")],
        )
        self.assertTrue(any("unknown repo" in e.lower() for e in validate_plan(bad_repo, self.repos)))

        two_parents = TicketPlan(
            ticket_id="T-3",
            title="M",
            summary="",
            prs=[
                PlanPR(id="a", repo="backend", title="A"),
                PlanPR(id="b", repo="backend", title="B"),
                PlanPR(id="c", repo="backend", title="C", depends_on=["a", "b"]),
            ],
        )
        self.assertTrue(any("multiple same-repo parents" in e.lower() for e in validate_plan(two_parents, self.repos)))


if __name__ == "__main__":
    unittest.main()
