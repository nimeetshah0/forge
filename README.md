# Forge

Local, zero-infra, **1-ticket → multi-PR** software factory built on deterministic **Stripe-style Blueprints** and **Verigate**.

- **Zero external dependencies:** Pure Python 3.9+ stdlib + SQLite (no Docker, no Temporal server).
- **BYO Ticketing CLI:** Wrap any internal ticketing CLI via `forge.toml` (`fetch_cmd`, `comment_cmd`, `status_cmd`, optional `hydrate_cmd`).
- **Deterministic rails around AI:** Python owns sandboxes (`git worktree` + per-slot DB setup/teardown), `autofix_cmd`, `lint_cmd`, `test_cmd`, Verigate verification, git commits, pushing, stacked Draft PRs, and hard retry caps (`max_repair_passes` + VRR-Stop).
- **Isolated headless harness:** Runs `claude -p` with `--setting-sources ""`, `--strict-mcp-config` (empty MCP by default, or an optional scoped `mcp_config`), sanitized env vars, transcript logging, and cause-aware retries (`RATE_LIMITED`, `STALLED`, `CONTEXT_PRESSURE`, `COST_CAP`).
- **Multi-PR stacking out of the box:** Parallel PRs run concurrently across local slots; dependent same-repo PRs stack immediately onto their parent branch, and `forge sync` rebases + re-targets PRs and re-anchors Verigate seals after squash-merges.
- **EGM design + Goldfish review (`[egm]`):** Optional clarity gate (`auto_draft = "auto" | "always" | "off"`) detects vague tickets and runs a section-by-section headless `egm-draft` flow (`forge draft`), enforces Rule 13 (2–3 unranked architectural options), honors direct edits to `design_draft.md`, runs parallel isolated Goldfish (`codebase_details`, `implementation_readiness`, `design_critic`), resolves findings headlessly (`PROPOSE_FIX` / `CONTEST` / `ESCALATE`), and supports `--spec design_draft.md` plus optional post-PR `drift_report`.
- **Live observability (`-v/--verbose` & `live.jsonl`):** Pass `-v`/`--verbose` (or set `factory.verbose = true`) to stream live agent tool calls and hook output; every run also writes structured NDJSON events to `runs/<ticket>/live.jsonl` for GUIs and scripts.
- **Post-implement polish (`[polish]`):** Runs a behavior-preserving Simplify pass and a read-only Over-Engineering review (+ safe cuts) before lint/tests/Verigate, so every simplification is automatically verified.
- **Opt-in ready & review notification (`[delivery]`):** Defaults to Draft PRs; enable `mark_ready = true` plus `notify_cmd` or `slack_webhook_url` to mark passing PRs ready (`gh pr ready`), post once to a Slack/review channel (deduplicated via PR body marker), and control stacked children via `stack_policy = "all" | "root_only"`.
- **PR watch & review-comment handling (`forge watch`):** Pure-Python polling (zero LLM cost when idle) with read-only comment triage, single-writer isolated fixes (pushed/replied only after lint & tests pass), duplicate/ack skipping, human escalations (`watch-escalations.md`), CI fixes, and auto-sync on merge. Never auto-merges.

## Quick Start

```bash
# Optional: put bin/forge on PATH or install editable
pip install -e .

forge init                    # creates forge.toml
forge doctor                  # checks git, gh, claude, verigate, config
forge run TICKET-420          # fetches ticket, drafts PR DAG + edge-case questions, pauses
forge approve TICKET-420 --answers "1. Only active+paused count. 2. NULL = unlimited."
forge status TICKET-420
forge logs TICKET-420
forge sync TICKET-420         # after squash-merging parent PR(s)
forge clean                   # remove orphan worktrees / slot locks
```

See [examples/forge.toml](examples/forge.toml) for a multi-repo Elixir/Phoenix + Next.js setup.

## Commands

| Command | Purpose |
| --- | --- |
| `forge init` | Create a starter `forge.toml` |
| `forge doctor` | Check local binaries (`git`, `gh`, `claude`, `verigate`) and config |
| `forge run <ticket-id> [--spec <doc>] [--draft\|--no-draft] [--egm off\|lean\|full]` | Intake ticket; auto-triggers `egm-draft` when vague, otherwise drafts EGM design doc & PR DAG and pauses at `PAUSED_APPROVAL` |
| `forge draft <ticket-id> [--approve\|--revise\|--choose\|--finish]` | Step through or finish an active section-by-section `egm-draft` session (honors edits to `design_draft.md`) |
| `forge approve <ticket-id> [-y/--yes]` | Reconcile answers (pausing if PR scope changes unless `--yes`), seal scoped Verigate holdouts, run PR DAG, open Draft PRs |
| `forge resume <ticket-id>` | Re-queue blocked/failed PRs (delivery-only fast path if already verified) and continue from SQLite checkpoint |
| `forge sync <ticket-id>` | Detect merged parents, rebase stacked child branches, re-target PR bases, rebase seals |
| `forge watch <ticket-id> [--once]` | Watch open PRs for review comments, CI failures, and merges (auto-syncs stacked children) |
| `forge status [ticket-id]` | Show run/PR status, cost, verdicts, and active slots |
| `forge logs <ticket-id>` | Show event log timeline |
| `forge clean [--force]` | Sweep orphan worktrees, test DBs, and stale slot rows |
