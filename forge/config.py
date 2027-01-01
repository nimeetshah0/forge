"""Configuration loader (stdlib TOML parser for Python 3.9+ / tomllib on 3.11+) and env sanitization."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import tomllib  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None  # type: ignore[assignment]


DEFAULT_STRIP_ENV = [
    "PROD_*",
    "*_PROD_*",
    "AWS_SECRET_*",
    "DATABASE_URL_PROD*",
]

DEFAULT_ALLOWED_TOOLS = ["Read", "Edit", "Write", "Bash", "Grep", "Glob"]

DEFAULT_NOTIFY_MESSAGE = ":github: {repo_title}: <{pr_url}|{pr_title}>"
DEFAULT_POSTED_MARKER = "<!-- forge-review-notified: true -->"

DEFAULT_EGM_LEAN_REVIEWERS = [
    "codebase_details",
    "implementation_readiness",
    "design_critic",
]

DEFAULT_EGM_SPEC_REVIEWERS = [
    "codebase_details",
    "implementation_readiness",
]

EGM_CANONICAL_REVIEWERS = (
    "codebase_details",
    "implementation_readiness",
    "design_critic",
    "zoom_out",
    "comprehension",
    "structural",
    "style",
    "inventive_catalyst",
)

EGM_REVIEWER_ALIASES = {
    "codebase_details": "codebase_details",
    "egm_codebase_details": "codebase_details",
    "implementation_readiness": "implementation_readiness",
    "egm_implementation_readiness": "implementation_readiness",
    "design_critic": "design_critic",
    "design": "design_critic",
    "egm_design": "design_critic",
    "egm_design_critic": "design_critic",
    "zoom_out": "zoom_out",
    "egm_zoom_out": "zoom_out",
    "comprehension": "comprehension",
    "egm_comprehension": "comprehension",
    "structural": "structural",
    "egm_structural": "structural",
    "style": "style",
    "egm_style": "style",
    "inventive_catalyst": "inventive_catalyst",
    "egm_inventive_catalyst": "inventive_catalyst",
}


def normalize_egm_reviewer(name: str) -> str:
    """Normalize an EGM reviewer name/alias to its canonical shortname."""
    key = str(name or "").strip().lower().replace("-", "_")
    canonical = EGM_REVIEWER_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unknown EGM reviewer {name!r} (allowed: {', '.join(EGM_CANONICAL_REVIEWERS)})"
        )
    return canonical


@dataclass
class FactorySettings:
    max_parallel_slots: int = 2
    max_cost_per_pr_usd: float = 10.0
    max_turns: int = 40
    max_repair_passes: int = 2
    stacked_mode: str = "stack"
    stall_timeout_sec: int = 300
    job_timeout_sec: int = 1800
    context_limit_tokens: int = 160000
    max_rate_limit_sleep_sec: int = 900
    model: Optional[str] = None
    claude_bin: Optional[str] = None
    verigate_bin: Optional[str] = None
    gh_bin: Optional[str] = None
    mcp_config: Optional[str] = None
    allowed_tools: List[str] = field(default_factory=lambda: list(DEFAULT_ALLOWED_TOOLS))
    local_only: bool = False
    state_dir: Optional[str] = None
    gh_user: Optional[str] = None
    gh_hostname: Optional[str] = None
    branch_prefix: str = "forge"
    verbose: bool = False


@dataclass
class TrackerConfig:
    fetch_cmd: str = ""
    comment_cmd: str = ""
    status_cmd: str = ""
    hydrate_cmd: str = ""
    poll_cmd: str = ""
    url_pattern: str = ""


@dataclass
class RepoConfig:
    name: str
    path: Path
    base_branch: str = "main"
    setup_cmd: str = ""
    autofix_cmd: str = ""
    lint_cmd: str = ""
    test_cmd: str = ""
    teardown_cmd: str = ""
    strip_env: List[str] = field(default_factory=lambda: list(DEFAULT_STRIP_ENV))
    mcp_config: Optional[str] = None
    gh_user: Optional[str] = None
    gh_hostname: Optional[str] = None
    branch_prefix: Optional[str] = None
    mark_ready: Optional[bool] = None
    notify_channel: Optional[str] = None


@dataclass
class EgmConfig:
    mode: str = "off"
    auto_draft: str = "off"
    plugin_dir: Optional[str] = None
    reviewers: List[str] = field(default_factory=lambda: list(DEFAULT_EGM_LEAN_REVIEWERS))
    spec_reviewers: List[str] = field(default_factory=lambda: list(DEFAULT_EGM_SPEC_REVIEWERS))
    drift_report: bool = False
    max_review_cost_usd: float = 2.0


@dataclass
class PolishConfig:
    simplify: bool = False
    overengineering: bool = False
    model: Optional[str] = None
    max_cost_usd: float = 1.5


@dataclass
class DeliveryConfig:
    mark_ready: bool = False
    stack_policy: str = "all"
    notify_channel: str = ""
    notify_message: str = DEFAULT_NOTIFY_MESSAGE
    notify_cmd: str = ""
    slack_webhook_url: str = ""
    posted_marker: str = DEFAULT_POSTED_MARKER


@dataclass
class WatchConfig:
    poll_interval_sec: int = 150
    max_cycles_per_pr: int = 5
    max_cost_per_pr_usd: float = 5.0
    handle_ci_failures: bool = True
    auto_rebase_on_conflict: bool = False
    auto_sync_on_merge: bool = True
    ignore_authors: List[str] = field(default_factory=list)
    ignore_body_prefixes: List[str] = field(default_factory=list)


@dataclass
class ForgeConfig:
    config_path: Optional[Path]
    factory: FactorySettings
    tracker: TrackerConfig
    repos: Dict[str, RepoConfig] = field(default_factory=dict)
    egm: EgmConfig = field(default_factory=EgmConfig)
    polish: PolishConfig = field(default_factory=PolishConfig)
    delivery: DeliveryConfig = field(default_factory=DeliveryConfig)
    watch: WatchConfig = field(default_factory=WatchConfig)

    @property
    def resolved_state_dir(self) -> Path:
        if self.factory.state_dir:
            return Path(self.factory.state_dir).expanduser().resolve()
        env_dir = os.environ.get("FORGE_STATE_DIR")
        if env_dir:
            return Path(env_dir).expanduser().resolve()
        return (Path.home() / ".local" / "share" / "forge").resolve()


# ---------------------------------------------------------------------------
# Lightweight stdlib TOML parser fallback (for Python 3.9 / 3.10)
# ---------------------------------------------------------------------------

def _strip_toml_comment(line: str) -> str:
    in_double = False
    in_single = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#":
                return line[:i]
        i += 1
    return line


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    in_double = False
    in_single = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_double:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
                buf.append(ch)
            elif ch == "'":
                in_single = True
                buf.append(ch)
            elif ch in "[{":
                depth += 1
                buf.append(ch)
            elif ch in "]}":
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch == sep and depth == 0:
                item = "".join(buf).strip()
                if item:
                    parts.append(item)
                buf = []
                i += 1
                continue
            else:
                buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _unescape_basic_string(raw: str) -> str:
    try:
        return json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return raw.replace('\\"', '"').replace("\\\\", "\\").replace("\\n", "\n").replace("\\t", "\t")


def _parse_toml_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        raise ValueError("Empty TOML value")
    if s.startswith('"""') and s.endswith('"""') and len(s) >= 6:
        inner = s[3:-3]
        if inner.startswith("\n"):
            inner = inner[1:]
        return inner
    if s.startswith("'''") and s.endswith("'''") and len(s) >= 6:
        inner = s[3:-3]
        if inner.startswith("\n"):
            inner = inner[1:]
        return inner
    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        return _unescape_basic_string(s[1:-1])
    if s.startswith("'") and s.endswith("'") and len(s) >= 2:
        return s[1:-1]
    if s == "true":
        return True
    if s == "false":
        return False
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_toml_value(p) for p in _split_top_level(inner, ",")]
    if re.match(r"^[+-]?[0-9][0-9_]*$", s):
        return int(s.replace("_", ""))
    if re.match(r"^[+-]?[0-9][0-9_]*\.[0-9_]+(?:[eE][+-]?[0-9_]+)?$", s):
        return float(s.replace("_", ""))
    raise ValueError(f"Unsupported TOML value: {s}")


def _parse_toml_fallback(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    current = root
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        raw_line = lines[i]
        cleaned = _strip_toml_comment(raw_line).strip()
        i += 1
        if not cleaned:
            continue
        if cleaned.startswith("[") and cleaned.endswith("]") and not cleaned.startswith("[["):
            sec_name = cleaned[1:-1].strip()
            parts = [p.strip().strip('"').strip("'") for p in sec_name.split(".")]
            cur = root
            for part in parts:
                nxt = cur.get(part)
                if not isinstance(nxt, dict):
                    nxt = {}
                    cur[part] = nxt
                cur = nxt
            current = cur
            continue
        if "=" not in cleaned:
            raise ValueError(f"Invalid TOML line {i}: {raw_line}")
        key_raw, val_raw = cleaned.split("=", 1)
        key = key_raw.strip().strip('"').strip("'")
        val_str = val_raw.strip()

        # Multi-line triple-quoted strings
        for q in ('"""', "'''"):
            if val_str.startswith(q) and not (len(val_str) >= 6 and val_str.endswith(q)):
                buf = [val_str]
                while i < n:
                    nxt_line = lines[i]
                    i += 1
                    buf.append(nxt_line)
                    if nxt_line.rstrip().endswith(q):
                        break
                val_str = "\n".join(buf)
                break

        # Multi-line arrays
        if val_str.startswith("[") and val_str.count("[") > val_str.count("]"):
            buf = [val_str]
            while i < n:
                nxt_line = _strip_toml_comment(lines[i]).strip()
                i += 1
                if nxt_line:
                    buf.append(nxt_line)
                joined = " ".join(buf)
                if joined.count("[") <= joined.count("]"):
                    val_str = joined
                    break
            else:
                val_str = " ".join(buf)

        current[key] = _parse_toml_value(val_str)
    return root


def parse_toml(text: str) -> Dict[str, Any]:
    if tomllib is not None:
        return dict(tomllib.loads(text))
    return _parse_toml_fallback(text)


# ---------------------------------------------------------------------------
# Discovery & config construction
# ---------------------------------------------------------------------------

def discover_config_path(explicit: Optional[Path] = None, cwd: Optional[Path] = None) -> Optional[Path]:
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_cfg = os.environ.get("FORGE_CONFIG")
    if env_cfg:
        return Path(env_cfg).expanduser().resolve()
    cur = (cwd or Path.cwd()).resolve()
    for parent in (cur, *cur.parents):
        for name in ("forge.toml", ".forge.toml", "forge.json"):
            cand = parent / name
            if cand.is_file():
                return cand
    return None


def _clean_branch_prefix(raw: Any, default: str) -> str:
    if raw is None:
        return default
    return str(raw).strip().strip("/")


def _coerce_str_list(val: Any, default: Sequence[str]) -> List[str]:
    if val is None:
        return list(default)
    if isinstance(val, list):
        return [str(x) for x in val if str(x).strip()]
    if isinstance(val, str):
        return [x.strip() for x in val.split(",") if x.strip()]
    return list(default)


def load_config(path: Optional[Path] = None, cwd: Optional[Path] = None) -> ForgeConfig:
    cfg_path = discover_config_path(path, cwd=cwd)
    if cfg_path is None:
        return ForgeConfig(config_path=None, factory=FactorySettings(), tracker=TrackerConfig(), repos={})
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Forge config not found: {cfg_path}")
    raw_text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        data = parse_toml(raw_text)

    base_dir = cfg_path.parent
    f_raw = data.get("factory") if isinstance(data.get("factory"), dict) else {}
    stacked_mode = str(f_raw.get("stacked_mode") or "stack").strip().lower()
    if stacked_mode not in ("stack", "wait_merge"):
        raise ValueError(f"Invalid factory.stacked_mode: {stacked_mode!r} (expected 'stack' or 'wait_merge')")

    raw_ctx = int(f_raw.get("context_limit_tokens", 160000))
    factory = FactorySettings(
        max_parallel_slots=max(1, int(f_raw.get("max_parallel_slots", 2))),
        max_cost_per_pr_usd=float(f_raw.get("max_cost_per_pr_usd", 10.0)),
        max_turns=max(1, int(f_raw.get("max_turns", 40))),
        max_repair_passes=max(0, int(f_raw.get("max_repair_passes", 2))),
        stacked_mode=stacked_mode,
        stall_timeout_sec=max(10, int(f_raw.get("stall_timeout_sec", 300))),
        job_timeout_sec=max(30, int(f_raw.get("job_timeout_sec", 1800))),
        context_limit_tokens=0 if raw_ctx <= 0 else max(4000, raw_ctx),
        max_rate_limit_sleep_sec=max(1, int(f_raw.get("max_rate_limit_sleep_sec", 900))),
        model=str(f_raw["model"]) if f_raw.get("model") else None,
        claude_bin=str(f_raw["claude_bin"]) if f_raw.get("claude_bin") else None,
        verigate_bin=str(f_raw["verigate_bin"]) if f_raw.get("verigate_bin") else None,
        gh_bin=str(f_raw["gh_bin"]) if f_raw.get("gh_bin") else None,
        mcp_config=str(f_raw["mcp_config"]) if f_raw.get("mcp_config") else None,
        allowed_tools=_coerce_str_list(f_raw.get("allowed_tools"), DEFAULT_ALLOWED_TOOLS),
        local_only=bool(f_raw.get("local_only", False)),
        state_dir=str(f_raw["state_dir"]) if f_raw.get("state_dir") else None,
        gh_user=str(f_raw["gh_user"]).strip() if f_raw.get("gh_user") and str(f_raw["gh_user"]).strip() else None,
        gh_hostname=str(f_raw["gh_hostname"]).strip() if f_raw.get("gh_hostname") and str(f_raw["gh_hostname"]).strip() else None,
        branch_prefix=_clean_branch_prefix(f_raw.get("branch_prefix"), "forge"),
        verbose=bool(f_raw.get("verbose", False)),
    )

    t_raw = data.get("tracker") if isinstance(data.get("tracker"), dict) else {}
    tracker = TrackerConfig(
        fetch_cmd=str(t_raw.get("fetch_cmd") or ""),
        comment_cmd=str(t_raw.get("comment_cmd") or ""),
        status_cmd=str(t_raw.get("status_cmd") or ""),
        hydrate_cmd=str(t_raw.get("hydrate_cmd") or ""),
        poll_cmd=str(t_raw.get("poll_cmd") or ""),
        url_pattern=str(t_raw.get("url_pattern") or "").strip(),
    )

    d_raw = data.get("delivery") if isinstance(data.get("delivery"), dict) else {}
    stack_policy = str(d_raw.get("stack_policy") or "all").strip().lower()
    if stack_policy not in ("all", "root_only"):
        raise ValueError(
            f"Invalid delivery.stack_policy: {stack_policy!r} (expected 'all' or 'root_only')"
        )
    delivery = DeliveryConfig(
        mark_ready=bool(d_raw.get("mark_ready", False)),
        stack_policy=stack_policy,
        notify_channel=str(d_raw.get("notify_channel") or "").strip(),
        notify_message=str(d_raw.get("notify_message") or DEFAULT_NOTIFY_MESSAGE),
        notify_cmd=str(d_raw.get("notify_cmd") or "").strip(),
        slack_webhook_url=str(d_raw.get("slack_webhook_url") or "").strip(),
        posted_marker=str(
            DEFAULT_POSTED_MARKER
            if d_raw.get("posted_marker") is None
            else d_raw.get("posted_marker")
        ).strip(),
    )

    repos: Dict[str, RepoConfig] = {}
    r_raw = data.get("repos") if isinstance(data.get("repos"), dict) else {}
    for rname, rinfo in r_raw.items():
        if not isinstance(rinfo, dict):
            continue
        raw_p = str(rinfo.get("path") or ".").strip()
        repo_p = Path(raw_p).expanduser()
        if not repo_p.is_absolute():
            repo_p = (base_dir / repo_p).resolve()
        else:
            repo_p = repo_p.resolve()
        mcp_cfg = str(rinfo["mcp_config"]) if rinfo.get("mcp_config") else factory.mcp_config
        repo_gh_user = (
            str(rinfo["gh_user"]).strip()
            if rinfo.get("gh_user") and str(rinfo["gh_user"]).strip()
            else factory.gh_user
        )
        repo_gh_host = (
            str(rinfo["gh_hostname"]).strip()
            if rinfo.get("gh_hostname") and str(rinfo["gh_hostname"]).strip()
            else factory.gh_hostname
        )
        repos[str(rname)] = RepoConfig(
            name=str(rname),
            path=repo_p,
            base_branch=str(rinfo.get("base_branch") or "main"),
            setup_cmd=str(rinfo.get("setup_cmd") or ""),
            autofix_cmd=str(rinfo.get("autofix_cmd") or ""),
            lint_cmd=str(rinfo.get("lint_cmd") or ""),
            test_cmd=str(rinfo.get("test_cmd") or ""),
            teardown_cmd=str(rinfo.get("teardown_cmd") or ""),
            strip_env=_coerce_str_list(rinfo.get("strip_env"), DEFAULT_STRIP_ENV),
            mcp_config=mcp_cfg,
            gh_user=repo_gh_user,
            gh_hostname=repo_gh_host,
            branch_prefix=_clean_branch_prefix(rinfo.get("branch_prefix"), factory.branch_prefix),
            mark_ready=bool(rinfo["mark_ready"]) if "mark_ready" in rinfo else delivery.mark_ready,
            notify_channel=(
                str(rinfo["notify_channel"]).strip()
                if rinfo.get("notify_channel") is not None
                else delivery.notify_channel
            ),
        )

    e_raw = data.get("egm") if isinstance(data.get("egm"), dict) else {}
    egm_mode = str(e_raw.get("mode") or "off").strip().lower()
    if egm_mode not in ("off", "lean", "full"):
        raise ValueError(f"Invalid egm.mode: {egm_mode!r} (expected 'off', 'lean', or 'full')")
    auto_draft = str(e_raw.get("auto_draft") or "off").strip().lower()
    if auto_draft not in ("auto", "always", "off"):
        raise ValueError(f"Invalid egm.auto_draft: {auto_draft!r} (expected 'auto', 'always', or 'off')")
    raw_reviewers = _coerce_str_list(e_raw.get("reviewers"), DEFAULT_EGM_LEAN_REVIEWERS)
    raw_spec_reviewers = _coerce_str_list(e_raw.get("spec_reviewers"), DEFAULT_EGM_SPEC_REVIEWERS)
    egm = EgmConfig(
        mode=egm_mode,
        auto_draft=auto_draft,
        plugin_dir=str(e_raw["plugin_dir"]).strip() if e_raw.get("plugin_dir") and str(e_raw["plugin_dir"]).strip() else None,
        reviewers=[normalize_egm_reviewer(r) for r in raw_reviewers],
        spec_reviewers=[normalize_egm_reviewer(r) for r in raw_spec_reviewers],
        drift_report=bool(e_raw.get("drift_report", False)),
        max_review_cost_usd=max(0.1, float(e_raw.get("max_review_cost_usd", 2.0))),
    )

    p_raw = data.get("polish") if isinstance(data.get("polish"), dict) else {}
    polish = PolishConfig(
        simplify=bool(p_raw.get("simplify", False)),
        overengineering=bool(p_raw.get("overengineering", False)),
        model=str(p_raw["model"]).strip() if p_raw.get("model") and str(p_raw["model"]).strip() else None,
        max_cost_usd=max(0.1, float(p_raw.get("max_cost_usd", 1.5))),
    )

    w_raw = data.get("watch") if isinstance(data.get("watch"), dict) else {}
    watch = WatchConfig(
        poll_interval_sec=max(5, int(w_raw.get("poll_interval_sec", 150))),
        max_cycles_per_pr=max(1, int(w_raw.get("max_cycles_per_pr", 5))),
        max_cost_per_pr_usd=max(0.0, float(w_raw.get("max_cost_per_pr_usd", 5.0))),
        handle_ci_failures=bool(w_raw.get("handle_ci_failures", True)),
        auto_rebase_on_conflict=bool(w_raw.get("auto_rebase_on_conflict", False)),
        auto_sync_on_merge=bool(w_raw.get("auto_sync_on_merge", True)),
        ignore_authors=_coerce_str_list(w_raw.get("ignore_authors"), ()),
        ignore_body_prefixes=_coerce_str_list(w_raw.get("ignore_body_prefixes"), ()),
    )

    return ForgeConfig(
        config_path=cfg_path,
        factory=factory,
        tracker=tracker,
        repos=repos,
        egm=egm,
        polish=polish,
        delivery=delivery,
        watch=watch,
    )


def build_sanitized_env(repo: RepoConfig, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Copy current env, remove CLAUDECODE and any key matching repo.strip_env patterns."""
    env: Dict[str, str] = {}
    patterns = list(repo.strip_env or ())
    for key, val in os.environ.items():
        if key == "CLAUDECODE":
            continue
        if any(fnmatch.fnmatch(key, pat) for pat in patterns):
            continue
        env[key] = val
    if extra:
        env.update(extra)
    return env


def discover_binary(
    explicit: Optional[str],
    name: str,
    fallbacks: Sequence[str] = (),
) -> Optional[str]:
    if explicit:
        exp_p = Path(explicit).expanduser()
        if exp_p.is_file():
            return str(exp_p.resolve())
        found_exp = shutil.which(explicit)
        if found_exp:
            return found_exp
    found = shutil.which(name)
    if found:
        return found
    for fb in fallbacks:
        p = Path(fb).expanduser()
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p.resolve())
    return None


def discover_claude_bin(cfg: FactorySettings) -> Optional[str]:
    return discover_binary(
        cfg.claude_bin,
        "claude",
        fallbacks=(
            "~/.local/bin/claude",
            "~/.claude/local/claude",
            "/opt/homebrew/bin/claude",
            "/usr/local/bin/claude",
        ),
    )


def discover_verigate_bin(cfg: FactorySettings) -> Optional[str]:
    return discover_binary(
        cfg.verigate_bin,
        "verigate",
        fallbacks=(
            "~/.gemini/config/plugins/verigate/bin/verigate",
            "~/.local/bin/verigate",
        ),
    )


def discover_gh_bin(cfg: FactorySettings) -> Optional[str]:
    return discover_binary(cfg.gh_bin, "gh", fallbacks=("/opt/homebrew/bin/gh", "/usr/local/bin/gh"))
