"""TOML-driven multi-box E2E release-gate runner for WarpGrid.

Runs selected (target, config) cells in parallel across distinct hosts and
sequentially per host so two configurations never collide on the same GPU.
Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VALID_PROFILES = ("quick", "full", "edge")
LOCAL_HOST_ALIASES = frozenset({"local", "localhost", "127.0.0.1", "::1"})
ALL_CHECKS = (
    "health_metrics",
    "pr_check",
    "agentic_multiturn",
    "concurrent_mixed_load",
    "tools_and_json",
    "thinking_controls",
    "cancel_recovery",
)
PROBE_MAX_TOKENS = 512
PROBE_THINKING_BUDGET = 128
PROBE_REASONING_EFFORT = "low"


class ManifestError(ValueError):
    """Raised when a fleet E2E TOML manifest or CLI filter is invalid."""


class FleetExecutionError(RuntimeError):
    """Raised when a server launch, health check, or probe fails."""


@dataclass(frozen=True)
class Defaults:
    """Top-level [defaults] configuration from the TOML manifest."""

    profile: str = "quick"
    startup_timeout_s: float = 180.0
    pr_check: str = "bench/pr_check.py"
    output_dir: str = "bench/fleet_e2e_results"
    poll_interval_s: float = 1.0
    request_timeout_s: float = 120.0
    shutdown_timeout_s: float = 15.0
    pr_check_timeout_s: float = 1800.0
    checks: tuple[str, ...] = ALL_CHECKS


@dataclass(frozen=True)
class RunConfig:
    """One [[targets.configs]] entry."""

    name: str
    args: tuple[str, ...] = ()
    profile: str | None = None
    checks: tuple[str, ...] | None = None
    thinking: bool = False
    tool_check: bool = False
    min_decode_tps: float | None = None
    agentic_check: bool = False
    agentic_prompt_tokens: int = 16384
    max_turn2_ttft_s: float = 3.0
    min_agentic_tps: float | None = None
    min_spec_vs_k0_ratio: float | None = None


@dataclass(frozen=True)
class TargetConfig:
    """One [[targets]] entry."""

    name: str
    host: str
    port: int = 8080
    ssh_host: str | None = None
    ssh_user: str | None = None
    ssh_key: str | None = None
    binary: str | None = None
    model: str | None = None
    model_id: str | None = None
    attach: bool = False
    configs: tuple[RunConfig, ...] = ()


@dataclass(frozen=True)
class Manifest:
    """Parsed fleet E2E manifest."""

    defaults: Defaults
    targets: tuple[TargetConfig, ...]


@dataclass(frozen=True)
class Cell:
    """A single (target, config) execution unit in manifest order."""

    index: int
    target: TargetConfig
    config: RunConfig


@dataclass
class ServerHandle:
    """Tracks a spawned local or remote warpgrid server process."""

    target: TargetConfig
    local_proc: subprocess.Popen[Any] | None = None
    remote_pid: int | None = None
    log_handle: Any = None
    remote_log: str | None = None


@dataclass
class CellResult:
    """Outcome and metrics for a single (target, config) cell."""

    target: str
    config: str
    model: str
    status: str
    decode_c1_tps: float | None
    prefill_tps: float | None
    quality_summary: str
    duration_s: float
    errors: list[str] = field(default_factory=list)
    endpoint_url: str = ""
    attach: bool = False
    command: list[str] = field(default_factory=list)
    pr_check_report: str | None = None
    cleanup_failed: bool = False
    turn1_ttft_s: float | None = None
    turn1_decode_tps: float | None = None
    turn2_ttft_s: float | None = None
    agentic_decode_tps: float | None = None
    checks: dict[str, str] = field(default_factory=dict)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{field_name} must be a non-empty string")
    return value.strip()


def _optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{field_name} must be a non-empty string when provided")
    return value.strip()


def _positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ManifestError(f"{field_name} must be a positive number")
    return float(value)


def _non_negative_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
        raise ManifestError(f"{field_name} must be a non-negative number")
    return float(value)


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ManifestError(f"{field_name} must be a positive integer")
    return value


def _parse_checks_list(raw: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ManifestError(f"{field_name} must be a list of check names")
    deduped: list[str] = []
    for item in raw:
        if item not in ALL_CHECKS:
            raise ManifestError(f"{field_name} contains unknown check {item!r}; valid checks: {ALL_CHECKS}")
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def _parse_defaults(raw: dict[str, Any]) -> Defaults:
    if not isinstance(raw, dict):
        raise ManifestError("[defaults] must be a TOML table")
    profile = _require_non_empty_str(raw.get("profile", "quick"), "defaults.profile")
    if profile not in VALID_PROFILES:
        raise ManifestError(f"defaults.profile must be one of {VALID_PROFILES}, got {profile!r}")
    checks = _parse_checks_list(raw["checks"], "defaults.checks") if "checks" in raw else ALL_CHECKS
    return Defaults(
        profile=profile,
        startup_timeout_s=_positive_float(raw.get("startup_timeout_s", 180.0), "defaults.startup_timeout_s"),
        pr_check=_require_non_empty_str(raw.get("pr_check", "bench/pr_check.py"), "defaults.pr_check"),
        output_dir=_require_non_empty_str(raw.get("output_dir", "bench/fleet_e2e_results"), "defaults.output_dir"),
        poll_interval_s=_positive_float(raw.get("poll_interval_s", 1.0), "defaults.poll_interval_s"),
        request_timeout_s=_positive_float(raw.get("request_timeout_s", 120.0), "defaults.request_timeout_s"),
        shutdown_timeout_s=_positive_float(raw.get("shutdown_timeout_s", 15.0), "defaults.shutdown_timeout_s"),
        pr_check_timeout_s=_positive_float(raw.get("pr_check_timeout_s", 1800.0), "defaults.pr_check_timeout_s"),
        checks=checks,
    )


def _parse_config(raw: Any, target_name: str) -> RunConfig:
    if not isinstance(raw, dict):
        raise ManifestError(f"target {target_name!r}: each config must be a TOML table")
    name = _require_non_empty_str(raw.get("name"), f"target {target_name!r} config.name")
    raw_args = raw.get("args", [])
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        raise ManifestError(f"target {target_name!r} config {name!r}: args must be a list of strings")
    profile = _optional_non_empty_str(raw.get("profile"), f"target {target_name!r} config {name!r}.profile")
    if profile is not None and profile not in VALID_PROFILES:
        raise ManifestError(f"target {target_name!r} config {name!r}: profile must be one of {VALID_PROFILES}")
    thinking = raw.get("thinking", False)
    if not isinstance(thinking, bool):
        raise ManifestError(f"target {target_name!r} config {name!r}: thinking must be a boolean")
    tool_check = raw.get("tool_check", False)
    if not isinstance(tool_check, bool):
        raise ManifestError(f"target {target_name!r} config {name!r}: tool_check must be a boolean")
    raw_min_tps = raw.get("min_decode_tps")
    min_decode_tps = (
        _non_negative_float(raw_min_tps, f"target {target_name!r} config {name!r}.min_decode_tps")
        if raw_min_tps is not None
        else None
    )
    agentic_check = raw.get("agentic_check", False)
    if not isinstance(agentic_check, bool):
        raise ManifestError(f"target {target_name!r} config {name!r}: agentic_check must be a boolean")
    agentic_prompt_tokens = _positive_int(
        raw.get("agentic_prompt_tokens", 16384),
        f"target {target_name!r} config {name!r}.agentic_prompt_tokens",
    )
    max_turn2_ttft_s = _positive_float(
        raw.get("max_turn2_ttft_s", 3.0),
        f"target {target_name!r} config {name!r}.max_turn2_ttft_s",
    )
    raw_min_agentic_tps = raw.get("min_agentic_tps")
    min_agentic_tps = (
        _non_negative_float(raw_min_agentic_tps, f"target {target_name!r} config {name!r}.min_agentic_tps")
        if raw_min_agentic_tps is not None
        else None
    )
    raw_spec_ratio = raw.get("min_spec_vs_k0_ratio")
    min_spec_vs_k0_ratio = (
        _non_negative_float(raw_spec_ratio, f"target {target_name!r} config {name!r}.min_spec_vs_k0_ratio")
        if raw_spec_ratio is not None
        else None
    )
    checks = (
        _parse_checks_list(raw["checks"], f"target {target_name!r} config {name!r}.checks")
        if "checks" in raw
        else None
    )
    return RunConfig(
        name=name,
        args=tuple(raw_args),
        profile=profile,
        checks=checks,
        thinking=thinking,
        tool_check=tool_check,
        min_decode_tps=min_decode_tps,
        agentic_check=agentic_check,
        agentic_prompt_tokens=agentic_prompt_tokens,
        max_turn2_ttft_s=max_turn2_ttft_s,
        min_agentic_tps=min_agentic_tps,
        min_spec_vs_k0_ratio=min_spec_vs_k0_ratio,
    )


def _parse_target(raw: Any, *, force_attach: bool = False) -> TargetConfig:
    if not isinstance(raw, dict):
        raise ManifestError("each [[targets]] entry must be a TOML table")
    name = _require_non_empty_str(raw.get("name"), "target.name")
    host = _require_non_empty_str(raw.get("host"), f"target {name!r}.host")
    port = raw.get("port", 8080)
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ManifestError(f"target {name!r}.port must be an integer between 1 and 65535")
    attach = raw.get("attach", False)
    if not isinstance(attach, bool):
        raise ManifestError(f"target {name!r}.attach must be a boolean")

    ssh_host = _optional_non_empty_str(raw.get("ssh_host"), f"target {name!r}.ssh_host")
    ssh_user = _optional_non_empty_str(raw.get("ssh_user"), f"target {name!r}.ssh_user")
    ssh_key = _optional_non_empty_str(raw.get("ssh_key"), f"target {name!r}.ssh_key")
    binary = _optional_non_empty_str(raw.get("binary"), f"target {name!r}.binary")
    model = _optional_non_empty_str(raw.get("model"), f"target {name!r}.model")
    model_id = _optional_non_empty_str(raw.get("model_id"), f"target {name!r}.model_id")

    if not attach and not force_attach:
        if not binary:
            raise ManifestError(f"target {name!r}: binary is required when attach=false")
        if not model:
            raise ManifestError(f"target {name!r}: model is required when attach=false")

    raw_configs = raw.get("configs")
    if not isinstance(raw_configs, list) or not raw_configs:
        raise ManifestError(f"target {name!r}: must define at least one [[targets.configs]] entry")

    configs: list[RunConfig] = []
    seen_configs: set[str] = set()
    for item in raw_configs:
        cfg = _parse_config(item, name)
        if cfg.name in seen_configs:
            raise ManifestError(f"target {name!r}: duplicate config name {cfg.name!r}")
        seen_configs.add(cfg.name)
        configs.append(cfg)

    return TargetConfig(
        name=name,
        host=host,
        port=port,
        ssh_host=ssh_host,
        ssh_user=ssh_user,
        ssh_key=ssh_key,
        binary=binary,
        model=model,
        model_id=model_id,
        attach=attach,
        configs=tuple(configs),
    )


def load_manifest(path: str | Path, *, force_attach: bool = False) -> Manifest:
    """Load and validate a fleet E2E TOML manifest."""
    manifest_path = Path(path)
    try:
        raw_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"failed to read manifest {manifest_path}: {exc}") from exc

    try:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ManifestError(f"invalid TOML in {manifest_path}: {exc}") from exc

    defaults = _parse_defaults(data.get("defaults", {}))
    raw_targets = data.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ManifestError("manifest must define at least one [[targets]] entry")

    targets: list[TargetConfig] = []
    seen_targets: set[str] = set()
    for item in raw_targets:
        target = _parse_target(item, force_attach=force_attach)
        if target.name in seen_targets:
            raise ManifestError(f"duplicate target name {target.name!r}")
        seen_targets.add(target.name)
        targets.append(target)

    return Manifest(defaults=defaults, targets=tuple(targets))


def select_cells(
    manifest: Manifest,
    *,
    target_names: list[str] | None = None,
    config_names: list[str] | None = None,
) -> list[Cell]:
    """Filter manifest targets and configs into an ordered list of execution cells."""
    available_targets = {t.name for t in manifest.targets}
    target_filter: set[str] | None = None
    if target_names:
        unknown = [name for name in target_names if name not in available_targets]
        if unknown:
            raise ManifestError(f"unknown target(s): {', '.join(unknown)}")
        target_filter = set(target_names)

    selected_targets = [
        t for t in manifest.targets if target_filter is None or t.name in target_filter
    ]
    config_filter: set[str] | None = None
    if config_names:
        available_configs = {cfg.name for t in selected_targets for cfg in t.configs}
        unknown_configs = [name for name in config_names if name not in available_configs]
        if unknown_configs:
            raise ManifestError(f"unknown config(s): {', '.join(unknown_configs)}")
        config_filter = set(config_names)

    cells: list[Cell] = []
    idx = 0
    for target in selected_targets:
        for config in target.configs:
            if config_filter is not None and config.name not in config_filter:
                continue
            cells.append(Cell(index=idx, target=target, config=config))
            idx += 1

    if not cells:
        raise ManifestError("no (target, config) cells matched the provided filters")
    return cells


def is_local_target(target: TargetConfig) -> bool:
    """Return True if the target runs on the local machine."""
    return target.ssh_host is None and target.host.lower() in LOCAL_HOST_ALIASES


def host_group_key(target: TargetConfig) -> str:
    """Normalize a target into its physical host scheduling key."""
    if is_local_target(target):
        return "local"
    return (target.ssh_host or target.host).strip().lower()


def connect_host(target: TargetConfig) -> str:
    """Return the HTTP host used to connect to the target's WarpGrid server."""
    if target.host.lower() == "local":
        return "127.0.0.1"
    return target.host


def base_url(target: TargetConfig) -> str:
    """Return the base HTTP URL (without trailing /v1) for a target."""
    host = connect_host(target)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{target.port}"


def build_server_command(target: TargetConfig, config: RunConfig) -> list[str]:
    """Construct the warpgrid CLI invocation for a (target, config) pair."""
    if not target.binary:
        raise FleetExecutionError(f"target {target.name!r}: missing binary path")
    cmd = [target.binary]
    args_list = list(config.args)
    if target.model and "--model" not in args_list:
        cmd.extend(["--model", target.model])
    if not is_local_target(target) and "--host" not in args_list:
        cmd.extend(["--host", "0.0.0.0"])
    if "--port" not in args_list:
        cmd.extend(["--port", str(target.port)])
    cmd.extend(args_list)
    return cmd


def _build_ssh_prefix(target: TargetConfig) -> list[str]:
    remote = target.ssh_host or target.host
    destination = f"{target.ssh_user}@{remote}" if target.ssh_user else remote
    prefix = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
    ]
    if target.ssh_key:
        prefix.extend(["-i", target.ssh_key])
    prefix.append(destination)
    return prefix


def _sanitize_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "item"


def start_local_server(target: TargetConfig, config: RunConfig, log_path: Path) -> ServerHandle:
    """Spawn warpgrid locally in its own process group and log to log_path."""
    cmd = build_server_command(target, config)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        log_handle.close()
        raise FleetExecutionError(f"failed to start local server {cmd[0]!r}: {exc}") from exc
    return ServerHandle(target=target, local_proc=proc, log_handle=log_handle)


def start_remote_server(target: TargetConfig, config: RunConfig, *, remote_log: str) -> ServerHandle:
    """Spawn warpgrid headless over SSH using nohup and capture its exact PID."""
    cmd = build_server_command(target, config)
    quoted_cmd = " ".join(shlex.quote(part) for part in cmd)
    quoted_log = shlex.quote(remote_log)
    remote_script = f"nohup {quoted_cmd} > {quoted_log} 2>&1 < /dev/null & echo $!"
    ssh_cmd = [*_build_ssh_prefix(target), remote_script]
    try:
        proc = subprocess.run(
            ssh_cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30.0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise FleetExecutionError(f"SSH launch timed out on {target.name}: {exc}") from exc
    if proc.returncode != 0:
        raise FleetExecutionError(
            f"SSH launch failed on {target.name} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines or not lines[-1].isdigit() or int(lines[-1]) <= 0:
        raise FleetExecutionError(
            f"SSH launch on {target.name} did not return a valid PID; stdout={proc.stdout!r}"
        )
    return ServerHandle(target=target, remote_pid=int(lines[-1]), remote_log=remote_log)


def stop_server(handle: ServerHandle, *, shutdown_timeout_s: float = 15.0) -> None:
    """Cleanly terminate the spawned local or remote warpgrid PID."""
    if handle.local_proc is not None:
        proc = handle.local_proc
        try:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    proc.terminate()
                try:
                    proc.wait(timeout=shutdown_timeout_s)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except PermissionError:
                        proc.kill()
                    proc.wait(timeout=5.0)
        finally:
            if handle.log_handle is not None:
                handle.log_handle.close()
        return

    if handle.remote_pid is not None:
        pid = handle.remote_pid
        kill_script = (
            f"kill -TERM {pid} 2>/dev/null || true; "
            f"for _ in 1 2 3 4 5; do kill -0 {pid} 2>/dev/null || exit 0; sleep 1; done; "
            f"kill -KILL {pid} 2>/dev/null || true; "
            f"sleep 1; "
            f"kill -0 {pid} 2>/dev/null && exit 1 || exit 0"
        )
        ssh_cmd = [*_build_ssh_prefix(handle.target), kill_script]
        try:
            proc = subprocess.run(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=shutdown_timeout_s + 15.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise FleetExecutionError(
                f"remote shutdown failed for {handle.target.name} PID {pid}: {exc}"
            ) from exc
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip()
            raise FleetExecutionError(
                f"remote shutdown unconfirmed for {handle.target.name} PID {pid} "
                f"(rc={proc.returncode})" + (f": {detail[:200]}" if detail else "")
            )


def _http_get_text(url: str, *, timeout_s: float) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FleetExecutionError(f"GET {url} failed: {exc}") from exc


def parse_prometheus_metric(metrics_text: str, metric_name: str) -> float | None:
    """Extract the numeric value of a Prometheus metric from /metrics text output."""
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(f"{metric_name} ") or line.startswith(f"{metric_name}{{"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return float(parts[-1])
                except ValueError:
                    return None
    return None


def resolve_checks(config: RunConfig, defaults: Defaults, cli_checks: list[str] | None = None) -> tuple[str, ...]:
    """Resolve the ordered tuple of enabled checks for a (target, config) cell."""
    if cli_checks:
        return _parse_checks_list(cli_checks, "--check")
    base = list(config.checks if config.checks is not None else defaults.checks)
    if config.thinking and "thinking_controls" not in base:
        base.append("thinking_controls")
    if config.tool_check and "tools_and_json" not in base:
        base.append("tools_and_json")
    if config.agentic_check and "agentic_multiturn" not in base:
        base.append("agentic_multiturn")
    return tuple(base)


def _decode_utf8_strict(raw: bytes, context: str) -> str:
    """Decode bytes as strict UTF-8 or raise FleetExecutionError with byte offset and hex preview."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        pos = exc.start
        preview = raw[max(0, pos - 16) : pos + 16].hex()
        raise FleetExecutionError(
            f"{context} invalid UTF-8 at byte {pos} ({exc.reason}); hex={preview}"
        ) from exc


def _http_get_json(url: str, *, timeout_s: float) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            body = _decode_utf8_strict(raw, f"GET {url}")
            return int(resp.status), json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        return int(exc.code), {}
    except FleetExecutionError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise FleetExecutionError(f"GET {url} failed: {exc}") from exc


def _http_post_json(url: str, payload: dict[str, Any], *, timeout_s: float) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            body = _decode_utf8_strict(raw, f"POST {url}")
            return int(resp.status), json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as exc:
        return int(exc.code), {}
    except FleetExecutionError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise FleetExecutionError(f"POST {url} failed: {exc}") from exc


def wait_for_ready(
    server_url: str,
    *,
    timeout_s: float,
    poll_interval_s: float = 1.0,
    handle: ServerHandle | None = None,
) -> str | None:
    """Poll /health and /v1/models until both return 200; return discovered model ID."""
    deadline = time.monotonic() + timeout_s
    last_error = "server did not become ready"
    while True:
        if handle is not None and handle.local_proc is not None:
            rc = handle.local_proc.poll()
            if rc is not None:
                raise FleetExecutionError(f"local server exited prematurely with code {rc}")

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FleetExecutionError(f"timed out after {timeout_s:.1f}s waiting for {server_url}: {last_error}")

        req_timeout = min(5.0, max(0.5, remaining))
        try:
            health_code, _ = _http_get_json(f"{server_url}/health", timeout_s=req_timeout)
            if health_code != 200:
                last_error = f"/health returned HTTP {health_code}"
            else:
                models_code, models_body = _http_get_json(f"{server_url}/v1/models", timeout_s=req_timeout)
                if models_code == 200 and isinstance(models_body.get("data"), list):
                    data_list = models_body["data"]
                    if data_list and isinstance(data_list[0], dict) and data_list[0].get("id"):
                        return str(data_list[0]["id"])
                    return None
                last_error = f"/v1/models returned HTTP {models_code}"
        except FleetExecutionError as exc:
            last_error = str(exc)

        sleep_for = min(poll_interval_s, max(0.0, deadline - time.monotonic()))
        if sleep_for > 0:
            time.sleep(sleep_for)


def run_health_metrics_snapshot(server_url: str, *, timeout_s: float = 10.0) -> tuple[bool, float | None, str]:
    """Check /health 200, /v1/models valid JSON, and /metrics warpgrid_requests_errors_total == 0."""
    try:
        health_code, _ = _http_get_json(f"{server_url}/health", timeout_s=timeout_s)
        if health_code != 200:
            return False, None, f"/health returned HTTP {health_code}"
        models_code, models_body = _http_get_json(f"{server_url}/v1/models", timeout_s=timeout_s)
        if models_code != 200 or not isinstance(models_body.get("data"), list):
            return False, None, f"/v1/models returned HTTP {models_code}"
        metrics_code, metrics_text = _http_get_text(f"{server_url}/metrics", timeout_s=timeout_s)
        if metrics_code != 200:
            return False, None, f"/metrics returned HTTP {metrics_code}"
    except FleetExecutionError as exc:
        return False, None, str(exc)

    err_total = parse_prometheus_metric(metrics_text, "warpgrid_requests_errors_total")
    if err_total is None:
        return False, None, "missing warpgrid_requests_errors_total in /metrics"
    if err_total != 0.0:
        return False, err_total, f"warpgrid_requests_errors_total={err_total:g} (expected 0)"
    return True, err_total, "ok"


def run_tools_and_json_probe(server_url: str, model_id: str, *, timeout_s: float) -> tuple[bool, str]:
    """Verify multi-turn native tool calling (tool_calls + role=tool follow-up) and response_format JSON schema."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }
    ]
    turn1_payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Call get_weather for Melbourne right now."}],
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": PROBE_MAX_TOKENS,
        "thinking_budget": PROBE_THINKING_BUDGET,
        "reasoning_effort": PROBE_REASONING_EFFORT,
        "temperature": 0.0,
    }
    try:
        code, body = _http_post_json(f"{server_url}/v1/chat/completions", turn1_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, f"tool turn1: {exc}"
    if code != 200:
        return False, f"tool turn1 HTTP {code}"
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return False, "tool turn1 missing choices"
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return False, "tool turn1 missing message"
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list) or not tool_calls:
        return False, "tool turn1 missing tool_calls"
    first = tool_calls[0]
    fn = first.get("function") if isinstance(first, dict) else None
    if not isinstance(fn, dict) or fn.get("name") != "get_weather":
        return False, f"unexpected function: {fn!r}"
    raw_args = fn.get("arguments", "")
    try:
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError as exc:
        return False, f"invalid tool arguments JSON: {exc}"
    if not isinstance(parsed_args, dict) or not parsed_args.get("location"):
        return False, f"missing location in tool arguments: {parsed_args!r}"

    call_id = str(first.get("id") or "call_1")
    turn2_payload = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": "Call get_weather for Melbourne right now."},
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": "get_weather",
                "content": json.dumps({"location": "Melbourne", "temp_c": 22, "condition": "sunny"}),
            },
        ],
        "tools": tools,
        "max_tokens": PROBE_MAX_TOKENS,
        "thinking_budget": PROBE_THINKING_BUDGET,
        "reasoning_effort": PROBE_REASONING_EFFORT,
        "temperature": 0.0,
    }
    try:
        code2, body2 = _http_post_json(f"{server_url}/v1/chat/completions", turn2_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, f"tool turn2: {exc}"
    if code2 != 200:
        return False, f"tool turn2 HTTP {code2}"
    choices2 = body2.get("choices")
    msg2 = choices2[0].get("message") if isinstance(choices2, list) and choices2 and isinstance(choices2[0], dict) else None
    if not isinstance(msg2, dict) or not str(msg2.get("content") or "").strip():
        return False, "tool turn2 returned empty assistant content"

    json_payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": "Return a JSON object with status='ok' and count=3.",
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "status_report",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "status": {"type": "string"},
                        "count": {"type": "integer"},
                    },
                    "required": ["status", "count"],
                    "additionalProperties": False,
                },
            },
        },
        "max_tokens": PROBE_MAX_TOKENS,
        "thinking_budget": PROBE_THINKING_BUDGET,
        "reasoning_effort": PROBE_REASONING_EFFORT,
        "temperature": 0.0,
    }
    try:
        code3, body3 = _http_post_json(f"{server_url}/v1/chat/completions", json_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, f"json_schema: {exc}"
    if code3 != 200:
        return False, f"json_schema HTTP {code3}"
    choices3 = body3.get("choices")
    msg3 = choices3[0].get("message") if isinstance(choices3, list) and choices3 and isinstance(choices3[0], dict) else None
    raw_json = str(msg3.get("content") or "").strip() if isinstance(msg3, dict) else ""
    try:
        parsed_obj = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, f"json_schema invalid JSON output: {exc}"
    if (
        not isinstance(parsed_obj, dict)
        or set(parsed_obj.keys()) != {"status", "count"}
        or not isinstance(parsed_obj.get("status"), str)
        or isinstance(parsed_obj.get("count"), bool)
        or not isinstance(parsed_obj.get("count"), int)
    ):
        return False, f"json_schema output failed schema check: {parsed_obj!r}"
    return True, "ok"


def run_thinking_controls_probe(server_url: str, model_id: str, *, timeout_s: float) -> tuple[bool, str]:
    """Verify thinking on vs off and thinking_budget/max_tokens finish_reason and visible content."""
    on_payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": "What is 17 * 23? Think step by step and give the final integer answer.",
            }
        ],
        "max_tokens": PROBE_MAX_TOKENS,
        "thinking_budget": PROBE_THINKING_BUDGET,
        "reasoning_effort": PROBE_REASONING_EFFORT,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    try:
        code_on, body_on = _http_post_json(f"{server_url}/v1/chat/completions", on_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, f"thinking_on: {exc}"
    if code_on != 200:
        return False, f"thinking_on HTTP {code_on}"
    c_on = (body_on.get("choices") or [{}])[0]
    m_on = c_on.get("message") if isinstance(c_on, dict) else None
    if not isinstance(m_on, dict):
        return False, "thinking_on missing message"
    content_on = str(m_on.get("content") or "").strip()
    reasoning_on = str(m_on.get("reasoning_content") or m_on.get("reasoning") or "").strip()
    has_inline_think = (
        ("<think>" in content_on and "</think>" in content_on)
        or ("[THINK]" in content_on and "[/THINK]" in content_on)
    )
    if not (reasoning_on or has_inline_think):
        return False, "thinking_on missing reasoning_content or <think>/[THINK] block"
    if not content_on:
        return False, "thinking_on empty visible content"

    off_payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with the single word: ready."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        code_off, body_off = _http_post_json(f"{server_url}/v1/chat/completions", off_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, f"thinking_off: {exc}"
    if code_off != 200:
        return False, f"thinking_off HTTP {code_off}"
    c_off = (body_off.get("choices") or [{}])[0]
    m_off = c_off.get("message") if isinstance(c_off, dict) else None
    if not isinstance(m_off, dict):
        return False, "thinking_off missing message"
    content_off = str(m_off.get("content") or "").strip()
    reasoning_off = str(m_off.get("reasoning_content") or m_off.get("reasoning") or "").strip()
    if reasoning_off or "<think>" in content_off or "[THINK]" in content_off:
        return False, "thinking_off unexpectedly emitted reasoning"
    if not content_off:
        return False, "thinking_off empty content"

    budget_payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Compute 29 * 31 and state the answer briefly."}],
        "max_tokens": 256,
        "thinking_budget": 32,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    try:
        code_b, body_b = _http_post_json(f"{server_url}/v1/chat/completions", budget_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, f"thinking_budget: {exc}"
    if code_b != 200:
        return False, f"thinking_budget HTTP {code_b}"
    c_b = (body_b.get("choices") or [{}])[0]
    m_b = c_b.get("message") if isinstance(c_b, dict) else None
    finish_b = c_b.get("finish_reason") if isinstance(c_b, dict) else None
    if not isinstance(m_b, dict) or not str(m_b.get("content") or "").strip():
        return False, "thinking_budget returned empty visible content"
    if finish_b not in ("stop", "length"):
        return False, f"thinking_budget unexpected finish_reason={finish_b!r}"
    return True, "ok"


def run_concurrent_mixed_load_probe(
    server_url: str,
    model_id: str,
    *,
    prompt_tokens: int,
    timeout_s: float,
) -> tuple[bool, str]:
    """Fire one long (16K) request simultaneously with two short requests and verify zero bleed or starvation."""
    system_prompt, long_context, _ = _build_agentic_prompts(prompt_tokens)
    short_a = (
        "Start your reply with the exact token MARKER_SHORT_A followed by a 5-word title: "
        + ("Summarize this short coding task. " * 20)
    )
    short_b = (
        "Start your reply with the exact token MARKER_SHORT_B followed by a concise branch name: "
        + ("Generate a branch name for this bug fix. " * 40)
    )

    def _run_long() -> tuple[str, str]:
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": long_context},
            ],
            "max_tokens": 256,
            "thinking_budget": PROBE_THINKING_BUDGET,
            "reasoning_effort": PROBE_REASONING_EFFORT,
            "temperature": 1.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        _, _, text, completion_tokens = _stream_chat_completion(server_url, payload, timeout_s=timeout_s)
        return "long", text.strip() or (f"tokens:{completion_tokens}" if completion_tokens > 0 else "")

    def _run_short(label: str, prompt: str) -> tuple[str, str]:
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": PROBE_MAX_TOKENS,
            "thinking_budget": PROBE_THINKING_BUDGET,
            "reasoning_effort": PROBE_REASONING_EFFORT,
            "temperature": 0.0,
        }
        code, body = _http_post_json(f"{server_url}/v1/chat/completions", payload, timeout_s=timeout_s)
        if code != 200:
            raise FleetExecutionError(f"{label} returned HTTP {code}")
        choices = body.get("choices")
        msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        text = str(msg.get("content") or "").strip() if isinstance(msg, dict) else ""
        if not text:
            raise FleetExecutionError(f"{label} returned empty content")
        return label, text

    outputs: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(_run_long),
            pool.submit(_run_short, "short_a", short_a),
            pool.submit(_run_short, "short_b", short_b),
        ]
        for fut in concurrent.futures.as_completed(futs):
            try:
                label, text = fut.result()
                outputs[label] = text
            except Exception as exc:
                return False, f"concurrent request failed: {exc}"

    if not outputs.get("long", "").strip():
        return False, "long request returned empty output"
    out_a = outputs.get("short_a", "")
    out_b = outputs.get("short_b", "")
    if "MARKER_SHORT_A" not in out_a or "MARKER_SHORT_B" in out_a:
        return False, "short_a reply missing MARKER_SHORT_A or contaminated by MARKER_SHORT_B"
    if "MARKER_SHORT_B" not in out_b or "MARKER_SHORT_A" in out_b:
        return False, "short_b reply missing MARKER_SHORT_B or contaminated by MARKER_SHORT_A"
    return True, "ok"


def run_cancel_recovery_probe(
    server_url: str,
    model_id: str,
    *,
    timeout_s: float,
    recovery_wait_s: float = 10.0,
) -> tuple[bool, str]:
    """Abort an in-flight streaming request mid-generation, verify active slots drop to 0, then complete a new request."""
    cancel_payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Count from 1 to 200 slowly, one number per line."}],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": True,
    }
    data = json.dumps(cancel_payload).encode("utf-8")
    req = urllib.request.Request(
        f"{server_url}/v1/chat/completions",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    saw_first_chunk = False
    try:
        resp = urllib.request.urlopen(req, timeout=timeout_s)
        try:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    break
                try:
                    event = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("error"):
                    return False, f"cancel stream emitted SSE error: {event['error']}"
                choices = event.get("choices") if isinstance(event, dict) else None
                delta = choices[0].get("delta") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
                if isinstance(delta, dict) and (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or delta.get("tool_calls")
                ):
                    saw_first_chunk = True
                    break
        finally:
            resp.close()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, f"cancel stream setup failed: {exc}"

    if not saw_first_chunk:
        return False, "cancel stream ended before first generated output delta"

    deadline = time.monotonic() + recovery_wait_s
    active_val: float | None = None
    while time.monotonic() < deadline:
        try:
            code, text = _http_get_text(f"{server_url}/metrics", timeout_s=5.0)
            if code == 200:
                active_val = parse_prometheus_metric(text, "warpgrid_requests_active")
                if active_val == 0.0:
                    break
        except FleetExecutionError:
            pass
        time.sleep(0.1)

    if active_val != 0.0:
        return False, f"slot did not free after cancel (warpgrid_requests_active={active_val})"

    followup_payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": PROBE_MAX_TOKENS,
        "thinking_budget": PROBE_THINKING_BUDGET,
        "reasoning_effort": PROBE_REASONING_EFFORT,
        "temperature": 0.0,
    }
    try:
        code, body = _http_post_json(f"{server_url}/v1/chat/completions", followup_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, f"post-cancel request failed: {exc}"
    if code != 200:
        return False, f"post-cancel request HTTP {code}"
    choices = body.get("choices")
    msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    if not isinstance(msg, dict) or not str(msg.get("content") or "").strip():
        return False, "post-cancel request returned empty content"
    return True, "ok"


def _build_agentic_prompts(target_prompt_tokens: int) -> tuple[str, str, str]:
    """Construct deterministic Turn-1 context (~target_prompt_tokens) and ~200-token Turn-2 follow-up."""
    system_prompt = (
        "You are a senior systems engineer reviewing a C++20 GPU inference engine codebase. "
        "Inspect the provided module snapshots carefully and answer concisely."
    )
    target_chars = max(256, target_prompt_tokens * 4)
    chunks: list[str] = []
    total_chars = len(system_prompt)
    module_idx = 0
    while total_chars < target_chars:
        snippet = (
            f"FILE: src/engine/module_{module_idx:04d}.hpp\n"
            f"namespace warpgrid::m{module_idx:04d} {{\n"
            f"struct BlockState_{module_idx:04d} {{\n"
            f"  uint64_t prefix_hash = {module_idx * 2654435761 & 0xFFFFFFFF}ULL;\n"
            f"  int32_t kv_page_id = {module_idx};\n"
            f"  int32_t ref_count = 1;\n"
            f"  float scale_factor = 1.0f / {module_idx + 1}.0f;\n"
            f"}};\n"
            f"inline int32_t compute_slot_stride_{module_idx:04d}(int32_t heads, int32_t dim) {{\n"
            f"  return (heads * dim) + {module_idx % 64};\n"
            f"}}\n"
            f"}}\n\n"
        )
        chunks.append(snippet)
        total_chars += len(snippet)
        module_idx += 1
    context_prompt = (
        "".join(chunks)[: max(256, target_chars - len(system_prompt))]
        + "\nSummarize the memory layout invariants across these modules in 3 bullet points."
    )
    followup_prompt = (
        "Now focus specifically on prefix-cache page reuse across multi-turn coding sessions. "
        "Given the exact module snapshots above, explain how ref_count transitions during Turn-2 "
        "prefill when the system and repository context prefix matches byte-for-byte, what happens "
        "if a page eviction races with an active decode slot, and list three concrete regression "
        "checks we should assert in host unit tests to verify zero redundant KV recomputation "
        "across concurrent requests sharing the same repository snapshot. Keep your response concise "
        "and structured with numbered points."
    )
    return system_prompt, context_prompt, followup_prompt


def _stream_chat_completion(
    server_url: str,
    payload: dict[str, Any],
    *,
    timeout_s: float,
) -> tuple[float, float, str, int]:
    """Stream /v1/chat/completions via SSE and return (ttft_s, decode_tps, text, completion_tokens)."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{server_url}/v1/chat/completions",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t_start = time.monotonic()
    t_first: float | None = None
    text_parts: list[str] = []
    delta_chunks = 0
    usage_completion_tokens: int | None = None
    saw_terminal = False

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if int(resp.status) != 200:
                raise FleetExecutionError(f"streaming POST returned HTTP {resp.status}")
            for raw_line in resp:
                line = _decode_utf8_strict(raw_line, f"POST {server_url}/v1/chat/completions SSE").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    saw_terminal = True
                    break
                try:
                    event = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("error"):
                    raise FleetExecutionError(f"streaming SSE error: {event['error']}")
                usage = event.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    usage_completion_tokens = usage["completion_tokens"]
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                if isinstance(choices[0], dict) and choices[0].get("finish_reason") is not None:
                    saw_terminal = True
                delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                if not isinstance(delta, dict):
                    continue
                piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                has_tool_delta = bool(delta.get("tool_calls"))
                if piece or has_tool_delta:
                    if t_first is None:
                        t_first = time.monotonic()
                    delta_chunks += 1
                    if isinstance(delta.get("content"), str):
                        text_parts.append(delta["content"])
    except urllib.error.HTTPError as exc:
        raise FleetExecutionError(f"streaming POST returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FleetExecutionError(f"streaming POST failed: {exc}") from exc

    t_end = time.monotonic()
    if t_first is None:
        raise FleetExecutionError("streaming response produced no output tokens")
    if not saw_terminal:
        raise FleetExecutionError("streaming response ended prematurely without completion")
    ttft_s = max(0.0, t_first - t_start)
    completion_tokens = usage_completion_tokens if (usage_completion_tokens and usage_completion_tokens > 0) else max(delta_chunks, 1)
    if completion_tokens > 1:
        decode_s = max(t_end - t_first, 1e-6)
        decode_tps = (completion_tokens - 1) / decode_s
    else:
        decode_tps = completion_tokens / max(t_end - t_start, 1e-6)
    return ttft_s, decode_tps, "".join(text_parts), completion_tokens


def evaluate_agentic_metrics(
    *,
    turn1_ttft_s: float,
    turn2_ttft_s: float,
    turn2_decode_tps: float,
    max_turn2_ttft_s: float,
    min_agentic_tps: float | None,
) -> tuple[bool, list[str]]:
    """Evaluate Turn-2 prefix-cache TTFT and agentic decode throughput thresholds."""
    errs: list[str] = []
    if turn2_ttft_s > max_turn2_ttft_s:
        errs.append(
            f"agentic_multiturn turn2_ttft_s {turn2_ttft_s:.2f}s > max_turn2_ttft_s {max_turn2_ttft_s:.2f}s"
        )
    if turn1_ttft_s > 5.0 and turn2_ttft_s > turn1_ttft_s * 0.25:
        errs.append(
            f"agentic_multiturn turn2_ttft_s {turn2_ttft_s:.2f}s > 25% of turn1_ttft_s {turn1_ttft_s:.2f}s (prefix cache miss)"
        )
    if min_agentic_tps is not None and turn2_decode_tps < min_agentic_tps:
        errs.append(
            f"agentic_multiturn decode {turn2_decode_tps:.1f} < min_agentic_tps {min_agentic_tps:.1f} tok/s"
        )
    return len(errs) == 0, errs


def run_agentic_multiturn_probe(
    server_url: str,
    model_id: str,
    *,
    prompt_tokens: int,
    max_turn2_ttft_s: float,
    min_agentic_tps: float | None,
    timeout_s: float,
) -> tuple[bool, dict[str, float], list[str]]:
    """Execute a 2-turn agentic probe at temp=1.0 with tools to gate prefix caching and long-ctx decode."""
    system_prompt, context_prompt, followup_prompt = _build_agentic_prompts(prompt_tokens)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a source file from the repository.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    turn1_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": context_prompt},
    ]
    turn1_payload = {
        "model": model_id,
        "messages": turn1_messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 1.0,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        t1_ttft, t1_tps, t1_text, _ = _stream_chat_completion(server_url, turn1_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, {}, [f"agentic_multiturn turn1 failed: {exc}"]

    turn2_messages = [
        *turn1_messages,
        {"role": "assistant", "content": t1_text.strip() or "Reviewed the repository snapshot."},
        {"role": "user", "content": followup_prompt},
    ]
    turn2_payload = {
        "model": model_id,
        "messages": turn2_messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 1.0,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        t2_ttft, t2_tps, _, _ = _stream_chat_completion(server_url, turn2_payload, timeout_s=timeout_s)
    except FleetExecutionError as exc:
        return False, {"turn1_ttft_s": t1_ttft, "turn1_decode_tps": t1_tps}, [f"agentic_multiturn turn2 failed: {exc}"]

    metrics = {
        "turn1_ttft_s": round(t1_ttft, 3),
        "turn1_decode_tps": round(t1_tps, 2),
        "turn2_ttft_s": round(t2_ttft, 3),
        "agentic_decode_tps": round(t2_tps, 2),
    }
    ok, errs = evaluate_agentic_metrics(
        turn1_ttft_s=t1_ttft,
        turn2_ttft_s=t2_ttft,
        turn2_decode_tps=t2_tps,
        max_turn2_ttft_s=max_turn2_ttft_s,
        min_agentic_tps=min_agentic_tps,
    )
    return ok, metrics, errs


def apply_spec_vs_k0_gates(cells: list[Cell], results: list[CellResult]) -> None:
    """Compare speculative configs against the k0 baseline on the same target for agentic decode speed."""
    cell_by_key = {(c.target.name, c.config.name): c for c in cells}
    by_target: dict[str, list[CellResult]] = {}
    for res in results:
        by_target.setdefault(res.target, []).append(res)

    for target_name, target_results in by_target.items():
        k0_res = next((r for r in target_results if r.config == "k0"), None)
        has_k0_baseline = k0_res is not None and k0_res.agentic_decode_tps is not None and k0_res.agentic_decode_tps > 0
        for res in target_results:
            if res.config == "k0" or res.agentic_decode_tps is None:
                continue
            cell = cell_by_key[(target_name, res.config)]
            explicit_ratio = cell.config.min_spec_vs_k0_ratio
            if not has_k0_baseline:
                if explicit_ratio is not None and explicit_ratio > 0:
                    res.status = "FAIL"
                    res.errors.append(
                        f"spec_vs_k0 gate failed: missing k0 baseline on target {target_name!r} "
                        f"(include k0 or set min_spec_vs_k0_ratio = 0)"
                    )
                    res.quality_summary = (
                        f"{res.quality_summary}, spec_vs_k0:FAIL"
                        if res.quality_summary and res.quality_summary != "none"
                        else "spec_vs_k0:FAIL"
                    )
                continue
            k0_tps = float(k0_res.agentic_decode_tps)
            ratio = explicit_ratio if explicit_ratio is not None else 1.0
            if ratio <= 0:
                continue
            threshold = k0_tps * ratio
            if res.agentic_decode_tps < threshold:
                res.status = "FAIL"
                res.errors.append(
                    f"spec_vs_k0 gate failed: {res.config} {res.agentic_decode_tps:.1f} < "
                    f"k0 {k0_tps:.1f} * {ratio:.2f} ({threshold:.1f} tok/s)"
                )
                res.quality_summary = (
                    f"{res.quality_summary}, spec_vs_k0:FAIL"
                    if res.quality_summary and res.quality_summary != "none"
                    else "spec_vs_k0:FAIL"
                )
            else:
                res.quality_summary = (
                    f"{res.quality_summary}, spec_vs_k0:PASS"
                    if res.quality_summary and res.quality_summary != "none"
                    else "spec_vs_k0:PASS"
                )


def _extract_pr_metrics(report: dict[str, Any]) -> tuple[float | None, float | None, str]:
    decode_c1: float | None = None
    prefill_tps: float | None = None
    throughput = report.get("throughput")
    if isinstance(throughput, list):
        c1_cases = [c for c in throughput if isinstance(c, dict) and c.get("concurrency", 1) == 1]
        if c1_cases:
            first_dec = c1_cases[0].get("decode_tok_s") or {}
            if isinstance(first_dec, dict) and first_dec.get("p50") is not None:
                decode_c1 = float(first_dec["p50"])
            elif isinstance(first_dec, dict) and first_dec.get("mean") is not None:
                decode_c1 = float(first_dec["mean"])
            last_pref = c1_cases[-1].get("prefill_tok_s") or {}
            if isinstance(last_pref, dict) and last_pref.get("p50") is not None:
                prefill_tps = float(last_pref["p50"])
            elif isinstance(last_pref, dict) and last_pref.get("mean") is not None:
                prefill_tps = float(last_pref["mean"])

    quality = report.get("quality")
    if isinstance(quality, list) and quality:
        passed_q = sum(1 for item in quality if isinstance(item, dict) and item.get("status") == "pass")
        quality_summary = f"pr_check:{passed_q}/{len(quality)}"
    else:
        quality_summary = "pr_check:n/a"
    return decode_c1, prefill_tps, quality_summary


def _resolve_pr_check_path(pr_check: str) -> Path:
    candidate = Path(pr_check)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def execute_cell(
    cell: Cell,
    defaults: Defaults,
    *,
    force_attach: bool,
    output_dir: Path,
    cli_checks: list[str] | None = None,
) -> CellResult:
    """Execute one (target, config) cell across all enabled modular checks with full lifecycle cleanup."""
    started = time.monotonic()
    target = cell.target
    config = cell.config
    effective_attach = force_attach or target.attach
    enabled_checks = resolve_checks(config, defaults, cli_checks=cli_checks)
    server_url = base_url(target)
    endpoint_v1 = f"{server_url}/v1"
    profile = config.profile or defaults.profile
    slug = f"{cell.index:03d}_{_sanitize_slug(target.name)}__{_sanitize_slug(config.name)}"
    pr_out_path = output_dir / f"{slug}_pr_check.json"
    local_log_path = output_dir / f"{slug}_server.log"
    planned_cmd = [] if effective_attach else build_server_command(target, config)

    handle: ServerHandle | None = None
    errors: list[str] = []
    check_statuses: dict[str, str] = {}
    decode_c1_tps: float | None = None
    prefill_tps: float | None = None
    turn1_ttft_s: float | None = None
    turn1_decode_tps: float | None = None
    turn2_ttft_s: float | None = None
    agentic_decode_tps: float | None = None
    resolved_model = target.model_id or ""
    cleanup_failed = False

    remote_launch_attempted = False
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not effective_attach:
            if is_local_target(target):
                handle = start_local_server(target, config, local_log_path)
            else:
                remote_log = f"/tmp/warpgrid_fleet_{slug}_{os.getpid()}.log"
                remote_launch_attempted = True
                handle = start_remote_server(target, config, remote_log=remote_log)

        ready_timeout = min(defaults.startup_timeout_s, 15.0) if effective_attach else defaults.startup_timeout_s
        discovered_model = wait_for_ready(
            server_url,
            timeout_s=ready_timeout,
            poll_interval_s=defaults.poll_interval_s,
            handle=handle,
        )
        resolved_model = target.model_id or discovered_model or "unknown"

        health_before_ok = True
        if "health_metrics" in enabled_checks:
            try:
                ok_pre, _, detail_pre = run_health_metrics_snapshot(
                    server_url, timeout_s=min(defaults.request_timeout_s, 15.0)
                )
            except Exception as exc:
                ok_pre, detail_pre = False, f"{type(exc).__name__}: {exc}"
            if not ok_pre:
                health_before_ok = False
                errors.append(f"health_metrics (pre): {detail_pre}")

        if "pr_check" in enabled_checks:
            pr_errors: list[str] = []
            try:
                pr_check_path = _resolve_pr_check_path(defaults.pr_check)
                pr_cmd = [
                    sys.executable,
                    str(pr_check_path),
                    "--url",
                    server_url,
                    "--profile",
                    profile,
                    "--label",
                    f"{target.name}/{config.name}",
                    "--out",
                    str(pr_out_path),
                ]
                if resolved_model and resolved_model != "unknown":
                    pr_cmd.extend(["--model", resolved_model])

                env = os.environ.copy()
                existing_py = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_py}" if existing_py else str(REPO_ROOT)

                try:
                    pr_proc = subprocess.run(
                        pr_cmd,
                        capture_output=True,
                        text=True,
                        env=env,
                        timeout=defaults.pr_check_timeout_s,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    pr_errors.append(f"pr_check timed out after {defaults.pr_check_timeout_s:.0f}s")
                    pr_proc = None

                if pr_proc is not None:
                    if pr_out_path.is_file():
                        try:
                            pr_report = json.loads(pr_out_path.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError) as exc:
                            pr_errors.append(f"failed to parse pr_check JSON: {exc}")
                            pr_report = {}
                        if pr_report:
                            if pr_report.get("model"):
                                resolved_model = str(pr_report["model"])
                            decode_c1_tps, prefill_tps, _ = _extract_pr_metrics(pr_report)
                            if not pr_report.get("passed", False):
                                pr_errors.append("pr_check reported passed=false")
                    else:
                        pr_errors.append(f"pr_check did not write output JSON (rc={pr_proc.returncode})")
                    if pr_proc.returncode != 0:
                        detail = pr_proc.stderr.strip() or pr_proc.stdout.strip()
                        pr_errors.append(
                            f"pr_check exited with code {pr_proc.returncode}" + (f": {detail[:200]}" if detail else "")
                        )

                if config.min_decode_tps is not None:
                    if decode_c1_tps is None:
                        pr_errors.append(
                            f"min_decode_tps gate failed: missing decode_c1_tps (required >= {config.min_decode_tps:.1f})"
                        )
                    elif decode_c1_tps < config.min_decode_tps:
                        pr_errors.append(
                            f"min_decode_tps gate failed: {decode_c1_tps:.1f} < {config.min_decode_tps:.1f} tok/s"
                        )
            except Exception as exc:
                pr_errors.append(f"pr_check crashed ({type(exc).__name__}): {exc}")

            check_statuses["pr_check"] = "PASS" if not pr_errors else "FAIL"
            errors.extend(pr_errors)

        if "agentic_multiturn" in enabled_checks:
            try:
                ok, agentic_metrics, agentic_errs = run_agentic_multiturn_probe(
                    server_url,
                    resolved_model,
                    prompt_tokens=config.agentic_prompt_tokens,
                    max_turn2_ttft_s=config.max_turn2_ttft_s,
                    min_agentic_tps=config.min_agentic_tps,
                    timeout_s=max(defaults.request_timeout_s, 300.0),
                )
            except Exception as exc:
                ok, agentic_metrics, agentic_errs = False, {}, [f"agentic_multiturn crashed ({type(exc).__name__}): {exc}"]
            turn1_ttft_s = agentic_metrics.get("turn1_ttft_s")
            turn1_decode_tps = agentic_metrics.get("turn1_decode_tps")
            turn2_ttft_s = agentic_metrics.get("turn2_ttft_s")
            agentic_decode_tps = agentic_metrics.get("agentic_decode_tps")
            check_statuses["agentic_multiturn"] = "PASS" if ok else "FAIL"
            errors.extend(agentic_errs)

        if "concurrent_mixed_load" in enabled_checks:
            try:
                ok, detail = run_concurrent_mixed_load_probe(
                    server_url,
                    resolved_model,
                    prompt_tokens=config.agentic_prompt_tokens,
                    timeout_s=max(defaults.request_timeout_s, 300.0),
                )
            except Exception as exc:
                ok, detail = False, f"crashed ({type(exc).__name__}): {exc}"
            check_statuses["concurrent_mixed_load"] = "PASS" if ok else "FAIL"
            if not ok:
                errors.append(f"concurrent_mixed_load failed: {detail}")

        if "tools_and_json" in enabled_checks:
            try:
                ok, detail = run_tools_and_json_probe(server_url, resolved_model, timeout_s=defaults.request_timeout_s)
            except Exception as exc:
                ok, detail = False, f"crashed ({type(exc).__name__}): {exc}"
            check_statuses["tools_and_json"] = "PASS" if ok else "FAIL"
            if not ok:
                errors.append(f"tools_and_json failed: {detail}")

        if "thinking_controls" in enabled_checks:
            try:
                ok, detail = run_thinking_controls_probe(server_url, resolved_model, timeout_s=defaults.request_timeout_s)
            except Exception as exc:
                ok, detail = False, f"crashed ({type(exc).__name__}): {exc}"
            check_statuses["thinking_controls"] = "PASS" if ok else "FAIL"
            if not ok:
                errors.append(f"thinking_controls failed: {detail}")

        if "cancel_recovery" in enabled_checks:
            try:
                ok, detail = run_cancel_recovery_probe(server_url, resolved_model, timeout_s=defaults.request_timeout_s)
            except Exception as exc:
                ok, detail = False, f"crashed ({type(exc).__name__}): {exc}"
            check_statuses["cancel_recovery"] = "PASS" if ok else "FAIL"
            if not ok:
                errors.append(f"cancel_recovery failed: {detail}")

        if "health_metrics" in enabled_checks:
            try:
                ok_post, _, detail_post = run_health_metrics_snapshot(
                    server_url, timeout_s=min(defaults.request_timeout_s, 15.0)
                )
            except Exception as exc:
                ok_post, detail_post = False, f"{type(exc).__name__}: {exc}"
            if not ok_post:
                errors.append(f"health_metrics (post): {detail_post}")
            check_statuses["health_metrics"] = "PASS" if (health_before_ok and ok_post) else "FAIL"

    except Exception as exc:
        if remote_launch_attempted and handle is None:
            cleanup_failed = True
        errors.append(str(exc) if isinstance(exc, FleetExecutionError) else f"{type(exc).__name__}: {exc}")
    finally:
        if handle is not None:
            try:
                stop_server(handle, shutdown_timeout_s=defaults.shutdown_timeout_s)
            except FleetExecutionError as exc:
                cleanup_failed = True
                errors.append(str(exc))

    ordered_checks = {k: check_statuses[k] for k in ALL_CHECKS if k in check_statuses}
    quality_summary = ", ".join(f"{k}:{v}" for k, v in ordered_checks.items()) if ordered_checks else "none"
    duration_s = round(time.monotonic() - started, 3)
    return CellResult(
        target=target.name,
        config=config.name,
        model=resolved_model or (target.model or "unknown"),
        status="PASS" if not errors else "FAIL",
        decode_c1_tps=round(decode_c1_tps, 2) if decode_c1_tps is not None else None,
        prefill_tps=round(prefill_tps, 2) if prefill_tps is not None else None,
        quality_summary=quality_summary,
        duration_s=duration_s,
        errors=errors,
        endpoint_url=endpoint_v1,
        attach=effective_attach,
        command=planned_cmd,
        pr_check_report=str(pr_out_path) if pr_out_path.is_file() else None,
        cleanup_failed=cleanup_failed,
        turn1_ttft_s=turn1_ttft_s,
        turn1_decode_tps=turn1_decode_tps,
        turn2_ttft_s=turn2_ttft_s,
        agentic_decode_tps=agentic_decode_tps,
        checks=ordered_checks,
    )


def run_fleet(
    cells: list[Cell],
    defaults: Defaults,
    *,
    force_attach: bool,
    output_dir: Path,
    cli_checks: list[str] | None = None,
) -> list[CellResult]:
    """Execute cells in parallel across distinct hosts and sequentially per host."""
    groups: dict[str, list[Cell]] = {}
    for cell in cells:
        groups.setdefault(host_group_key(cell.target), []).append(cell)

    results_by_index: dict[int, CellResult] = {}

    def _run_host_group(group_cells: list[Cell]) -> list[tuple[int, CellResult]]:
        group_results: list[tuple[int, CellResult]] = []
        host_poisoned = False
        for cell in group_cells:
            if host_poisoned:
                res = CellResult(
                    target=cell.target.name,
                    config=cell.config.name,
                    model=cell.target.model_id or cell.target.model or "unknown",
                    status="FAIL",
                    decode_c1_tps=None,
                    prefill_tps=None,
                    quality_summary="aborted",
                    duration_s=0.0,
                    errors=["aborted: previous server cleanup unconfirmed on host"],
                    endpoint_url=f"{base_url(cell.target)}/v1",
                    attach=force_attach or cell.target.attach,
                )
            else:
                res = execute_cell(
                    cell,
                    defaults,
                    force_attach=force_attach,
                    output_dir=output_dir,
                    cli_checks=cli_checks,
                )
                if res.cleanup_failed:
                    host_poisoned = True
            group_results.append((cell.index, res))
        return group_results

    max_workers = max(1, len(groups))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_host_group, group_cells) for group_cells in groups.values()]
        for fut in concurrent.futures.as_completed(futures):
            for idx, res in fut.result():
                results_by_index[idx] = res

    ordered_results = [results_by_index[cell.index] for cell in cells]
    apply_spec_vs_k0_gates(cells, ordered_results)
    return ordered_results


def build_dry_run_results(
    cells: list[Cell],
    defaults: Defaults,
    *,
    force_attach: bool,
    cli_checks: list[str] | None = None,
) -> list[CellResult]:
    """Build deterministic dry-run results without starting servers or making network calls."""
    results: list[CellResult] = []
    for cell in cells:
        effective_attach = force_attach or cell.target.attach
        planned_cmd = [] if effective_attach else build_server_command(cell.target, cell.config)
        enabled = resolve_checks(cell.config, defaults, cli_checks=cli_checks)
        results.append(
            CellResult(
                target=cell.target.name,
                config=cell.config.name,
                model=cell.target.model_id or cell.target.model or "auto",
                status="DRY_RUN",
                decode_c1_tps=None,
                prefill_tps=None,
                quality_summary=", ".join(enabled),
                duration_s=0.0,
                endpoint_url=f"{base_url(cell.target)}/v1",
                attach=effective_attach,
                command=planned_cmd,
                checks={name: "DRY_RUN" for name in enabled},
            )
        )
    return results


def build_json_report(
    *,
    manifest_path: str | Path,
    results: list[CellResult],
    dry_run: bool,
) -> dict[str, Any]:
    """Build the machine-readable JSON report dictionary."""
    passed_count = sum(1 for r in results if r.status == "PASS")
    failed_count = sum(1 for r in results if r.status == "FAIL")
    dry_count = sum(1 for r in results if r.status == "DRY_RUN")
    overall_passed = failed_count == 0
    return {
        "schema": 1,
        "kind": "fleet_e2e",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest": str(manifest_path),
        "dry_run": dry_run,
        "passed": overall_passed,
        "summary": {
            "total": len(results),
            "passed": passed_count,
            "failed": failed_count,
            "dry_run": dry_count,
        },
        "results": [asdict(r) for r in results],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a Markdown summary table for the fleet E2E run."""
    verdict = "DRY-RUN" if report.get("dry_run") else ("PASS" if report.get("passed") else "FAIL")
    lines = [
        f"### WarpGrid Fleet E2E Release Gate ({verdict})",
        "",
        f"**Manifest:** `{report.get('manifest')}` | **Timestamp:** `{report.get('timestamp')}`",
        "",
        "| Target | Config | Model | Status | Decode c=1 (tok/s) | Prefill (tok/s) | Turn-2 TTFT | Agentic 16K tok/s | Quality Checks | Duration |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in report.get("results", []):
        status = row["status"]
        badge = f"**{status}**"
        dec = f"{row['decode_c1_tps']:.1f}" if row.get("decode_c1_tps") is not None else "-"
        pref = f"{row['prefill_tps']:.1f}" if row.get("prefill_tps") is not None else "-"
        t2_ttft = f"{row['turn2_ttft_s']:.2f}s" if row.get("turn2_ttft_s") is not None else "-"
        ag_tps = f"{row['agentic_decode_tps']:.1f}" if row.get("agentic_decode_tps") is not None else "-"
        quality = str(row.get("quality_summary", "")).replace("|", "\\|")
        dur = f"{float(row.get('duration_s', 0.0)):.1f}s"
        lines.append(
            f"| {row['target']} | {row['config']} | {row['model']} | {badge} | {dec} | {pref} | {t2_ttft} | {ag_tps} | {quality} | {dur} |"
        )

    failures = [row for row in report.get("results", []) if row.get("errors")]
    if failures:
        lines.extend(["", "#### Failures", ""])
        for row in failures:
            joined = "; ".join(row["errors"])
            lines.append(f"- `{row['target']}/{row['config']}`: {joined}")

    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python3 scripts/fleet_e2e.py",
        description="TOML-driven multi-box E2E release-gate runner for WarpGrid.",
    )
    parser.add_argument("--manifest", required=True, help="Path to fleet E2E TOML manifest")
    parser.add_argument("--target", action="append", default=None, help="Filter to target name (repeatable)")
    parser.add_argument("--config", action="append", default=None, help="Filter to config name (repeatable)")
    parser.add_argument(
        "--check",
        action="append",
        default=None,
        help="Override enabled check list (repeatable; valid: " + ", ".join(ALL_CHECKS) + ")",
    )
    parser.add_argument(
        "--attach",
        action="store_true",
        help="Attach to already-running servers instead of launching/stopping warpgrid",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest and print execution plan without launching servers or making network calls",
    )
    parser.add_argument("--json-out", default=None, help="Path to write machine-readable JSON report")
    parser.add_argument("--md-out", default=None, help="Path to write Markdown summary report")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for scripts/fleet_e2e.py."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest, force_attach=args.attach)
        cells = select_cells(manifest, target_names=args.target, config_names=args.config)
        if args.check:
            _parse_checks_list(args.check, "--check")
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output_dir = Path(manifest.defaults.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    if args.dry_run:
        results = build_dry_run_results(
            cells,
            manifest.defaults,
            force_attach=args.attach,
            cli_checks=args.check,
        )
    else:
        results = run_fleet(
            cells,
            manifest.defaults,
            force_attach=args.attach,
            output_dir=output_dir,
            cli_checks=args.check,
        )

    report = build_json_report(manifest_path=args.manifest, results=results, dry_run=args.dry_run)
    markdown = render_markdown(report)

    json_dest = Path(args.json_out) if args.json_out else (None if args.dry_run else output_dir / "fleet_e2e_report.json")
    if json_dest is not None:
        json_dest.parent.mkdir(parents=True, exist_ok=True)
        json_dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_dest = Path(args.md_out) if args.md_out else (None if args.dry_run else output_dir / "fleet_e2e_report.md")
    if md_dest is not None:
        md_dest.parent.mkdir(parents=True, exist_ok=True)
        md_dest.write_text(markdown, encoding="utf-8")

    print(markdown)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
