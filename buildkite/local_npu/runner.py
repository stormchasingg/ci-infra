"""Run selected Native NPU CI jobs on the local machine.

Each job keeps Buildkite's shape (`commands`, `env`, `num_devices`,
`working_dir`, `timeout_in_minutes`) but is executed directly: commands run
sequentially through `bash -lc` with the job env layered over the caller's,
one log file per command, and a JSON result per job. A job whose
`num_devices` exceeds what this machine has free is reported as `blocked`
instead of being started.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import cache as cache_module

LOG_NAME = "cmd-{:02d}.log"


def device_count() -> int | None:
    """Devices this process may use, from the visibility env or `npu-smi`."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is not None:
        entries = [item for item in visible.split(",") if item.strip()]
        return len(entries)
    try:
        result = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=60
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    ids = {
        match.group(1)
        for match in re.finditer(r"^\|\s*(\d+)\s+\S+\s+\|", result.stdout, re.M)
    }
    return len(ids) or None


def parse_device_list(spec: str) -> list[int]:
    """Parse `0-15`, `8-15`, `0,1,2` or a mix like `0-3,8-15` into ids."""
    devices: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            first, last = int(start), int(end)
            if last < first:
                raise ValueError(f"descending range in {part!r}")
            devices.extend(range(first, last + 1))
        else:
            devices.append(int(part))
    if not devices:
        raise ValueError("no device ids")
    return sorted(set(devices))


def run_job(
    repo: Path,
    job: dict,
    output: Path,
    *,
    extra_env: dict[str, str] | None = None,
    env_prefix: dict[str, str] | None = None,
    timeout_seconds: int | None = None,
    devices: int | None = None,
    dry_run: bool = False,
) -> dict:
    key = job["key"]
    required = int(job.get("num_devices", 1) or 0)
    if not dry_run and devices is not None and required > devices:
        return {
            "key": key,
            "status": "blocked",
            "reason": f"needs {required} devices, {devices} available",
            "reasons": job.get("reasons", []),
        }

    directory = output / key
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **(job.get("env") or {}), **(extra_env or {}))
    # `env_prefix` prepends to a value the job already sets (PYTHONPATH shims).
    for name, prefix in (env_prefix or {}).items():
        current = env.get(name)
        env[name] = f"{prefix}:{current}" if current else prefix
    working_dir = repo / (job.get("working_dir") or ".")
    commands = job.get("commands") or []
    records: list[dict] = []
    status = "passed"

    for index, command in enumerate(commands, 1):
        log_path = directory / LOG_NAME.format(index)
        started = time.time()
        if dry_run:
            records.append({"command": command, "status": "dry-run"})
            continue
        with log_path.open("w") as handle:
            handle.write(f"$ {command}\n")
            handle.flush()
            try:
                completed = subprocess.run(
                    [
                        "bash",
                        "--noprofile",
                        "--norc",
                        "-o",
                        "pipefail",
                        "-c",
                        command,
                    ],
                    cwd=working_dir,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_seconds,
                )
                code = completed.returncode
            except subprocess.TimeoutExpired:
                handle.write(f"\n[timeout after {timeout_seconds}s]\n")
                code = "timeout"
        records.append(
            {
                "command": command,
                "exit": code,
                "log": str(log_path),
                "seconds": round(time.time() - started, 1),
            }
        )
        if code != 0:
            status = "timeout" if code == "timeout" else "failed"
            break

    result = {
        "key": key,
        "label": job.get("label", key),
        "status": "dry-run" if dry_run else status,
        "definition": job.get("definition"),
        "reasons": job.get("reasons", []),
        "commands": records,
    }
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


FAILURE_TAIL_LINES = 20


def _print_tail(result: dict) -> None:
    """Show why a job failed without opening its log."""
    for record in result.get("commands") or []:
        if record.get("exit") in (0, None):
            continue
        log = record.get("log")
        if not log:
            continue
        try:
            lines = Path(log).read_text(errors="replace").splitlines()
        except OSError:
            continue
        print(f"  ---- tail of {log} ----")
        for line in lines[-FAILURE_TAIL_LINES:]:
            print(f"  {line}")
        print("  ---- end of tail ----")
        return


def run_selection(
    repo: Path,
    selected: list[dict],
    output: Path,
    *,
    extra_env: dict[str, str] | None = None,
    env_prefix: dict[str, str] | None = None,
    timeout_minutes: int | None = None,
    devices: int | None = None,
    dry_run: bool = False,
    keep_going: bool = True,
    cache: cache_module.Cache | None = None,
    changed: list[str] | None = None,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    state = cache_module.repo_state(repo) if cache is not None else ""
    for job in selected:
        timeout_seconds = timeout_minutes * 60 if timeout_minutes else (
            int(job.get("timeout_in_minutes", 60)) * 60
        )
        digest = (
            cache_module.fingerprint(job, repo, changed or [], state)
            if cache is not None
            else None
        )
        cached = cache.hit(job["key"], digest) if cache is not None and digest else None
        if cached is not None:
            results.append(
                {
                    "key": job["key"],
                    "status": "cached",
                    "reason": f"inputs unchanged since {cached.get('finished')}",
                    "reasons": job.get("reasons", []),
                }
            )
            print(f"[cached] {job['key']} (inputs unchanged since {cached.get('finished')})")
            continue

        result = run_job(
            repo,
            job,
            output,
            extra_env=extra_env,
            env_prefix=env_prefix,
            timeout_seconds=timeout_seconds,
            devices=devices,
            dry_run=dry_run,
        )
        results.append(result)
        if cache is not None and digest and not dry_run:
            if result["status"] == "passed":
                cache.record(job["key"], digest)
            else:
                cache.drop(job["key"])
        print(f"[{result['status']:>7}] {result['key']}")
        if result["status"] in ("failed", "timeout"):
            _print_tail(result)
        if result["status"] in ("failed", "timeout") and not keep_going:
            break
    summary = {
        "jobs": results,
        "passed": [r["key"] for r in results if r["status"] == "passed"],
        "failed": [r["key"] for r in results if r["status"] in ("failed", "timeout")],
        "blocked": [r["key"] for r in results if r["status"] == "blocked"],
        "cached": [r["key"] for r in results if r["status"] == "cached"],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
