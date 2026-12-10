"""Skip jobs whose inputs are byte-identical to the last successful run.

A job is identified by the content of everything that decided it should run:
its definition (commands, env, device count, timeout) plus every path in the
current change set. Re-running with an unchanged tree therefore costs only the
selection pass, and any edit — to a test file, to the job yaml, to the code
under test — changes a hash and forces the job to run again.

Only passing jobs are recorded; a failing job is dropped from the cache so it
always runs again until it passes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

VERSION = 1


def default_path(repo: Path) -> Path:
    """One cache per checkout, outside the repo so it never affects selection."""
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    digest = hashlib.sha256(str(repo.resolve()).encode()).hexdigest()[:16]
    return root / "local_npu" / f"{digest}.json"


def _file_digest(path: Path) -> str:
    if not path.is_file():
        return "absent"
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _git(repo: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return completed.stdout if completed.returncode == 0 else ""


def repo_state(repo: Path) -> str:
    """Digest HEAD plus tracked modifications, ignoring untracked job output.

    `--all` runs have no diff to fingerprint against, and a job may write files
    into the checkout (logs, artifacts): those are untracked and must not
    invalidate the cache, while any edit to tracked code must.
    """
    head = _git(repo, "rev-parse", "HEAD").strip()
    status = [line for line in _git(repo, "status", "--porcelain", "-uno").splitlines() if line]
    digests = {line[3:]: _file_digest(repo / line[3:]) for line in status}
    payload = {"head": head, "tracked_changes": digests}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def fingerprint(job: dict, repo: Path, changed: list[str], state: str = "") -> str:
    """Hash the job definition, the change set and the repository state."""
    payload = {
        "repo_state": state,
        "key": job.get("key"),
        "commands": job.get("commands") or [],
        "env": job.get("env") or {},
        "num_devices": job.get("num_devices", 1),
        "timeout_in_minutes": job.get("timeout_in_minutes"),
        "working_dir": job.get("working_dir"),
        "changed": {path: _file_digest(repo / path) for path in sorted(set(changed))},
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()


class Cache:
    """Per-checkout record of the fingerprint each job last passed with."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        if payload.get("version") != VERSION:
            return
        entries = payload.get("jobs")
        if isinstance(entries, dict):
            self._entries = entries

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": VERSION, "jobs": self._entries}
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True))

    def hit(self, key: str, digest: str) -> dict | None:
        entry = self._entries.get(key)
        if entry is None or entry.get("fingerprint") != digest:
            return None
        return entry

    def record(self, key: str, digest: str) -> None:
        self._entries[key] = {
            "fingerprint": digest,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._flush()

    def drop(self, key: str) -> None:
        if self._entries.pop(key, None) is not None:
            self._flush()

    def entries(self) -> dict[str, dict]:
        return dict(self._entries)
