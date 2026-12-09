"""Select Native NPU CI jobs for a candidate source tree.

Same rules the Buildkite generator applies for `device: native_npu` steps:

* a job runs when one of its `source_file_dependencies` patterns matches a
  changed path, when the changed path *is* the job's own definition file, or
  when a `run_all_patterns` entry matches (minus `run_all_exclude_patterns`);
* patterns are prefix or `fnmatch` matches, and a pattern starting with `!`
  subtracts from the job's own matches;
* changed paths come from `git diff --no-renames --name-only <base> --` plus
  untracked files, so a working-tree experiment is selected like a commit.

Anything under `vllm/`, `tests/` or `.buildkite/` that no job claims is
reported as unmapped instead of being silently skipped.
"""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

import yaml

SCANNED_PREFIXES = ("vllm/", "tests/", ".buildkite/")
DEFAULT_CONFIG = ".buildkite/ci_config_native_npu.yaml"
# Generated operator artifacts, not source changes: a local checkout that holds a
# copied kernel bundle (for an editable install) would otherwise report hundreds
# of untracked files as changes.
BUILD_OUTPUT_PREFIXES = ("vllm/_cann_ops_custom/",)
BUILD_OUTPUT_SUFFIXES = (".so",)


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=False
    )
    if result.returncode != 0:
        raise SystemExit(
            f"git {' '.join(args)} failed: {result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def _split_z(output: bytes) -> list[str]:
    return [item for item in output.decode().split("\0") if item]


def load_config(root: Path, config_path: str = DEFAULT_CONFIG) -> dict:
    path = root / config_path
    if not path.is_file():
        raise SystemExit(f"CI config not found: {path}")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or not config.get("job_dirs"):
        raise SystemExit(f"{path} has no job_dirs")
    return config


def load_jobs(root: Path, config: dict) -> list[dict]:
    """Load every native NPU step, keeping only jobs that can run here."""
    jobs: list[dict] = []
    for directory in config["job_dirs"]:
        for path in sorted((root / directory).glob("*.yaml")):
            document = yaml.safe_load(path.read_text()) or {}
            for step in document.get("steps") or []:
                job = dict(step, definition=path.relative_to(root).as_posix())
                if not job.get("key", "").startswith("native-npu-"):
                    continue
                if job.get("soft_fail") or job.get("optional") or not job.get("commands"):
                    continue
                if job.get("device") not in (None, "npu", "native_npu"):
                    continue
                jobs.append(job)
    return jobs


def matches(path: str, patterns: list[str] | None) -> bool:
    """Buildkite-style match: positives must contribute, negatives veto."""

    def hit(pattern: str) -> bool:
        return path.startswith(pattern) or fnmatch.fnmatchcase(path, pattern)

    patterns = patterns or []
    positive = [p for p in patterns if not p.startswith("!")]
    negative = [p[1:] for p in patterns if p.startswith("!")]
    return any(hit(p) for p in positive) and not any(hit(p) for p in negative)


def is_build_output(path: str) -> bool:
    return path.startswith(BUILD_OUTPUT_PREFIXES) or path.endswith(BUILD_OUTPUT_SUFFIXES)


def changed_paths(root: Path, base: str, *, include_build_output: bool = False) -> list[str]:
    """Paths changed against `base`, including untracked ones.

    Build outputs are dropped by default: they only exist in a working tree that
    carries a copied kernel bundle and never map to a job.
    """
    tracked = _split_z(
        _git(root, "diff", "--no-renames", "--name-only", "-z", base, "--")
    )
    untracked = _split_z(
        _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    )
    paths = sorted({*tracked, *untracked})
    if include_build_output:
        return paths
    return [path for path in paths if not is_build_output(path)]


def global_patterns(config: dict) -> list[str]:
    include = list(config.get("run_all_patterns") or [])
    exclude = [f"!{p}" for p in config.get("run_all_exclude_patterns") or []]
    return include + exclude


def select(
    config: dict,
    jobs: list[dict],
    paths: list[str],
    *,
    all_jobs: bool = False,
) -> tuple[list[dict], list[str]]:
    """Return (selected jobs with reasons, unmapped paths)."""
    global_hits = [p for p in paths if matches(p, global_patterns(config))]
    selected: list[dict] = []
    for job in jobs:
        reasons = [
            path
            for path in paths
            if path == job["definition"] or matches(path, job["source_file_dependencies"])
        ]
        if all_jobs or global_hits or reasons:
            selected.append(
                dict(
                    job,
                    reasons=["all Native NPU jobs"]
                    if all_jobs
                    else sorted({*global_hits, *reasons}),
                )
            )

    unmapped: list[str] = []
    for path in paths:
        if not path.startswith(SCANNED_PREFIXES):
            continue
        if matches(path, global_patterns(config)):
            continue
        if any(
            path == job["definition"] or matches(path, job["source_file_dependencies"])
            for job in jobs
        ):
            continue
        unmapped.append(path)
    return selected, unmapped
