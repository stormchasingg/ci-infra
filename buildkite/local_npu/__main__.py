"""Plan or run the Native NPU CI jobs of a candidate vLLM source tree.

    PYTHONPATH=<ci-infra>/buildkite python3 -m local_npu plan \
        --repo <vllm-checkout> --base 16c34bd86 --output /tmp/plan
    PYTHONPATH=<ci-infra>/buildkite python3 -m local_npu run \
        --repo <vllm-checkout> --base 16c34bd86 --output /tmp/run \
        --visible-devices 8-15 \
        --cann-env /usr/local/Ascend/ascend-toolkit/set_env.sh
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import cache as cache_module
from . import coverage_support, runner, selection

UNMAPPED_PRINT_LIMIT = 20


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", type=Path, required=True, help="candidate vLLM checkout")
    parser.add_argument(
        "--config",
        default=selection.DEFAULT_CONFIG,
        help="CI config path inside the repo (default: %(default)s)",
    )
    parser.add_argument("--base", help="git ref to diff against (working tree included)")
    parser.add_argument("--all", action="store_true", help="ignore the diff, select every job")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--only", action="append", help="restrict to these job keys")
    parser.add_argument(
        "--include-build-output",
        action="store_true",
        help="also treat generated operator artifacts (vllm/_cann_ops_custom, *.so) "
        "as changes",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-npu")
    sub = parser.add_subparsers(dest="action", required=True)

    plan = sub.add_parser("plan", help="select jobs and write plan.json")
    _common(plan)

    run = sub.add_parser("run", help="select and execute jobs")
    _common(run)
    run.add_argument(
        "--visible-devices",
        default="0-15",
        help="devices the jobs may use: ASCEND_RT_VISIBLE_DEVICES as a list/range "
        "(0-15, 8-15, 0,1,2), or 'auto' to inherit the caller's environment "
        "(default: %(default)s). Its size is also the job budget.",
    )
    run.add_argument("--timeout-minutes", type=int, help="override the per-job timeout")
    run.add_argument("--env-file", type=Path, help="KEY=VALUE lines added to every job")
    run.add_argument("--cann-env", help="script sourced before every job command")
    run.add_argument(
        "--cache",
        nargs="?",
        const="auto",
        default="auto",
        help="skip jobs whose definition and changed inputs are unchanged since "
        "their last pass; optional value overrides the state file path "
        "(default: ~/.cache/local_npu/<checkout>.json)",
    )
    run.add_argument(
        "--no-cache",
        action="store_true",
        help="always run every selected job, ignoring the cache",
    )
    run.add_argument(
        "--coverage",
        action="store_true",
        help="collect coverage from every process the jobs spawn and write "
        "<output>/coverage/coverage.json (requires the 'coverage' package)",
    )
    run.add_argument(
        "--coverage-source",
        action="append",
        help="path or module to measure when --coverage is set "
        "(repeatable; default: the candidate repo tree)",
    )
    run.add_argument("--dry-run", action="store_true", help="print the plan only")
    run.add_argument("--stop-on-failure", action="store_true")
    return parser


def _env_file(path: Path | None) -> dict[str, str]:
    values: dict[str, str] = {}
    if path is None:
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo = args.repo.resolve()
    env_file = getattr(args, "env_file", None)
    if env_file is not None and not Path(env_file).is_file():
        print(f"--env-file not found: {env_file}", file=sys.stderr)
        return 2
    if args.output.exists():
        print(f"refusing to reuse existing output directory: {args.output}", file=sys.stderr)
        return 2

    config = selection.load_config(repo, args.config)
    jobs = selection.load_jobs(repo, config)
    if not jobs:
        print("no native NPU jobs found in the candidate repo", file=sys.stderr)
        return 2

    if args.all:
        paths: list[str] = []
    else:
        if not args.base:
            print("--base is required unless --all is given", file=sys.stderr)
            return 2
        paths = selection.changed_paths(
            repo, args.base, include_build_output=args.include_build_output
        )

    selected, unmapped = selection.select(config, jobs, paths, all_jobs=args.all)
    if args.only:
        wanted = set(args.only)
        selected = [job for job in selected if job["key"] in wanted]
    selected.sort(key=lambda job: job["key"])

    plan = {
        "repo": str(repo),
        "base": args.base,
        "all": args.all,
        "changed_paths": paths,
        "selected": [
            {"key": job["key"], "definition": job["definition"], "reasons": job["reasons"]}
            for job in selected
        ],
        "unmapped": unmapped,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    print(f"selected {len(selected)} of {len(jobs)} jobs, {len(unmapped)} unmapped paths")
    for job in selected:
        print(f"  {job['key']:<40} {len(job['reasons'])} reason(s)")
    for path in unmapped[:UNMAPPED_PRINT_LIMIT]:
        print(f"  UNMAPPED {path}")
    if len(unmapped) > UNMAPPED_PRINT_LIMIT:
        print(f"  ... and {len(unmapped) - UNMAPPED_PRINT_LIMIT} more unmapped paths")

    if args.action == "plan":
        return 0

    extra_env: dict[str, str] = {}
    if args.visible_devices != "auto":
        try:
            visible = runner.parse_device_list(args.visible_devices)
        except ValueError as exc:
            print(f"invalid --visible-devices: {exc}", file=sys.stderr)
            return 2
        extra_env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(item) for item in visible)
    else:
        visible = []
    # An --env-file entry outranks the CLI default, so a machine-specific list can
    # live beside the other run settings.
    extra_env.update(_env_file(args.env_file))

    if args.cann_env:
        prefix = f"source {args.cann_env} && "
        for job in selected:
            job["commands"] = [prefix + command for command in job["commands"]]

    # The visible list is the budget: a job that needs more devices than are
    # visible is reported blocked instead of being started.
    devices = len(visible) if visible else runner.device_count()
    if not devices:
        print(
            "--visible-devices auto could not detect the device count; "
            "pass an explicit list/range",
            file=sys.stderr,
        )
        return 2

    job_cache = None
    if args.coverage and not args.no_cache:
        # Cached jobs would emit no coverage data, skewing the report.
        print("cache: disabled for --coverage")
    elif not args.no_cache and not args.dry_run:
        path = args.cache
        cache_path = cache_module.default_path(repo) if path in (None, "auto") else Path(path)
        job_cache = cache_module.Cache(cache_path)
        print(f"cache: {cache_path}")

    env_prefix: dict[str, str] = {}
    if args.coverage:
        if not coverage_support.available():
            print(
                f"--coverage needs the 'coverage' package: "
                f"{coverage_support.install_hint()}",
                file=sys.stderr,
            )
            return 2
        sources = args.coverage_source or [str(repo)]
        cov_env, env_prefix = coverage_support.prepare(args.output, sources, repo)
        extra_env.update(cov_env)
        print(f"coverage sources: {', '.join(sources)}")

    summary = runner.run_selection(
        repo,
        selected,
        args.output,
        extra_env=extra_env,
        env_prefix=env_prefix,
        cache=job_cache,
        changed=paths,
        timeout_minutes=args.timeout_minutes,
        devices=devices,
        dry_run=args.dry_run,
        keep_going=not args.stop_on_failure,
    )
    print(
        f"passed {len(summary['passed'])}, failed {len(summary['failed'])}, "
        f"blocked {len(summary['blocked'])}, cached {len(summary['cached'])}"
    )
    if args.coverage:
        coverage_support.finish(args.output, args.coverage_source or [str(repo)])
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
