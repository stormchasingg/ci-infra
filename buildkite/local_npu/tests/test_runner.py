"""Execution and CLI tests for the local Native NPU runner.

Run from the ci-infra root: python3 -m unittest discover -s buildkite/local_npu/tests -v
(pytest collects them too: python3 -m pytest buildkite/local_npu/tests -q)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from local_npu.__main__ import main  # noqa: E402
from local_npu.runner import parse_device_list, run_job, run_selection  # noqa: E402

CONFIG = """\
name: vllm_native_npu_ci
job_dirs:
  - .buildkite/native_npu
run_all_patterns:
  - .buildkite/ci_config_native_npu.yaml
"""

JOB = """\
group: T
steps:
- label: T
  key: native-npu-t
  device: native_npu
  num_devices: 1
  source_file_dependencies:
  - vllm/
  commands:
  - printf '%s' "[$ASCEND_RT_VISIBLE_DEVICES][$JOB_VAR]"
  env:
    JOB_VAR: job
"""


class RunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.output = self.repo / "out"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _job(self, *commands: str, **extra) -> dict:
        job = {"key": "native-npu-t", "commands": list(commands)}
        job.update(extra)
        return job

    def test_command_environment_is_layered_over_caller(self) -> None:
        os.environ["LOCAL_NPU_CALLER_VAR"] = "caller"
        job = self._job("echo $JOB_VAR:$LOCAL_NPU_CALLER_VAR", env={"JOB_VAR": "job"})
        result = run_job(self.repo, job, self.output, devices=1)
        self.assertEqual(result["status"], "passed")
        log = Path(result["commands"][0]["log"]).read_text()
        self.assertIn("job:caller", log)

    def test_shell_is_not_a_login_shell(self) -> None:
        job = self._job('printf "%s" "$PATH"')
        result = run_job(self.repo, job, self.output, devices=1)
        log = Path(result["commands"][0]["log"]).read_text().splitlines()
        self.assertEqual(log[-1], os.environ["PATH"])

    def test_failure_stops_remaining_commands(self) -> None:
        job = self._job("true", "false", "touch never")
        result = run_job(self.repo, job, self.output, devices=1)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["commands"]), 2)
        self.assertFalse((self.repo / "never").exists())

    def test_insufficient_devices_blocks_the_job(self) -> None:
        job = self._job("true", num_devices=4)
        result = run_job(self.repo, job, self.output, devices=2)
        self.assertEqual(result["status"], "blocked")

    def test_pipefail_is_enabled(self) -> None:
        job = self._job("false | true")
        result = run_job(self.repo, job, self.output, devices=1)
        self.assertEqual(result["status"], "failed")

    def test_failure_prints_the_log_tail(self) -> None:
        job = self._job("echo boom && false")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            run_selection(self.repo, [job], self.output, devices=1)
        printed = buffer.getvalue()
        self.assertIn("---- tail of", printed)
        self.assertIn("boom", printed)

    def test_selection_writes_summary(self) -> None:
        jobs = [self._job("true"), dict(self._job("false"), key="native-npu-u")]
        summary = run_selection(self.repo, jobs, self.output, devices=1)
        self.assertEqual(summary["passed"], ["native-npu-t"])
        self.assertEqual(summary["failed"], ["native-npu-u"])
        written = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(written["failed"], ["native-npu-u"])


class CacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        self.repo.mkdir()
        (self.repo / "tests.py").write_text("a = 1\n")
        self.cache_path = Path(self.tmp.name) / "cache.json"
        self.job = {
            "key": "native-npu-t",
            "commands": ["sh -c 'echo run >> runs.txt'"],
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, output: str, changed: list[str]) -> dict:
        from local_npu.cache import Cache

        return run_selection(
            self.repo,
            [dict(self.job, reasons=changed)],
            Path(self.tmp.name) / output,
            devices=1,
            cache=Cache(self.cache_path),
            changed=changed,
        )

    def test_unchanged_inputs_are_cached(self) -> None:
        first = self._run("out1", ["tests.py"])
        self.assertEqual(first["passed"], ["native-npu-t"])
        second = self._run("out2", ["tests.py"])
        self.assertEqual(second["cached"], ["native-npu-t"])
        self.assertEqual(second["passed"], [])
        runs = (self.repo / "runs.txt").read_text().count("run")
        self.assertEqual(runs, 1, "cached job executed again")

    def test_edited_input_forces_a_rerun(self) -> None:
        self._run("out1", ["tests.py"])
        (self.repo / "tests.py").write_text("a = 2\n")
        second = self._run("out2", ["tests.py"])
        self.assertEqual(second["passed"], ["native-npu-t"])
        runs = (self.repo / "runs.txt").read_text().count("run")
        self.assertEqual(runs, 2)

    def test_failure_is_never_cached(self) -> None:
        from local_npu.cache import Cache

        job = {"key": "native-npu-f", "commands": ["sh -c 'exit 3'"]}
        for output in ("out1", "out2"):
            summary = run_selection(
                self.repo,
                [job],
                Path(self.tmp.name) / output,
                devices=1,
                cache=Cache(self.cache_path),
                changed=["tests.py"],
            )
            self.assertEqual(summary["failed"], ["native-npu-f"])
            self.assertEqual(summary["cached"], [])


class CoverageSupportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.output = Path(self.tmp.name) / "run"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_prepare_writes_config_shim_and_env(self) -> None:
        from local_npu import coverage_support

        overrides, prefixes = coverage_support.prepare(
            self.output, ["/repo/vllm", "vllm.platforms.npu"]
        )
        root = self.output / coverage_support.DIR_NAME
        config = (root / coverage_support.CONFIG_NAME).read_text()
        self.assertIn("parallel = True", config)
        self.assertIn("/repo/vllm", config)
        self.assertIn("vllm.platforms.npu", config)
        self.assertTrue((root / coverage_support.SHIM_DIR / "sitecustomize.py").is_file())
        self.assertEqual(
            overrides["COVERAGE_PROCESS_START"], str(root / coverage_support.CONFIG_NAME)
        )
        self.assertTrue(prefixes["PYTHONPATH"].endswith(coverage_support.SHIM_DIR))

    def test_report_prints_the_least_covered_files_first(self) -> None:
        from local_npu import coverage_support

        report = self.output / coverage_support.DIR_NAME / coverage_support.JSON_NAME
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(
                {
                    "totals": {
                        "percent_covered": 50.0,
                        "num_statements": 10,
                        "missing_lines": 5,
                    },
                    "files": {
                        "pkg/a.py": {"summary": {"percent_covered": 90.0,
                                                 "num_statements": 10,
                                                 "missing_lines": 1}},
                        "pkg/b.py": {"summary": {"percent_covered": 10.0,
                                                 "num_statements": 20,
                                                 "missing_lines": 18}},
                    },
                }
            )
        )
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            coverage_support._print_report(report, ["pkg"])
        text = printed.getvalue()
        self.assertIn("coverage total: 50.0%", text)
        self.assertLess(text.index("pkg/b.py"), text.index("pkg/a.py"))

    def test_prepare_resolves_module_names_to_repo_paths(self) -> None:
        from local_npu import coverage_support

        repo = Path(self.tmp.name) / "repo"
        (repo / "vllm" / "models" / "qwen4_exp").mkdir(parents=True)
        (repo / "vllm" / "platforms").mkdir(parents=True)

        coverage_support.prepare(
            self.output, ["vllm.models.qwen4_exp", "vllm.platforms", "unknown.mod"], repo
        )
        config = (self.output / coverage_support.DIR_NAME / coverage_support.CONFIG_NAME)
        text = config.read_text()
        # Paths, so the startup hook never imports the package.
        self.assertIn(str(repo / "vllm" / "models" / "qwen4_exp"), text)
        self.assertIn(str(repo / "vllm" / "platforms"), text)
        self.assertIn("unknown.mod", text)

    def test_finish_is_a_no_op_without_a_config(self) -> None:
        from local_npu import coverage_support

        self.assertIsNone(coverage_support.finish(self.output, ["vllm"]))

    def test_env_prefix_prepends_to_the_job_value(self) -> None:
        job = {
            "key": "native-npu-t",
            "commands": ['printf "%s" "$PYTHONPATH"'],
            "env": {"PYTHONPATH": ".:.buildkite/scripts"},
        }
        result = run_job(
            Path(self.tmp.name),
            job,
            self.output,
            devices=1,
            env_prefix={"PYTHONPATH": "/shim"},
        )
        log = Path(result["commands"][0]["log"]).read_text()
        self.assertIn("/shim:.:.buildkite/scripts", log)


class DeviceListTest(unittest.TestCase):
    def test_range_and_list(self) -> None:
        self.assertEqual(parse_device_list("8-11"), [8, 9, 10, 11])
        self.assertEqual(parse_device_list("0,2,4"), [0, 2, 4])
        self.assertEqual(parse_device_list("0-1, 8-9"), [0, 1, 8, 9])
        self.assertEqual(parse_device_list("0-15"), list(range(16)))

    def test_duplicates_are_collapsed(self) -> None:
        self.assertEqual(parse_device_list("0-2,2-3"), [0, 1, 2, 3])

    def test_invalid_specs_raise(self) -> None:
        for spec in ("", " ", "5-3", "a-b"):
            with self.assertRaises((ValueError, TypeError)):
                parse_device_list(spec)


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        (self.repo / ".buildkite/native_npu").mkdir(parents=True)
        (self.repo / ".buildkite/ci_config_native_npu.yaml").write_text(CONFIG)
        (self.repo / ".buildkite/native_npu/t.yaml").write_text(JOB)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_visible_devices_are_the_budget(self) -> None:
        output = self.repo / "out"
        code = main(
            [
                "run",
                "--repo",
                str(self.repo),
                "--all",
                "--output",
                str(output),
                "--visible-devices",
                "8-9",
                "--no-cache",
            ]
        )
        self.assertEqual(code, 0)
        log = (output / "native-npu-t/cmd-01.log").read_text()
        self.assertIn("[8,9][job]", log)

    def test_env_file_overrides_the_cli_list(self) -> None:
        env_file = self.repo / "npu.env"
        env_file.write_text("ASCEND_RT_VISIBLE_DEVICES=12,13\n")
        output = self.repo / "out"
        code = main(
            [
                "run",
                "--repo",
                str(self.repo),
                "--all",
                "--output",
                str(output),
                "--visible-devices",
                "0-1",
                "--env-file",
                str(env_file),
                "--no-cache",
            ]
        )
        self.assertEqual(code, 0)
        log = (output / "native-npu-t/cmd-01.log").read_text()
        self.assertIn("[12,13][job]", log)

    def test_missing_env_file_fails_cleanly(self) -> None:
        output = self.repo / "out"
        code = main(
            ["run", "--repo", str(self.repo), "--all", "--output", str(output),
             "--env-file", str(self.repo / "missing.env")]
        )
        self.assertEqual(code, 2)
        self.assertFalse(output.exists())

    def test_existing_output_directory_is_refused(self) -> None:
        output = self.repo / "out"
        output.mkdir()
        code = main(["plan", "--repo", str(self.repo), "--all", "--output", str(output)])
        self.assertEqual(code, 2)



    def test_job_above_the_visible_count_is_blocked(self) -> None:
        big = JOB.replace("num_devices: 1", "num_devices: 3").replace(
            "key: native-npu-t", "key: native-npu-big"
        )
        (self.repo / ".buildkite/native_npu/big.yaml").write_text(big)
        output = self.repo / "out"
        code = main(
            ["run", "--repo", str(self.repo), "--all", "--output", str(output),
             "--visible-devices", "8-9", "--no-cache"]
        )
        self.assertEqual(code, 0)
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["blocked"], ["native-npu-big"])


if __name__ == "__main__":
    unittest.main()
