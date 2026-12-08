"""Selection tests for the local Native NPU runner.

Run from the ci-infra root: python3 -m unittest discover -s buildkite/local_npu/tests -v
(pytest collects them too: python3 -m pytest buildkite/local_npu/tests -q)
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from local_npu.selection import (  # noqa: E402
    changed_paths,
    load_config,
    load_jobs,
    matches,
    select,
)

CONFIG = """\
name: vllm_native_npu_ci
job_dirs:
  - .buildkite/native_npu
run_all_patterns:
  - .buildkite/ci_config_native_npu.yaml
run_all_exclude_patterns: []
"""

JOB_A = """\
group: A
steps:
- label: A
  key: native-npu-a
  device: native_npu
  num_devices: 1
  source_file_dependencies:
  - vllm/foo/
  commands:
  - echo a
"""

JOB_B = """\
group: B
steps:
- label: B
  key: native-npu-b
  device: native_npu
  num_devices: 2
  source_file_dependencies:
  - tests/bar/test_x.py
  - vllm/foo/
  - "!vllm/foo/skip.py"
  commands:
  - echo b
- label: optional
  key: native-npu-skipped
  optional: true
  source_file_dependencies:
  - vllm/
  commands:
  - echo skipped
"""

FILES = {
    ".buildkite/ci_config_native_npu.yaml": CONFIG,
    ".buildkite/native_npu/a.yaml": JOB_A,
    ".buildkite/native_npu/b.yaml": JOB_B,
    "vllm/foo/x.py": "x = 1\n",
    "vllm/foo/skip.py": "skip = 1\n",
    "vllm/other/y.py": "y = 1\n",
    "tests/bar/test_x.py": "def test_x():\n    pass\n",
}


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


class SelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        for name, content in FILES.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        _git(self.repo, "init", "-q")
        _git(self.repo, "config", "user.email", "t@example.com")
        _git(self.repo, "config", "user.name", "t")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-qm", "base")
        self.base = subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        self.config = load_config(self.repo)
        self.jobs = load_jobs(self.repo, self.config)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _select(self, *paths: str) -> tuple[list[str], list[str]]:
        selected, unmapped = select(self.config, self.jobs, sorted(paths))
        return [job["key"] for job in selected], unmapped

    def test_match_prefix_and_negation(self) -> None:
        self.assertTrue(matches("vllm/foo/x.py", ["vllm/foo/"]))
        self.assertFalse(matches("vllm/foo/skip.py", ["vllm/foo/", "!vllm/foo/skip.py"]))
        self.assertTrue(matches("tests/bar/test_x.py", ["tests/*/test_*.py"]))

    def test_optional_job_is_not_loaded(self) -> None:
        self.assertEqual([job["key"] for job in self.jobs], ["native-npu-a", "native-npu-b"])

    def test_tracked_change_selects_its_job(self) -> None:
        (self.repo / "vllm/foo/x.py").write_text("x = 2\n")
        paths = changed_paths(self.repo, self.base)
        self.assertEqual(paths, ["vllm/foo/x.py"])
        selected, unmapped = self._select(*paths)
        self.assertEqual(selected, ["native-npu-a", "native-npu-b"])
        self.assertEqual(unmapped, [])

    def test_negated_pattern_vetoes_only_its_path(self) -> None:
        (self.repo / "vllm/foo/skip.py").write_text("skip = 2\n")
        selected, _ = self._select("vllm/foo/skip.py")
        self.assertEqual(selected, ["native-npu-a"])

    def test_unmapped_change_is_reported(self) -> None:
        (self.repo / "vllm/other/y.py").write_text("y = 2\n")
        selected, unmapped = self._select("vllm/other/y.py")
        self.assertEqual(selected, [])
        self.assertEqual(unmapped, ["vllm/other/y.py"])

    def test_run_all_pattern_selects_everything(self) -> None:
        selected, unmapped = self._select(".buildkite/ci_config_native_npu.yaml")
        self.assertEqual(selected, ["native-npu-a", "native-npu-b"])
        self.assertEqual(unmapped, [])

    def test_job_definition_change_selects_that_job(self) -> None:
        selected, _ = self._select(".buildkite/native_npu/b.yaml")
        self.assertEqual(selected, ["native-npu-b"])

    def test_all_jobs_ignores_the_diff(self) -> None:
        selected, _ = select(self.config, self.jobs, [], all_jobs=True)
        self.assertEqual([job["key"] for job in selected], ["native-npu-a", "native-npu-b"])

    def test_untracked_file_is_included(self) -> None:
        (self.repo / "vllm/foo/new.py").write_text("new = 1\n")
        self.assertIn("vllm/foo/new.py", changed_paths(self.repo, self.base))

    def test_untracked_build_output_is_ignored(self) -> None:
        bundle = self.repo / "vllm/_cann_ops_custom/vendors/custom_transformer"
        bundle.mkdir(parents=True)
        (bundle / "version.info").write_text("soc=ascend910_9382\n")
        (self.repo / "vllm/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so").write_text("")
        paths = changed_paths(self.repo, self.base)
        self.assertEqual(paths, [])
        self.assertEqual(
            len(changed_paths(self.repo, self.base, include_build_output=True)), 2
        )


if __name__ == "__main__":
    unittest.main()
