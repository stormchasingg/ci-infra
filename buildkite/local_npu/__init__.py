"""Local execution of the vLLM Native NPU CI job definitions.

The job definitions themselves stay in the candidate vLLM repository
(`.buildkite/ci_config_native_npu.yaml` + `.buildkite/native_npu/*.yaml`).
This package reuses them in the same way `pipeline-generator` does for
Buildkite, but plans and runs the selected jobs on the machine that has the
NPU devices, without Buildkite, and without any `vllm-ascend` code path.
"""

__all__ = ["selection", "runner"]
