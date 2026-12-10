# local_npu — run the Native NPU CI jobs on the machine that has the NPUs

The Native NPU job definitions live in the candidate vLLM repository
(`.buildkite/ci_config_native_npu.yaml` + `.buildkite/native_npu/*.yaml`). This
directory reuses them the way `pipeline-generator` does for Buildkite, but plans
and executes the selected jobs locally: no Buildkite queue, no agent, and no
`vllm-ascend` code path.

What it reuses from mainline:

| Mainline piece | Reused here |
| --- | --- |
| `pipeline_generator`'s step schema (`key`, `device`, `commands`, `env`, `source_file_dependencies`, `num_devices`, `timeout_in_minutes`, `working_dir`) | loaded verbatim by [`selection.load_jobs`](selection.py) |
| `run_all_patterns` / `run_all_exclude_patterns` semantics | same include-plus-`!`-exclude rule |
| Buildkite's `source_file_dependencies` matching (prefix or `fnmatch`, `!` veto) | [`selection.matches`](selection.py), unit-tested |
| `ci_selector`'s test-selection *idea* | a diff selects jobs here; the coverage-record half of `ci_selector` targets the CUDA pipeline and is not used |

The vLLM repository's own `.buildkite/scripts/native_npu.py` implements the same
selection for ad-hoc use. This runner is the ci-infra-owned equivalent, with a
per-job result tree, device accounting and a JSON summary so a CI wrapper can
consume it.

## Usage

```bash
# `local_npu` sits beside this README, so put <ci-infra>/buildkite on PYTHONPATH.
# Keep it on the same command line: a fresh shell (ssh, itask exec) loses exports.
export PYTHONPATH=<ci-infra>/buildkite

# 1) what would run for this diff
python3 -m local_npu plan --repo <vllm-checkout> --base 16c34bd86 --output /tmp/npu-plan

# 2) run it (8 idle devices, CANN sourced inside every command)
python3 -m local_npu run --repo <vllm-checkout> --base 16c34bd86 --output /tmp/npu-run \
  --visible-devices 8-15 \
  --cann-env /usr/local/Ascend/ascend-toolkit/set_env.sh \
  --env-file /tmp/npu.env

# 3) whole registered suite (rebase / full regression)
python3 -m local_npu run --all --repo <vllm-checkout> --output /tmp/npu-all \
  --visible-devices 0-15
```

Without the export, `python3 -m local_npu` fails with
`No module named local_npu`; in a one-shot shell use
`PYTHONPATH=<ci-infra>/buildkite python3 -m local_npu ...` on the same line.

`/tmp/npu.env` carries the run configuration the jobs do not declare (the path
must exist, otherwise the run stops with `--env-file not found`), e.g.

```
HF_ENDPOINT=https://hf-mirror.com
HF_HUB_CACHE=<shared-hf-cache>
```

### Options

| Option | Meaning |
| --- | --- |
| `--repo` | candidate vLLM checkout (its `.buildkite` definitions are the source of truth) |
| `--config` | alternate CI config inside the repo (default `.buildkite/ci_config_native_npu.yaml`) |
| `--base` | git ref to diff against; staged, unstaged, deleted and untracked paths are included |
| `--all` | ignore the diff and select every registered Native NPU job |
| `--only KEY` | keep only these job keys (repeatable) |
| `--include-build-output` | also treat generated operator artifacts (`vllm/_cann_ops_custom/`, `*.so`) as changes; off by default |
| `--output` | new directory; an existing directory is refused |
| `--visible-devices` | `ASCEND_RT_VISIBLE_DEVICES` for the jobs: `0-15`, `8-15`, `0,1,2` or `auto` to inherit the caller's (default: `0-15`). Its size is the job budget: a job whose `num_devices` exceeds it is reported `blocked` |
| `--timeout-minutes` | override the per-job timeout (default: the step's `timeout_in_minutes`) |
| `--env-file` | `KEY=VALUE` lines layered over the job `env` |
| `--cann-env` | script sourced before every command |
| `--dry-run` | plan and write result shells without executing |
| `--stop-on-failure` | stop at the first failed job (default: keep going) |

## Output

```
<output>/
  plan.json                     # selected jobs and their reasons, unmapped paths
  summary.json                  # per-job status lists
  <job-key>/
    cmd-01.log ...              # one log per command, in order
    result.json                 # status, exit codes, durations, reasons
```

Statuses: `passed`, `failed`, `timeout`, `blocked` (not enough devices),
`dry-run`. The exit code is 0 only when nothing failed.

## Incremental runs

A run skips a job when nothing that decided it should run has changed since
its last pass:

```bash
python3 -m local_npu run --repo <vllm> --base <ref> --output /tmp/run   # cached by default
python3 -m local_npu run ... --no-cache                                # force everything
python3 -m local_npu run ... --cache /tmp/my-cache.json                # custom state file
```

* The fingerprint covers the job definition (`commands`, `env`,
  `num_devices`, timeout, working dir), the current change set with the content
  hash of every changed path, and the checkout state (HEAD plus tracked
  modifications). Untracked job output does not invalidate anything.
* Only `passed` jobs are recorded; failures and `blocked` jobs always run again.
* Cached jobs are reported as `[cached] <key> (inputs unchanged since ...)` and
  counted separately in `summary.json` (`cached`), so a run of all-cached jobs
  is visibly different from a run that executed them.
* State lives in `~/.cache/local_npu/<checkout>.json` (one file per checkout);
  `--coverage` disables the cache because cached jobs emit no coverage data.

## Coverage

`run --coverage` measures the code the jobs actually execute, including the
processes they spawn (the vLLM EngineCore, pytest workers, torchrun ranks):

```bash
python3 -m local_npu run --repo <vllm-checkout> --base <ref> --output /tmp/run \
  --coverage --coverage-source <vllm-checkout>
```

* `--coverage-source` takes a path or an importable module and is repeatable;
  it defaults to the candidate repo tree. Narrow it to what the job is meant to
  cover (the whole tree reports thousands of untouched files and a meaningless
  total): `--coverage-source vllm.models.qwen4_exp --coverage-source
  vllm.platforms`.
* The report lists the measured files with the lowest coverage first, plus the
  total for the selected sources.
* Requires the `coverage` package in the job interpreter; the command exits
  with the install hint when it is missing.
* Nothing is injected into the job command: a generated `sitecustomize` shim
  plus `COVERAGE_PROCESS_START` make every Python child record, so pytest,
  torchrun and plain scripts all work.
* Results land in `<output>/coverage/`: `.coveragerc`, the parallel data files,
  `coverage.json` (machine readable) and a printed report.

## Running while a service holds the NPUs

`local_npu` never talks to a served model, so a running service is not a
dependency: the jobs import the candidate source tree and run pytest directly.
They do share the machine, though:

- **Devices.** `--visible-devices` is both the boundary and the budget: the jobs
  see only those cards, and a job whose `num_devices` exceeds the list length is
  reported `blocked` instead of starting. Nothing is reserved, so a card listed
  here must really be idle:

  ```bash
  python3 -m local_npu run ... --visible-devices 8-15
  ```

  `--env-file` may still set `ASCEND_RT_VISIBLE_DEVICES` (it outranks the CLI
  default) when the list belongs to the machine rather than the command.

- **Host memory.** A live mix instance keeps the PLE/Engram tables in host
  memory; check `free -g` before running suites that allocate host tables.
- **The source tree.** The jobs load the source as it is *now*; an already
  running service keeps the modules it imported at startup. Do not edit the
  tree mid-run, and restart the service after a change, or the two sides
  disagree and the result cannot be attributed.

Network: the registered Native NPU jobs are operator/config/loading unit tests.
None of the selected commands needs the Hub — the only `from_pretrained` call in
the referenced files sits behind a `-k` filter the jobs never select, and
`tests/test_config.py` only monkeypatches `HF_HUB_CACHE`. Pointing
`HF_HUB_CACHE` at a warm shared cache is still recommended, and
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` turns any accidental download into an
error instead of a hang on an air-gapped machine.

## Assumptions

- The candidate repository owns the job definitions; this runner only reads
  `.buildkite/ci_config_native_npu.yaml` and the directories it names.
- Unmapped-path reporting covers `vllm/`, `tests/` and `.buildkite/`, the trees
  a vLLM change normally touches; at most 20 are printed, the rest are counted.
- Generated operator artifacts (`vllm/_cann_ops_custom/`, `*.so`) are ignored
  even when untracked, because a working tree that carries a copied kernel
  bundle would otherwise report hundreds of them as changes.
- `npu-smi` is only used when `--visible-devices auto` is requested and the
  caller's `ASCEND_RT_VISIBLE_DEVICES` is unset.

## What it does not do

- **No device reservation**: `--visible-devices` decides what the jobs can see
  and how many devices a job may ask for; it never stops other workloads or
  keepalives.
- **No dependency installation**: test dependencies must already be in the
  interpreter, exactly as Buildkite would assume. A serving image ships vLLM's
  runtime stack but not its test-only packages; install them once per
  interpreter, pinned like `requirements/test/cpu.txt`:

  ```bash
  python3 -m pip install -i https://artifacts.antgroup-inc.cn/simple/ \
    --extra-index-url https://pypi.antfin-inc.com/simple/ \
    'pytest==9.2.0' 'tblib==3.1.0'
  ```

  Add the pins a selected job needs beyond that (`numpy`/`pillow` are usually
  already present in an image; do not let pip upgrade them).
- **No service or accuracy acceptance**: these are the registered Native NPU
  unit/integration jobs. Serving, formal accuracy (Antoc) and performance runs
  stay separate.
- **No `vllm-ascend`**: jobs run against the candidate source; their `env` sets
  `VLLM_PLUGINS=''` and the interpreter must not carry `vllm-ascend` on
  `PYTHONPATH`.

## Tests

```bash
# from the ci-infra repository root; pytest collects the same tests
python3 -m unittest discover -s buildkite/local_npu/tests -v
python3 -m pytest buildkite/local_npu/tests -q
```

The suite builds a throw-away git repo: tracked change, negated pattern,
unmapped path, run-all pattern, job-definition change, `--all`, untracked file,
optional-job filtering.
