#!/usr/bin/env bash
# BASE=origin/hpu-releases/v0.35.0 COV=1 bash run_ci.sh
set -euo pipefail

CI=/a3_inference/itask/workdir/dingshihao.dsh/ci-infra
V=/a3_inference/itask/workdir/dingshihao.dsh/vllm
BASE=${BASE:-ff1913e204}
DEVICES=${DEVICES:-0-7}
COV=${COV:-0}                # COV=1 -> 额外跑一轮覆盖率诊断（含 EngineCore 子进程）
CACHE=${CACHE:-1}            # CACHE=0 -> 忽略缓存，强制重跑所有选中 job
# 覆盖率统计范围：只含 NPU 上可能执行的代码。整棵 qwen4_exp 与 platforms 里
# nvidia/amd/xpu 后端、其它平台共占 ~81% 语句，永远为 0，会把总计压到 ~28%。
COV_SOURCES=${COV_SOURCES:-"vllm.models.qwen4_exp.npu vllm.models.qwen4_exp.common vllm.platforms.npu vllm.platforms.npu_device vllm.platforms.npu_runtime vllm.platforms.npu_numa"}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=/tmp/npu-ci/$STAMP
ENVF=/tmp/npu.env

# 运行配置：只放 job 没声明的变量；缺文件会直接报错，所以这里先建好
mkdir -p "$(dirname "$ENVF")"
cat > "$ENVF" <<EOF
HF_ENDPOINT=https://hf-mirror.com
HF_HUB_CACHE=/a3_inference/itask/workdir/models/huggingface
EOF

export PYTHONPATH="$CI/buildkite"

echo "== plan ($BASE)"
python3 -m local_npu plan --repo "$V" --base "$BASE" --output "$OUT/plan"

CACHEFLAG=""
[ "$CACHE" = "0" ] && CACHEFLAG="--no-cache"

COVFLAG=""
if [ "$COV" = "1" ]; then
  COVFLAG="--coverage"
  for src in $COV_SOURCES; do
    COVFLAG="$COVFLAG --coverage-source $src"
  done
fi

echo "== run (devices $DEVICES${COVFLAG:+, coverage}${CACHEFLAG:+, no-cache})"
# job 失败时 local_npu run 返回 1；先捕获返回码，保证 summary 一定打印
set +e
python3 -m local_npu run --repo "$V" --base "$BASE" --output "$OUT/run" \
  --visible-devices "$DEVICES" \
  --cann-env /usr/local/Ascend/ascend-toolkit/set_env.sh \
  --env-file "$ENVF" $CACHEFLAG $COVFLAG
RC=$?
set -e

echo "== summary"
cat "$OUT/run/summary.json" || true
exit "$RC"
