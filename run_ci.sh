#!/usr/bin/env bash
set -euo pipefail

CI=/a3_inference/itask/workdir/dingshihao.dsh/ci-infra
V=/a3_inference/itask/workdir/dingshihao.dsh/vllm
BASE=${BASE:-ff1913e204}
DEVICES=${DEVICES:-0-7}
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

echo "== run (devices $DEVICES)"
# job 失败时 local_npu run 返回 1；先捕获返回码，保证 summary 一定打印
set +e
python3 -m local_npu run --repo "$V" --base "$BASE" --output "$OUT/run" \
  --visible-devices "$DEVICES" \
  --cann-env /usr/local/Ascend/ascend-toolkit/set_env.sh \
  --env-file "$ENVF"
RC=$?
set -e

echo "== summary"
cat "$OUT/run/summary.json" || true
exit "$RC"
