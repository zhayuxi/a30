#!/usr/bin/env bash
# 25 四卡并行跑完 val，全部结束后合并评测
# 每张卡一个进程、一个分片文件；中断后重跑本脚本会自动跳过已完成样本
set -euo pipefail

ROOT=/home/zyx
REC=$ROOT/rec-qwen3vl
RUN=$ROOT/rec_qwen3vl_val
PY=$ROOT/miniforge3/envs/rec-qwen3vl/bin/python

BATCH=${BATCH:-8}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
MAX_PIXELS=${MAX_PIXELS:-1048576}
export MAX_PIXELS MIN_PIXELS=${MIN_PIXELS:-4096}

mkdir -p "$RUN/shards" "$RUN/logs"
cd "$REC"

echo "[launch] 4 shards, batch=$BATCH, max_new_tokens=$MAX_NEW_TOKENS, MAX_PIXELS=$MAX_PIXELS"
pids=()
for rank in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$rank OMP_NUM_THREADS=4 \
    "$PY" scripts/rec/24_infer_shard.py \
      --shard "$rank" --num-shards 4 \
      --samples "$RUN/val_samples.jsonl" \
      --out "$RUN/shards/shard${rank}.jsonl" \
      --gpu 0 --batch-size "$BATCH" --max-new-tokens "$MAX_NEW_TOKENS" \
      > "$RUN/logs/infer_shard${rank}.log" 2>&1 &
  pids+=($!)
  echo "[launch] shard $rank -> pid ${pids[-1]} (cuda:$rank)"
done

fail=0
for rank in 0 1 2 3; do
  if ! wait "${pids[$rank]}"; then
    echo "[FAIL] shard $rank 退出码非 0，见 $RUN/logs/infer_shard${rank}.log" >&2
    fail=1
  fi
done

for rank in 0 1 2 3; do
  n=$(wc -l < "$RUN/shards/shard${rank}.jsonl" 2>/dev/null || echo 0)
  echo "[done] shard $rank: $n 条"
done

if [ "$fail" -ne 0 ]; then
  echo "[stop] 有分片失败，先修问题再重跑（已完成的样本会自动跳过）" >&2
  exit 1
fi

echo "[merge] 合并分片并计算指标"
"$PY" scripts/rec/26_merge_eval.py
