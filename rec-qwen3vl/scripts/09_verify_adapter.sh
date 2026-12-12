#!/usr/bin/env bash
# 09 用 swift infer 回载 adapter，确认能重新推理并输出合法 bbox_2d
set -euo pipefail

ROOT=$HOME/rec-qwen3vl
export PATH=$HOME/miniforge3/envs/rec-qwen3vl/bin:$PATH
export QWENVL_BBOX_FORMAT=new
export IMAGE_MAX_TOKEN_NUM=512
export CUDA_VISIBLE_DEVICES=0

cd "$ROOT"

CKPT=$(ls -d outputs/smoke_lora/*/checkpoint-8 2>/dev/null | head -n 1)
if [ -z "${CKPT:-}" ]; then
  echo "[FAIL] 找不到 checkpoint-8" >&2
  exit 1
fi
echo "[info] adapter: $CKPT"

swift infer \
  --adapters "$CKPT" \
  --val_dataset data/smoke/test.jsonl \
  --infer_backend pt \
  --temperature 0 \
  --max_new_tokens 64 \
  --load_args true 2>&1 | tee logs/09_verify_adapter.log

python - "$CKPT" <<'PY'
import glob, json, re, sys
from pathlib import Path

ckpt = Path(sys.argv[1])
cands = sorted(glob.glob(str(ckpt / "**" / "*.jsonl"), recursive=True))
if not cands:
    print("[FAIL] 未找到推理输出 jsonl")
    sys.exit(1)

rows = []
for p in cands:
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

if not rows:
    print("[FAIL] 推理输出为空")
    sys.exit(1)

pat = re.compile(r'"bbox_2d"\s*:\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]')
ok = 0
for r in rows:
    # 直接在 response 文本上匹配；不要 json.dumps 后匹配（引号会被转义成 \"）
    text = r.get("response") or ""
    m = pat.search(text)
    if m:
        coords = [int(g) for g in m.groups()]
        if all(0 <= v <= 1000 for v in coords) and coords[2] > coords[0] and coords[3] > coords[1]:
            ok += 1
            print(f"[info] bbox_2d={coords}")
print(f"[info] 预测条数={len(rows)} 合法 bbox_2d={ok}")
print("[PASS] adapter 回载推理成功" if ok > 0 else "[FAIL] 回载推理未产出合法 bbox_2d")
sys.exit(0 if ok > 0 else 1)
PY
