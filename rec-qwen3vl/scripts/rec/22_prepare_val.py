#!/usr/bin/env python
"""22 把 validation 划分展开成逐句样本 val_samples.jsonl。

每条记录字段：
  idx            全局序号（确定性分片与续跑对账用）
  image_id       COCO image id
  ref_id         RefCOCOg 引用 id
  sent_id        句子 id
  expression     原始表达（sentences[].raw，保留原始大小写与标点）
  gt_bbox        原图像素 xyxy
  image_path     绝对路径
  width / height 原图尺寸
"""
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

DATA_ROOT = Path(os.environ.get("REC_DATA_ROOT", "/farm/zyx/refcocog-umd"))
RUN_DIR = Path(os.environ.get("REC_RUN_DIR", "/home/zyx/rec_qwen3vl_val"))
OUT = RUN_DIR / "val_samples.jsonl"
EXPECT_EXPR = 4896  # UMD val 句子数


def main() -> int:
    parquet = DATA_ROOT / "data" / "validation.parquet"
    if not parquet.exists():
        raise SystemExit(f"[FAIL] 找不到 {parquet}")

    cols = ["image_id", "ref_id", "sentences", "bbox", "image_path", "raw_image_info"]
    rows = pq.read_table(parquet, columns=cols).to_pylist()
    print(f"[info] parquet 行数（refs）= {len(rows)}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = missing = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for row in rows:
            info = json.loads(row["raw_image_info"]) if row.get("raw_image_info") else {}
            w, h = int(info.get("width", 0)), int(info.get("height", 0))
            img = DATA_ROOT / row["image_path"]
            if not img.exists():
                missing += 1
            bbox = [float(v) for v in row["bbox"]]
            for sent in row["sentences"]:
                f.write(json.dumps({
                    "idx": n,
                    "image_id": int(row["image_id"]),
                    "ref_id": int(row["ref_id"]),
                    "sent_id": int(sent["sent_id"]),
                    "expression": sent["raw"],
                    "gt_bbox": bbox,
                    "image_path": str(img),
                    "width": w,
                    "height": h,
                }, ensure_ascii=False) + "\n")
                n += 1

    print(f"[done] 句子样本数 = {n}（refs={len(rows)}），图片缺失 {missing}", flush=True)
    print(f"[done] {OUT}", flush=True)
    if n != EXPECT_EXPR:
        print(f"[warn] 期望 {EXPECT_EXPR} 条，实际 {n} 条", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
