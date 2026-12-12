#!/usr/bin/env python
"""26 合并四个分片 -> predictions.jsonl，并计算指标。

指标口径：
  total_samples    val 应有样本数（val_samples.jsonl 行数）
  records          实际推理得到的记录数（去重后）
  parsed_ok        parse_status == "ok" 的条数
  parse_fail_rate  (total_samples - parsed_ok) / total_samples   ← 解析失败计为未命中
  Acc@0.5          IoU >= 0.5 的条数 / total_samples
  Acc@0.5|parsed   IoU >= 0.5 的条数 / parsed_ok（参考值）
  mean_iou_parsed  解析成功样本的平均 IoU
"""
import json
import os
from collections import Counter
from pathlib import Path

RUN_DIR = Path(os.environ.get("REC_RUN_DIR", "/home/zyx/rec_qwen3vl_val"))
SHARDS = RUN_DIR / "shards"
THRESH = 0.5


def main() -> int:
    expected = sum(1 for line in open(RUN_DIR / "val_samples.jsonl", encoding="utf-8") if line.strip())

    merged = {}
    dup = 0
    for path in sorted(SHARDS.glob("shard*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = f"{rec['image_id']}|{rec['ref_id']}|{rec['sent_id']}"
                if key in merged:
                    dup += 1
                    continue
                merged[key] = rec

    records = sorted(merged.values(), key=lambda r: r["idx"])
    out = RUN_DIR / "predictions.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total = len(records)
    status = Counter(r["parse_status"] for r in records)
    parsed_ok = status.get("ok", 0)
    hits = sum(1 for r in records if r["parse_status"] == "ok" and r["iou"] >= THRESH)
    ious = [r["iou"] for r in records if r["parse_status"] == "ok"]

    report = {
        "dataset": "RefCOCOg-UMD",
        "split": "validation",
        "total_samples": expected,
        "records": total,
        "missing_records": expected - total,
        "duplicates_dropped": dup,
        "parsed_ok": parsed_ok,
        "parse_status_dist": dict(status),
        "parse_fail_rate": round((expected - parsed_ok) / expected, 4) if expected else None,
        "acc_at_0.5": round(hits / expected, 4) if expected else None,
        "acc_at_0.5_on_parsed": round(hits / parsed_ok, 4) if parsed_ok else None,
        "mean_iou_parsed": round(sum(ious) / len(ious), 4) if ious else None,
        "iou_threshold": THRESH,
    }
    (RUN_DIR / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# RefCOCOg-UMD val 推理结果",
        "",
        "| 指标 | 值 |",
        "| --- | --- |",
        f"| 总样本数 | {expected} |",
        f"| 实际记录数 | {total}（缺失 {expected - total}） |",
        f"| 有效预测数（解析成功） | {parsed_ok} |",
        f"| 解析失败率 | {report['parse_fail_rate']:.4f} |",
        f"| **Acc@0.5** | **{report['acc_at_0.5']:.4f}** |",
        f"| Acc@0.5（仅解析成功） | {report['acc_at_0.5_on_parsed']:.4f} |",
        f"| 平均 IoU（解析成功） | {report['mean_iou_parsed']:.4f} |",
        "",
        f"解析状态分布：`{dict(status)}`",
        "",
        "口径说明：解析失败按未命中计入 Acc@0.5。",
    ]
    (RUN_DIR / "report.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n[done] {out}")
    print(f"[done] {RUN_DIR/'report.json'}  {RUN_DIR/'report.md'}")
    return 0 if total == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
