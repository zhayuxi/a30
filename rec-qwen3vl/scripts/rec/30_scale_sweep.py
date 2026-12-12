#!/usr/bin/env python
"""30 E1 框尺度标定扫描。

固定预测框中心，对宽高乘全局因子 α，重新计算 Acc@0.5：
  - 全局 α 曲线：看是否存在系统性放大
  - 逐样本最优 α（oracle 上界）：看后处理能否修好
  - 按错误桶拆分：范围类（C / D-high-coverage / B-loose）是否被救回
只作诊断，不进最终指标（最终确认需 test）。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rec_utils import iou  # noqa: E402

RUN_DIR = Path("/home/zyx/rec_qwen3vl_val")
OUT_DIR = RUN_DIR / "analysis"
ALPHAS = np.round(np.arange(0.50, 1.51, 0.02), 3)


def scale_box(box, a, w, h):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw, bh = (box[2] - box[0]) * a, (box[3] - box[1]) * a
    x1, y1 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
    x2, y2 = min(float(w), cx + bw / 2), min(float(h), cy + bh / 2)
    return [x1, y1, x2, y2]


def main() -> int:
    recs = [json.loads(l) for l in open(RUN_DIR / "predictions.jsonl", encoding="utf-8") if l.strip()]
    bucket = {json.loads(l)["idx"]: json.loads(l)["bucket"]
              for l in open(OUT_DIR / "error_buckets.jsonl", encoding="utf-8") if l.strip()}
    sub = {json.loads(l)["idx"]: (json.loads(l).get("b_subgroup") or json.loads(l).get("d_subgroup"))
           for l in open(OUT_DIR / "error_buckets.jsonl", encoding="utf-8") if l.strip()}

    N = len(recs)
    has_box = [i for i, r in enumerate(recs) if r["parse_status"] == "ok" and r["pred_bbox"]]

    # ---- 全局 α 曲线 ----
    curve = []
    for a in ALPHAS:
        hits = 0
        per_bucket = {"C": 0, "D-high": 0, "B-loose": 0, "B-tight": 0, "other": 0}
        for i in has_box:
            r = recs[i]
            ious = iou(scale_box(r["pred_bbox"], a, r["width"], r["height"]), r["gt_bbox"])
            if ious >= 0.5:
                hits += 1
                b = bucket.get(r["idx"], "NONE")
                key = {"C": "C"}.get(b) or (
                    "D-high" if sub.get(r["idx"]) == "D-high-coverage" else
                    "B-loose" if sub.get(r["idx"]) == "B-loose" else
                    "B-tight" if sub.get(r["idx"]) == "B-tight" else "other")
                per_bucket[key] += 1
        curve.append({"alpha": float(a), "acc": round(hits / N, 5), "hits": hits,
                      "rescued": {k: v for k, v in per_bucket.items()}})

    best = max(curve, key=lambda c: c["acc"])
    base = next(c for c in curve if abs(c["alpha"] - 1.0) < 1e-6)

    # ---- 逐样本 oracle ----
    oracle_hits = 0
    argmax_alpha = []
    flipped = []
    for i in has_box:
        r = recs[i]
        ious = np.array([iou(scale_box(r["pred_bbox"], a, r["width"], r["height"]), r["gt_bbox"])
                         for a in ALPHAS])
        k = int(ious.argmax())
        if ious[k] >= 0.5:
            oracle_hits += 1
            if r["iou"] < 0.5:
                flipped.append({"idx": r["idx"], "bucket": bucket.get(r["idx"]),
                                "subgroup": sub.get(r["idx"]),
                                "alpha": float(ALPHAS[k]),
                                "iou_before": r["iou"], "iou_after": round(float(ious[k]), 4),
                                "area_ratio": (lambda b, g: round(
                                    ((b[2]-b[0])*(b[3]-b[1])) / max(1e-6, (g[2]-g[0])*(g[3]-g[1])), 3))(
                                        r["pred_bbox"], r["gt_bbox"])})
        argmax_alpha.append(float(ALPHAS[k]))

    # ---- 范围类样本的面积比分布 ----
    scope = [r for r in recs if bucket.get(r["idx"]) == "C" or
             sub.get(r["idx"]) in ("D-high-coverage", "B-loose")]
    ratios = []
    for r in scope:
        g, p = r["gt_bbox"], r["pred_bbox"]
        ag = (g[2]-g[0])*(g[3]-g[1]); ap = (p[2]-p[0])*(p[3]-p[1])
        if ag > 0:
            ratios.append(ap / ag)

    oracle_acc = oracle_hits / N
    out = {
        "alphas": [float(a) for a in ALPHAS],
        "n_records": N,
        "n_with_box": len(has_box),
        "baseline": base,
        "best_global": best,
        "delta_pp": round((best["acc"] - base["acc"]) * 100, 2),
        "oracle_hits": oracle_hits,
        "oracle_acc": round(oracle_hits / N, 5),
        "oracle_delta_pp": round((oracle_hits / N - base["acc"]) * 100, 2),
        "n_flipped_by_oracle": len(flipped),
        "flipped": flipped[:200],
        "scope_area_ratio_quartiles": {
            "n": len(ratios),
            "q25": round(float(np.percentile(ratios, 25)), 3),
            "median": round(float(np.median(ratios)), 3),
            "q75": round(float(np.percentile(ratios, 75)), 3),
        },
        "curve": curve,
    }
    (OUT_DIR / "scale_sweep.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                              encoding="utf-8")

    print(f"基线 α=1.00: hits={base['hits']} acc={base['acc']:.4f}")
    print(f"全局最优 α={best['alpha']:.2f}: hits={best['hits']} acc={best['acc']:.4f} "
          f"({out['delta_pp']:+.2f}pp)")
    print(f"oracle 上界: hits={oracle_hits} acc={oracle_acc:.4f} ({out['oracle_delta_pp']:+.2f}pp)，"
          f"可翻转 {len(flipped)} 条")
    print("范围类面积比四分位:", out["scope_area_ratio_quartiles"])
    print("\nα 曲线（每 0.1 抽样）:")
    for c in curve[::5]:
        print(f"  α={c['alpha']:.2f} acc={c['acc']:.4f} hits={c['hits']} "
              f"C={c['rescued']['C']} D-high={c['rescued']['D-high']} B-loose={c['rescued']['B-loose']}")
    if flipped:
        from collections import Counter
        print("\n被 oracle 翻转的样本桶分布:", Counter((f["bucket"], f["subgroup"]) for f in flipped))
        print("翻转样本的 α 分布中位数:",
              round(float(np.median([f["alpha"] for f in flipped])), 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
