#!/usr/bin/env python
"""27 四桶错误诊断（几何证据优先，因果留待抽样复核）。

口径（2026-12-12 确认版）：
  A 无有效框      parse_status != ok；子类自然语言拒答 / numeric-only / null-box / empty
  B 可疑错实例    中心不在 GT 内 且 与候选池实例最大 IoU > 0.5
                  内部再分 B-tight(coverage<0.5) / B-loose(coverage>=0.5)，并记录 same_category
  C 中心命中但重叠不足 中心在 GT 内 且 IoU < 0.5；附 b_prime_any / b_prime_strong
  D 其余          内部再分 D-high-coverage(coverage>=0.5) / D-low-coverage
主计数 A+B+C+D = 665 不变。coverage/precision/area_ratio 对 B、C、D 全部记录。

候选池：val 全部 refs，按 ann_id 去重；与目标 GT IoU > 0.8 的不同 ann_id 实例保留并标记
high_overlap。B 的检出率同时用「全量 4896」与「有效框且候选数>=1」两个分母报告。
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rec_utils import iou  # noqa: E402

DATA_ROOT = Path("/farm/zyx/refcocog-umd")
RUN_DIR = Path("/home/zyx/rec_qwen3vl_val")
OUT_DIR = RUN_DIR / "analysis"
PRED = RUN_DIR / "predictions.jsonl"
EXPECT_ERR, EXPECT_A = 665, 121
REL_WORDS = re.compile(
    r"\b(left|right|above|below|behind|under|underneath|in front of|between|"
    r"next to|top|bottom|center|middle|front|back)\b", re.I)
SEED, N_BOOT = 0, 1000
COV_SPLIT = 0.5


def load_pool():
    rows = pq.read_table(DATA_ROOT / "data" / "validation.parquet",
                         columns=["image_id", "ref_id", "ann_id", "category_id", "bbox"]).to_pylist()
    pool, ref2ann, ref2cat = {}, {}, {}
    for r in rows:
        iid, ann = int(r["image_id"]), int(r["ann_id"])
        ref2ann[(iid, int(r["ref_id"]))] = ann
        ref2cat[(iid, int(r["ref_id"]))] = int(r["category_id"])
        pool.setdefault(iid, {})
        if ann not in pool[iid]:
            pool[iid][ann] = {"bbox": [float(v) for v in r["bbox"]],
                              "category_id": int(r["category_id"])}
    return pool, ref2ann, ref2cat, len(rows)


def a_subclass(raw: str) -> str:
    if not raw or not raw.strip():
        return "empty"
    if "bbox_2d" in raw:
        return "null-or-broken-box"
    if re.search(r"\d", raw):
        return "numeric-only"
    return "natural-language-refusal"


def center_in(box, gt) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3]


def geometry(pred, gt):
    inter = max(0.0, min(pred[2], gt[2]) - max(pred[0], gt[0])) * \
            max(0.0, min(pred[3], gt[3]) - max(pred[1], gt[1]))
    ap = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
    ag = max(0.0, gt[2] - gt[0]) * max(0.0, gt[3] - gt[1])
    return {"area_ratio": round(ap / ag, 3) if ag else None,
            "coverage": round(inter / ag, 3) if ag else None,
            "precision": round(inter / ap, 3) if ap else None}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool, ref2ann, ref2cat, n_refs = load_pool()
    recs = [json.loads(l) for l in open(PRED, encoding="utf-8") if l.strip()]
    print(f"[info] predictions={len(recs)} val_refs={n_refs} images_with_refs={len(pool)}")

    out, counters, numeric_only = [], Counter(), []
    cand_counts = []
    for r in recs:
        iid, gt = r["image_id"], r["gt_bbox"]
        ann_self = ref2ann.get((iid, int(r["ref_id"])))
        cat_self = ref2cat.get((iid, int(r["ref_id"])))
        rec = {"idx": r["idx"], "image_id": iid, "ref_id": r["ref_id"], "sent_id": r["sent_id"],
               "expression": r["expression"], "image_path": r["image_path"],
               "width": r["width"], "height": r["height"],
               "parse_status": r["parse_status"], "iou": r["iou"],
               "gt_bbox": gt, "pred_bbox": r["pred_bbox"]}

        dists = []
        for ann, info in pool.get(iid, {}).items():
            if ann == ann_self:
                continue
            bb = info["bbox"]
            i_gt = iou(bb, gt)
            dists.append({"ann_id": ann,
                          "category_id": info["category_id"],
                          "same_category": info["category_id"] == cat_self,
                          "bbox": [round(v, 2) for v in bb],
                          "iou_with_gt": round(i_gt, 4),
                          "high_overlap": i_gt > 0.8,
                          "iou_with_pred": round(iou(bb, r["pred_bbox"]), 4) if r["pred_bbox"] else None})
        rec["n_candidates"] = len(dists)
        cand_counts.append(len(dists))

        if r["parse_status"] != "ok":
            sub = a_subclass(r["raw_output"])
            rec.update(bucket="A", a_subclass=sub, n_distractors=len(dists),
                       max_dist_iou=None, distractor=None, geometry=None)
            counters["A"] += 1
            counters[f"A:{sub}"] += 1
            if sub == "numeric-only":
                numeric_only.append({"idx": r["idx"], "expression": r["expression"],
                                     "raw_output": r["raw_output"],
                                     "gt_bbox": gt, "width": r["width"], "height": r["height"]})
            out.append(rec)
            continue

        pred = r["pred_bbox"]
        dists.sort(key=lambda d: d["iou_with_pred"], reverse=True)
        best = dists[0] if dists else None
        geo = geometry(pred, gt)
        in_gt = center_in(pred, gt)
        rec.update(n_distractors=len(dists),
                   max_dist_iou=best["iou_with_pred"] if best else None,
                   distractor=best, geometry=geo, center_in_gt=in_gt)

        # 命中（IoU >= 0.5）即正确，不进入错误分桶
        if r["iou"] >= 0.5:
            rec["bucket"] = "NONE"
            counters["NONE"] += 1
            out.append(rec)
            continue

        if (not in_gt) and best and best["iou_with_pred"] > 0.5:
            rec["bucket"] = "B"
            rec["b_subgroup"] = "B-loose" if geo["coverage"] >= COV_SPLIT else "B-tight"
            counters["B"] += 1
            counters[rec["b_subgroup"]] += 1
            if best["same_category"]:
                counters["B:same_category"] += 1
            if best["high_overlap"]:
                counters["B:high_overlap_candidate"] += 1
        elif in_gt and r["iou"] < 0.5:
            rec["bucket"] = "C"
            strong = [d for d in dists if d["iou_with_pred"] > 0.5 and d["iou_with_pred"] > r["iou"]]
            anyb = [d for d in dists if d["iou_with_pred"] > r["iou"]]
            rec["b_prime_strong"] = bool(strong)
            rec["b_prime_any"] = bool(anyb)
            counters["C"] += 1
            if strong:
                counters["C:b_prime_strong"] += 1
            if anyb:
                counters["C:b_prime_any"] += 1
        else:
            rec["bucket"] = "D"
            rec["d_subgroup"] = ("D-high-coverage" if geo["coverage"] >= COV_SPLIT
                                 else "D-low-coverage")
            counters["D"] += 1
            counters[rec["d_subgroup"]] += 1
        out.append(rec)

    errs = [r for r in out if r["bucket"] != "NONE"]
    with open(OUT_DIR / "error_buckets.jsonl", "w", encoding="utf-8") as f:
        for rec in errs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    buckets = {k: counters[k] for k in ("A", "B", "C", "D")}
    total_err = sum(buckets.values())
    n_valid = sum(1 for r in recs if r["parse_status"] == "ok")
    n_with_cand = sum(1 for r, c in zip(recs, cand_counts) if r["parse_status"] == "ok" and c >= 1)
    n_zero_cand = sum(1 for c in cand_counts if c == 0)

    pool_stats = {
        "images_with_refs": len(pool),
        "val_refs": n_refs,
        "instances_per_image": {
            "min": int(min(len(v) for v in pool.values())),
            "median": float(np.median([len(v) for v in pool.values()])),
            "max": int(max(len(v) for v in pool.values())),
            "mean": round(float(np.mean([len(v) for v in pool.values()])), 3),
        },
        "candidates_per_sentence": {
            "min": int(min(cand_counts)), "median": float(np.median(cand_counts)),
            "max": int(max(cand_counts)),
            "zero_candidate_sentences": n_zero_cand,
            "zero_candidate_rate": round(n_zero_cand / len(recs), 4),
        },
        "b_denominators": {
            "all_sentences": len(recs),
            "valid_box_sentences": n_valid,
            "valid_box_with_candidate": n_with_cand,
            "b_detected": buckets["B"],
            "b_rate_all": round(buckets["B"] / len(recs), 4),
            "b_rate_with_candidate": round(buckets["B"] / n_with_cand, 4) if n_with_cand else None,
        },
    }
    (OUT_DIR / "pool_stats.json").write_text(
        json.dumps(pool_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # numeric-only 核查：能否用更宽松的规则救出合法框
    blind = []
    for item in numeric_only:
        nums = [int(x) for x in re.findall(r"\d+", item["raw_output"])]
        cand = None
        for i in range(len(nums) - 3):
            a, b, c, d = nums[i:i + 4]
            if 0 <= a < c <= 1000 and 0 <= b < d <= 1000:
                cand = [a, b, c, d]
                break
        blind.append({**item, "numbers_found": nums[:8], "candidate_box_norm": cand,
                      "needs_manual_check": cand is not None})
    (OUT_DIR / "parser_blindspot.json").write_text(
        json.dumps({"n_numeric_only": len(blind), "items": blind}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    # ---------- 切片 ----------
    img_ids = sorted({r["image_id"] for r in recs})
    pos = {v: i for i, v in enumerate(img_ids)}
    img_index = np.array([pos[r["image_id"]] for r in recs])
    err = np.array([r["parse_status"] != "ok" or r["iou"] < 0.5 for r in recs])
    bucket_of = {r["idx"]: r["bucket"] for r in errs}

    def rel_scale(r):
        ag = max(0.0, r["gt_bbox"][2] - r["gt_bbox"][0]) * max(0.0, r["gt_bbox"][3] - r["gt_bbox"][1])
        return (ag / (r["width"] * r["height"])) ** 0.5

    scale_vals = np.array([rel_scale(r) for r in recs])
    scale_edges = [float(x) for x in np.quantile(scale_vals, [1 / 3, 2 / 3])]
    words = np.array([len(r["expression"].split()) for r in recs])
    word_edges = [float(x) for x in np.quantile(words, [1 / 3, 2 / 3])]

    def lbl(v, edges, name):
        return f"{name}_low" if v <= edges[0] else (f"{name}_mid" if v <= edges[1] else f"{name}_high")

    rng = np.random.default_rng(SEED)
    n_img = len(img_ids)

    def cluster_boot(mask):
        ge = np.bincount(img_index, np.asarray(mask & err, float), minlength=n_img)
        gt_ = np.bincount(img_index, np.asarray(mask, float), minlength=n_img)
        re_ = np.bincount(img_index, np.asarray((~mask) & err, float), minlength=n_img)
        rt = np.bincount(img_index, np.asarray(~mask, float), minlength=n_img)
        idx = rng.integers(0, n_img, size=(N_BOOT, n_img))
        rate = ge[idx].sum(1) / np.maximum(gt_[idx].sum(1), 1)
        rrate = re_[idx].sum(1) / np.maximum(rt[idx].sum(1), 1)
        q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
        return q(rate), q(rate - rrate)

    slices, ranking = {}, []
    for name, labels in (
        ("scale", [lbl(s, scale_edges, "scale") for s in scale_vals]),
        ("length", [lbl(w, word_edges, "len") for w in words]),
        ("relation", ["relation_word" if REL_WORDS.search(r["expression"]) else "no_relation_word"
                      for r in recs]),
    ):
        for lv in sorted(set(labels)):
            mask = np.array([l == lv for l in labels])
            n_s = int(mask.sum())
            n_i = len({recs[i]["image_id"] for i in np.where(mask)[0]})
            n_e = int((mask & err).sum())
            rate_ci, diff_ci = cluster_boot(mask)
            rest_rate = (err.sum() - n_e) / (len(err) - n_s)
            diff = (n_e / n_s) - rest_rate
            bc = {b: sum(1 for i in np.where(mask)[0] if bucket_of.get(recs[i]["idx"]) == b)
                  for b in "ABCD"}
            slices.setdefault(name, {})[lv] = {
                "n_sentences": n_s, "n_images": n_i, "n_errors": n_e,
                "error_rate": round(n_e / n_s, 4), "error_rate_ci": rate_ci,
                "share_of_all_errors": round(n_e / total_err, 4),
                "vs_rest_diff": round(diff, 4), "vs_rest_diff_ci": diff_ci,
                "bucket_counts": bc,
            }
            ranking.append({"slice": name, "level": lv, "diff": round(diff, 4),
                            "diff_ci": diff_ci, "n_errors": n_e, "n_sentences": n_s,
                            "ci_excludes_0": (diff_ci[0] > 0 or diff_ci[1] < 0)})

    ranking.sort(key=lambda x: (x["ci_excludes_0"], abs(x["diff"]), x["n_errors"]), reverse=True)
    slice_stats = {
        "total_sentences": len(recs), "total_errors": total_err,
        "buckets": buckets, "n_valid_box": n_valid,
        "edges": {"scale_sqrt_area_ratio": scale_edges, "word_count": word_edges},
        "cov_split": COV_SPLIT,
        "ranking_rule": "先保留 CI 不跨 0 的档，按 |vs_rest_diff| 降序，同分看 n_errors；CI 跨 0 的档单列仅登记",
        "slices": slices, "ranking": ranking,
    }
    (OUT_DIR / "slice_stats.json").write_text(
        json.dumps(slice_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "bootstrap.json").write_text(json.dumps(
        {"n_boot": N_BOOT, "seed": SEED, "cluster_key": "image_id", "n_clusters": n_img,
         "slices": slices}, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 抽样：26 张判定 + 20 张展示 ----------
    def pick(bucket, k, exclude, subgroup=None):
        cand = [r for r in errs if r["bucket"] == bucket and r["idx"] not in exclude
                and (subgroup is None or r.get("d_subgroup") == subgroup)]
        if not cand:
            return []
        take = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
        return [cand[i] for i in take]

    used, review = set(), []
    for b, k in (("D-high-coverage", 5), ("D-low-coverage", 5)):
        got = pick("D", k, used, subgroup=b)
        used |= {r["idx"] for r in got}
        review += [dict(r, slot="verdict", review_group=b) for r in got]
    got = pick("B", 8, used)
    used |= {r["idx"] for r in got}
    review += [dict(r, slot="verdict", review_group="B") for r in got]
    got = pick("C", 8, used)
    used |= {r["idx"] for r in got}
    review += [dict(r, slot="verdict", review_group="C") for r in got]
    for b in "ABCD":
        got = pick(b, 5, used)
        used |= {r["idx"] for r in got}
        review += [dict(r, slot="display", review_group=b) for r in got]

    (OUT_DIR / "review_samples.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[check] buckets:", buckets, "sum", total_err)
    print("[check] A subs:", {k.split(":")[1]: v for k, v in counters.items() if k.startswith("A:")})
    print("[check] B subs:", {k: v for k, v in counters.items() if k.startswith("B") })
    print("[check] C flags:", {k: v for k, v in counters.items() if k.startswith("C:")})
    print("[check] D subs:", {k: v for k, v in counters.items() if k.startswith("D:")})
    print("[check] b_rate_all=%.4f b_rate_with_cand=%.4f zero_cand=%d"
          % (pool_stats["b_denominators"]["b_rate_all"],
             pool_stats["b_denominators"]["b_rate_with_candidate"] or 0, n_zero_cand))
    print("[check] review samples:", Counter((r["review_group"], r["slot"]) for r in review))
    print("[done]", OUT_DIR)
    ok = total_err == EXPECT_ERR and buckets["A"] == EXPECT_A
    if not ok:
        print("[FAIL] 计数对账不通过")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
