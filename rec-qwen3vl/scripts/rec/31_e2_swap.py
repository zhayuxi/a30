#!/usr/bin/env python
"""31 E2 同图换目标对照。

对象：B-tight（复核 6/6 确认为选错同类实例）。
做法：保持图像不变，把提示词换成同图另一个已标注实例的官方表达，重新推理。
判读：
  - 换表达后输出框几乎不变（IoU>=0.8）→ 模型按位置/显著性猜，指代消解不足
  - 换表达后框随之改变并命中新目标 → 模型确实在读表达
"""
import json
import os
import sys
from pathlib import Path

import torch
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rec_utils import denorm, iou, parse_bbox_norm  # noqa: E402

MODEL_DIR = os.environ.get("REC_MODEL_DIR", "/home/zyx/rec-qwen3vl/models/Qwen3-VL-4B-Instruct")
RUN_DIR = Path("/home/zyx/rec_qwen3vl_val")
OUT_DIR = RUN_DIR / "analysis"
DATA_ROOT = Path("/farm/zyx/refcocog-umd")
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", "1048576"))
MIN_PIXELS = int(os.environ.get("MIN_PIXELS", "4096"))
BATCH = int(os.environ.get("BATCH", "8"))
GPU = os.environ.get("GPU", "0")


def prompt_of(expr: str) -> str:
    return f"Locate the {expr} in the image. Output its bbox_2d."


def load_alternatives():
    rows = pq.read_table(DATA_ROOT / "data" / "validation.parquet",
                         columns=["image_id", "ref_id", "ann_id", "category_id",
                                  "bbox", "sentences"]).to_pylist()
    per_image = {}
    for r in rows:
        iid = int(r["image_id"])
        per_image.setdefault(iid, []).append({
            "ref_id": int(r["ref_id"]),
            "ann_id": int(r["ann_id"]),
            "category_id": int(r["category_id"]),
            "bbox": [float(v) for v in r["bbox"]],
            "expression": r["sentences"][0]["raw"],
        })
    return per_image


def main() -> int:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    errs = [json.loads(l) for l in open(OUT_DIR / "error_buckets.jsonl", encoding="utf-8") if l.strip()]
    targets = [r for r in errs if r.get("b_subgroup") == "B-tight"]
    per_image = load_alternatives()
    print(f"[info] B-tight 目标 {len(targets)} 条", flush=True)

    # 选同图另一个实例：与目标 GT 的 IoU < 0.3，优先面积大（更显著）
    jobs = []
    for t in targets:
        alts = [a for a in per_image.get(t["image_id"], [])
                if a["ref_id"] != t["ref_id"] and iou(a["bbox"], t["gt_bbox"]) < 0.3]
        if not alts:
            continue
        alts.sort(key=lambda a: (a["bbox"][2] - a["bbox"][0]) * (a["bbox"][3] - a["bbox"][1]),
                  reverse=True)
        alt = alts[0]
        jobs.append({"idx": t["idx"], "image_id": t["image_id"], "image_path": t["image_path"],
                     "width": t["width"], "height": t["height"],
                     "orig_expr": t["expression"], "orig_gt": t["gt_bbox"],
                     "orig_pred": t["pred_bbox"],
                     "alt_expr": alt["expression"], "alt_gt": alt["bbox"],
                     "alt_same_category": alt["category_id"] == t.get("category_id", alt["category_id"]),
                     "n_alternatives": len(alts)})
    print(f"[info] 可用对照 {len(jobs)} / {len(targets)}", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    processor.tokenizer.padding_side = "left"
    try:
        processor.image_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
    except Exception:  # noqa: BLE001
        pass
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": f"cuda:{GPU}"})
    model.eval()
    merge = int(getattr(processor.image_processor, "merge_size", 2))

    results = []
    for i in range(0, len(jobs), BATCH):
        batch = jobs[i:i + BATCH]
        convs = [[{"role": "user", "content": [
            {"type": "image", "image": j["image_path"]},
            {"type": "text", "text": prompt_of(j["alt_expr"])},
        ]}] for j in batch]
        inputs = processor.apply_chat_template(
            convs, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        texts = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                       skip_special_tokens=True)
        for j, text in zip(batch, texts):
            box_norm, status = parse_bbox_norm(text)
            px = denorm(box_norm, j["width"], j["height"]) if status == "ok" else None
            rec = dict(j, swap_raw=text, swap_status=status,
                       swap_bbox_norm=box_norm, swap_bbox=px)
            if px:
                rec["iou_origpred_swappred"] = round(iou(px, j["orig_pred"]), 4)
                rec["hit_new_gt"] = iou(px, j["alt_gt"]) >= 0.5
                rec["hit_orig_gt"] = iou(px, j["orig_gt"]) >= 0.5
                rec["iou_with_alt_gt"] = round(iou(px, j["alt_gt"]), 4)
            results.append(rec)
        print(f"[run] {min(i+BATCH, len(jobs))}/{len(jobs)}", flush=True)

    ok = [r for r in results if r["swap_bbox"]]
    same_box = [r for r in ok if r["iou_origpred_swappred"] >= 0.8]
    follows = [r for r in ok if r["hit_new_gt"]]
    stuck = [r for r in ok if r["hit_orig_gt"]]
    summary = {
        "n_targets": len(targets),
        "n_compared": len(results),
        "n_parsed": len(ok),
        "n_parse_fail": len(results) - len(ok),
        "same_box_rate": round(len(same_box) / len(ok), 4) if ok else None,
        "follows_expression_rate": round(len(follows) / len(ok), 4) if ok else None,
        "still_hits_original_gt_rate": round(len(stuck) / len(ok), 4) if ok else None,
        "median_iou_orig_vs_swap": round(float(sorted(r["iou_origpred_swappred"] for r in ok)[len(ok)//2]), 4) if ok else None,
    }
    (OUT_DIR / "e2_swap.json").write_text(
        json.dumps({"summary": summary, "records": results}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    # 6 张示例：原 GT 绿、备选目标 GT 橙、原预测红、换表达后预测蓝
    rev = OUT_DIR / "e2_review"
    rev.mkdir(exist_ok=True)
    for r in results[:6]:
        img = Image.open(r["image_path"]).convert("RGB")
        d = ImageDraw.Draw(img)
        d.rectangle(r["orig_gt"], outline=(0, 200, 0), width=3)
        d.text((r["orig_gt"][0] + 3, max(0, r["orig_gt"][1] - 11)), "GT-orig", fill=(0, 255, 0))
        d.rectangle(r["alt_gt"], outline=(255, 165, 0), width=3)
        d.text((r["alt_gt"][0] + 3, max(0, r["alt_gt"][1] - 11)), "GT-alt", fill=(255, 165, 0))
        if r["orig_pred"]:
            d.rectangle(r["orig_pred"], outline=(255, 0, 0), width=2)
        if r["swap_bbox"]:
            d.rectangle(r["swap_bbox"], outline=(60, 140, 255), width=2)
        d.rectangle([0, 0, img.width, 13], fill=(0, 0, 0))
        d.text((3, 1), f"idx={r['idx']} IoU(orig,swap)={r.get('iou_origpred_swappred')}",
               fill=(255, 255, 0))
        img.save(rev / f"e2_{r['idx']:05d}.png")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[done] {OUT_DIR/'e2_swap.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
