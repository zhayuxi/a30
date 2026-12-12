#!/usr/bin/env python
"""28 抽样复核出图：单张大图，GT 绿 / 预测红 / 候选实例蓝。"""
import json
from pathlib import Path

from PIL import Image, ImageDraw

OUT_DIR = Path("/home/zyx/rec_qwen3vl_val/analysis")
REVIEW = OUT_DIR / "review"
REVIEW.mkdir(parents=True, exist_ok=True)


def draw_one(rec: dict) -> Path:
    img = Image.open(rec["image_path"]).convert("RGB")
    d = ImageDraw.Draw(img)
    gt = rec["gt_bbox"]
    d.rectangle(gt, outline=(0, 200, 0), width=3)
    d.text((gt[0] + 3, max(0, gt[1] - 11)), "GT", fill=(0, 255, 0))

    pred = rec.get("pred_bbox")
    if pred:
        d.rectangle(pred, outline=(255, 0, 0), width=3)
        d.text((pred[0] + 3, max(0, pred[1] - 11)), "PRED", fill=(255, 60, 60))

    # 候选实例：画与预测最像的前 3 个（或与 GT 高重叠的）
    for dist in (rec.get("distractor_extra") or [])[:3]:
        bb = dist["bbox"]
        d.rectangle(bb, outline=(40, 120, 255), width=2)
        d.text((bb[0] + 3, max(0, bb[1] - 11)),
               f"#{dist['ann_id']}", fill=(80, 160, 255))

    geo = rec.get("geometry") or {}
    head = (f"idx={rec['idx']} {rec['bucket']} "
            f"cov={geo.get('coverage')} ar={geo.get('area_ratio')} IoU={rec['iou']}")
    d.rectangle([0, 0, img.width, 13], fill=(0, 0, 0))
    d.text((3, 1), head, fill=(255, 255, 0))

    name = f"{rec.get('review_group','NA')}_{rec.get('slot','NA')}_{rec['idx']:05d}.png"
    path = REVIEW / name
    img.save(path)
    return path


def main() -> None:
    samples = json.loads((OUT_DIR / "review_samples.json").read_text(encoding="utf-8"))
    # 把 record 里的 distractor 包成 distractor_extra 以便画蓝框
    for s in samples:
        extra = []
        if s.get("distractor"):
            extra.append(s["distractor"])
        s["distractor_extra"] = extra
    paths = [draw_one(s) for s in samples]
    print(f"[done] 出图 {len(paths)} 张 -> {REVIEW}")
    for p in paths[:6]:
        print("   ", p.name)


if __name__ == "__main__":
    main()
