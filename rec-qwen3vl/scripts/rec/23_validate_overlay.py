#!/usr/bin/env python
"""23 真实样本叠框自检：先用少量真实图确认坐标转换正确，再放全量。

- 取若干条真实样本（默认 6 条，跨整个 val 分布）
- 同一模型/参数/提示词与全量推理完全一致
- 每张图输出 GT（绿）与预测（红）叠框，并打印归一化坐标、像素坐标、IoU
- 硬性检查：坐标在 0-1000、宽高为正、框在原图内
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rec_utils import denorm, iou, load_samples, parse_bbox_norm  # noqa: E402

MODEL_DIR = os.environ.get(
    "REC_MODEL_DIR", "/home/zyx/rec-qwen3vl/models/Qwen3-VL-4B-Instruct"
)
RUN_DIR = Path(os.environ.get("REC_RUN_DIR", "/home/zyx/rec_qwen3vl_val"))
SAMPLES = RUN_DIR / "val_samples.jsonl"
OUT_DIR = RUN_DIR / "overlay"
GPU = os.environ.get("GPU", "0")
N = int(os.environ.get("N_SAMPLES", "6"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "64"))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", "1048576"))
MIN_PIXELS = int(os.environ.get("MIN_PIXELS", "4096"))


def build_prompt(expr: str) -> str:
    return f"Locate the {expr} in the image. Output its bbox_2d."


def main() -> int:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    rows = load_samples(SAMPLES)
    picks = [rows[i] for i in sorted({0, len(rows) // 5, 2 * len(rows) // 5,
                                      3 * len(rows) // 5, 4 * len(rows) // 5,
                                      len(rows) - 1})][:N]
    print(f"[info] 总样本 {len(rows)}，抽检 {len(picks)} 条", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    try:
        processor.image_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
        print(f"[info] image_processor.size = {processor.image_processor.size}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 设置 max_pixels 失败: {exc}", flush=True)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": f"cuda:{GPU}"},
    )
    model.eval()
    merge = int(getattr(processor.image_processor, "merge_size", 2))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    bad = 0
    for row in picks:
        t0 = time.time()
        messages = [{"role": "user", "content": [
            {"type": "image", "image": row["image_path"]},
            {"type": "text", "text": build_prompt(row["expression"])},
        ]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)

        v_tokens = 0
        if "image_grid_thw" in inputs:
            for t, gh, gw in inputs["image_grid_thw"].tolist():
                v_tokens += int(t * gh * gw) // (merge ** 2)

        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        text = processor.decode(gen[0][inputs["input_ids"].shape[1]:],
                               skip_special_tokens=True)

        box_norm, status = parse_bbox_norm(text)
        w, h = row["width"], row["height"]
        rec = {
            "idx": row["idx"], "image_id": row["image_id"], "ref_id": row["ref_id"],
            "sent_id": row["sent_id"], "expression": row["expression"],
            "raw_output": text, "parse_status": status,
            "pred_bbox_norm": box_norm, "gt_bbox": row["gt_bbox"],
            "image_size": [w, h], "visual_tokens": v_tokens,
            "latency_s": round(time.time() - t0, 2),
        }
        if status == "ok":
            px = denorm(box_norm, w, h)
            rec["pred_bbox"] = px
            rec["iou"] = round(iou(px, row["gt_bbox"]), 4)
            inside = px[0] >= -2 and px[1] >= -2 and px[2] <= w + 2 and px[3] <= h + 2
            rec["inside_image"] = bool(inside)
            if not inside:
                bad += 1
        else:
            rec["pred_bbox"] = None
            rec["iou"] = 0.0

        # 叠框：GT 绿、预测红
        img = Image.open(row["image_path"]).convert("RGB")
        d = ImageDraw.Draw(img)
        g = row["gt_bbox"]
        d.rectangle([g[0], g[1], g[2], g[3]], outline=(0, 200, 0), width=3)
        if rec["pred_bbox"]:
            p = rec["pred_bbox"]
            d.rectangle([p[0], p[1], p[2], p[3]], outline=(255, 0, 0), width=3)
        d.text((4, 4), f"idx={row['idx']} IoU={rec['iou']:.3f}", fill=(255, 255, 0))
        png = OUT_DIR / f"idx{row['idx']:05d}.png"
        img.save(png)

        print(f"[{row['idx']}] {row['expression'][:52]!r}\n"
              f"     norm={box_norm} status={status} px={rec['pred_bbox']} "
              f"gt={row['gt_bbox']} IoU={rec['iou']} vt={v_tokens} -> {png.name}",
              flush=True)
        summary.append(rec)

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for r in summary if r["parse_status"] == "ok")
    mean_iou = sum(r["iou"] for r in summary) / max(1, len(summary))
    print(f"\n[summary] 解析成功 {ok}/{len(summary)}，平均 IoU {mean_iou:.3f}", flush=True)
    if bad:
        print(f"[FAIL] {bad} 条预测框超出图像范围，坐标还原有问题", flush=True)
        return 1
    if ok == 0:
        print("[FAIL] 全部解析失败，检查输出格式", flush=True)
        return 1
    print("[PASS] 叠框自检通过，坐标转换正常", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
