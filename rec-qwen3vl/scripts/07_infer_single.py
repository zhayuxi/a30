#!/usr/bin/env python
"""07 单卡定位推理：本地图 + 一句指代表达 -> bbox_2d，存原始输出与叠框图。

- bf16 + sdpa，do_sample=False（贪心，可复现）
- 用非正方形图检查坐标还原（x/W、y/H 必须分开算）
- 同时报告视觉 token 数与 IMAGE_MAX_TOKEN_NUM=512 上限的关系（小图少于 512 属正常）
"""
import json
import os
import re
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = os.environ.get("MODEL_DIR", str(ROOT / "models" / "Qwen3-VL-4B-Instruct"))
GPU = os.environ.get("GPU", "0")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "64"))
OUT_DIR = ROOT / "outputs" / "smoke"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_bbox(text: str):
    """从自由文本里取 4 个 0-1000 的坐标。优先按 bbox_2d 解析。"""
    for pat in (r'"bbox_2d"\s*:\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]',
                r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]",
                r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*,\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)"):
        m = re.search(pat, text)
        if m:
            return [int(g) for g in m.groups()]
    return None


def main() -> int:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    meta = json.loads((ROOT / "data" / "smoke" / "meta.json").read_text(encoding="utf-8"))[0]
    image_path = meta["image"]
    expr = meta["objects"][0]["expr"]
    w, h = meta["width"], meta["height"]

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": f"cuda:{GPU}"},
    )
    model.eval()

    prompt = f"Locate the {expr} in the image. Output its bbox_2d."
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image_path},
        {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)

    merge = getattr(processor.image_processor, "merge_size", 2)
    v_tokens = 0
    if "image_grid_thw" in inputs:
        grid = inputs["image_grid_thw"]
        for t, gh, gw in grid.tolist():
            v_tokens += int(t * gh * gw) // (int(merge) ** 2)

    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    new_ids = gen[0][inputs["input_ids"].shape[1]:]
    text = processor.decode(new_ids, skip_special_tokens=True)
    box_norm = parse_bbox(text)

    result = {
        "model": MODEL_DIR,
        "gpu": GPU,
        "image": image_path,
        "image_size": [w, h],
        "prompt": prompt,
        "raw_output": text,
        "bbox_2d_norm": box_norm,
        "visual_tokens": v_tokens,
        "image_max_token_num": 512,
    }

    (OUT_DIR / "infer_raw.txt").write_text(text, encoding="utf-8")

    ok = False
    if box_norm:
        x1 = box_norm[0] / 1000 * w
        y1 = box_norm[1] / 1000 * h
        x2 = box_norm[2] / 1000 * w
        y2 = box_norm[3] / 1000 * h
        result["bbox_2d_pixel"] = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
        in_range = all(0 <= v <= 1000 for v in box_norm)
        positive = (x2 - x1) > 1 and (y2 - y1) > 1
        inside = x1 >= 0 and y1 >= 0 and x2 <= w and y2 <= h
        ok = bool(in_range and positive and inside)
        result["checks"] = {"in_0_1000": in_range, "positive_area": positive, "inside_image": inside}

        img = Image.open(image_path).convert("RGB")
        d = ImageDraw.Draw(img)
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=4)
        img.save(OUT_DIR / "infer_box.png")

    (OUT_DIR / "infer_meta.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("[PASS] 单卡定位出合法框" if ok else "[FAIL] 未得到合法框")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
