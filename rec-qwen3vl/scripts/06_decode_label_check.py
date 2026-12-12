#!/usr/bin/env python
"""06 训练标签归一化抽查：确认 bbox 只被归一化一次。

做法：取 train.jsonl 第一条，走 Swift 的 template 编码后解码 labels，
把解码出的框与 round(px / W * 1000) 对比（容差 2）。
若 Swift 又对已归一化坐标归一化一次，数值会明显偏离（通常差一个量级）。
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QWENVL_BBOX_FORMAT", "new")

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = os.environ.get("MODEL_DIR", str(ROOT / "models" / "Qwen3-VL-4B-Instruct"))
DATA = ROOT / "data" / "smoke"
LOG = ROOT / "logs" / "06_label_decode.txt"
TOL = 2


def main() -> int:
    from swift.llm import get_model_tokenizer, get_template

    meta = {Path(m["image"]).name: m for m in json.loads((DATA / "meta.json").read_text())}
    row = json.loads((DATA / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])

    img_name = Path(row["images"][0]).name
    w, h = meta[img_name]["width"], meta[img_name]["height"]
    px = row["objects"]["bbox"][0]
    expect = [round(px[0] / w * 1000), round(px[1] / h * 1000),
              round(px[2] / w * 1000), round(px[3] / h * 1000)]

    _, tokenizer = get_model_tokenizer(MODEL_DIR, load_model=False)
    template = get_template(tokenizer.model_meta.template, tokenizer)
    template.set_mode("train")
    encoded = template.encode(row, return_template_inputs=True)

    decoded = template.safe_decode(encoded["labels"])
    # safe_decode 会把被屏蔽的 token 渲染成 "[-100 * 239]" 这类标记，
    # 先把这些标记剔除，避免把其中的数字误当作坐标
    cleaned = re.sub(r"\[-100 \* \d+\]", "", decoded)
    got = []
    for pat in (
        r'"bbox_2d"\s*:\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]',
        r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\]",
        r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*,\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
    ):
        m = re.search(pat, cleaned)
        if m:
            got = [int(g) for g in m.groups()]
            break

    lines = [
        f"model      : {MODEL_DIR}",
        f"image      : {row['images'][0]} ({w}x{h})",
        f"pixel xyxy : {px}",
        f"expect x1000: {expect}",
        f"decoded bbox: {got}",
        f"tolerance  : {TOL}",
        "--- decoded labels ---",
        decoded,
    ]
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6]))

    if len(got) != 4:
        print("[FAIL] 解码结果里找不到 4 个坐标数字")
        return 1
    diffs = [abs(a - b) for a, b in zip(got, expect)]
    if max(diffs) > TOL:
        print(f"[FAIL] 坐标偏差过大 {diffs}（疑似重复归一化或未归一化）")
        return 1
    print(f"[PASS] 偏差 {diffs} <= {TOL}，归一化只做了一次")
    return 0


if __name__ == "__main__":
    sys.exit(main())
