#!/usr/bin/env python
"""05 生成冒烟用的合成图与 ms-swift grounding 数据。

要点（对齐 ms-swift grounding「方案二」）:
  - objects.bbox 填**原图像素 xyxy**，Swift 负责按模型归一到 0-1000
  - messages 里用 <bbox> / <ref-object> 占位符，assistant 内容写成 QWENVL_BBOX_FORMAT='new'
    风格的 {"bbox_2d": <bbox>, "label": "..."}
  - 图片给绝对路径
产出:
  data/smoke/img_landscape.png (640x360, 横版)
  data/smoke/img_portrait.png  (360x640, 竖版)
  data/smoke/train.jsonl (8 条) / data/smoke/test.jsonl (2 条) / data/smoke/meta.json
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "smoke"
DATA.mkdir(parents=True, exist_ok=True)


def make_landscape(path: Path) -> dict:
    w, h = 640, 360
    img = Image.new("RGB", (w, h), (238, 238, 238))
    d = ImageDraw.Draw(img)
    red = (120, 80, 240, 200)
    d.rectangle(red, fill=(200, 40, 40))
    d.ellipse((380, 140, 500, 260), fill=(40, 80, 200))
    img.save(path)
    return {
        "image": str(path),
        "width": w,
        "height": h,
        "objects": [
            {"expr": "red rectangle", "box": list(red)},
            {"expr": "blue circle", "box": [380, 140, 500, 260]},
        ],
    }


def make_portrait(path: Path) -> dict:
    w, h = 360, 640
    img = Image.new("RGB", (w, h), (245, 245, 245))
    d = ImageDraw.Draw(img)
    green = (60, 400, 160, 520)
    d.rectangle(green, fill=(40, 160, 80))
    d.ellipse((210, 100, 310, 200), fill=(220, 190, 40))
    img.save(path)
    return {
        "image": str(path),
        "width": w,
        "height": h,
        "objects": [
            {"expr": "green rectangle", "box": list(green)},
            {"expr": "yellow circle", "box": [210, 100, 310, 200]},
        ],
    }


def to_sample(meta: dict, obj: dict) -> dict:
    return {
        "messages": [
            {"role": "user", "content": "<image>Locate the <ref-object> in the image."},
            {
                "role": "assistant",
                "content": '[{"bbox_2d": <bbox>, "label": "%s"}]' % obj["expr"],
            },
        ],
        "images": [meta["image"]],
        "objects": {"ref": [obj["expr"]], "bbox": [obj["box"]]},
    }


def main() -> None:
    metas = [
        make_landscape(DATA / "img_landscape.png"),
        make_portrait(DATA / "img_portrait.png"),
    ]

    train, test = [], []
    for meta in metas:
        for obj in meta["objects"]:
            sample = to_sample(meta, obj)
            train.append(sample)          # 每个目标 2 条
            train.append(dict(sample))    # 复制成 4 条/图，共 8 条
        test.append(to_sample(meta, meta["objects"][0]))

    for name, rows in (("train.jsonl", train), ("test.jsonl", test)):
        with (DATA / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (DATA / "meta.json").write_text(
        json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] train={len(train)} test={len(test)}")
    print(json.dumps(train[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
