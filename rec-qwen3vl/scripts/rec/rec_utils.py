"""REC 评测公共工具：解析 bbox、坐标还原、IoU、读取样本。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BBox = List[float]

# Qwen3-VL cookbook 风格 bbox_2d / 通用 4 元组 / legacy <|box_start|> 风格
_PAT_JSON = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*'
    r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)
_PAT_LIST = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)
_PAT_LEGACY = re.compile(
    r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*,\s*"
    r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
)


def parse_bbox_norm(text: str) -> Tuple[Optional[BBox], str]:
    """解析 0-1000 归一化坐标框，返回 (box, status)。

    status: ok / empty / unparsable / out_of_range
    """
    if not text or not text.strip():
        return None, "empty"
    for pat in (_PAT_JSON, _PAT_LIST, _PAT_LEGACY):
        m = pat.search(text)
        if not m:
            continue
        box = [float(g) for g in m.groups()]
        if any(v < -1 or v > 1001 for v in box):
            return box, "out_of_range"
        if box[2] <= box[0] or box[3] <= box[1]:
            return box, "out_of_range"
        return box, "ok"
    return None, "unparsable"


def denorm(box: BBox, w: int, h: int) -> BBox:
    """0-1000 -> 原图像素。x 除以宽、y 除以高，必须分别计算。"""
    return [box[0] / 1000 * w, box[1] / 1000 * h, box[2] / 1000 * w, box[3] / 1000 * h]


def iou(a: BBox, b: BBox) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_samples(path: str | Path) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_key(row: Dict) -> str:
    return f"{row['image_id']}|{row['ref_id']}|{row['sent_id']}"
