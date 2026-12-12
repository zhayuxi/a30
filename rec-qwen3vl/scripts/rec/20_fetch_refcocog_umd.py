#!/usr/bin/env python
"""20 下载 RefCOCOg-UMD（标注 + COCO2014 图像 tar.zst 分片）。

数据源：huuthientran/RefCOCOg-wImages
  - 标注来自 jxu124/refcocog rev=55319436ad54b9480cefda6b9d64397de92456dd（UMD 划分）
  - 本仓库 revision 固定 110ae9fe3219819c750d9c68a997b2bf28191790
  - val = 2,573 refs / 4,896 expressions

落盘：/farm/zyx/refcocog-umd/{data,images,...}
"""
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download  # noqa: E402

REPO_ID = "huuthientran/RefCOCOg-wImages"
REVISION = "110ae9fe3219819c750d9c68a997b2bf28191790"
DEST = Path(os.environ.get("REC_DATA_ROOT", "/farm/zyx/refcocog-umd"))


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"[info] {REPO_ID}@{REVISION} -> {DEST}", flush=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=str(DEST),
        max_workers=8,
    )
    (DEST / "SOURCE.txt").write_text(
        f"{REPO_ID}\nrevision={REVISION}\nendpoint={os.environ['HF_ENDPOINT']}\n",
        encoding="utf-8",
    )
    print(f"[done] snapshot at {path}", flush=True)


if __name__ == "__main__":
    main()
