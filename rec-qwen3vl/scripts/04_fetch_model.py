#!/usr/bin/env python
"""04 以固定 revision 下载 Qwen3-VL-4B-Instruct 到本地快照。

官方 huggingface.co 在本机不可达，默认走 hf-mirror.com。
之后单卡推理 / 训练 / adapter 回载三处都指向这个本地目录，避免版本漂移。
"""
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import model_info, snapshot_download  # noqa: E402

REPO_ID = "Qwen/Qwen3-VL-4B-Instruct"
ROOT = Path(os.path.expanduser("~/rec-qwen3vl"))
DEST = ROOT / "models" / "Qwen3-VL-4B-Instruct"
REV_FILE = ROOT / "models" / "MODEL_REVISION.txt"


def main() -> None:
    info = model_info(REPO_ID, revision="main")
    sha = info.sha
    print(f"[info] {REPO_ID}@main -> {sha}", flush=True)

    DEST.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        revision=sha,
        local_dir=str(DEST),
        max_workers=8,
    )
    REV_FILE.write_text(f"{REPO_ID}\n{sha}\nrepo={os.environ['HF_ENDPOINT']}\n", encoding="utf-8")
    print(f"[done] snapshot: {path}", flush=True)
    print(f"[done] revision recorded in {REV_FILE}", flush=True)


if __name__ == "__main__":
    main()
