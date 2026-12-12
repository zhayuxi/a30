#!/usr/bin/env python
"""21 解压 images/*.tar.zst -> <REC_DATA_ROOT>/coco/train2014/。

- zstandard 流式解压 + tarfile 流式读取，不依赖系统 tar/zstd
- 幂等：同名同大小文件跳过；分片解压完写 .done 标记，可断点续跑
"""
import os
import sys
import tarfile
from pathlib import Path

import zstandard as zstd

ROOT = Path(os.environ.get("REC_DATA_ROOT", "/farm/zyx/refcocog-umd"))


def extract_one(shard: Path) -> None:
    marker = shard.with_suffix(shard.suffix + ".done")
    if marker.exists():
        print(f"[skip] {shard.name} 已解压", flush=True)
        return
    n_new = n_skip = 0
    with open(shard, "rb") as fh:
        reader = zstd.ZstdDecompressor().stream_reader(fh)
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                target = ROOT / member.name
                if target.exists() and target.stat().st_size == member.size:
                    n_skip += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(member)
                if src is None:
                    continue
                with open(target, "wb") as out:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                n_new += 1
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[done] {shard.name}: 新增 {n_new}，跳过 {n_skip}", flush=True)


def main() -> int:
    shards = sorted((ROOT / "images").glob("*.tar.zst"))
    if not shards:
        print(f"[FAIL] {ROOT}/images 下没有 tar.zst", file=sys.stderr)
        return 1
    print(f"[info] {len(shards)} 个分片 -> {ROOT}", flush=True)
    for shard in shards:
        extract_one(shard)
    total = len(list((ROOT / "coco" / "train2014").glob("*.jpg")))
    print(f"[done] coco/train2014 共 {total} 张图", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
