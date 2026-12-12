#!/usr/bin/env python
"""24 单卡分片推理（可断点续跑）。

分片规则：全局 idx % num_shards == shard，保证任何一次重跑落到同一分片。
续跑：启动时读取已有 jsonl 的 (image_id, ref_id, sent_id)，已完成的直接跳过；
      每条结果立即 append + flush，进程被杀也只丢最后一条。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rec_utils import denorm, iou, load_samples, parse_bbox_norm, sample_key  # noqa: E402

MODEL_DIR = os.environ.get(
    "REC_MODEL_DIR", "/home/zyx/rec-qwen3vl/models/Qwen3-VL-4B-Instruct"
)
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", "1048576"))
MIN_PIXELS = int(os.environ.get("MIN_PIXELS", "4096"))


def build_prompt(expr: str) -> str:
    return f"Locate the {expr} in the image. Output its bbox_2d."


def load_done(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(sample_key(json.loads(line)))
            except Exception:  # noqa: BLE001
                continue
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--samples", default="/home/zyx/rec_qwen3vl_val/val_samples.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    rows = load_samples(args.samples)
    shard_rows = [r for r in rows if r["idx"] % args.num_shards == args.shard]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path)
    pending = [r for r in shard_rows if sample_key(r) not in done]
    if args.limit:
        pending = pending[: args.limit]
    print(f"[shard{args.shard}] 分片 {len(shard_rows)} 条，已完成 {len(shard_rows) - len(pending)}，"
          f"待处理 {len(pending)}", flush=True)
    if not pending:
        return 0

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    processor.tokenizer.padding_side = "left"
    try:
        processor.image_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 设置 max_pixels 失败: {exc}", flush=True)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": f"cuda:{args.gpu}"},
    )
    model.eval()
    merge = int(getattr(processor.image_processor, "merge_size", 2))
    print(f"[shard{args.shard}] model loaded on cuda:{args.gpu}, "
          f"size={processor.image_processor.size}", flush=True)

    # 按图像面积排序，减小 batch 内 padding
    pending.sort(key=lambda r: r["width"] * r["height"])

    t_start = time.time()
    n_done = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        for i in range(0, len(pending), args.batch_size):
            batch = pending[i: i + args.batch_size]
            convs = [[{"role": "user", "content": [
                {"type": "image", "image": r["image_path"]},
                {"type": "text", "text": build_prompt(r["expression"])},
            ]}] for r in batch]
            inputs = processor.apply_chat_template(
                convs, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", padding=True,
            ).to(model.device)

            grid = inputs.get("image_grid_thw")
            v_tokens = ([int(t * gh * gw) // (merge ** 2) for t, gh, gw in grid.tolist()]
                        if grid is not None else [0] * len(batch))

            t0 = time.time()
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=False)
            gen_ids = gen[:, inputs["input_ids"].shape[1]:]
            texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
            dt = time.time() - t0

            for row, text, vt in zip(batch, texts, v_tokens):
                box_norm, status = parse_bbox_norm(text)
                w, h = row["width"], row["height"]
                pred_px = denorm(box_norm, w, h) if status == "ok" else None
                rec = {
                    "idx": row["idx"],
                    "image_id": row["image_id"],
                    "ref_id": row["ref_id"],
                    "sent_id": row["sent_id"],
                    "expression": row["expression"],
                    "image_path": row["image_path"],
                    "width": w,
                    "height": h,
                    "visual_tokens": vt,
                    "raw_output": text,
                    "parse_status": status,
                    "pred_bbox_norm": box_norm,
                    "pred_bbox": pred_px,
                    "gt_bbox": row["gt_bbox"],
                    "iou": round(iou(pred_px, row["gt_bbox"]), 4) if pred_px else 0.0,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            n_done += len(batch)
            elapsed = time.time() - t_start
            rate = n_done / elapsed if elapsed > 0 else 0
            eta = (len(pending) - n_done) / rate if rate > 0 else 0
            print(f"[shard{args.shard}] {n_done}/{len(pending)} "
                  f"({rate:.2f} sample/s, batch {dt:.2f}s, ETA {eta/60:.1f} min)",
                  flush=True)

    print(f"[shard{args.shard}] DONE {n_done} 条 -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
