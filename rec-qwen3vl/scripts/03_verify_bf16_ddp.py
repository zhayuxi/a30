#!/usr/bin/env python
"""03 四卡 BF16 + NCCL all_reduce 验收。

用法:
  EXPECT_CUDA=12.6 torchrun --nproc_per_node=4 scripts/03_verify_bf16_ddp.py
"""
import json
import os
import sys

import torch
import torch.distributed as dist


def main() -> None:
    expect_cuda = os.environ.get("EXPECT_CUDA", "12.6")
    out_path = os.environ.get(
        "OUTPUT", os.path.expanduser("~/rec-qwen3vl/logs/03_ddp_bf16.json")
    )

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)

    info = {
        "rank": rank,
        "local_rank": local,
        "world_size": world,
        "device_name": torch.cuda.get_device_name(local),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_expected": expect_cuda,
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "nccl_version": ".".join(str(v) for v in torch.cuda.nccl.version()),
    }

    # BF16 计算：4096^2 矩阵乘，检查数值有限
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    c = a @ b
    info["bf16_matmul_finite"] = bool(torch.isfinite(c).all().item())

    # NCCL 集合通信：每个 rank 贡献 rank+1，SUM 应等于 world*(world+1)/2
    t = torch.full((4,), float(rank + 1), device=dev, dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    expected_sum = float(world * (world + 1) / 2)
    info["allreduce_ok"] = bool(torch.allclose(t, torch.full_like(t, expected_sum)))
    info["allreduce_value"] = float(t[0].item())

    torch.cuda.synchronize()
    info["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(dev) / 1024**3, 3)

    # 注意：all_gather_object 的输出列表必须在所有 rank 上都分配
    gathered = [None] * world
    dist.all_gather_object(gathered, info)

    if rank == 0:
        ok = all(
            r["bf16_supported"] and r["bf16_matmul_finite"] and r["allreduce_ok"]
            for r in gathered
        )
        cuda_ok = all(r["torch_cuda"] == expect_cuda for r in gathered)
        summary = {"expect_cuda": expect_cuda, "cuda_match": cuda_ok, "all_ok": ok,
                   "world_size": world, "ranks": gathered}
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if not (ok and cuda_ok):
            print("[FAIL] 验收未通过", flush=True)
            dist.destroy_process_group()
            sys.exit(1)
        print("[PASS] 四卡 BF16 + NCCL 正常", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
