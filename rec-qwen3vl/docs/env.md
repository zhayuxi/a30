# REC 冒烟环境记录（Qwen3-VL-4B / 4×A30）

生成时间：2026-12-11
负责人环境：`rec-qwen3vl`（Miniforge，`/home/zyx/miniforge3`）
项目根：`/home/zyx/rec-qwen3vl`

## 1. 系统与硬件（实测）

| 项 | 值 |
| --- | --- |
| 架构 | `x86_64`，内核 `5.15.0-204-generic` |
| glibc | `glibc 2.35`（满足 manylinux_2_28 wheel 的 ≥2.28 要求） |
| CPU / 内存 | 48 核 / 377 GiB |
| GPU | 4 × `NVIDIA A30` 24576 MiB，全部可见且空闲 |
| 驱动 | `535.309.01`（driver 侧最高 CUDA 12.2） |
| 卡间拓扑 | 无 NVLink；GPU0/1 同 NUMA(0)，GPU2/3 同 NUMA(1)，跨组走 SYS |
| `/home` 可用空间 | 147 GiB（挂载点已用 96%，后续接 RefCOCOg 需先清理） |
| 系统 CUDA Toolkit | `/usr/local/cuda-11.7`（**与 wheel 选择无关**，未做任何改动） |

## 2. 网络与镜像

官方源全部不可达（`pypi.org` / `download.pytorch.org` / `github.com` / `huggingface.co` 均超时）。
实际使用：

| 用途 | 地址 |
| --- | --- |
| conda 包 | `https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud`（写入 `~/.condarc`） |
| PyPI | `https://pypi.tuna.tsinghua.edu.cn/simple`（写入 `~/.config/pip/pip.conf`） |
| PyTorch wheel | **`https://mirrors.nju.edu.cn/pytorch/whl/cu126`** |
| Model 权重 | `https://hf-mirror.com` |

Miniforge 安装包取自 `https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-x86_64.sh`。

## 3. 版本

| 组件 | 版本 |
| --- | --- |
| conda | 26.9.4 |
| Python | 3.10.22 |
| **torch** | **2.8.0+cu126**（`torch.version.cuda == 12.6`） |
| **torchvision** | **0.23.0+cu126** |
| transformers | 4.57.6 |
| ms-swift | 3.11.3 |
| qwen-vl-utils | 0.0.14 |
| pycocotools | 2.0.11 |
| peft / trl / datasets | 0.18.1 / 0.24.0 / 3.6.0 |
| accelerate | 1.15.0 |
| NCCL / cuDNN | 2.27.3 / 9.10.2 |

`python -m pip check` → `No broken requirements found.`

**CUDA 分支说明**：驱动 535.309.01 低于 cu126 推荐的 560.35.05，但高于 525.60.13，
依据「实际 BF16 运算 + 四卡 NCCL」实测通过，故**保留 cu126，未退到 cu118**。

## 4. 模型

| 项 | 值 |
| --- | --- |
| repo | `Qwen/Qwen3-VL-4B-Instruct` |
| **revision** | **`ebb281ec70b05090aa6165b016eac8ec08e71b17`** |
| 本地快照 | `/home/zyx/rec-qwen3vl/models/Qwen3-VL-4B-Instruct` |
| 下载通道 | `hf-mirror.com`，14 个文件 |

单卡推理、训练、adapter 回载三处均使用该同一本地快照。

## 5. 验收一：四卡 BF16 + NCCL

```bash
cd ~/rec-qwen3vl
EXPECT_CUDA=12.6 ~/miniforge3/envs/rec-qwen3vl/bin/torchrun \
  --master_port=29512 --nproc_per_node=4 scripts/03_verify_bf16_ddp.py
```

结果（`logs/03_ddp_bf16.json`）：

- 4 个 rank 全部：`bf16_supported=true`、`bf16_matmul_finite=true`
- `all_reduce` 结果 `10.0`（= 1+2+3+4），四卡一致
- `torch 2.8.0+cu126`，`torch_cuda 12.6`，NCCL 2.27.3
- 结论：**PASS**

## 6. 验收二：单卡定位推理

```bash
cd ~/rec-qwen3vl
GPU=0 ~/miniforge3/envs/rec-qwen3vl/bin/python scripts/07_infer_single.py
```

- 模型：bf16 + `attn_implementation="sdpa"`，`do_sample=False`
- 输入：`data/smoke/img_landscape.png`（640×360 非正方形），表达 "red rectangle"
- 原始输出：```` ```json [{"bbox_2d": [180, 210, 380, 560], "label": "red rectangle"}] ``` ````
- 还原像素框：`[115.2, 75.6, 243.2, 201.6]`，真值 `[120, 80, 240, 200]` → **IoU ≈ 0.89**
- 视觉 token：**220**（≤ 512 上限）
- 产出：`outputs/smoke/infer_raw.txt`、`outputs/smoke/infer_box.png`、`outputs/smoke/infer_meta.json`
- 结论：**PASS**

## 7. 训练标签归一化抽查

```bash
~/miniforge3/envs/rec-qwen3vl/bin/python scripts/06_decode_label_check.py
```

Swift 编码后解码 assistant 标签：

```
[{"bbox_2d": [188, 222, 375, 556], "label": "red rectangle"}]
```

原图 640×360、像素框 `[120, 80, 240, 200]` → 期望 `[188, 222, 375, 556]`，偏差 `[0,0,0,0]`。
**确认 bbox 只归一化一次**。结论：**PASS**

## 8. 验收三：四卡 DDP LoRA 8 步

```bash
cd ~/rec-qwen3vl
bash scripts/08_train_smoke.sh
```

配置：`--train_type lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear`，
`--freeze_vit true --freeze_aligner true`，`--per_device_train_batch_size 1`，
`--gradient_accumulation_steps 1`，`--max_steps 8`，`--attn_impl sdpa`，
`--torch_dtype bfloat16`，`IMAGE_MAX_TOKEN_NUM=512`，`QWENVL_BBOX_FORMAT=new`，
`NPROC_PER_NODE=4`，数据 `data/smoke/train.jsonl`（8 条）。

| step | loss | grad_norm | token_acc |
| --- | --- | --- | --- |
| 1 | 1.3361 | 11.43 | 0.750 |
| 2 | 0.7573 | 8.565 | 0.777 |
| 3 | 0.4863 | 1.780 | 0.811 |
| 4 | 0.4033 | 1.292 | 0.851 |
| 5 | 0.3451 | 1.611 | 0.878 |
| 6 | 0.3834 | 3.226 | 0.851 |
| 7 | 0.3364 | 1.768 | 0.865 |
| 8 | 0.3199 | 1.214 | 0.892 |

- `train_loss` = 0.5460，`train_runtime` = 7.59 s，约 1.14 iter/s，8 步全跑完，loss 与 grad_norm 均有限
- **每卡实测峰值显存（`nvidia-smi` 采样，`logs/mem.csv`）：GPU0–3 均为 11050 MiB（10.79 GiB）**
- Trainer 统计 `memory(GiB)` = 10.39
- checkpoint：`outputs/smoke_lora/v0-20261211-185242/checkpoint-8`
- 结论：**PASS**

## 9. adapter 回载

```bash
cd ~/rec-qwen3vl
bash scripts/09_verify_adapter.sh
```

`swift infer --adapters <checkpoint-8> --val_dataset data/smoke/test.jsonl --infer_backend pt --temperature 0`

| 样本 | 预测 bbox_2d | 真值像素 | 期望 x1000 | 还原后 IoU |
| --- | --- | --- | --- | --- |
| 横版红块 | `[184, 214, 378, 556]` | `[120,80,240,200]` | `[188,222,375,556]` | ≈0.94 |
| 竖版绿块 | `[156, 618, 444, 810]` | `[60,400,160,520]` | `[167,625,444,813]` | ≈0.91 |

预测结果：`outputs/smoke_lora/*/checkpoint-8/infer_result/*.jsonl`
结论：**PASS（adapter 可重新加载并推理）**

## 10. 复现命令

```bash
# 环境
source ~/miniforge3/etc/profile.d/conda.sh && conda activate rec-qwen3vl

cd ~/rec-qwen3vl
bash scripts/00_check_server.sh
bash scripts/01_install_miniforge.sh
bash scripts/02_install_env.sh

EXPECT_CUDA=12.6 ~/miniforge3/envs/rec-qwen3vl/bin/torchrun \
  --nproc_per_node=4 scripts/03_verify_bf16_ddp.py

HF_ENDPOINT=https://hf-mirror.com ~/miniforge3/envs/rec-qwen3vl/bin/python scripts/04_fetch_model.py
~/miniforge3/envs/rec-qwen3vl/bin/python scripts/05_make_smoke_data.py
~/miniforge3/envs/rec-qwen3vl/bin/python scripts/06_decode_label_check.py
GPU=0 ~/miniforge3/envs/rec-qwen3vl/bin/python scripts/07_infer_single.py
bash scripts/08_train_smoke.sh
bash scripts/09_verify_adapter.sh
bash scripts/10_export_records.sh
```

锁定文件：`environment.yml`、`requirements.lock.txt`、`logs/pip_freeze.txt`、`logs/10_versions.txt`。

## 11. 已知事项 / 下一步

- `decord` 未安装（swift 提示），仅视频读取路径需要；单图 REC 不受影响。
- DDP 出现 `find_unused_parameters=True` 但未发现未使用参数的提示，属正常噪声（冻结 ViT/aligner 后无梯度分支）。
- `/home` 仅剩 147 GiB，接入 RefCOCOg-UMD（COCO 图像 + UMD 标注，数十 GB）前需先清理空间。
- 正式训练（RefCOCOg-UMD）**未启动**，待数据清单就绪后另行开始；届时需重新评估 `IMAGE_MAX_TOKEN_NUM`
  与每卡 batch（当前峰值 10.8 GiB / 24 GiB，还有较大余量）。
