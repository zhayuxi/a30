# rec-qwen3vl

在 4×NVIDIA A30（24 GB）上，用 ms-swift 对 `Qwen/Qwen3-VL-4B-Instruct` 做 REC（指代目标定位）
的 LoRA SFT 环境与冒烟验证。

## 环境激活

```bash
~/miniforge3/bin/conda activate rec-qwen3vl
# 或（未执行 conda init 时）
source ~/miniforge3/etc/profile.d/conda.sh && conda activate rec-qwen3vl
```

## 关键约束（本机实测）

| 项 | 值 |
| --- | --- |
| 架构 | x86_64 |
| glibc | 2.35（≥ 2.28，满足 manylinux_2_28 wheel） |
| 驱动 | 535.309.01（driver 侧最高 CUDA 12.2） |
| 显卡 | 4×A30 24576 MiB，可用；无 NVLink（0/1 同 NUMA，2/3 同 NUMA） |
| 外网 | 官方源不可达，走清华 / NJU / hf-mirror 镜像 |

## 脚本顺序

| 脚本 | 作用 |
| --- | --- |
| `scripts/00_check_server.sh` | 架构 / glibc / 驱动 / 四卡 / 磁盘 / 网络体检 |
| `scripts/01_install_miniforge.sh` | 用户目录安装 Miniforge |
| `scripts/02_install_env.sh` | 建环境；先装 torch+cu126，再装模型依赖；pip check |
| `scripts/03_verify_bf16_ddp.py` | 四卡 BF16 matmul + NCCL all_reduce 验收 |
| `scripts/04_fetch_model.py` | 固定 revision 下载模型到 `models/` |
| `scripts/05_make_smoke_data.py` | 合成横竖两张图 + `train.jsonl` / `test.jsonl` |
| `scripts/06_decode_label_check.py` | 抽查训练标签，确认 bbox 只归一化一次 |
| `scripts/07_infer_single.py` | 单卡定位推理，输出 `bbox_2d` + 叠框图 |
| `scripts/08_train_smoke.sh` | 四卡 DDP LoRA，8 个 optimizer step |
| `scripts/09_verify_adapter.sh` | `swift infer` 回载 adapter 并校验输出 |
| `scripts/10_export_records.sh` | 导出 `environment.yml` / `requirements.lock.txt` / 版本清单 |

## 关键约定

- **bbox 格式**：`QWENVL_BBOX_FORMAT=new`，模型输出 `{"bbox_2d": [x1,y1,x2,y2], "label": ...}`，
  坐标为 0–1000 归一化；像素还原时 `x/1000*W`、`y/1000*H` 分开计算。
- **视觉 token**：`IMAGE_MAX_TOKEN_NUM=512` 是**上限**，小图少于 512 属正常。
- **模型快照**：单卡推理 / 训练 / adapter 回载共用 `models/Qwen3-VL-4B-Instruct`，
  revision 记录在 `models/MODEL_REVISION.txt`。
- **不启用**：FlashAttention（首轮用 `sdpa`）、cuda-compat 注入、DeepSpeed。

## 范围

本轮只做冒烟链路：四卡 BF16/NCCL → 单卡产出合法框 → 四卡 LoRA 8 step → adapter 回载。
RefCOCOg-UMD 的正式训练待数据清单就绪后另起。
