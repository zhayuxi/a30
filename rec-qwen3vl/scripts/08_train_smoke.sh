#!/usr/bin/env bash
# 08 四卡 DDP LoRA 冒烟：8 个 optimizer step
# 冻结视觉塔与连接层；每卡 batch 1；视觉 token 上限 512；attention 用 sdpa
set -euo pipefail

ROOT=$HOME/rec-qwen3vl
export PATH=$HOME/miniforge3/envs/rec-qwen3vl/bin:$PATH
export QWENVL_BBOX_FORMAT=new
export IMAGE_MAX_TOKEN_NUM=512
export NPROC_PER_NODE=4
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=4

cd "$ROOT"

# 后台采样每卡显存，用于记录峰值
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 2 > logs/mem.csv &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

swift sft \
  --model models/Qwen3-VL-4B-Instruct \
  --model_type qwen3_vl \
  --train_type lora \
  --target_modules all-linear \
  --lora_rank 8 \
  --lora_alpha 32 \
  --freeze_vit true \
  --freeze_aligner true \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --max_steps 8 \
  --learning_rate 1e-4 \
  --max_length 2048 \
  --gradient_checkpointing true \
  --dataset data/smoke/train.jsonl \
  --split_dataset_ratio 0 \
  --save_steps 8 \
  --save_total_limit 1 \
  --logging_steps 1 \
  --dataloader_num_workers 0 \
  --use_hf true \
  --output_dir outputs/smoke_lora 2>&1 | tee logs/08_train_smoke.log
