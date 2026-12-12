#!/usr/bin/env bash
# 02 创建环境并安装依赖：先 PyTorch（cu126），再模型依赖
# 镜像说明：
#   conda  -> 清华 conda-forge 镜像（见 ~/.condarc）
#   pip    -> 清华 PyPI 镜像（见 ~/.config/pip/pip.conf）
#   torch  -> NJU 的 download.pytorch.org 镜像（官方源本机不可达）
set -euo pipefail

PY=${PY:-$HOME/miniforge3/envs/rec-qwen3vl/bin/python}
LOG=$HOME/rec-qwen3vl/logs
mkdir -p "$LOG"

# --- 环境 ---
if [ ! -x "$PY" ]; then
  "$HOME/miniforge3/bin/conda" create -n rec-qwen3vl python=3.10 pip -y
fi
"$PY" -V

# --- 第一步：PyTorch（本机驱动 535.309.01 落在 525.60.13 <= drv < 560.35.05，先试 cu126）---
# 用 +cu126 本地版本号锁定，确保不会解析到 PyPI 上的 cu128 构建
"$PY" -m pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 \
  --extra-index-url https://mirrors.nju.edu.cn/pytorch/whl/cu126 2>&1 | tee "$LOG/03_install_torch.log"

# --- 第二步：模型依赖 ---
"$PY" -m pip install \
  transformers==4.57.6 \
  qwen-vl-utils==0.0.14 \
  ms-swift==3.11.3 \
  pycocotools 2>&1 | tee "$LOG/04_install_model_deps.log"

# --- 第三步：一致性检查与锁定 ---
"$PY" -m pip check 2>&1 | tee "$LOG/04_pip_check.log"
"$PY" -m pip freeze > "$HOME/rec-qwen3vl/logs/pip_freeze.txt"
echo "[done] 依赖安装完成"
