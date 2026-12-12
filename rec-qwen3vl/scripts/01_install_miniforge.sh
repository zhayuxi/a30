#!/usr/bin/env bash
# 01 在用户目录安装 Miniforge（不触碰系统 Python / 驱动 / 系统 CUDA）
# 官方源 github.com 在本机不可达，改用清华镜像的 github-release
set -euo pipefail

CONDA_ROOT=${CONDA_ROOT:-$HOME/miniforge3}
MIRROR=${MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease}
INSTALLER=$HOME/rec-qwen3vl/logs/Miniforge3-Linux-x86_64.sh

mkdir -p "$(dirname "$INSTALLER")"
if [ -x "$CONDA_ROOT/bin/conda" ]; then
  echo "[skip] conda 已存在: $($CONDA_ROOT/bin/conda --version)"
  exit 0
fi

curl -L --max-time 900 -o "$INSTALLER" "$MIRROR/Miniforge3-Linux-x86_64.sh"
ls -lh "$INSTALLER"
bash "$INSTALLER" -b -p "$CONDA_ROOT"
"$CONDA_ROOT/bin/conda" --version
