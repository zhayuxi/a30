#!/usr/bin/env bash
# 00 系统体检：架构 / glibc / 驱动 / 四卡 / 磁盘 / 网络
# 用法: bash scripts/00_check_server.sh [输出文件]
set -uo pipefail
OUT=${1:-$HOME/rec-qwen3vl/logs/00_check.txt}
mkdir -p "$(dirname "$OUT")"
{
  echo "=== DATE ==="; date -Is
  echo "=== ARCH ==="; uname -m; uname -r
  echo "=== GLIBC ==="; getconf GNU_LIBC_VERSION
  echo "=== CPU/MEM ==="; nproc; free -g | head -n 2
  echo "=== DISK ==="; df -h "$HOME"
  echo "=== NVIDIA-SMI ==="; nvidia-smi
  echo "=== TOPO ==="; nvidia-smi topo -m
  echo "=== PROXY ENV ==="; env | grep -i -E 'proxy|INDEX_URL' || echo none
  echo "=== NET PROBE ==="
  for u in \
    https://pypi.org/simple/ \
    https://download.pytorch.org/whl/cu126/torch/ \
    https://huggingface.co \
    https://pypi.tuna.tsinghua.edu.cn/simple/ \
    https://mirrors.nju.edu.cn/pytorch/whl/cu126/ \
    https://hf-mirror.com ; do
    printf '%-58s ' "$u"
    curl -s -o /dev/null -w '%{http_code} %{time_total}s\n' --max-time 12 "$u" || echo "FAIL"
  done
} 2>&1 | tee "$OUT"
