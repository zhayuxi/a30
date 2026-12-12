#!/usr/bin/env bash
# 10 导出可复现记录：environment.yml + 依赖锁 + 版本清单
set -euo pipefail

ROOT=$HOME/rec-qwen3vl
export PATH=$HOME/miniforge3/envs/rec-qwen3vl/bin:$PATH
cd "$ROOT"

~/miniforge3/bin/conda env export -n rec-qwen3vl --no-builds > environment.yml
python -m pip freeze > requirements.lock.txt

{
  echo "# 系统"; uname -m; uname -r; getconf GNU_LIBC_VERSION
  echo
  echo "# 驱动与显卡"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  echo
  echo "# 关键版本"
  python -c "import torch, transformers, peft, trl, datasets, sys; \
print('python', sys.version.split()[0]); print('torch', torch.__version__); \
print('torch_cuda', torch.version.cuda); print('transformers', transformers.__version__); \
print('peft', peft.__version__); print('trl', trl.__version__); print('datasets', datasets.__version__)"
  python -c "import importlib.metadata as m; print('ms-swift', m.version('ms-swift')); \
print('qwen-vl-utils', m.version('qwen-vl-utils')); print('pycocotools', m.version('pycocotools'))"
  echo
  echo "# 模型 revision"; cat models/MODEL_REVISION.txt
} > logs/10_versions.txt

cat logs/10_versions.txt
echo "[done] $ROOT/environment.yml  $ROOT/requirements.lock.txt"
