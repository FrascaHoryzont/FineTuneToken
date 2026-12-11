#!/usr/bin/env bash
cd "$HOME/FineTuneToken"
source .venv/bin/activate
mkdir -p runs
ENV=runs/pilot_response_1m_mb4.env.txt
{
  echo "date_start: $(date -Is)"
  echo "git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted paths"
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv
  nvidia-smi --query-gpu=memory.used --format=csv
  python -c "import torch,flash_attn;print('torch',torch.__version__,'cuda',torch.version.cuda,'flash_attn',flash_attn.__version__)"
  python -c "import importlib.metadata as m;print('liger-kernel',m.version('liger-kernel'))"
  echo "os: $(uname -srm) WSL2 Ubuntu $(lsb_release -rs 2>/dev/null)"
  echo "cpus: $(nproc)"
} > "$ENV" 2>&1
SECONDS=0
python train_sft.py \
  --init-checkpoint baselines/50b/final_l3_mix.pt \
  --expect-sha256 957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898 \
  --train data/train.jsonl --dev data/dev.jsonl \
  --out-dir runs/pilot_response_1m_mb4 --loss-mode response \
  --max-sft-tokens 1000000 --lr 1e-5 --micro-batch-size 4 --grad-accum 8 --eval-every 25 --device auto --seed 1337 \
  > runs/pilot_response_1m_mb4.log 2>&1
code=$?
echo "exit_code: $code" >> "$ENV"
echo "shell_elapsed_seconds: $SECONDS" >> "$ENV"
echo "date_end: $(date -Is)" >> "$ENV"
echo "EXIT=$code ELAPSED=${SECONDS}s"
tail -25 runs/pilot_response_1m_mb4.log
