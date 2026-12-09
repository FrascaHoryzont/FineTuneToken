#!/usr/bin/env bash
# LR sweep: 3 LRs x 2 loss modes, mb4/ga8, 1M tokens, seed 1337.
# response@1e-5 is runs/pilot_response_1m_mb4 (identical config), not rerun.
cd "$HOME/FineTuneToken"
source .venv/bin/activate
mkdir -p runs
ENV=runs/sweep.env.txt
{
  echo "date_start: $(date -Is)"
  echo "git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted paths"
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv
  python -c "import torch,flash_attn;print('torch',torch.__version__,'cuda',torch.version.cuda,'flash_attn',flash_attn.__version__)"
  python -c "import importlib.metadata as m;print('liger-kernel',m.version('liger-kernel'))"
  echo "os: $(uname -srm) WSL2 Ubuntu $(lsb_release -rs 2>/dev/null)"
  echo "note: response@1e-5 = runs/pilot_response_1m_mb4"
} > "$ENV" 2>&1
for spec in response:5e-6 response:5e-5 all:5e-6 all:1e-5 all:5e-5; do
  mode=${spec%%:*}; lr=${spec##*:}
  out=runs/sweep_${mode}_lr${lr}
  SECONDS=0
  python train_sft.py \
    --init-checkpoint baselines/50b/final_l3_mix.pt \
    --expect-sha256 957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898 \
    --train data/train.jsonl --dev data/dev.jsonl \
    --out-dir "$out" --loss-mode "$mode" \
    --max-sft-tokens 1000000 --lr "$lr" --micro-batch-size 4 --grad-accum 8 \
    --eval-every 25 --device auto --seed 1337 \
    > "$out.log" 2>&1
  code=$?
  echo "$out exit=$code shell_elapsed=${SECONDS}s end=$(date -Is)" | tee -a "$ENV"
  tail -3 "$out.log"
done
echo "date_end: $(date -Is)" >> "$ENV"
