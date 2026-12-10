#!/usr/bin/env bash
# One Track E SFT run with its environment recorded.
#
#   track_e/scripts/run_sft.sh NAME LOSS_MODE LR [extra train_sft.py flags]
#
# Writes runs/NAME/ (checkpoint, metrics.jsonl, run_meta.json), runs/NAME.log
# and runs/NAME.env.txt. Defaults: 1M tokens, micro-batch 4 x grad-accum 8,
# eval every 25 updates, seed 1337. Extra flags come last, so they override
# (e.g. `--micro-batch-size 8 --grad-accum 4` reproduces the first pilot).
set -u
cd "$(dirname "$0")/../.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
name=$1; mode=$2; lr=$3; shift 3
out=runs/$name; env=runs/$name.env.txt
mkdir -p runs
{
  echo "date_start: $(date -Is)"
  echo "git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted paths"
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv
  python -c "import torch,flash_attn;print('torch',torch.__version__,'cuda',torch.version.cuda,'flash_attn',flash_attn.__version__)"
  python -c "import importlib.metadata as m;print('liger-kernel',m.version('liger-kernel'))"
  echo "os: $(uname -srm) $(lsb_release -ds 2>/dev/null)"
  echo "cpus: $(nproc)"
} > "$env" 2>&1
SECONDS=0
python train_sft.py \
  --init-checkpoint baselines/50b/final_l3_mix.pt \
  --expect-sha256 957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898 \
  --train data/train.jsonl --dev data/dev.jsonl \
  --out-dir "$out" --loss-mode "$mode" --lr "$lr" \
  --max-sft-tokens 1000000 --micro-batch-size 4 --grad-accum 8 \
  --eval-every 25 --device auto --seed 1337 "$@" \
  > "$out.log" 2>&1
code=$?
{ echo "exit_code: $code"; echo "shell_elapsed_seconds: $SECONDS"; echo "date_end: $(date -Is)"; } >> "$env"
echo "$name exit=$code ${SECONDS}s"
tail -3 "$out.log"
exit $code
