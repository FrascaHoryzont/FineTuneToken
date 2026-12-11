#!/usr/bin/env bash
# Track E final runs: everything in one command, for a fresh CUDA machine.
#
#   BUDGET=20000000 bash track_e/final_runs.sh
#
# Variables (BUDGET is required, the rest have defaults):
#   BUDGET   tokens_processed per run, as agreed by the team   (required)
#   SEEDS    seeds to run, e.g. "1337 1338 1339"                (default: 1337)
#   TAG      suffix naming the machine, e.g. 3090 or 4070       (default: 3090)
#   ABLATION 1 = also run the supervised-matched ablation       (default: 1)
#
# What it does, in order (safe to re-run: finished runs are skipped):
#   1. installs the environment if missing (scripts/install.sh)
#   2. downloads and verifies the base checkpoint, builds and verifies the data
#   3. checks the repo is clean and runs the test suite
#   4. per seed: response, all, then the ablation (all, stopped when it has
#      supervised as many tokens as the response run did)
#   5. prints a summary and packs logs + metadata (not checkpoints) into
#      runs/final_<TAG>_results.tar.gz, plus a sha256 list of the checkpoints
#
# Fixed settings (decided on dev, see track_e/LEDGER.md): LR 5e-5, cosine,
# warmup 3%, grad clip 1.0, micro-batch 4 x grad-accum 8, eval every 50
# updates, checkpoint every 500. Do not change them: the LR was chosen at this
# batch geometry, and micro-batch size changes which data the model sees.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${BUDGET:?Set BUDGET, e.g. BUDGET=20000000 bash track_e/final_runs.sh}"
SEEDS="${SEEDS:-1337}"
TAG="${TAG:-3090}"
ABLATION="${ABLATION:-1}"
LR=5e-5
BASE=baselines/50b/final_l3_mix.pt
BASE_SHA=957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898
declare -A DATA_SHA=(
  [data/train.jsonl]=7ec4a07f1c72a56232f83734f989e61503827ae05402bfd7f84645bc17d0dd63
  [data/dev.jsonl]=52023742239a99e7d1385d94f5195fe9f933f2b9dcf2a004f4f74df7f56391b3
  [data/test.jsonl]=291974920f1d2a16654800e1039bdde4aa43e4160873b8b92e405dda4c0bba52
)
LOG=runs/final_${TAG}_driver.log
mkdir -p runs
exec > >(tee -a "$LOG") 2>&1
say() { echo "[$(date -Is)] $*"; }

say "== 0. system packages"
# A rented GPU box may lack Python 3.12 (e.g. Ubuntu 22.04 ships 3.10) or a C
# compiler. Install what is missing with apt; skip entirely when all is there.
need=()
command -v python3.12 >/dev/null || need+=(python3.12)
python3.12 -c 'import ensurepip' 2>/dev/null || need+=(python3.12-venv)
[ -f /usr/include/python3.12/Python.h ] || need+=(python3.12-dev)
command -v gcc >/dev/null || need+=(build-essential)
command -v git >/dev/null || need+=(git)
if [ ${#need[@]} -gt 0 ]; then
  say "installing: ${need[*]}"
  command -v apt-get >/dev/null || { say "no apt-get here: install ${need[*]} by hand, then re-run"; exit 1; }
  SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update
  if ! apt-cache show python3.12 >/dev/null 2>&1; then   # not in this release: use deadsnakes
    $SUDO apt-get install -y software-properties-common
    $SUDO add-apt-repository -y ppa:deadsnakes/ppa
    $SUDO apt-get update
  fi
  $SUDO apt-get install -y "${need[@]}"
else
  say "nothing to install"
fi
# The pinned torch build is CUDA 12.8: the driver must support at least that.
# Older drivers print "CUDA Version: X.Y", newer ones "CUDA UMD Version: X.Y".
cuda=$(nvidia-smi | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\2/p' | head -1)
if [ -z "$cuda" ]; then
  say "could not read the CUDA version from nvidia-smi; continuing (step 1 checks the GPU)"
elif python3.12 -c "import sys; sys.exit(0 if tuple(map(int,'$cuda'.split('.')))>=(12,8) else 1)"; then
  say "driver supports CUDA $cuda"
else
  say "this machine's driver supports CUDA $cuda; choose one with CUDA >= 12.8"; exit 1
fi

say "== 1. environment"
[ -d .venv ] || bash scripts/install.sh
source .venv/bin/activate
python -c 'import torch,flash_attn; assert torch.cuda.is_available(); print("torch", torch.__version__, "flash_attn", flash_attn.__version__, "|", torch.cuda.get_device_name(0))'
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv

say "== 2. base checkpoint and data"
[ -f "$BASE" ] || python3 scripts/download_checkpoints.py --checkpoint 50b
got=$(sha256sum "$BASE" | cut -d' ' -f1)
[ "$got" = "$BASE_SHA" ] || { say "base checkpoint sha256 $got is wrong"; exit 1; }
[ -f data/train.jsonl ] || python sft.py build-data
for f in "${!DATA_SHA[@]}"; do
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "${DATA_SHA[$f]}" ] || { say "$f sha256 $got differs from the data every pilot used"; exit 1; }
done
say "base and data verified"

say "== 3. repo state and tests"
if [ -n "$(git status --porcelain)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  git status --short
  say "the repo has uncommitted changes; commit or stash them (runs record git_dirty)"; exit 1
fi
say "git $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted paths"
python -m unittest discover -s tests > "runs/final_${TAG}_tests.log" 2>&1 \
  || { tail -20 "runs/final_${TAG}_tests.log"; say "tests failed"; exit 1; }
say "tests passed"

run() {  # name mode budget seed
  local name=$1 mode=$2 budget=$3 seed=$4
  if [ -f "runs/$name/sft_final.pt" ]; then say "skip $name (already finished)"; return; fi
  rm -rf "runs/$name"   # an interrupted run cannot be resumed; start it again cleanly
  say "start $name"
  {
    echo "date_start: $(date -Is)"
    echo "git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted paths"
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv
    python -c "import torch,flash_attn;print('torch',torch.__version__,'cuda',torch.version.cuda,'flash_attn',flash_attn.__version__)"
    python -c "import importlib.metadata as m;print('liger-kernel',m.version('liger-kernel'))"
    echo "os: $(uname -srm) $(lsb_release -ds 2>/dev/null)"
    echo "cpus: $(nproc)"
  } > "runs/$name.env.txt" 2>&1
  SECONDS=0
  set +e
  python train_sft.py \
    --init-checkpoint "$BASE" --expect-sha256 "$BASE_SHA" \
    --train data/train.jsonl --dev data/dev.jsonl \
    --out-dir "runs/$name" --loss-mode "$mode" --lr "$LR" \
    --max-sft-tokens "$budget" --micro-batch-size 4 --grad-accum 8 \
    --eval-every 50 --save-every 500 --device auto --seed "$seed" \
    > "runs/$name.log" 2>&1
  local code=$?
  set -e
  { echo "exit_code: $code"; echo "shell_elapsed_seconds: $SECONDS"; echo "date_end: $(date -Is)"; } >> "runs/$name.env.txt"
  tail -2 "runs/$name.log"
  [ "$code" = 0 ] || { say "$name failed (exit $code); see runs/$name.log"; exit 1; }
  say "finished $name in ${SECONDS}s"
}

for seed in $SEEDS; do
  say "== 4. seed $seed"
  run "final_response_s${seed}_${TAG}" response "$BUDGET" "$seed"
  run "final_all_s${seed}_${TAG}" all "$BUDGET" "$seed"
  if [ "$ABLATION" = 1 ]; then
    matched=$(python -c "import json;print(json.load(open('runs/final_response_s${seed}_${TAG}/run_meta.json'))['tokens_supervised'])")
    say "ablation budget = supervised tokens of the response run = $matched"
    run "final_ablation_s${seed}_${TAG}" all "$matched" "$seed"
  fi
done

say "== 5. summary"
python - "$TAG" <<'PY'
import glob, json, sys
tag = sys.argv[1]
print(f"{'run':38} {'updates':>7} {'processed':>12} {'supervised':>12} {'wall s':>8} {'peak GiB':>8} {'dev loss':>8}")
for d in sorted(glob.glob(f"runs/final_*_{tag}")):
    m = json.load(open(f"{d}/run_meta.json"))
    print(f"{d[5:]:38} {m['steps']:>7} {m['tokens_processed']:>12,} {m['tokens_supervised']:>12,} "
          f"{m['wall_seconds']:>8.0f} {m['environment']['peak_gpu_memory_bytes']/2**30:>8.2f} {m['final_dev_loss']:>8.4f}")
PY
( cd runs && sha256sum final_*_"${TAG}"/sft_final.pt > "final_${TAG}_checkpoints.sha256" )
tar -czf "runs/final_${TAG}_results.tar.gz" --exclude='*.pt' \
  runs/final_*_"${TAG}" runs/final_*_"${TAG}".log runs/final_*_"${TAG}".env.txt \
  "runs/final_${TAG}_checkpoints.sha256" "runs/final_${TAG}_tests.log" "$LOG"
say "done. Send runs/final_${TAG}_results.tar.gz and the sft_final.pt files listed in runs/final_${TAG}_checkpoints.sha256"
