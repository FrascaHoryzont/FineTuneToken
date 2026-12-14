#!/usr/bin/env bash
# Track E extra runs, on the same machine that ran final_runs.sh:
#   A. test-split loss of the base model and of every final model of a set
#   B. the oasst2 mechanism experiment: build the data, train response and
#      all per seed, evaluate every model like the final ones
#
#   TAG=3090 bash track_e/extra_runs.sh
#
# Variables (all optional):
#   TAG           which final_runs.sh set to score in part A, and the suffix of
#                 every run name here (default: 3090)
#   SEEDS         oasst2 seeds (default: "1337 1338 1339")
#   OASST_BUDGET  tokens per oasst2 run (default: the value chosen on dev, below)
#   PART          A, B or AB (default: AB)
#
# Safe to re-run: finished steps are skipped. Writes runs/extra_<TAG>_results.tar.gz
# (logs, metrics, scores, generated answers; no checkpoints).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

TAG="${TAG:-3090}"
SEEDS="${SEEDS:-1337 1338 1339}"
OASST_BUDGET="${OASST_BUDGET:-4074558}"   # 2 epochs, chosen on dev (LEDGER.md)
PART="${PART:-AB}"
LR=5e-5
BASE=baselines/50b/final_l3_mix.pt
BASE_SHA=957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898
declare -A DATA_SHA=(
  [data/train.jsonl]=7ec4a07f1c72a56232f83734f989e61503827ae05402bfd7f84645bc17d0dd63
  [data/dev.jsonl]=52023742239a99e7d1385d94f5195fe9f933f2b9dcf2a004f4f74df7f56391b3
  [data/test.jsonl]=291974920f1d2a16654800e1039bdde4aa43e4160873b8b92e405dda4c0bba52
)
LOG=runs/extra_${TAG}_driver.log
mkdir -p runs
exec > >(tee -a "$LOG") 2>&1
say() { echo "[$(date -Is)] $*"; }

say "== 0. environment and inputs"
[ -d .venv ] || bash scripts/install.sh
source .venv/bin/activate
python -c "import lm_eval, langdetect, nltk, immutabledict" 2>/dev/null \
  || python -m pip install -q -r requirements-eval.txt langdetect nltk immutabledict
[ -f "$BASE" ] || python3 scripts/download_checkpoints.py --checkpoint 50b
[ "$(sha256sum "$BASE" | cut -d' ' -f1)" = "$BASE_SHA" ] || { say "base checkpoint sha256 is wrong"; exit 1; }
[ -f data/train.jsonl ] || python sft.py build-data
for f in "${!DATA_SHA[@]}"; do
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "${DATA_SHA[$f]}" ] || { say "$f is not the Dolly file every run used"; exit 1; }
done
if [ -n "$(git status --porcelain)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  git status --short; say "the repo has uncommitted changes; commit or stash them"; exit 1
fi
say "git $(git rev-parse HEAD); $(nvidia-smi --query-gpu=name --format=csv,noheader)"

testloss() {  # checkpoint split-file out.json
  [ -f "$3" ] && { say "skip $3"; return; }
  mkdir -p "$(dirname "$3")"
  python track_e/scripts/dev_loss.py "$1" --dev "$2" --out "$3" > /dev/null
  say "$(python -c "import json;d=json.load(open('$3'));print('$3', round(d['dev_loss'],4), d['dev_supervised_targets'])")"
}

if [[ "$PART" == *A* ]]; then
  say "== A. assistant-token loss on the Dolly test split"
  testloss "$BASE" data/test.jsonl "runs/test_loss_${TAG}/base.json"
  found=0
  for ckpt in runs/final_*_"${TAG}"/sft_final.pt; do
    [ -f "$ckpt" ] || continue
    found=1
    name=$(basename "$(dirname "$ckpt")")
    testloss "$ckpt" data/test.jsonl "runs/test_loss_${TAG}/${name}.json"
  done
  [ "$found" = 1 ] || say "WARNING: no runs/final_*_${TAG}/sft_final.pt found; is TAG right?"
fi

train() {  # name mode seed
  local name=$1 mode=$2 seed=$3
  if [ -f "runs/$name/sft_final.pt" ]; then say "skip $name (already finished)"; return; fi
  rm -rf "runs/$name"
  say "start $name"
  {
    echo "date_start: $(date -Is)"
    echo "git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted paths"
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit --format=csv
    python -c "import torch,flash_attn;print('torch',torch.__version__,'cuda',torch.version.cuda,'flash_attn',flash_attn.__version__)"
  } > "runs/$name.env.txt" 2>&1
  SECONDS=0
  set +e
  python train_sft.py \
    --init-checkpoint "$BASE" --expect-sha256 "$BASE_SHA" \
    --train data/oasst2/train.jsonl --dev data/oasst2/dev.jsonl \
    --out-dir "runs/$name" --loss-mode "$mode" --lr "$LR" \
    --max-sft-tokens "$OASST_BUDGET" --micro-batch-size 4 --grad-accum 8 \
    --eval-every 50 --save-every 500 --device auto --seed "$seed" \
    > "runs/$name.log" 2>&1
  local code=$?
  set -e
  { echo "exit_code: $code"; echo "shell_elapsed_seconds: $SECONDS"; echo "date_end: $(date -Is)"; } >> "runs/$name.env.txt"
  [ "$code" = 0 ] || { tail -5 "runs/$name.log"; say "$name failed (exit $code)"; exit 1; }
  say "finished $name in ${SECONDS}s"
}

evaluate() {  # name
  local name=$1 ckpt=runs/$1/sft_final.pt out=runs/eval_extra_${TAG}/$1
  mkdir -p "$out"
  [ -f "runs/ifeval/$name/scores.json" ] || track_e/ifeval/run_ifeval.sh "$name" "$ckpt" > "$out/ifeval.console.log" 2>&1
  [ -f "runs/prompt_set/$name/scores.json" ] || track_e/prompt_set/run_prompt_set.sh "$name" "$ckpt" > "$out/prompt_set.console.log" 2>&1
  [ -f "$out/evaluation.json" ] || python scripts/evaluate.py --checkpoint "$ckpt" \
      --data-dir baselines/validation --batch-size 8 --out "$out/evaluation.json" > "$out/evaluate.log" 2>&1
  [ -f "$out/validation.json" ] || python scripts/evaluate_loss.py --checkpoint "$ckpt" \
      --data-dir baselines/validation --out "$out/validation.json" > "$out/evaluate_loss.log" 2>&1
  testloss "$ckpt" data/oasst2/test.jsonl "$out/test_loss_oasst2.json"
  testloss "$ckpt" data/test.jsonl "$out/test_loss_dolly.json"
  say "evaluated $name"
}

if [[ "$PART" == *B* ]]; then
  [[ "$OASST_BUDGET" =~ ^[0-9]+$ ]] || { say "OASST_BUDGET is not set to a number"; exit 1; }
  say "== B. oasst2 experiment (budget $OASST_BUDGET tokens, seeds $SEEDS)"
  python track_e/oasst2/build_data.py   # verifies the frozen output hashes
  testloss "$BASE" data/oasst2/test.jsonl "runs/eval_extra_${TAG}/base/test_loss_oasst2.json"
  for seed in $SEEDS; do
    for mode in response all; do
      train "oasst2_${mode}_s${seed}_${TAG}" "$mode" "$seed"
      evaluate "oasst2_${mode}_s${seed}_${TAG}"
    done
  done
fi

say "== summary"
python - "$TAG" <<'PY'
import glob, json, os, sys
tag = sys.argv[1]
for f in sorted(glob.glob(f"runs/test_loss_{tag}/*.json")):
    print(f"Dolly test loss  {os.path.basename(f)[:-5]:30} {json.load(open(f))['dev_loss']:.4f}")
for d in sorted(glob.glob(f"runs/oasst2_*_{tag}")):
    if not os.path.isdir(d):
        continue
    n = os.path.basename(d); e = f"runs/eval_extra_{tag}/{n}"
    m = json.load(open(f"{d}/run_meta.json"))
    ife = json.load(open(f"runs/ifeval/{n}/scores.json"))
    ps = json.load(open(f"runs/prompt_set/{n}/scores.json"))
    print(f"{n:30} dev {m['final_dev_loss']:.4f}  IFEval p-s {ife['prompt_level_strict_acc']*100:5.2f}  "
          f"prompts {round(ps['item_pass_rate']*ps['items'])}/28  "
          f"oasst2-test {json.load(open(f'{e}/test_loss_oasst2.json'))['dev_loss']:.4f}  "
          f"val {json.load(open(f'{e}/validation.json'))['loss']:.4f}")
PY
( cd runs && ls oasst2_*_"${TAG}"/sft_final.pt >/dev/null 2>&1 && sha256sum oasst2_*_"${TAG}"/sft_final.pt > "extra_${TAG}_checkpoints.sha256" || true )
shopt -s nullglob
tar -czf "runs/extra_${TAG}_results.tar.gz" --exclude='*.pt' --ignore-failed-read \
  "runs/test_loss_${TAG}" "runs/eval_extra_${TAG}" runs/oasst2_*_"${TAG}" runs/oasst2_*_"${TAG}".log \
  runs/oasst2_*_"${TAG}".env.txt runs/ifeval/oasst2_*_"${TAG}" runs/prompt_set/oasst2_*_"${TAG}" \
  data/oasst2/provenance.json "runs/extra_${TAG}_checkpoints.sha256" "$LOG" 2>/dev/null || true
say "done. Send runs/extra_${TAG}_results.tar.gz (and the oasst2 sft_final.pt files if asked)"
