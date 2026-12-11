#!/usr/bin/env bash
# Generate on the Track E prompt set with the protocol's decoding, then score.
#
#   track_e/prompt_set/run_prompt_set.sh NAME CHECKPOINT
#
# Same decoding as IFEval (greedy, 512 new tokens, seed 1337). Writes
# runs/prompt_set/NAME/outputs.jsonl (+ .meta.json) and scores.json.
set -eu
cd "$(dirname "$0")/../.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
name=$1; ckpt=$2; out=runs/prompt_set/$name
mkdir -p "$out"
python chat.py --checkpoint "$ckpt" --prompts track_e/prompt_set/prompts.jsonl \
  --out "$out/outputs.jsonl" --max-new-tokens 512 --batch-size 16 \
  --device auto --seed 1337 2>&1 | tee "$out/generate.log"
python track_e/prompt_set/score_prompts.py "$out/outputs.jsonl" --out "$out/scores.json"
