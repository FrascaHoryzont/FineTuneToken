#!/usr/bin/env bash
# Generate on the frozen IFEval subset with the protocol's decoding, then score.
#
#   track_e/ifeval/run_ifeval.sh NAME CHECKPOINT
#
# Writes runs/ifeval/NAME/outputs.jsonl (+ .meta.json), scores.json and a log.
# Do not change the decoding flags: every model must be decoded identically.
set -eu
cd "$(dirname "$0")/../.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
name=$1; ckpt=$2; out=runs/ifeval/$name
mkdir -p "$out"
python chat.py --checkpoint "$ckpt" --prompts track_e/ifeval/ifeval_subset.jsonl \
  --out "$out/outputs.jsonl" --max-new-tokens 512 --batch-size 16 \
  --device auto --seed 1337 2>&1 | tee "$out/generate.log"
python track_e/ifeval/score_ifeval.py "$out/outputs.jsonl" --out "$out/scores.json"
