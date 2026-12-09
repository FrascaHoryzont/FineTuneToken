#!/usr/bin/env bash
# Track E learning-rate sweep, 2026-12-08: 4 LRs x 2 loss modes, everything
# else as in run_sft.sh. response@1e-5 was run as `pilot_response_1m_mb4`
# (identical configuration), so it is not repeated here.
set -u
cd "$(dirname "$0")/../.."
for spec in response:5e-6 response:5e-5 response:1e-4 all:5e-6 all:1e-5 all:5e-5 all:1e-4; do
  mode=${spec%%:*}; lr=${spec##*:}
  track_e/scripts/run_sft.sh "sweep_${mode}_lr${lr}" "$mode" "$lr"
done
