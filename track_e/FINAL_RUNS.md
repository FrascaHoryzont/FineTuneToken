# Track E final runs: how to launch them

One script does everything: [`final_runs.sh`](final_runs.sh). Tested end to
end on the RTX 4070 with a tiny budget (2026-12-11).

## Machine

When renting on Vast.ai, pick:

- an **Ubuntu** image (24.04 is easiest: it already has Python 3.12);
- a driver with **CUDA 12.8 or newer** (the pinned PyTorch build needs it;
  the script stops early with a clear message otherwise);
- an NVIDIA GPU with at least 12 GB (micro-batch 4 peaks at about 11 GiB);
- **at least 40 GB of free disk** (base checkpoint 1.4 GB, environment about
  10 GB, about 1.8 GB per finished run plus a rolling `latest.pt`).

Nothing else needs to be installed by hand: if Python 3.12 (with `venv` and
headers), a C compiler or git are missing, the script installs them with
`apt` (using the deadsnakes repository on Ubuntu 22.04). It needs root, which
is the default on Vast.ai, or `sudo`.

## Run

```bash
apt-get update && apt-get install -y git tmux   # only if they are missing
git clone https://github.com/FrascaHoryzont/FineTuneToken.git
cd FineTuneToken
git checkout track-e-sft
tmux                                     # so the runs survive an SSH disconnect
BUDGET=4496442 bash track_e/final_runs.sh
```

`BUDGET` is the number of tokens per run. 4496442 = 2 epochs of the training
set, chosen by the budget pilot on dev (see `LEDGER.md`); use it unless the
team agrees otherwise.
Optional: `SEEDS="1337 1338 1339"` for the extra seeds, `TAG=4070` when running
on another machine (default `3090`), `ABLATION=0` to skip the ablation.

If anything stops it, just run the same command again: finished runs are
skipped, an interrupted run starts over.

## What it does

1. Installs missing system packages (Python 3.12, compiler, git), checks the
   CUDA version, installs the Python environment if missing, downloads and verifies the base
   checkpoint, builds and verifies the data (same hashes as every pilot).
2. Refuses to start if the repo has uncommitted changes; runs the 95 tests.
3. Per seed: `response`, `all`, then the ablation (`all`, stopped once it has
   supervised as many tokens as the `response` run).
4. Prints a summary table, writes `runs/final_<TAG>_checkpoints.sha256` and
   packs logs and metadata (no checkpoints) into
   `runs/final_<TAG>_results.tar.gz`.

Settings are fixed inside the script (LR 5e-5, cosine, warmup 3%, grad clip
1.0, micro-batch 4 × grad-accum 8, eval every 50 updates). Do not change them:
the LR was chosen at this batch geometry, and the micro-batch size changes
which data the model sees. (`docs/SFT.md` §11.5 still shows older values.)

## Send back

`runs/final_<TAG>_results.tar.gz` and every `sft_final.pt` listed in
`runs/final_<TAG>_checkpoints.sha256` (about 1.8 GB each). All models are then
evaluated on the same GPU (IFEval, our prompt set, the four benchmarks,
validation loss).

## Expected time

On the RTX 4070: about 165 s per million tokens for `response`, about 193 s
for `all`, so with the 2-epoch budget roughly 13 and 15 minutes, and about 7
for the ablation (a bit more with the dev evaluations). The 3090 will differ; the first run's log shows its real speed.
