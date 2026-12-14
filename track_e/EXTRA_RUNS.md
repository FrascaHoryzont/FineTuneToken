# Track E extra runs: test loss + oasst2 experiment

One script, [`extra_runs.sh`](extra_runs.sh), to run **on the machine that
already ran `final_runs.sh`** (it reuses its environment, data and
checkpoints). Tested on the RTX 4070 with a small budget.

## Run

```bash
cd FineTuneToken
git pull
tmux
TAG=3090 bash track_e/extra_runs.sh
```

`TAG` must match the set of final runs on that machine (`3090` or `a100`):
part A looks for `runs/final_*_<TAG>/sft_final.pt`. If anything stops, run the
same command again: finished steps are skipped.

Optional: `PART=A` or `PART=B` to run only one part; `SEEDS="1337"` for a
single oasst2 seed (default is all three).

## What it does

**A. Test-split loss.** Assistant-token loss on Dolly's `data/test.jsonl` for
the base model and every final model of the set (the last planned measurement;
the test split was not touched before).

**B. oasst2 mechanism experiment.**

1. Builds `data/oasst2/{train,dev,test}.jsonl` with
   `track_e/oasst2/build_data.py` and checks the frozen hashes (identical files
   on every machine).
2. Per seed, trains `response` and `all` on oasst2 with the same settings as
   the final runs (LR 5e-5, micro-batch 4 × 8) and a budget of 4,074,558
   tokens (2 epochs, chosen on oasst2 dev with the same rule as Dolly). No
   ablation: the question is only whether the response−all gap shrinks.
3. Evaluates every oasst2 model exactly like the final ones: IFEval (frozen
   subset), our prompt set (frozen), the four benchmarks, `val_l2` loss, plus
   test loss on both oasst2 and Dolly.

Compare against the base model and the Dolly models **evaluated on the same
GPU** (the base reference from the final runs' evaluation).

## Send back

`runs/extra_<TAG>_results.tar.gz` (logs, metrics, scores and generated
answers; no checkpoints). Keep the oasst2 `sft_final.pt` files: their sha256
are in `runs/extra_<TAG>_checkpoints.sha256`.

## Expected time

On the RTX 3090 roughly 1.5–2 hours in total: part A a few minutes, each
oasst2 training run about 10 minutes, each evaluation about 10–15 minutes
(IFEval generation takes most of it).
