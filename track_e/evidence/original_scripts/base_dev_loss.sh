cd ~/FineTuneToken && source .venv/bin/activate
S=/mnt/c/Users/andre/AppData/Local/Temp/claude/s/080373345320/scratchpad/base_dev_loss.py
python $S baselines/50b/final_l3_mix.pt 4 | tee runs/base_dev_loss.json
echo "--- check: pilot_mb4 final (train log said 2.3120)"
python $S runs/pilot_response_1m_mb4/sft_final.pt 4 | grep -E '"dev_loss"|targets'
