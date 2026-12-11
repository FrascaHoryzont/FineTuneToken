cd ~/FineTuneToken && source .venv/bin/activate
python /mnt/c/Users/andre/AppData/Local/Temp/claude/s/080373345320/scratchpad/stopcheck.py > runs/stopcheck.log 2>&1
echo "exit=$?"
grep -E "SUMMARY|reference|Error|error|Traceback| in [0-9.]+s" runs/stopcheck.log | tail -20
