#!/bin/bash
cd /workspace/wsp/cbj
python3 gen_multi.py --tag base --out out/base.jsonl > out/gen_base.log 2>&1; echo "base exit $? $(date -u +%H:%M:%S)" >> early_status.txt
python3 gen_multi.py --sysfile rules.txt --tag prompt --out out/prompt.jsonl > out/gen_prompt.log 2>&1; echo "prompt exit $? $(date -u +%H:%M:%S)" >> early_status.txt
touch early.DONE
