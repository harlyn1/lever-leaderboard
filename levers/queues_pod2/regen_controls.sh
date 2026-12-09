#!/bin/bash
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd /workspace/wsp/cbj
python3 gen_multi.py --tag base --out out/base.jsonl > out/gen_base.log 2>&1; echo "base(kernels off) exit $? $(date -u +%H:%M:%S)" >> early_status.txt
python3 gen_multi.py --sysfile rules.txt --tag prompt --out out/prompt.jsonl > out/gen_prompt.log 2>&1; echo "prompt(kernels off) exit $? $(date -u +%H:%M:%S)" >> early_status.txt
