#!/bin/bash
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd /workspace/wsp/cbj
waitfree(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && break; sleep 45; done; }
while ! grep -q "end z4_200M" /workspace/keep/theta/lt/status.txt; do sleep 30; done
sleep 420
waitfree 40000
python3 gen_multi.py --adapters /workspace/sdpo_inti --openings /workspace/wsp/cb_openings_big.json --sysfile rules.txt --tag big_sdpo_inti_prompt --out out/big_sdpo_inti_prompt.jsonl > out/gen_big_sdpo_inti_prompt.log 2>&1; echo "big_sdpo_inti_prompt exit $? $(date -u +%H:%M:%S)" >> big_status.txt
waitfree 40000
python3 gen_multi.py --adapters /workspace/sdpo_inti --openings /workspace/wsp/cb_openings_big.json --tag big_sdpo_inti --out out/big_sdpo_inti.jsonl > out/gen_big_sdpo_inti.log 2>&1; echo "big_sdpo_inti exit $? $(date -u +%H:%M:%S)" >> big_status.txt
