#!/bin/bash
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd /workspace/wsp/cbj; L=/workspace/keep/theta/lt
waitfree(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && break; sleep 30; done; }
while ! grep -q "end z4_200M" $L/status.txt; do sleep 20; done
waitfree 22000
python3 gen_multi.py --edits_dir $L/z4_200M --tag lt_latent4 --out out/lt_latent4.jsonl > out/gen_lt_latent4.log 2>&1; echo "lt_latent4 exit $? $(date -u +%H:%M:%S)" >> big_status.txt
waitfree 22000
python3 gen_multi.py --edits_dir $L/w4_lr3e-5 --tag lt_weights4 --out out/lt_weights4.jsonl > out/gen_lt_weights4.log 2>&1; echo "lt_weights4 exit $? $(date -u +%H:%M:%S)" >> big_status.txt
