#!/bin/bash
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd /workspace/wsp/cbj; L=/workspace/keep/theta/lt; I=/workspace/keep/edits/nh_inti_trace_interim_0315
waitfree(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && break; sleep 45; done; }
while kill -0 27164 2>/dev/null; do sleep 15; done
echo "big_lt_latent4 exit ? $(date -u +%H:%M:%S) rows $(wc -l < out/big_lt_latent4.jsonl)" >> big_status.txt
waitfree 20000
python3 gen_multi.py --edits_dir $I --tag nh_interim --out out/nh_interim.jsonl > out/gen_nh_interim.log 2>&1; echo "nh_interim exit $? $(date -u +%H:%M:%S)" >> big_status.txt
waitfree 20000
python3 gen_multi.py --edits_dir $L/w4_lr3e-5 --openings /workspace/wsp/cb_openings_big.json --tag big_lt_weights4 --out out/big_lt_weights4.jsonl > out/gen_big_lt_weights4.log 2>&1; echo "big_lt_weights4 exit $? $(date -u +%H:%M:%S)" >> big_status.txt
