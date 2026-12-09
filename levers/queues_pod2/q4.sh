#!/bin/bash
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd /workspace/wsp/cbj; L=/workspace/keep/theta/lt
waitfree(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && break; sleep 45; done; }
g(){ tag=$1; shift; waitfree 20000; python3 gen_multi.py "$@" --tag $tag --out out/$tag.jsonl > out/gen_$tag.log 2>&1; echo "$tag exit $? $(date -u +%H:%M:%S)" >> big_status.txt; }
g lt_latent4_prompt --edits_dir $L/z4_200M --sysfile rules.txt
g lt_weights4_lr1e-4 --edits_dir $L/w4_lr1e-4
g lt_weights4_lr1e-5 --edits_dir $L/w4_lr1e-5
