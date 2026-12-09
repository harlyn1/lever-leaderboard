#!/bin/bash
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd /workspace/wsp/cbj; L=/workspace/keep/theta/lt; BIG=/workspace/wsp/cb_openings_big.json
waitfree(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && break; sleep 45; done; }
g(){ tag=$1; shift; waitfree 20000; python3 gen_multi.py "$@" --tag $tag --out out/$tag.jsonl > out/gen_$tag.log 2>&1; echo "$tag exit $? $(date -u +%H:%M:%S)" >> big_status.txt; }
g big_lt_latent4_prompt --edits_dir $L/z4_200M --sysfile rules.txt --openings $BIG
g big_lt_weights4_lr1e-4 --edits_dir $L/w4_lr1e-4 --openings $BIG
waitfree 26000
K4=model.layers.15.self_attn.o_proj.weight,model.layers.16.self_attn.o_proj.weight,model.layers.17.self_attn.o_proj.weight,model.layers.18.self_attn.o_proj.weight
(cd /workspace/wsp/theta && /workspace/venv_theta/bin/python latent_train.py --mode weights --keys $K4 --lr 0.0003 --steps 150 --out $L/w4_lr3e-4 > $L/w4_lr3e-4.log 2>&1)
echo "train w4_lr3e-4 exit $? $(grep -a LT_DONE $L/w4_lr3e-4.log | cut -c1-70)" >> big_status.txt
g lt_weights4_lr3e-4 --edits_dir $L/w4_lr3e-4
