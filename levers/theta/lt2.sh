#!/bin/bash
# Waits for the SDPO adapter (so the rollout cache exists and GPU memory is free), then runs the
# latent-training comparison the notebook way. Never stops the pod.
export USE_HUB_KERNELS=NO
cd /workspace/wsp/theta; P=/workspace/venv_theta/bin/python; O=/workspace/keep/theta/lt; mkdir -p $O
say(){ echo "### [$(date -u +%H:%M:%S)] $*" >> $O/status.txt; }
while ps -eo args | grep -q "[l]atent_train.py"; do sleep 20; done
K4=model.layers.15.self_attn.o_proj.weight,model.layers.16.self_attn.o_proj.weight,model.layers.17.self_attn.o_proj.weight,model.layers.18.self_attn.o_proj.weight
K1=model.layers.16.self_attn.o_proj.weight
waitfree(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && break; sleep 60; done; }
run(){ # name mode keys lr steps backbone needMiB
  [ -f $O/$1/curve.json ] && return
  waitfree $7
  say "start $1"
  $P latent_train.py --mode $2 --keys $3 --lr $4 --steps $5 --backbone $6 --chunk 4 --out $O/$1 > $O/$1.log 2>&1
  say "end $1 exit $? $(grep -a LT_DONE $O/$1.log | cut -c1-80)"
}
run w4_lr1e-5 weights $K4 0.00001 150 theta-200M 30000
run w4_lr3e-5 weights $K4 0.00003 150 theta-200M 30000
run w4_lr1e-4 weights $K4 0.0001 150 theta-200M 30000
run z4_200M latent $K4 0.03 100 theta-200M 50000
run w1_lr1e-5 weights $K1 0.00001 150 theta-200M 30000
run w1_lr3e-5 weights $K1 0.00003 150 theta-200M 30000
run w1_lr1e-4 weights $K1 0.0001 150 theta-200M 30000
run z1_200M latent $K1 0.03 100 theta-200M 50000
run z1_3B latent $K1 0.02 40 theta-3B 62000
say "LT_QUEUE_DONE"
waitfree 30000; $P adapters.py sft=/workspace/wsp/cbj/lora_inti sdpo=/workspace/sdpo_inti --theta > /workspace/keep/theta/adapters_both.log 2>&1
say "ADAPTERS_DONE"
