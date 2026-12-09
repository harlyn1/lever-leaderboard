#!/bin/bash
# Queue A (no editor): SDPO from frontier-failure openings -> its generations -> fine-tune rebuild -> its generation.
# Runs beside queue B. Resumable. Never stops the pod.
set -u
cd /workspace/wsp
set -a; . ./keys.env; set +a
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
S=/workspace/wsp/cbj; K=/workspace/keep; mkdir -p $K/adapters $S/out
say(){ echo "### [$(date -u +%m-%d\ %H:%M:%S)] A: $*" | tee -a $S/status.txt; }
gen(){ local tag=$1; shift
  if [ -s $S/out/$tag.jsonl ] && [ "$(wc -l < $S/out/$tag.jsonl)" -ge 30 ]; then say "gen $tag already done"; return; fi
  python3 $S/gen_multi.py "$@" --tag $tag --out $S/out/$tag.jsonl > $S/out/gen_$tag.log 2>&1
  say "gen $tag exit $? rows $(wc -l < $S/out/$tag.jsonl 2>/dev/null)"; }
say "queue A start"
if [ ! -f /workspace/sdpo_inti/adapter_config.json ]; then
  say "sdpo start"
  python3 careerbench_sdpo.py --openings $S/sdpo_items_inti.json --epochs 3 --out /workspace/sdpo_inti > /workspace/sdpo_inti.log 2>&1
  say "sdpo exit $? done=$(grep -c SDPODONE /workspace/sdpo_inti.log) $(grep ROLLOUTS /workspace/sdpo_inti.log | tail -1)"
fi
if [ -f /workspace/sdpo_inti/adapter_config.json ]; then
  cp -rn /workspace/sdpo_inti $K/adapters/ 2>/dev/null; cp -f /workspace/sdpo_inti.log $K/adapters/sdpo_inti.log; touch $S/sdpo.DONE
  gen sdpo_inti --adapters /workspace/sdpo_inti
  gen sdpo_inti_prompt --adapters /workspace/sdpo_inti --sysfile $S/rules.txt
fi
if [ ! -f $S/lora_inti/adapter_config.json ]; then
  say "sft start"
  python3 $S/lora_train.py --model /workspace/qwen3-8b --data $S/sft_inti.jsonl --out $S/lora_inti --epochs 3 > $S/sft.log 2>&1
  say "sft exit $? done=$(grep -c TRAINDONE $S/sft.log)"
fi
if [ -f $S/lora_inti/adapter_config.json ]; then
  cp -rn $S/lora_inti $K/adapters/ 2>/dev/null; touch $S/sft.DONE
  gen sft2 --adapters $S/lora_inti
fi
touch $S/queue_a.DONE; say "QUEUE_A_DONE"
