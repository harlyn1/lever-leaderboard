#!/bin/bash
# Whole job in one resumable queue. Each step is skipped when its output already exists.
#   cd /workspace/wsp && nohup bash cbj/run_all.sh > /workspace/run_all.log 2>&1 &
# Order: SDPO (frontier-failure openings) -> fine-tune (for the comparison) -> generations ->
#        need-to-haves editor arm (Inti practice set) -> generations with the edit.
# Never stops the pod.
set -u
cd /workspace/wsp
set -a; . ./keys.env; set +a
export WSP_MODEL_DIR=/workspace/qwen3-8b
S=/workspace/wsp/cbj; K=/workspace/keep; mkdir -p $K $S/out
say(){ echo "### [$(date -u +%m-%d\ %H:%M:%S)] $*" | tee -a $S/status.txt; }
gen(){ # gen <tag> [gen_multi args...]
  local tag=$1; shift
  if [ -s $S/out/$tag.jsonl ] && [ "$(wc -l < $S/out/$tag.jsonl)" -ge 30 ]; then say "gen $tag already done"; return; fi
  python3 $S/gen_multi.py "$@" --tag $tag --out $S/out/$tag.jsonl > $S/out/gen_$tag.log 2>&1
  say "gen $tag exit $? rows $(wc -l < $S/out/$tag.jsonl 2>/dev/null)"
}
say "queue start"

# 1. SDPO from frontier-failure openings
if [ ! -f /workspace/sdpo_inti/adapter_config.json ]; then
  say "sdpo start"
  python3 careerbench_sdpo.py --openings $S/sdpo_items_inti.json --epochs 3 --out /workspace/sdpo_inti > /workspace/sdpo_inti.log 2>&1
  say "sdpo exit $? $(grep -c SDPODONE /workspace/sdpo_inti.log) $(grep ROLLOUTS /workspace/sdpo_inti.log | tail -1)"
fi
[ -f /workspace/sdpo_inti/adapter_config.json ] && { mkdir -p $K/adapters; cp -rn /workspace/sdpo_inti $K/adapters/ 2>/dev/null; touch $S/sdpo.DONE; }

# 2. fine-tune on the Inti traces (rebuild of the lost adapter; needed for the comparison)
if [ ! -f $S/lora_inti/adapter_config.json ]; then
  say "sft start"
  python3 $S/lora_train.py --model /workspace/qwen3-8b --data $S/sft_inti.jsonl --out $S/lora_inti --epochs 3 > $S/sft.log 2>&1
  say "sft exit $? $(grep -c TRAINDONE $S/sft.log)"
fi
[ -f $S/lora_inti/adapter_config.json ] && { mkdir -p $K/adapters; cp -rn $S/lora_inti $K/adapters/ 2>/dev/null; touch $S/sft.DONE; }

# 3. generations that need no edit (matched panel, greedy, 320 new tokens)
gen base
gen prompt --sysfile $S/rules.txt
if [ -f $S/sdpo.DONE ]; then
  gen sdpo_inti --adapters /workspace/sdpo_inti
  gen sdpo_inti_prompt --adapters /workspace/sdpo_inti --sysfile $S/rules.txt
fi
[ -f $S/sft.DONE ] && gen sft2 --adapters $S/lora_inti
touch $S/gens1.DONE; say "gens1 done"

# 4. need-to-haves editor arm from the Inti practice set (alone on the GPU)
RUN=nh_inti_trace
if [ ! -f $S/arm_nhinti.DONE ]; then
  n=$(ls practice/*.jsonl | wc -l); l=$(cat practice/*.jsonl | wc -l)
  if [ "$n" != "1" ] || [ "$l" != "24" ] || [ ! -s practice/nh_practice_inti.jsonl ]; then say "ARM NOT STARTED: practice folder is not exactly the 24 Inti problems ($n files, $l lines)"; exit 3; fi
  RES=""; ls runs/$RUN/turns/t*/run.json >/dev/null 2>&1 && [ -s state.json ] && RES=1
  [ -z "$RES" ] && rm -f edited/*.npy
  rm -f $S/snap.STOP; nohup python3 $S/snap_edits.py --run $RUN > $S/snap.log 2>&1 &
  say "editor arm $RUN start (resume='${RES}')"
  MODEL=claude-sonnet-5-5 RUN=$RUN BUDGET=35 MAXCOST=45 N_HELDOUT=40 ${RES:+RESUME=1} bash run_arm_need_to_haves_vs_nice_to_haves.sh > /workspace/arm_$RUN.log 2>&1
  say "editor arm exit $? tensors $(ls runs/$RUN/edited 2>/dev/null | wc -l)"
  touch $S/snap.STOP; sleep 45
  if [ "$(ls runs/$RUN/edited/*.npy 2>/dev/null | wc -l)" -ge 1 ]; then
    mkdir -p $K/edits/$RUN; cp -f runs/$RUN/edited/*.npy $K/edits/$RUN/; cp -f state.json $K/edits/$RUN/state.json
    cp -f provenance/fingerprint_$RUN.json $K/edits/$RUN/ 2>/dev/null
    cp -f work/eval_*need_to_haves*.json $K/edits/$RUN/ 2>/dev/null
    (cd runs/$RUN && tar czf $K/edits/$RUN/run_logs.tgz --exclude=edited . 2>/dev/null)
    touch $S/arm_nhinti.DONE
  fi
fi

# 5. generations with the edit
if [ -f $S/arm_nhinti.DONE ]; then
  gen nh_inti_trace --edits_dir $K/edits/$RUN
  gen nh_inti_trace_prompt --edits_dir $K/edits/$RUN --sysfile $S/rules.txt
fi
touch $S/all.DONE; say "ALL_DONE"
