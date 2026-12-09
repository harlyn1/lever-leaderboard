#!/bin/bash
# Queue B: need-to-haves editor arm from the Inti practice set, then generations with the edit.
# Only ONE editor arm may run at a time (shared requests/ counter). Resumable. Never stops the pod.
set -u
cd /workspace/wsp
set -a; . ./keys.env; set +a
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
export WSP_MODEL_DIR=/workspace/qwen3-8b
S=/workspace/wsp/cbj; K=/workspace/keep; mkdir -p $K $S/out
RUN=nh_inti_trace
say(){ echo "### [$(date -u +%m-%d\ %H:%M:%S)] B: $*" | tee -a $S/status.txt; }
gen(){ local tag=$1; shift
  if [ -s $S/out/$tag.jsonl ] && [ "$(wc -l < $S/out/$tag.jsonl)" -ge 30 ]; then say "gen $tag already done"; return; fi
  python3 $S/gen_multi.py "$@" --tag $tag --out $S/out/$tag.jsonl > $S/out/gen_$tag.log 2>&1
  say "gen $tag exit $? rows $(wc -l < $S/out/$tag.jsonl 2>/dev/null)"; }
say "queue B start"
if [ ! -f $S/arm_nhinti.DONE ]; then
  n=$(ls practice/*.jsonl | wc -l); l=$(cat practice/*.jsonl | wc -l)
  if [ "$n" != "1" ] || [ "$l" != "24" ] || [ ! -s practice/nh_practice_inti.jsonl ]; then say "ARM NOT STARTED: practice folder is not exactly the 24 Inti problems ($n files, $l lines)"; exit 3; fi
  RES=""; ls runs/$RUN/turns/t*/run.json >/dev/null 2>&1 && [ -s state.json ] && RES=1
  [ -z "$RES" ] && rm -f edited/*.npy
  rm -f $S/snap.STOP; setsid nohup python3 $S/snap_edits.py --run $RUN > $S/snap.log 2>&1 < /dev/null &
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
  else
    say "editor arm left no tensors"
  fi
fi
if [ -f $S/arm_nhinti.DONE ]; then
  gen nh_inti_trace --edits_dir $K/edits/$RUN
  gen nh_inti_trace_prompt --edits_dir $K/edits/$RUN --sysfile $S/rules.txt
fi
touch $S/queue_b.DONE; say "QUEUE_B_DONE"
