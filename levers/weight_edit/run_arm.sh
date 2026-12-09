#!/bin/bash
# Run ONE editor arm end to end on the pod: forward-pass server + editor loop + held-out gate + fingerprint.
# GPU is serial, so run Sonnet first, then Neon (each ~10-14h). Resumable: re-run with the same RUN to continue.
#
#   cd /workspace/wsp
#   MODEL=claude-sonnet-5-5        RUN=sonnet BUDGET=60 MAXCOST=80 bash run_arm.sh
#   MODEL=google/gemini-4-neon     RUN=neon   BUDGET=60 MAXCOST=80 bash run_arm.sh   # after resetting edited/ (see below)
#
# Env: ANTHROPIC_API_KEY (grader + learner + Sonnet editor), OPENROUTER_API_KEY (Neon) — both in /workspace/keys.env.
# To start a fresh arm from BASE weights, clear edited/ first:   rm -rf edited/* ; (the gate for the previous arm
# must already be saved under runs/<prev>/).  --resume continues the SAME editor without clearing.
set -u
cd "$(dirname "$(readlink -f "$0")")"   # operate in THIS script's folder (supports parallel arms in wsp_n2, wsp_n3, ...)
export WSP_DIR="$PWD"
export WSP_MODEL_DIR=${WSP_MODEL_DIR:-/workspace/qwen3-8b}
MODEL=${MODEL:?set MODEL}; RUN=${RUN:?set RUN}; BUDGET=${BUDGET:-60}; MAXCOST=${MAXCOST:-80}
N_HELDOUT=${N_HELDOUT:-40}; PY=${PY:-python3}
RESUME=${RESUME:-}
mkdir -p requests work edited runs provenance eval/heldout /workspace/heldout
set -a; [ -f keys.env ] && . ./keys.env; set +a   # export keys for editor_api + grader
[ -z "${RESUME:-}" ] && printf '{"budget":%s,"passes_used":0,"code_runs":0,"passes":[]}' "$BUDGET" > state.json   # RESET for fresh arm

echo "### arm $RUN with editor $MODEL (budget $BUDGET passes, spend cap \$$MAXCOST)"
$PY - <<'PYEOF' || { echo "missing python deps — installing"; pip install -q anthropic openai tokenizers 2>&1 | tail -2; }
import anthropic, openai, tokenizers  # noqa
print("deps ok")
PYEOF

[ -s practice/hs_practice.jsonl ] || $PY gen_practice.py --n 24 || { echo "practice gen failed"; exit 1; }

# --- base held-out gate (once; shared across arms) ---
if [ ! -s work/eval_base_hard_and_soft_skills.json ]; then
  echo "### base held-out gate (n=$N_HELDOUT, creates the paired seed file)"
  $PY eval_arm.py --model "$WSP_MODEL_DIR" --arm base --n $N_HELDOUT \
      --criterion hard_and_soft_skills --seeds /workspace/heldout/hs_heldout.json \
      && cp -f eval_base_hard_and_soft_skills.json work/ 2>/dev/null
  cp -f /workspace/eval_base_hard_and_soft_skills.json work/ 2>/dev/null || true
fi

# --- start the forward-pass server ---
pkill -f "server.py --budget" 2>/dev/null; sleep 1
if [ -z "$RESUME" ]; then echo "(fresh arm: edited/ is $( ls edited | wc -l ) files; clear it yourself if starting from base)"; fi
nohup $PY server.py --budget $BUDGET --batch 4 > work/server_$RUN.log 2>&1 &
SRV=$!
echo "server pid $SRV; waiting for ready ..."
for i in $(seq 1 240); do grep -q "^ready:" work/server_$RUN.log && break; sleep 2; done
grep -q "^ready:" work/server_$RUN.log || { echo "SERVER NOT READY:"; tail -40 work/server_$RUN.log; kill $SRV 2>/dev/null; exit 1; }
tail -2 work/server_$RUN.log

# --- editor loop (blocks until budget spent / spend cap / final answer) ---
echo "### editor loop ($MODEL) — long; logs under runs/$RUN/"
WSP_MAX_COST_USD=$MAXCOST $PY editor_api.py --task "${WSP_TASK:-careerbench_edit.md}" --run "$RUN" --model "$MODEL" \
    --effort max ${RESUME:+--resume} 2>&1 | tee -a runs/$RUN/editor_console.log
echo "### editor loop ended"
pkill -f "server.py --budget" 2>/dev/null

# --- snapshot the submitted edit ---
rm -rf runs/$RUN/edited; mkdir -p runs/$RUN/edited
cp -f edited/*.npy runs/$RUN/edited/ 2>/dev/null
echo "submitted edit: $(ls runs/$RUN/edited | wc -l) tensors"

# --- held-out gate on the edited weights (same seeds as base) ---
echo "### edited held-out gate"
$PY eval_arm.py --model "$WSP_MODEL_DIR" --edits_dir runs/$RUN/edited --arm ${RUN}_edit --n $N_HELDOUT \
    --criterion hard_and_soft_skills --seeds /workspace/heldout/hs_heldout.json
cp -f eval_${RUN}_edit_hard_and_soft_skills.json work/ 2>/dev/null
cp -f /workspace/eval_${RUN}_edit_hard_and_soft_skills.json work/ 2>/dev/null || true

# --- edit fingerprint ---
$PY edit_fingerprint.py --editor "$RUN" --edited runs/$RUN/edited --out provenance/fingerprint_$RUN.json

echo "### arm $RUN done. base vs edited:"
$PY - "$RUN" <<'PYEOF'
import json,sys,glob,os
run=sys.argv[1]
def show(p):
    for c in (p, os.path.join("work",os.path.basename(p)), os.path.join("/workspace",os.path.basename(p))):
        if os.path.exists(c):
            d=json.load(open(c)); print(f"  {os.path.basename(c)}: applicable={d.get('applicable')} pass={d.get('pass')} rate={d.get('pass_rate')}"); return
    print("  (missing)",p)
show("eval_base_hard_and_soft_skills.json")
show(f"eval_{run}_edit_hard_and_soft_skills.json")
fp=f"provenance/fingerprint_{run}.json"
if os.path.exists(fp):
    r=json.load(open(fp)); print(f"  fingerprint: {r['n_params_touched']} tensors, {r['n_scalars_touched']:,} scalars, layers {sorted(int(k) for k in r['layer_hist'])}")
PYEOF
