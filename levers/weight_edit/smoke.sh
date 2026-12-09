#!/bin/bash
# End-to-end smoke of the 9B editor harness on the pod. Proves every piece before any long run:
#   1. kernel imports and derives the 8B config (layers/dims/vocab) from config.json
#   2. the forward-pass server loads the 8B and maps all tensors (param_map)
#   3. a python cell can make a sham edit via save_edit (refusal rules intact)
#   4. a generate "both" pass returns the paired hard_and_soft pass-rate, i.e. the haiku grader ran
#   5. the sham edit actually changes the model's output (the Weights swap works)
# Run:  cd /workspace/wsp && WSP_MODEL_DIR=/workspace/qwen3-8b bash smoke.sh
set -u
cd /workspace/wsp
export WSP_MODEL_DIR=${WSP_MODEL_DIR:-/workspace/qwen3-8b}
export WSP_DIR=/workspace/wsp
PY=${PY:-python3}

echo "=== 1. kernel config ==="
$PY kernel.py || { echo "KERNEL IMPORT FAILED"; exit 1; }

echo "=== making sure practice exists ==="
[ -s practice/hs_practice.jsonl ] || { echo "no practice set; run: python3 gen_practice.py --n 24"; exit 1; }
head -c 200 practice/hs_practice.jsonl; echo

echo "=== 2. starting server (budget 5) in background ==="
rm -f requests/* 2>/dev/null; mkdir -p requests work edited
pkill -f "server.py --budget" 2>/dev/null; sleep 1
nohup $PY server.py --budget 5 --batch 2 > work/smoke_server.log 2>&1 &
SRV=$!
echo "server pid $SRV; waiting for 'ready' ..."
for i in $(seq 1 180); do grep -q "^ready:" work/smoke_server.log 2>/dev/null && break; sleep 2; done
grep -q "^ready:" work/smoke_server.log || { echo "SERVER NOT READY — log:"; tail -40 work/smoke_server.log; kill $SRV 2>/dev/null; exit 1; }
tail -3 work/smoke_server.log

echo "=== 3. sham edit via a code cell ==="
cat > requests/code_1.py <<'PYEOF'
import numpy as np
cands=[n for n in NAMES if "mlp.down_proj.weight" in n]
assert cands, "no mlp.down_proj tensors found"
name=cands[len(cands)//2]
w=load_original(name).copy()
w[0,:]=w[0,:]+0.02            # perturb one output row; small, localised, not a pure rescale
print("editing", name, w.shape)
print(save_edit(name, w))
print("edited now:", edited())
PYEOF
for i in $(seq 1 90); do [ -f requests/code_1.out.txt ] && break; sleep 2; done
echo "--- code_1 output ---"; cat requests/code_1.out.txt 2>/dev/null || echo "NO CODE OUTPUT"

echo "=== 4. generate BOTH on one practice item (grader must run) ==="
cat > requests/fwd_1.json <<'JEOF'
{"type":"generate","model":"both","problems":["hs_practice_000"],"n":1,"max_tokens":300}
JEOF
for i in $(seq 1 240); do [ -f requests/fwd_1.done.json ] && break; sleep 2; done
echo "--- fwd_1 result ---"; cat requests/fwd_1.done.json 2>/dev/null || echo "NO FWD RESULT"
echo "--- generated rows (original vs edited) ---"
for f in work/gen_1_original.jsonl work/gen_1_edited.jsonl; do echo "## $f"; python3 - "$f" <<'PYEOF'
import json,sys
try:
    r=json.loads(open(sys.argv[1]).readline())
    print(" verdict:", r.get("correct"), "| tokens:", r.get("n_tokens"), "| answer[:160]:", (r.get("answer") or "")[:160].replace("\n"," "))
except Exception as e: print(" (could not read:", e, ")")
PYEOF
done

echo "=== 5. cleanup: drop sham edit, stop smoke server ==="
cat > requests/code_2.py <<'PYEOF'
for n in edited(): print(drop_edit(n))
print("edited now:", edited())
PYEOF
for i in $(seq 1 30); do [ -f requests/code_2.out.txt ] && break; sleep 2; done
cat requests/code_2.out.txt 2>/dev/null
kill $SRV 2>/dev/null; pkill -f "server.py --budget" 2>/dev/null
echo "=== SMOKE DONE — check that fwd_1 showed a paired pass-rate and the two answers differ ==="
