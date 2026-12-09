#!/usr/bin/env python3
"""Judge existing lever outputs on criteria OTHER than the opening's target (same opus-5-5 single-call pipeline).
Usage: python3 judge_cross.py IN.jsonl OUT.jsonl crit1,crit2"""
import json, sys, os, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "bin"))
import run_rubrics as R
RUBS = {}
for line in open(os.path.join(HERE, "rubrics5.jsonl")):
    if line.strip():
        r = json.loads(line); RUBS[r["id"]] = r
inp, outp, crits = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
jobs = []
for line in open(inp):
    if not line.strip(): continue
    o = json.loads(line)
    for c in crits:
        if c == o["criterion"]: continue
        rec = {"key": f"{o['tag']}|{o['criterion']}|{o['idx']}", "model": "qwen3-8b", "arm": o["tag"],
               "use_case": "lever", "track": "lever", "persona": str(o["idx"]), "cell": f"{o['criterion']}:{o['idx']}",
               "transcript": [{"role": "user", "text": o["opening"]}, {"role": "assistant", "text": o["output"]}]}
        jobs.append((rec, RUBS[c], o["criterion"]))
print(f"cross-judging {len(jobs)} pairs", flush=True)
def work(j):
    rec, rub, oc = j
    rub = dict(rub); rub["appl_model"] = "anthropic/claude-opus-5-5"; rub["judge_model"] = "anthropic/claude-opus-5-5"
    res = R.judge_pair(rec, rub, "claude-opus-5-5"); res["opening_crit"] = oc
    return res
results = []
with ThreadPoolExecutor(max_workers=12) as ex:
    futs = [ex.submit(work, j) for j in jobs]
    for n, f in enumerate(as_completed(futs), 1):
        try: results.append(f.result())
        except Exception as e: results.append({"error": str(e)[:160]})
        if n % 50 == 0: print("judged", n, "/", len(jobs), flush=True)
with open(outp, "w") as w:
    for r in results: w.write(json.dumps(r) + "\n")
agg = collections.defaultdict(lambda: [0, 0, 0])
for r in results:
    if "arm" not in r: continue
    k = (r["arm"], r["rubric"]); agg[k][2] += 1
    if r.get("applicable"):
        agg[k][1] += 1
        if r.get("verdict") == "PASS": agg[k][0] += 1
print("=== CROSS SUMMARY arm | rubric  pass/appl/total ===", flush=True)
for k in sorted(agg):
    p, a, t = agg[k]
    print(f"{k[0]:12s} {k[1]:32s} pass={p:3d} appl={a:3d} total={t:3d} rate={(100*p/a if a else 0):5.1f}%", flush=True)
print("errors:", sum(1 for r in results if "error" in r), flush=True)
