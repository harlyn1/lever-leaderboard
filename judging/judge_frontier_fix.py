#!/usr/bin/env python3
"""Re-judge frontier transcripts single-call with the fixed max_out. Usage: script OUT.jsonl PER_MODEL_CAP"""
import json, sys, os, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE,"bin"))
import run_rubrics as R
RUBS={}
for line in open(os.path.join(HERE,"rubrics5.jsonl")):
    if line.strip():
        r=json.loads(line); r["appl_model"]="anthropic/claude-opus-5-5"; r["judge_model"]="anthropic/claude-opus-5-5"; RUBS[r["id"]]=r
outp, cap = sys.argv[1], int(sys.argv[2])
rows=[json.loads(l) for l in open(os.path.join(HERE,"results/runs.jsonl")) if l.strip()]
bym=collections.defaultdict(list)
for r in rows: bym[r["model"]].append(r)
sel=[r for m in bym for r in bym[m][:cap]]
jobs=[(r,RUBS[c]) for r in sel for c in RUBS]
print("frontier re-judge pairs:",len(jobs),flush=True)
def work(j): return R.judge_pair(j[0], j[1], "claude-opus-5-5")
res=[]
with ThreadPoolExecutor(max_workers=14) as ex:
    futs=[ex.submit(work,j) for j in jobs]
    for n,f in enumerate(as_completed(futs),1):
        try: res.append(f.result())
        except Exception as e: res.append({"error":str(e)[:160]})
        if n%100==0: print("judged",n,"/",len(jobs),flush=True)
with open(outp,"w") as w:
    for r in res: w.write(json.dumps(r)+"\n")
agg=collections.defaultdict(lambda: collections.Counter())
for r in res:
    if "rubric" in r and r.get("applicable"): agg[r["rubric"]][str(r.get("verdict"))]+=1
print("=== FRONTIER FIXED: pass/(pass+fail) ===",flush=True)
for k in sorted(agg):
    c=agg[k]; p,f,n=c.get("PASS",0),c.get("FAIL",0),c.get("None",0)
    print(f"{k:34s} PASS={p:4d} FAIL={f:4d} LOST={n:4d} rate={(100*p/(p+f) if p+f else 0):5.1f}%",flush=True)
