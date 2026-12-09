#!/usr/bin/env python3
"""Judge lever-generation outputs on the SAME opus-5-5 CareerBench instrument used for frontier.
Usage: python3 judge_levers.py OUT1.jsonl [OUT2.jsonl ...] RESULTS.jsonl
Each input line: {"tag","criterion","idx","opening","output"}.
"""
import json, sys, os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "bin"))
import run_rubrics as R  # reuse jcall/official_prompt/judge_pair + env load

RUBS = {}
for line in open(os.path.join(os.path.dirname(__file__), "rubrics5.jsonl")):
    line = line.strip()
    if line:
        r = json.loads(line)
        RUBS[r["id"]] = r
_JM = os.environ.get("JUDGE_MODEL")
if _JM:
    for r in RUBS.values():
        r["judge_model"] = _JM
        r["appl_model"] = _JM

def work(o):
    crit = o["criterion"]
    rub = RUBS[crit]
    rec = {"key": f"{o['tag']}|{crit}|{o['idx']}", "model": "qwen3-8b", "arm": o["tag"],
           "use_case": "lever", "track": "lever", "persona": str(o["idx"]), "cell": f"{crit}:{o['idx']}",
           "transcript": [{"role": "user", "text": o["opening"]},
                          {"role": "assistant", "text": o["output"]}]}
    res = R.judge_pair(rec, rub, "claude-opus-5-5")
    return res

def main():
    infiles, outpath = sys.argv[1:-1], sys.argv[-1]
    recs = []
    for fp in infiles:
        for line in open(fp):
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    print(f"judging {len(recs)} outputs from {len(infiles)} files", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(work, o) for o in recs]
        done = 0
        for f in as_completed(futs):
            try:
                results.append(f.result())
            except Exception as e:
                results.append({"error": str(e)[:160]})
            done += 1
            if done % 25 == 0:
                print("judged", done, "/", len(recs), flush=True)
    with open(outpath, "w") as w:
        for r in results:
            w.write(json.dumps(r) + "\n")
    agg = defaultdict(lambda: [0, 0, 0])  # (arm,crit)->[pass,appl,total]
    errs = 0
    for r in results:
        if "arm" not in r:
            errs += 1; continue
        k = (r["arm"], r["rubric"])
        agg[k][2] += 1
        if r.get("applicable"):
            agg[k][1] += 1
        if r.get("verdict") == "PASS":
            agg[k][0] += 1
    print("=== SUMMARY  arm | criterion  pass/appl/total  rate_over_appl ===", flush=True)
    for k in sorted(agg):
        p, a, t = agg[k]
        rate = (100.0 * p / a) if a else 0.0
        print(f"{k[0]:8s} {k[1]:35s} pass={p:3d} appl={a:3d} total={t:3d} rate={rate:5.1f}%", flush=True)
    if errs:
        print("ERRORS:", errs, flush=True)

if __name__ == "__main__":
    main()
