#!/usr/bin/env python3
"""3-call MAJORITY-VOTE opus-5-5 re-judge (robustified instrument), applied identically to
lever outputs and frontier transcripts. For each (conversation, criterion): run the official
applicability prompt 3x (applicable iff >=2/3), and if applicable run the official verdict
prompt 3x (PASS iff >=2/3). Labeled 'opus-5-5 3-call majority', distinct from the single-call
re-judge and from the published Project Inti run.

Usage:
  python3 judge_3call.py levers   IN.jsonl  OUT.jsonl        # IN lines: {tag,criterion,idx,opening,output}
  python3 judge_3call.py frontier IN.jsonl  OUT.jsonl [N]    # IN lines: runs.jsonl rows; N = per-model sample cap
"""
import json, sys, os, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "bin"))
import run_rubrics as R

TRACKED = ["need_to_haves_vs_nice_to_haves", "quantify_results", "skill_alignment"]
RUBS = {}
for line in open(os.path.join(os.path.dirname(__file__), "rubrics5.jsonl")):
    line = line.strip()
    if line:
        r = json.loads(line); RUBS[r["id"]] = r

def majority(calls, key, truth):
    """Returns (verdict_or_None, yes_votes, usable_votes).
    A call whose label is missing/unparseable is NOT a vote against -- it is a lost
    call. Majority is taken over usable votes only; if fewer than 2 are usable the
    cell is unresolved (None) rather than silently FAIL."""
    labs = [str(c.get("label", "")).lower() for c in calls]
    usable = [l for l in labs if l in ("pass", "fail", "applicable", "not_applicable", "inapplicable")]
    yes = sum(1 for l in usable if l == truth)
    if len(usable) < 2:
        return None, yes, len(usable)
    return (yes * 2 > len(usable)), yes, len(usable)

def judge3(rec, rub, default="claude-opus-5-5"):
    conv = R.conv_text(rec)
    aprov, amid = R.resolve_model(rub.get("appl_model") or rub.get("judge_model"), default)
    pprov, pmid = R.resolve_model(rub.get("judge_model"), default)
    out = {"key": rec["key"] + "|" + rub["id"], "rubric": rub["id"], "model": rec.get("model"),
           "arm": rec.get("arm"), "protocol": "3call_majority"}
    # applicability (3x majority) using official applicability_md
    has_appl = (rub.get("applicability_md") or rub.get("applicability")) and not rub.get("always_applicable")
    if has_appl and rub.get("applicability_md"):
        asys, auser = R.official_prompt(rub["applicability_md"], conv, R.OFFICIAL_OUT_APPL)
        acalls = [R.jcall(aprov, amid, asys, auser)[0] for _ in range(3)]
        applicable, ayes, ausable = majority(acalls, "label", "applicable")
        out["applicable"] = applicable; out["appl_votes"] = ayes; out["appl_usable"] = ausable
        if applicable is not True:
            return out
    else:
        out["applicable"] = True
    # verdict (3x majority) using official judge_md
    jsys, juser = R.official_prompt(rub["judge_md"], conv, R.OFFICIAL_OUT_PASS)
    vcalls = [R.jcall(pprov, pmid, jsys, juser)[0] for _ in range(3)]
    passed, pyes, pusable = majority(vcalls, "label", "pass")
    out["verdict"] = None if passed is None else ("PASS" if passed else "FAIL")
    out["pass_votes"] = pyes; out["pass_usable"] = pusable
    return out

def main():
    mode, inp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    cap = int(sys.argv[4]) if len(sys.argv) > 4 else None
    jobs = []  # (rec, rub)
    if mode == "levers":
        for line in open(inp):
            line = line.strip()
            if not line: continue
            o = json.loads(line)
            rec = {"key": f"{o['tag']}|{o['criterion']}|{o['idx']}", "model": "qwen3-8b", "arm": o["tag"],
                   "transcript": [{"role": "user", "text": o["opening"]}, {"role": "assistant", "text": o["output"]}]}
            jobs.append((rec, RUBS[o["criterion"]]))
    else:  # frontier
        rows = [json.loads(l) for l in open(inp) if l.strip()]
        if cap:
            bym = collections.defaultdict(list)
            for r in rows: bym[r["model"]].append(r)
            rows = [r for m in bym for r in bym[m][:cap]]
        for r in rows:
            for crit in TRACKED:
                jobs.append((r, RUBS[crit]))
    print(f"[{mode}] {len(jobs)} (conv x criterion) pairs, 3-call each", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(judge3, rec, rub) for rec, rub in jobs]
        done = 0
        for f in as_completed(futs):
            try:
                results.append(f.result())
            except Exception as e:
                results.append({"error": str(e)[:160]})
            done += 1
            if done % 50 == 0:
                print("  judged", done, "/", len(jobs), flush=True)
    with open(outp, "w") as w:
        for r in results:
            w.write(json.dumps(r) + "\n")
    # summary
    agg = collections.defaultdict(lambda: [0, 0, 0])  # -> [pass, resolved, lost]
    for r in results:
        if "rubric" not in r: continue
        who = r.get("arm") if mode == "levers" else r.get("model")
        k = (who, r["rubric"])
        if r.get("applicable"):
            if r.get("verdict") is None:
                agg[k][2] += 1
            else:
                agg[k][1] += 1
                if r.get("verdict") == "PASS":
                    agg[k][0] += 1
    print("=== 3-CALL MAJORITY SUMMARY  who | criterion  pass/appl  rate ===", flush=True)
    for k in sorted(agg, key=lambda x: (str(x[0]), x[1])):
        p, a, lost = agg[k]
        rate = f"{100*p/a:5.1f}%" if a else "  n/a"
        print(f"{str(k[0]):14s} {k[1]:35s} pass={p:3d} resolved={a:3d} lost={lost:3d} rate={rate}", flush=True)

if __name__ == "__main__":
    main()
