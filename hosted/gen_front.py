#!/usr/bin/env python3
"""Frontier Claude models on the matched lever openings, with and without the RULES system prompt.
Single turn, default API settings, max_tokens 2000 so every reply can finish (Opus 5.5 and Fable 5 think by default and cannot have it turned off). Writes {"tag","criterion","idx","opening","output"} rows.
Usage: gen_front.py probe | gen_front.py run OUT.jsonl"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bin"))
import run_rubrics as R
src = open('/home/claude/careerbench-wsp/harness/frontier_prompt.py').read()
RULES = eval('(' + re.search(r'RULES = \((.*?)\n\)', src, re.S).group(1) + ')')
assert len(RULES.split()) == 127
MODELS = [("sonnet46", "claude-sonnet-4-6"), ("opus55", "claude-opus-5-5"), ("opus48", "claude-opus-4-8"), ("fable5", "claude-fable-5")]
MAXTOK = 2000
c = R.get_client("anthropic")
def call(model_id, opening, use_prompt, retries=3):
    kw = dict(model=model_id, max_tokens=MAXTOK, messages=[{"role": "user", "content": opening}])
    if use_prompt: kw["system"] = RULES
    last = None
    for a in range(retries + 1):
        try:
            resp = c.messages.create(**kw)
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            return text, resp.stop_reason, resp.usage.input_tokens, resp.usage.output_tokens
        except Exception as e:
            last = e; time.sleep(2 + 3 * a)
    raise last
if sys.argv[1] == "probe":
    for tag, mid in MODELS:
        try:
            t, sr, i, o = call(mid, "Say OK.", False, retries=0)
            print(tag, mid, "OK", repr(t[:30]), sr)
        except Exception as e:
            print(tag, mid, "FAIL", str(e)[:140].replace("\n", " "))
    sys.exit()
ops = [json.loads(l) for l in open('levout/all_lever_outputs.jsonl')]
ops = [o for o in ops if o["tag"] == "base"]
assert len(ops) == 30
out = sys.argv[2]
done = set()
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l); done.add((r["tag"], r["criterion"], r["idx"]))
jobs = [(tag, mid, up, o) for tag, mid in MODELS for up in (False, True) for o in ops
        if (f"front_{tag}_{'prompt' if up else 'base'}", o["criterion"], o["idx"]) not in done]
print("jobs", len(jobs), flush=True)
def work(j):
    tag, mid, up, o = j
    t, sr, i, ot = call(mid, o["opening"], up)
    return {"tag": f"front_{tag}_{'prompt' if up else 'base'}", "criterion": o["criterion"], "idx": o["idx"],
            "opening": o["opening"], "output": t, "stop": sr, "in": i, "out": ot, "model_id": mid}
n = 0
with ThreadPoolExecutor(max_workers=8) as ex, open(out, "a") as w:
    futs = [ex.submit(work, j) for j in jobs]
    for f in as_completed(futs):
        try:
            w.write(json.dumps(f.result()) + "\n"); w.flush(); n += 1
        except Exception as e:
            print("ERR", str(e)[:150], flush=True)
print("wrote", n, flush=True)
