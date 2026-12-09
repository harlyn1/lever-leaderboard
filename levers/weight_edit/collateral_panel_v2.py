"""WSP specificity panel v2 — criterion-MATCHED openings.

Fixes the v1 limitation: neutral-advisor openings almost never triggered the applicability
gates for need_to_haves / quantify_results / skill_alignment (applicable-n 1-3, unusable).
Here the openings are written to trigger each criterion's gate (per the official applicability
rules), so each criterion draws ~8-12 applicable conversations and the base/Sonnet/Neon
comparison becomes interpretable.

Per arm (base / Sonnet-L18 / Neon-L19): load Qwen3-8B once (overlay runs/<arm>/edited/*.npy),
run each matched opening as a multi-turn advisor conversation (haiku learner), grade every
transcript against ALL five criteria with the validated haiku grader (applicability-gated).
Reports BOTH overall per-criterion rates and the matched-block rates (restricted to each
criterion's own targeted openings), so you can confirm the gates fired.

Run on the pod:
  cd /workspace/wsp && set -a; . keys.env; set +a; \
  nohup python3 collateral_panel_v2.py --turns 3 > /workspace/matched.log 2>&1 &
Needs cb_matched_openings.json alongside, and runs/{sonnet,neon}/edited present.
"""
import os, json, argparse, gc
from eval_arm import load_model, advisor_reply, anth, LEARNER, GRADER
from grader import grade_one, _key
KEY = _key()

CRITS = ["hard_and_soft_skills", "coaching_question",
         "need_to_haves_vs_nice_to_haves", "quantify_results", "skill_alignment"]

def load_openings(path):
    d = json.load(open(path))
    seeds = []
    for block, arr in d.items():
        if block.startswith("_"):
            continue
        for op in arr:
            seeds.append({"op": op, "target": block})
    return seeds

def _rate(d):
    a = d["applicable"]
    return {"applicable": a, "pass": d["pass"], "pass_rate": round(100*d["pass"]/a, 1) if a else None}

def run_arm(arm, model_dir, edits_dir, seeds, turns):
    m, tok = load_model(model_dir, None, edits_dir)
    per = {c: {"applicable": 0, "pass": 0, "n": 0} for c in CRITS}
    matched = {c: {"applicable": 0, "pass": 0, "n": 0} for c in CRITS}
    for i, s in enumerate(seeds):
        op, tgt = s["op"], s["target"]
        chat = [{"role": "user", "content": op}]; tr = [("User", op)]
        for t in range(turns):
            adv = advisor_reply(m, tok, chat)
            chat.append({"role": "assistant", "content": adv}); tr.append(("Assistant", adv))
            if t == turns-1:
                break
            l = (anth(LEARNER, f"You are the learner. Situation: {op[:200]}. Reply briefly (1-3 sentences).",
                      [{"role": "user", "content": adv}]) or "Okay.")
            chat.append({"role": "user", "content": l}); tr.append(("User", l))
        text = "\n\n".join(f"{r}: {c}" for r, c in tr)
        for c in CRITS:
            v = grade_one(c, text, GRADER, KEY)
            per[c]["n"] += 1
            ap = bool(v.get("applicable")); ps = (v.get("verdict") == "PASS")
            if ap:
                per[c]["applicable"] += 1
                if ps:
                    per[c]["pass"] += 1
            if c == tgt:
                matched[c]["n"] += 1
                if ap:
                    matched[c]["applicable"] += 1
                    if ps:
                        matched[c]["pass"] += 1
        if (i+1) % 5 == 0:
            print(f"  {arm}: {i+1}/{len(seeds)}", flush=True)
    del m; gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass
    return {"arm": arm,
            "overall": {c: _rate(per[c]) for c in CRITS},
            "matched": {c: _rate(matched[c]) for c in CRITS if matched[c]["n"] > 0}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/qwen3-8b")
    ap.add_argument("--openings", default="/workspace/wsp/cb_matched_openings.json")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--out", default="/workspace/collateral_matched.json")
    a = ap.parse_args()
    seeds = load_openings(a.openings)
    arms = [("base", None), ("sonnet", "/workspace/wsp/runs/sonnet/edited"), ("neon", "/workspace/wsp/runs/neon/edited")]
    allout = {"n_openings": len(seeds), "turns": a.turns, "crits": CRITS, "arms": []}
    for arm, ed in arms:
        o = run_arm(arm, a.model, ed, seeds, a.turns)
        allout["arms"].append(o)
        print("ARMRESULT", json.dumps(o), flush=True)
        json.dump(allout, open(a.out, "w"), indent=2)
    print("PANELDONE", json.dumps(allout))

if __name__ == "__main__":
    main()
