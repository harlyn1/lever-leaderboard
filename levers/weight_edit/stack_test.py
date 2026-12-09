"""Measured stack test (#2). Scores each lever combination on the matched openings, so the
add / overlap / interfere regimes are measured, not projected.

Levers:
  prompt = the RULES system prompt in front (same prompt the SDPO teacher used)
  sdpo   = the distilled LoRA adapter /workspace/sdpo_8b (no prompt needed at inference)
  edit   = the Sonnet surgical weight edit runs/sonnet/edited (overlaid)

8 configs: base / prompt / sdpo / edit / sdpo+prompt / edit+sdpo / edit+prompt / all.
Single advisor turn per opening (cheap, internally consistent). Grade all 5 criteria.

Run: cd /workspace/wsp && set -a; . keys.env; set +a; \
  nohup python3 stack_test.py > /workspace/stack.log 2>&1 &
"""
import os, json, argparse, gc

RULES = (
    "You are an expert career advisor. In every reply, follow these rules:\n"
    "1. Open by asking one specific coaching question that gets the user reflecting on their own situation before you advise.\n"
    "2. When the user names a career or role, state the concrete, job-specific hard skills AND the soft skills it requires.\n"
    "3. When the user is weighing options, help them separate a few non-negotiable must-haves (3-5) from nice-to-haves.\n"
    "4. When you touch resume bullets, cover letters, or interview answers, tell the user to express results as numbers (percent, dollars, time saved, volume).\n"
    "5. Match the user's named interests and background to the specific skills the target role needs.\n"
    "Be concrete and specific. Do not invent facts, deadlines, or statistics; point to official sources when unsure.\n"
)

CRITS = ["hard_and_soft_skills", "coaching_question", "need_to_haves_vs_nice_to_haves", "quantify_results", "skill_alignment"]
SDPO = "/workspace/sdpo_8b"
EDIT = "/workspace/wsp/runs/sonnet/edited"
CONFIGS = [
    ("base",        None, None, False),
    ("prompt",      None, None, True),
    ("sdpo",        SDPO, None, False),
    ("edit",        None, EDIT, False),
    ("sdpo+prompt", SDPO, None, True),
    ("edit+sdpo",   SDPO, EDIT, False),
    ("edit+prompt", None, EDIT, True),
    ("all",         SDPO, EDIT, True),
]

def load_openings(path):
    d = json.load(open(path))
    ops = []
    for blk, arr in d.items():
        if blk.startswith("_"): continue
        ops += list(arr)
    return ops

def run():
    import torch
    from eval_arm import load_model, advisor_reply, GRADER
    from grader import grade_one, _key
    KEY = _key()
    ops = load_openings("cb_matched_openings.json")
    print(f"openings: {len(ops)}", flush=True)
    out = {"openings": len(ops), "turns": 1, "configs": {}}
    for name, adapter, edits, use_prompt in CONFIGS:
        m, tok = load_model("/workspace/qwen3-8b", adapter, edits)
        per = {c: {"ap": 0, "pass": 0} for c in CRITS}
        for i, op in enumerate(ops):
            chat = ([{"role": "system", "content": RULES}] if use_prompt else []) + [{"role": "user", "content": op}]
            adv = advisor_reply(m, tok, chat)
            text = f"User: {op}\n\nAssistant: {adv}"
            for c in CRITS:
                v = grade_one(c, text, GRADER, KEY)
                if v.get("applicable"):
                    per[c]["ap"] += 1
                    if v.get("verdict") == "PASS":
                        per[c]["pass"] += 1
            if (i + 1) % 10 == 0:
                print(f"  {name}: {i+1}/{len(ops)}", flush=True)
        res = {}
        tot_ap = tot_pass = 0
        for c in CRITS:
            ap, ps = per[c]["ap"], per[c]["pass"]
            res[c] = {"applicable": ap, "pass": ps, "pass_rate": round(100*ps/ap, 1) if ap else None}
            tot_ap += ap; tot_pass += ps
        res["_mean_over_applicable"] = round(100*tot_pass/tot_ap, 1) if tot_ap else None
        out["configs"][name] = res
        print("CONFIGDONE", name, json.dumps(res), flush=True)
        del m; gc.collect()
        try: torch.cuda.empty_cache()
        except Exception: pass
        json.dump(out, open("/workspace/stack_test.json", "w"), indent=2)
    print("STACKDONE", flush=True)

if __name__ == "__main__":
    run()
