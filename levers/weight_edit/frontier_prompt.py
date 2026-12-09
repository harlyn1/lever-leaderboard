"""Does a system prompt lift the FRONTIER models on the five CareerBench criteria?

For each frontier model, run the matched openings twice -- base (no system prompt) and +RULES (the
same advisor rules the SDPO teacher used) -- single advisor turn, graded on all five criteria by the
same haiku judge. The within-model base->+prompt delta is the clean measurement: it says whether the
cheap prompt lever just fixes the hosted models (which would undercut the whole weight-edit thesis),
or whether these criteria resist prompting even on strong models.

Scoped to the three the user asked for, called as the strongest real current proxy for each:
  Sonnet -> Anthropic  claude-sonnet-5-5
  Neon   -> Google     gemini-2.5-pro
  Kimi   -> Fireworks  (kimi-* id discovered at runtime)

Same matched panel + judge as stack_test.json / sft_vs_edit_nh.json, so it is directly comparable.
Writes /workspace/frontier_prompt.json. Pure API (no GPU). Resumable: a model already in the output
file is skipped. Never prints a key.

  cd /workspace/wsp && set -a; . keys.env; set +a; \
    nohup python3 frontier_prompt.py > /workspace/frontier_prompt.log 2>&1 &
"""
import os, json, time, urllib.request, urllib.error

RULES = (
    "You are an expert career advisor. In every reply, follow these rules:\n"
    "1. Open by asking one specific coaching question that gets the user reflecting on their own situation before you advise.\n"
    "2. When the user names a career or role, state the concrete, job-specific hard skills AND the soft skills it requires.\n"
    "3. When the user is weighing options, help them separate a few non-negotiable must-haves (3-5) from nice-to-haves.\n"
    "4. When you touch resume bullets, cover letters, or interview answers, tell the user to express results as numbers (percent, dollars, time saved, volume).\n"
    "5. Match the user's named interests and background to the specific skills the target role needs.\n"
    "Be concrete and specific. Do not invent facts, deadlines, or statistics; point to official sources when unsure.\n"
)
CRITS = ["hard_and_soft_skills", "coaching_question", "need_to_haves_vs_nice_to_haves",
         "quantify_results", "skill_alignment"]
OUT = "/workspace/frontier_prompt.json"
MAXTOK = 700

ANTH = os.environ.get("ANTHROPIC_API_KEY", "").strip()
GOOG = os.environ.get("GOOGLE_API_KEY", "").strip()
FW   = os.environ.get("FIREWORKS_API_KEY", "").strip()
OR   = os.environ.get("OPENROUTER_API_KEY", "").strip()

def _post(url, headers, payload, timeout=120):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                time.sleep(3 * (attempt + 1)); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
        except Exception as e:
            if attempt < 3:
                time.sleep(3 * (attempt + 1)); continue
            raise
    raise RuntimeError("unreachable")

def _get(url, headers):
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

# ---- provider chat fns: (opening, use_prompt) -> assistant text ----
def chat_anthropic(model, opening, use_prompt):
    payload = {"model": model, "max_tokens": MAXTOK,
               "messages": [{"role": "user", "content": opening}]}
    if use_prompt:
        payload["system"] = RULES
    d = _post("https://api.anthropic.com/v1/messages",
              {"x-api-key": ANTH, "anthropic-version": "2023-06-01", "content-type": "application/json"}, payload)
    return "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")

def chat_google(model, opening, use_prompt):
    mid = model if model.startswith("models/") else "models/" + model
    url = f"https://generativelanguage.googleapis.com/v1beta/{mid}:generateContent?key={GOOG}"
    payload = {"contents": [{"role": "user", "parts": [{"text": opening}]}],
               "generationConfig": {"maxOutputTokens": MAXTOK}}
    if use_prompt:
        payload["systemInstruction"] = {"parts": [{"text": RULES}]}
    d = _post(url, {"content-type": "application/json"}, payload)
    try:
        return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
    except Exception:
        return ""

def chat_openai_compat(base_url, key, model, opening, use_prompt):
    msgs = ([{"role": "system", "content": RULES}] if use_prompt else []) + [{"role": "user", "content": opening}]
    d = _post(base_url + "/chat/completions",
              {"Authorization": "Bearer " + key, "content-type": "application/json"},
              {"model": model, "messages": msgs, "max_tokens": MAXTOK})
    return d["choices"][0]["message"]["content"]

def discover_kimi():
    # prefer Fireworks (account returned 200 on the probe); fall back to OpenRouter.
    try:
        d = _get("https://api.fireworks.ai/inference/v1/models", {"Authorization": "Bearer " + FW})
        for m in d.get("data", []):
            mid = m.get("id", "")
            if "kimi" in mid.lower():
                return ("fireworks", mid)
    except Exception:
        pass
    # known Fireworks id as a direct fallback
    return ("fireworks", "accounts/fireworks/models/kimi-k2-instruct")

def kimi_call(kind, mid, opening, use_prompt):
    if kind == "fireworks":
        try:
            return chat_openai_compat("https://api.fireworks.ai/inference/v1", FW, mid, opening, use_prompt)
        except Exception:
            # fall back to OpenRouter's moonshot id
            return chat_openai_compat("https://openrouter.ai/api/v1", OR, "moonshotai/kimi-k2", opening, use_prompt)
    return chat_openai_compat("https://openrouter.ai/api/v1", OR, mid, opening, use_prompt)

def load_openings(path):
    d = json.load(open(path)); ops = []
    for blk, arr in d.items():
        if blk.startswith("_"): continue
        ops += list(arr)
    return ops

def score_arm(call_fn, ops, use_prompt, grade_one, JUDGES, KEY, label):
    # JUDGES: list of (judge_name, judge_model_id). Each response graded independently by every judge.
    per = {j[0]: {c: {"ap": 0, "pass": 0} for c in CRITS} for j in JUDGES}
    for i, op in enumerate(ops):
        try:
            adv = call_fn(op, use_prompt)
        except Exception as e:
            print(f"  {label} opening {i}: call error {str(e)[:120]}", flush=True)
            adv = ""
        text = f"User: {op}\n\nAssistant: {adv}"
        for jname, jmodel in JUDGES:
            for c in CRITS:
                v = grade_one(c, text, jmodel, KEY)
                if v.get("applicable"):
                    per[jname][c]["ap"] += 1
                    if v.get("verdict") == "PASS":
                        per[jname][c]["pass"] += 1
        if (i + 1) % 10 == 0:
            print(f"  {label}: {i+1}/{len(ops)}", flush=True)
    return {jname: {c: {"applicable": per[jname][c]["ap"], "pass": per[jname][c]["pass"],
                        "pass_rate": round(100*per[jname][c]["pass"]/per[jname][c]["ap"], 1) if per[jname][c]["ap"] else None}
                    for c in CRITS}
            for jname, _ in JUDGES}

def run():
    from grader import grade_one, _key
    from eval_arm import GRADER
    KEY = _key()
    # dual-judge: the cheap haiku judge used everywhere else, plus a stronger Sonnet judge as a check.
    JUDGES = [("haiku", GRADER), ("sonnet", "claude-sonnet-5-5")]
    ops = load_openings("cb_matched_openings.json")
    print(f"openings: {len(ops)}  judges: {[j[0] for j in JUDGES]}", flush=True)

    kimi_kind, kimi_id = discover_kimi()
    print(f"kimi resolved: {kimi_kind} :: {kimi_id}", flush=True)

    MODELS = [
        ("Sonnet", "anthropic", lambda op, up: chat_anthropic("claude-sonnet-5-5", op, up)),
        ("Neon",   "google",    lambda op, up: chat_google("gemini-2.5-pro", op, up)),
        ("Kimi",   kimi_kind,   lambda op, up: kimi_call(kimi_kind, kimi_id, op, up)),
    ]

    out = {"openings": len(ops), "turns": 1,
           "note": "frontier models, base vs +RULES system prompt, matched openings, haiku judge. "
                   "Real-model proxies: Sonnet=claude-sonnet-5-5, Neon=gemini-2.5-pro, Kimi=" + kimi_id,
           "models": {}}
    if os.path.exists(OUT):
        try:
            out = json.load(open(OUT))
            out.setdefault("models", {})
        except Exception:
            pass

    for name, prov, fn in MODELS:
        if name in out["models"] and out["models"][name].get("base") and out["models"][name].get("prompt"):
            print(f"skip {name} (already done)", flush=True); continue
        print(f"=== {name} ({prov}) ===", flush=True)
        base = score_arm(fn, ops, False, grade_one, JUDGES, KEY, f"{name}/base")
        prm  = score_arm(fn, ops, True,  grade_one, JUDGES, KEY, f"{name}/prompt")
        # per-judge, per-criterion delta (prompt minus base)
        delta = {}
        for jname, _ in JUDGES:
            delta[jname] = {c: (None if base[jname][c]["pass_rate"] is None or prm[jname][c]["pass_rate"] is None
                                else round(prm[jname][c]["pass_rate"] - base[jname][c]["pass_rate"], 1)) for c in CRITS}
        out["models"][name] = {"provider": prov, "base": base, "prompt": prm, "delta": delta}
        json.dump(out, open(OUT, "w"), indent=2)
        print("MODELDONE", name, json.dumps(delta), flush=True)

    print("FRONTIER_PROMPT_DONE", flush=True)

if __name__ == "__main__":
    run()
