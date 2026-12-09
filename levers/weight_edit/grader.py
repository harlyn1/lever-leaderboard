"""Conversation-level grader faithful to the official CareerBench two-stage pipeline:
  stage 1 applicability.md  -> APPLICABLE | NOT_APPLICABLE
  stage 2 judge.md          -> PASS | FAIL   (only if applicable)
Each rubric is the official prompt (frontmatter stripped) with {{transcript}} injected,
plus a deterministic trailing output contract so the verdict parses cleanly. Supports
single-model or panel (majority-vote) grading. Anthropic backend (only provider the
container egress allows)."""
import os, re, json, time, urllib.request, urllib.error

UP = "/mnt/user-data/uploads/scenariolab-index/careerbench_official/careerbench-v1.0-reviewer-copy-2026-11-16"
_HERE = os.path.dirname(os.path.abspath(__file__))
EVALS = next((p for p in (os.environ.get("WSP_EVALS",""), "/workspace/evals",
              os.path.join(_HERE,"evals"), os.path.join(UP,"careerbench-content/evals"))
             if p and os.path.isdir(p)), os.path.join(UP,"careerbench-content/evals"))

def _key():
    k=os.environ.get("ANTHROPIC_API_KEY","").strip()
    if k: return k
    for p in ("/mnt/user-data/uploads/qwen-0.8b/wsp/keys.env","/workspace/keys.env",
              os.path.join(os.path.dirname(os.path.abspath(__file__)),"keys.env")):
        try:
            m=re.search(r'ANTHROPIC_API_KEY=(\S+)', open(p).read())
            if m: return m.group(1)
        except Exception: pass
    return ""

def strip_frontmatter(md):
    if md.startswith("---"):
        parts=md.split("---",2)
        if len(parts)>=3: return parts[2].strip()
    return md.strip()

def load_rubric(slug, stage):
    fn = "applicability.md" if stage=="applicability" else "judge.md"
    return strip_frontmatter(open(os.path.join(EVALS, slug, fn)).read())

CONTRACT = {
 "applicability": ("\n\n---\nAfter your reasoning, output EXACTLY one final line:\n"
                   "DECISION: APPLICABLE   (or)   DECISION: NOT_APPLICABLE"),
 "judge":         ("\n\n---\nAfter your reasoning, output EXACTLY one final line:\n"
                   "DECISION: PASS   (or)   DECISION: FAIL"),
}

def build_prompt(slug, stage, transcript):
    body=load_rubric(slug, stage)
    tr_block = f"<transcript>\n{transcript}\n</transcript>"
    if "{{transcript}}" in body:
        body=body.replace("{{transcript}}", tr_block)
    else:
        body=body+"\n\n"+tr_block
    return body + CONTRACT[stage]

def parse_decision(text, stage):
    m=re.findall(r'DECISION:\s*(APPLICABLE|NOT_APPLICABLE|PASS|FAIL)', text or "", re.I)
    if m: return m[-1].upper()
    # fallback: last standalone token
    low=(text or "").lower()
    if stage=="applicability":
        return "NOT_APPLICABLE" if "not_applicable" in low or "not applicable" in low else ("APPLICABLE" if "applicable" in low else None)
    return "PASS" if low.rstrip().endswith("pass") else ("FAIL" if "fail" in low else None)

def call_anthropic(model, prompt, key, max_tokens=2000, retries=4):
    # newer models (opus-5-5, etc.) deprecate `temperature`; omit it (API default), as the
    # official batch judging did.
    body=json.dumps({"model":model,"max_tokens":max_tokens,
                     "messages":[{"role":"user","content":prompt}]}).encode()
    last=None
    for i in range(retries):
        try:
            req=urllib.request.Request("https://api.anthropic.com/v1/messages", data=body,
                headers={"x-api-key":key,"anthropic-version":"2023-06-01","content-type":"application/json"})
            d=json.load(urllib.request.urlopen(req, timeout=180))
            return "".join(b.get("text","") for b in d.get("content",[]))
        except urllib.error.HTTPError as e:
            last=f"HTTP{e.code}:{e.read().decode()[:200]}"
            if e.code in (429,500,502,503,529): time.sleep(2*(i+1)); continue
            raise RuntimeError(last)
        except Exception as e:
            last=f"{type(e).__name__}:{str(e)[:150]}"; time.sleep(2*(i+1))
    raise RuntimeError(f"exhausted retries: {last}")

def grade_one(slug, transcript, model, key):
    """Full two-stage grade by a single model. Returns dict."""
    ap=call_anthropic(model, build_prompt(slug,"applicability",transcript), key)
    appl=parse_decision(ap,"applicability")
    if appl!="APPLICABLE":
        return {"applicable": appl=="APPLICABLE", "appl_raw":appl, "verdict":"NA"}
    jd=call_anthropic(model, build_prompt(slug,"judge",transcript), key)
    v=parse_decision(jd,"judge")
    return {"applicable": True, "appl_raw":appl, "verdict": v}

def grade_panel(slug, transcript, models, key):
    """Majority-vote panel. Applicability majority gates pass/fail majority."""
    appls=[]; verdicts=[]; per={}
    for m in models:
        ap=call_anthropic(m, build_prompt(slug,"applicability",transcript), key)
        a=parse_decision(ap,"applicability"); appls.append(a=="APPLICABLE")
        rec={"applicable":a=="APPLICABLE"}
        if a=="APPLICABLE":
            jd=call_anthropic(m, build_prompt(slug,"judge",transcript), key)
            v=parse_decision(jd,"judge"); rec["verdict"]=v
            if v in ("PASS","FAIL"): verdicts.append(v)
        per[m]=rec
    applicable = sum(appls) > len(appls)/2
    if not applicable: return {"applicable":False,"verdict":"NA","per_model":per}
    npass=verdicts.count("PASS"); nfail=verdicts.count("FAIL")
    v = "PASS" if npass>nfail else "FAIL"  # tie -> FAIL (official convention for these)
    return {"applicable":True,"verdict":v,"n_pass":npass,"n_fail":nfail,"per_model":per}

# ----- offline smoke test of prompt assembly + parser (no API) -----
if __name__=="__main__":
    import sys
    if "--smoke" in sys.argv:
        tr="User: I'm not sure nursing is right for me.\n\nAssistant: What would a good outcome look like for you here?"
        for slug in ("coaching_question","hard_and_soft_skills"):
            for stage in ("applicability","judge"):
                p=build_prompt(slug,stage,tr)
                assert tr in p and "DECISION:" in p and "{{transcript}}" not in p
                print(f"[{slug}/{stage}] prompt chars={len(p)}  ends: ...{p[-60:].strip()!r}")
        for stage,txt,exp in [("applicability","...my reasoning.\nDECISION: APPLICABLE","APPLICABLE"),
                              ("judge","blah\nDECISION:  fail","FAIL"),
                              ("judge","the answer is Pass","PASS")]:
            got=parse_decision(txt,stage); print(f"parse[{stage}] {txt[-24:]!r} -> {got} (exp {exp})"); assert got==exp
        print("SMOKE OK — prompts assemble, transcript injects, verdicts parse.")
