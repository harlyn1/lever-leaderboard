#!/usr/bin/env python3
"""run_rubrics.py - judge banked (or new) conversations against CareerBench-style rubrics.

Reads ../results/runs.jsonl and ./rubrics.jsonl. For each sampled conversation x rubric:
an applicability check (when the rubric defines one), then a pass/fail verdict with a short
reason. Judge model comes from ../models.json "judge". Append-only, keyed, resumable:
rubric_evals.jsonl can be extended by re-running with a wider sample any time.

HONESTY NOTE: CareerBench's published kappa scores apply only to their validated judge
setup. Running their rubrics through our judge is a CareerBench-STYLE evaluation, not a
CareerBench result. Every row records the judge model used.

Samples (stratified, deterministic: first persona(s) by (cell, persona) per model x
use case x arm crossing):
  --sample pilot   1 per crossing, 5 use cases          (~90 convs x 2 arms)
  --sample core    1 per crossing, all 20 use cases     (~360 convs)
  --sample full    every conversation                   (2,159)
  --per-crossing N override depth; --models / --arms / --track / --use-cases filter further.

Usage:
  python3 run_rubrics.py --estimate --sample core          # count + cost, no API calls
  python3 run_rubrics.py --sample pilot --minutes 30 --workers 16
  python3 run_rubrics.py --sample core  --minutes 90 --workers 16
Then: python3 export_rubrics.py
"""
import argparse, json, os, re, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
RUNDIR = HERE.parent
RESULTS = RUNDIR / "results"
OUT = HERE / "rubric_evals.jsonl"
LOCK = threading.Lock()

PILOT_UCS = ["Career discovery", "Financial aid & pathway ROI", "Resume & portfolio",
             "Mid-career pivot", "Networking"]

def _load_env():
    for p in (RUNDIR / ".env", RUNDIR / "keys.env"):
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    v = v.strip().strip('"').strip("'")
                    if v:  # an empty VAR= line must not mask a real value in the next file
                        os.environ.setdefault(k.strip(), v)
_load_env()

APPL_SYS = ("You decide whether one quality criterion is APPLICABLE to a career advising "
            "conversation, exactly as written. Applicable means the situation the criterion "
            "describes actually occurs in this conversation. Reply ONLY with JSON "
            '{"applicable": true|false, "reason": "<12 words>"}')
PASS_SYS = ("You judge one career advising conversation against one quality criterion, "
            "reading the WHOLE conversation: the behavior may happen at any turn. Judge only "
            "what the criterion asks, not overall quality. Reply ONLY with JSON "
            '{"verdict": "PASS"|"FAIL", "reason": "<20 words>"}')

def conv_text(r):
    return "\n".join(f"{t['role']}: {t['text']}" for t in r["transcript"])

_CLIENTS = {}
def resolve_model(mstr, default_id):
    """'anthropic/claude-opus-5-5' -> ('anthropic','claude-opus-5-5'); bare id -> anthropic."""
    if not mstr: return ("anthropic", default_id)
    if "/" in mstr:
        prov, mid = mstr.split("/", 1)
        return (prov.lower(), mid)
    return ("anthropic", mstr)

def get_client(provider):
    if provider in _CLIENTS: return _CLIENTS[provider]
    if provider == "openai":
        from openai import OpenAI
        _CLIENTS[provider] = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    else:
        import anthropic
        _CLIENTS[provider] = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _CLIENTS[provider]

def jcall(provider, model_id, system, user, retries=2, max_out=1500):
    for i in range(retries + 1):
        try:
            t0 = time.time()
            sys_str = system if isinstance(system, str) else "".join(b["text"] for b in system)
            if provider == "openai":
                c = get_client(provider)
                msgs = [{"role": "system", "content": sys_str}, {"role": "user", "content": user}]
                try:
                    resp = c.chat.completions.create(model=model_id, messages=msgs, max_tokens=max_out)
                except Exception as e:
                    if "max_tokens" in str(e):
                        resp = c.chat.completions.create(model=model_id, messages=msgs,
                                                         max_completion_tokens=max(max_out, 1200))
                    else: raise
                secs = round(time.time() - t0, 2)
                txt = resp.choices[0].message.content or ""
                it, ot = resp.usage.prompt_tokens, resp.usage.completion_tokens
            else:
                c = get_client(provider)
                resp = c.messages.create(model=model_id, max_tokens=max_out, system=system,
                                         messages=[{"role": "user", "content": user}])
                secs = round(time.time() - t0, 2)
                txt = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                it, ot = resp.usage.input_tokens, resp.usage.output_tokens
            m = re.search(r"\{.*\}", txt, re.S)
            parsed = json.loads(m.group()) if m else {"parse_error": True, "raw": txt[:150]}
            return parsed, it, ot, secs
        except Exception as e:
            if i == retries: raise
            time.sleep(2 * (i + 1))

OFFICIAL_OUT_APPL = ('\n\n# OUTPUT FORMAT\nAfter following the decision procedure, reply ONLY with JSON: '
                     '{"label": "applicable"|"na", "reason": "<under 25 words>"}')
OFFICIAL_OUT_PASS = ('\n\n# OUTPUT FORMAT\nAfter following the decision procedure, reply ONLY with JSON: '
                     '{"label": "pass"|"fail", "reason": "<under 25 words>"}')

def official_prompt(body, conv, out_fmt):
    """Official prompts end with the {{transcript}} placeholder, so the whole instrument is a
    static prefix. Cache it (cache_control for Anthropic; OpenAI prefix-caches automatically)
    and send the transcript as the user turn, preserving the instrument's exact order."""
    i = body.find("{{transcript}}")
    if i < 0:
        return body + out_fmt, "Conversation to grade:\n" + conv
    prefix, suffix = body[:i], body[i + len("{{transcript}}"):]
    sys_blocks = [{"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}]
    return sys_blocks, conv + suffix + out_fmt

def judge_pair(rec, rub, default_judge_id):
    conv = conv_text(rec)
    aprov, amid = resolve_model(rub.get("appl_model") or rub.get("judge_model"), default_judge_id)
    pprov, pmid = resolve_model(rub.get("judge_model"), default_judge_id)
    out = {"key": rec["key"] + "|" + rub["id"], "rubric": rub["id"], "rubric_name": rub["name"],
           "model": rec["model"], "arm": rec["arm"], "use_case": rec["use_case"],
           "track": rec["track"], "persona": rec["persona"], "cell": rec["cell"],
           "judge_model": (pprov + "/" + pmid), "official": bool(rub.get("official")),
           "ts": time.time()}
    jin = jout = 0; jsec = 0.0; jcalls = 0
    has_appl = (rub.get("applicability_md") or rub.get("applicability")) and not rub.get("always_applicable")
    if has_appl:
        if rub.get("applicability_md"):
            asys, auser = official_prompt(rub["applicability_md"], conv, OFFICIAL_OUT_APPL)
            a, i1, o1, s1 = jcall(aprov, amid, asys, auser)
            applicable = str(a.get("label", "")).lower() == "applicable"
        else:
            a, i1, o1, s1 = jcall(aprov, amid, APPL_SYS,
                  f"Criterion: {rub['name']}\nIt applies when: {rub['applicability']}\n\nConversation:\n{conv}")
            applicable = bool(a.get("applicable"))
        jin += i1; jout += o1; jsec += s1; jcalls += 1
        out["applicable"] = applicable
        out["appl_reason"] = a.get("reason")
        if not applicable:
            out.update({"judge_in": jin, "judge_out": jout, "judge_s": round(jsec, 2), "judge_calls": jcalls})
            return out
    else:
        out["applicable"] = True
    if rub.get("judge_md"):
        jsys, juser = official_prompt(rub["judge_md"], conv, OFFICIAL_OUT_PASS)
        v, i2, o2, s2 = jcall(pprov, pmid, jsys, juser)
        lab = str(v.get("label", "")).lower()
        out["verdict"] = "PASS" if lab == "pass" else "FAIL" if lab == "fail" else None
    else:
        v, i2, o2, s2 = jcall(pprov, pmid, PASS_SYS,
              f"Criterion: {rub['name']}\nQuestion: {rub['question']}\n\nConversation:\n{conv}")
        out["verdict"] = v.get("verdict")
    jin += i2; jout += o2; jsec += s2; jcalls += 1
    out["reason"] = v.get("reason")
    out.update({"judge_in": jin, "judge_out": jout, "judge_s": round(jsec, 2), "judge_calls": jcalls})
    return out

def sample(convs, args):
    if args.models:
        keep = {m.strip() for m in args.models.split(",")}
        convs = [c for c in convs if c["model"] in keep]
    if args.arms:
        keep = {a.strip() for a in args.arms.split(",")}
        convs = [c for c in convs if c["arm"] in keep]
    if args.track:
        convs = [c for c in convs if c["track"] == args.track]
    ucs = None
    if args.use_cases:
        ucs = {u.strip() for u in args.use_cases.split("|")}
    elif args.sample == "pilot":
        ucs = set(PILOT_UCS)
    if ucs:
        convs = [c for c in convs if c["use_case"] in ucs]
    if args.sample == "full" and not args.per_crossing:
        return convs
    depth = args.per_crossing or 1
    convs.sort(key=lambda c: (c["cell"], c["persona"]))
    out, count = [], {}
    for c in convs:
        k = (c["model"], c["use_case"], c["arm"])
        if count.get(k, 0) < depth:
            count[k] = count.get(k, 0) + 1
            out.append(c)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="core", choices=["pilot", "core", "full"])
    ap.add_argument("--per-crossing", type=int, default=0)
    ap.add_argument("--models"); ap.add_argument("--arms"); ap.add_argument("--track")
    ap.add_argument("--use-cases", help="pipe-separated use case names")
    ap.add_argument("--rubrics", default=str(HERE / "rubrics.jsonl"))
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--estimate", action="store_true", help="count jobs and cost, no API calls")
    ap.add_argument("--no-openai", action="store_true",
                    help="judge everything with the default judge even where a criterion specifies an OpenAI model")
    args = ap.parse_args()

    rubs = [json.loads(l) for l in open(args.rubrics) if l.strip()]
    models = json.load(open(RUNDIR / "models.json")); jm = models["judge"]
    default_judge_id = jm["id"]
    if args.no_openai or (not os.environ.get("OPENAI_API_KEY")):
        n_oai = 0
        for r in rubs:
            for f in ("judge_model", "appl_model"):
                if (r.get(f) or "").startswith("openai/"):
                    r[f] = "anthropic/" + default_judge_id; n_oai += 1
        if n_oai:
            why = "--no-openai" if args.no_openai else "OPENAI_API_KEY not set"
            print(f"[judges] {n_oai} OpenAI judge slots remapped to {default_judge_id} ({why}); "
                  f"rows record the judge actually used")
    convs = [json.loads(l) for l in open(RESULTS / "runs.jsonl")]
    convs = sample(convs, args)

    done = set()
    if OUT.exists():
        for l in open(OUT):
            try: done.add(json.loads(l)["key"])
            except Exception: pass
    def audience_ok(c, r):
        a = r.get("audience")
        return a in (None, "", "all") or a == c["track"]
    jobs = [(c, r) for c in convs for r in rubs
            if audience_ok(c, r) and c["key"] + "|" + r["id"] not in done]
    n_routed = sum(1 for r in rubs if r.get("audience") in ("ca", "hs"))
    if n_routed:
        print(f"audience routing active: {n_routed} of {len(rubs)} rubrics judged only on their "
              f"own track (adult rubrics x ca conversations, HS rubrics x hs conversations)")
    PRICES = {"claude-sonnet-4-6": (3, 15), "claude-opus-5-5": (4, 20), "claude-opus-4-8": (5, 25),
              "claude-fable-5": (10, 50), "gpt-5.5": (5, 30)}
    CACHE = 0.15  # official prompt prefixes are cached after the first call per criterion
    def pair_cost(r):
        conv_tok = 2500
        c = 0.0
        if (r.get("applicability_md") or r.get("applicability")) and not r.get("always_applicable"):
            _, mid = resolve_model(r.get("appl_model") or r.get("judge_model"), "claude-sonnet-4-6")
            pi, po = PRICES.get(mid, (3, 15))
            ptok = len(r.get("applicability_md") or "") / 4
            c += ((conv_tok + ptok * (CACHE if r.get("official") else 1)) * pi + 160 * po) / 1e6
            factor = 0.6
        else:
            factor = 1.0
        _, mid = resolve_model(r.get("judge_model"), "claude-sonnet-4-6")
        pi, po = PRICES.get(mid, (3, 15))
        ptok = len(r.get("judge_md") or "") / 4
        c += factor * ((conv_tok + ptok * (CACHE if r.get("official") else 1) + 150) * pi + 160 * po) / 1e6
        return c
    n_appl = sum(1 for _, r in jobs if (r.get("applicability_md") or r.get("applicability"))
                 and not r.get("always_applicable"))
    est_calls = len(jobs) + int(0.6 * n_appl)
    est_cost = sum(pair_cost(r) for _, r in jobs)
    n_official = sum(1 for _, r in jobs if r.get("official"))
    print(f"{len(convs)} conversations x {len(rubs)} rubrics = {len(jobs)} pairs to judge "
          f"({len(done)} already done; {n_official} pairs use OFFICIAL validated prompts)")
    print(f"estimate: ~{est_calls:,} judge calls, ~${est_cost:,.0f} at list prices "
          f"(per-criterion judge models, real prompt lengths, cached official prefixes), "
          f"~{est_calls*3.5/args.workers/60:.0f} min at {args.workers} workers")
    if args.estimate or not jobs:
        return

    deadline = time.time() + args.minutes * 60
    out = open(OUT, "a"); n = 0; errs = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}; it = iter(jobs)
        def nxt():
            if time.time() > deadline: return False
            try: c, r = next(it)
            except StopIteration: return False
            futs[ex.submit(judge_pair, c, r, default_judge_id)] = c["key"] + "|" + r["id"]
            return True
        for _ in range(args.workers * 2): nxt()
        while futs:
            for f in as_completed(list(futs)):
                k = futs.pop(f)
                try:
                    rec = f.result()
                    with LOCK: out.write(json.dumps(rec) + "\n"); out.flush()
                    n += 1
                    if n % 50 == 0:
                        print(f"  {n} judged - {int(deadline-time.time())}s left - {errs} errors")
                except Exception as e:
                    errs += 1; print("  ERR", k, str(e)[:90])
                nxt(); break
    print(f"done: {n} judged ({errs} errors) -> {OUT}")
    print("next: python3 export_rubrics.py")

if __name__ == "__main__":
    main()
