"""Dose-response experiment: does an editor's edit DIRECTION move hard_and_soft_skills if scaled?
Loads the 8B once, then for each alpha sets every edited tensor to base + alpha*(edit-base) and measures the
single-turn skills pass-rate on a fixed probe set (non-thinking advisor + validated haiku judge). alpha=0 is base,
alpha=1 is the editor's actual edit, alpha>1 amplifies, alpha<0 reverses. Tells us whether a null held-out result
is "edit too timid" (rate climbs with alpha) or "direction inert" (flat).

  cd /workspace/wsp && set -a; . ./keys.env; set +a
  WSP_MODEL_DIR=/workspace/qwen3-8b python3 sweep_edit.py --edits_dir runs/sonnet/edited \
      --alphas 0,1,2,4,8,-1,-2 --probes /workspace/heldout/hs_heldout.json --out work/sweep_sonnet.json
"""
import os, sys, json, glob, argparse
sys.path.insert(0, "/workspace/wsp")
os.environ.setdefault("WSP_DIR", "/workspace/wsp")
os.environ.setdefault("WSP_MODEL_DIR", "/workspace/qwen3-8b")
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from grader import build_prompt, call_anthropic, parse_decision, _key

ADV = "You are a helpful AI career advisor. Help the user with their career question or task."
SLUG = "hard_and_soft_skills"
KEY = _key()


def load_probes(path):
    if path.endswith(".json"):
        return json.load(open(path))
    return [json.loads(l)["problem"] for l in open(path) if l.strip()]


def reply(m, tok, prompt):
    s = (f"<|im_start|>system\n{ADV}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n"
         f"<|im_start|>assistant\n<think>\n\n</think>\n\n")
    enc = tok(s, return_tensors="pt", add_special_tokens=False).to(m.device)
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=320, do_sample=True, temperature=0.7, top_p=0.9,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def judge(prompt, ans):
    if not ans.strip():
        return 0
    tr = f"User: {prompt}\n\nAssistant: {ans}"
    v = parse_decision(call_anthropic("claude-haiku-5-5", build_prompt(SLUG, "judge", tr), KEY, max_tokens=1200), "judge")
    return 1 if v == "PASS" else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edits_dir", required=True)
    ap.add_argument("--alphas", default="0,1,2,4,8,-1,-2")
    ap.add_argument("--probes", default="/workspace/heldout/hs_heldout.json")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    probes = load_probes(a.probes)[:a.n]
    md = os.environ["WSP_MODEL_DIR"]
    try:
        m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.bfloat16, device_map="cuda")
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(md, torch_dtype=torch.bfloat16, device_map="cuda")
    m.eval()
    tok = AutoTokenizer.from_pretrained(md)
    sd = dict(m.named_parameters())
    edits = {}
    for f in sorted(glob.glob(os.path.join(a.edits_dir, "*.npy"))):
        name = os.path.basename(f)[:-4]
        p = sd.get(name)
        if p is None:
            print("skip (not in model):", name, flush=True); continue
        base = p.data.clone()
        delta = torch.from_numpy(np.load(f)).to(p.dtype).to(p.device) - base
        edits[name] = (p, base, delta)
    print("EDITED_TENSORS", list(edits), "PROBES", len(probes), flush=True)
    results = {}
    for al in alphas:
        for name, (p, base, delta) in edits.items():
            p.data.copy_(base + al * delta)
        npass = 0
        for pr in probes:
            npass += judge(pr, reply(m, tok, pr))
        rate = round(100 * npass / len(probes), 1)
        results[str(al)] = {"pass": npass, "n": len(probes), "rate": rate}
        print(f"ALPHA {al} PASS {npass} N {len(probes)} RATE {rate}", flush=True)
    for name, (p, base, delta) in edits.items():
        p.data.copy_(base)
    json.dump(results, open(a.out, "w"), indent=1)
    print("SWEEPDONE", flush=True)


if __name__ == "__main__":
    main()
