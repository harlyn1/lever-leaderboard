"""Parameterized practice generator for the per-criterion editor arms.

Mirrors gen_practice.py (LLM-generated, diverse, criterion-eliciting openings) but takes the
criterion as --slug and reads the per-criterion system prompt from editor_setup.CRITS. Writes
practice/<stem>.jsonl with the conversation-level "cb" grader. Runs ON the pod (reaches the API).

  cd /workspace/wsp && python3 gen_practice_crit.py --n 24 --slug quantify_results --out practice/qr_practice.jsonl
"""
import os, json, argparse, urllib.request, time
from grader import _key
from editor_setup import CRITS
KEY = _key()


def anth(model, sys, msgs, mx=900):
    data = json.dumps({"model": model, "max_tokens": mx, "system": sys, "messages": msgs}).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=data,
        headers={"x-api-key": KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    for i in range(5):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=120))
            return "".join(b.get("text", "") for b in d.get("content", []))
        except Exception:
            if i == 4:
                raise
            time.sleep(2 * (i + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.slug not in CRITS:
        raise SystemExit(f"unknown slug {a.slug}; known: {list(CRITS)}")
    sys = CRITS[a.slug]["sys"]
    src = os.path.splitext(os.path.basename(a.out))[0]  # e.g. qr_practice
    out = []
    while len(out) < a.n:
        r = anth("claude-sonnet-4-6", sys,
                 [{"role": "user", "content": f"Give {min(12, a.n - len(out))} such opening messages, each different."}])
        for l in r.split("\n"):
            s = l.strip("-•* ").strip()
            if len(s) > 20 and s not in out:
                out.append(s)
    out = out[:a.n]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for i, p in enumerate(out):
            f.write(json.dumps({"id": f"{src}_{i:03d}", "source": src, "problem": p,
                                "grader": "cb", "slug": a.slug}) + "\n")
    print(f"wrote {len(out)} practice items to {a.out}")
    print("sample:", out[0][:90])


if __name__ == "__main__":
    main()
