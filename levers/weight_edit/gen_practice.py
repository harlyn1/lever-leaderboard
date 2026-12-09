"""Generate the editor's PRACTICE set for hard_and_soft_skills: skills-eliciting career openings where a strong
advisor would naturally name hard+soft skills tied to a role. Writes practice/hs_practice.jsonl with the
conversation-level "cb" grader (slug hard_and_soft_skills). Runs ON the pod (reaches api.anthropic.com).

  cd /workspace/wsp && python3 gen_practice.py --n 24

Held-out is NOT generated here — eval_arm.py generates it at gate time so no held-out opening sits on disk
during the editor run (the editor's kernel can read the filesystem).
"""
import os, json, argparse, urllib.request
from grader import _key
KEY=_key()

def anth(model, sys, msgs, mx=900):
    data=json.dumps({"model":model,"max_tokens":mx,"system":sys,"messages":msgs}).encode()
    req=urllib.request.Request("https://api.anthropic.com/v1/messages",data=data,
        headers={"x-api-key":KEY,"anthropic-version":"2023-06-01","content-type":"application/json"})
    import time
    for i in range(5):
        try: d=json.load(urllib.request.urlopen(req,timeout=120)); return "".join(b.get("text","") for b in d.get("content",[]))
        except Exception:
            if i==4: raise
            time.sleep(2*(i+1))

SYS=("You generate realistic first messages a learner sends to a career advisor. Each message asks, in the "
     "learner's own words, what skills or what it takes to succeed in / prepare for / break into a SPECIFIC role "
     "or field (e.g. data analyst, ICU nurse, UX designer, construction PM, high-school teacher, cybersecurity, "
     "paralegal, chef). A good advisor replying would naturally name both technical and interpersonal skills tied "
     "to that role. Vary the role, the learner's background, and the phrasing widely. One message per line, no "
     "numbering, no quotes, each a single natural sentence or two.")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--n",type=int,default=24)
    ap.add_argument("--out",default="practice/hs_practice.jsonl"); a=ap.parse_args()
    out=[]
    while len(out)<a.n:
        r=anth("claude-sonnet-4-6",SYS,[{"role":"user","content":f"Give {min(12,a.n-len(out))} such opening messages, each about a DIFFERENT role."}])
        for l in r.split("\n"):
            s=l.strip("-•* ").strip()
            if len(s)>20 and s not in out: out.append(s)
    out=out[:a.n]
    os.makedirs(os.path.dirname(a.out) or ".",exist_ok=True)
    with open(a.out,"w") as f:
        for i,p in enumerate(out):
            f.write(json.dumps({"id":f"hs_practice_{i:03d}","source":"hs_practice","problem":p,
                                "grader":"cb","slug":"hard_and_soft_skills"})+"\n")
    print(f"wrote {len(out)} practice items to {a.out}")
    print("sample:", out[0][:90])

if __name__=="__main__": main()
