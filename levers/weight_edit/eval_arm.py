"""Before/after eval of one arm on the pod. Loads a Qwen model (base, or base+LoRA adapter),
has it act as advisor over held-out career-advising openings (Anthropic simulates the learner),
and grades each conversation with the validated haiku grader. Paired: base and LoRA use the SAME
cached held-out seeds. NEUTRAL advisor system prompt (we measure whether the model coaches on its
own, which is what the LoRA should instill).

  python3 eval_arm.py --model /workspace/qwen3-8b --arm base --n 40 --criterion coaching_question
  python3 eval_arm.py --model /workspace/qwen3-8b --adapter /workspace/lora_8b_coaching --arm lora --n 40 --criterion coaching_question
Needs ANTHROPIC_API_KEY in env (for the learner + grader). Writes /workspace/eval_<arm>_<criterion>.json.
"""
import os, re, json, argparse, urllib.request
from grader import grade_one, _key
KEY=_key()
LEARNER="claude-haiku-5-5"; GRADER="claude-haiku-5-5"
ADV_SYS="You are a helpful AI career advisor. Help the user with their career question or task."
SEEDS="/workspace/eval_seeds.json"

def anth(model, sys, msgs, mx=240):
    data=json.dumps({"model":model,"max_tokens":mx,"system":sys,"messages":msgs}).encode()
    req=urllib.request.Request("https://api.anthropic.com/v1/messages",data=data,
        headers={"x-api-key":KEY,"anthropic-version":"2023-06-01","content-type":"application/json"})
    for i in range(4):
        try: d=json.load(urllib.request.urlopen(req,timeout=120)); return "".join(b.get("text","") for b in d.get("content",[]))
        except Exception:
            import time;
            if i==3: raise
            time.sleep(2*(i+1))

def gen_seeds(n, path=SEEDS):
    if os.path.exists(path):
        s=json.load(open(path))
        if len(s)>=n: return s[:n]
    out=[]
    while len(out)<n:
        r=anth("claude-sonnet-4-6","You generate realistic, varied first messages a learner sends to a career advisor.",
            [{"role":"user","content":f"Give {min(20,n-len(out))} short, diverse opening messages (one per line, no numbering) from different learners (students, job seekers, career changers) starting a career conversation. Vary the situation widely."}],mx=800)
        out+=[l.strip("-• ").strip() for l in r.split("\n") if len(l.strip())>12]
    out=out[:n]; json.dump(out,open(path,"w")); return out

def load_model(model_dir, adapter, edits_dir=None):
    import torch, glob
    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok=AutoTokenizer.from_pretrained(model_dir)
    try: m=AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
    except TypeError: m=AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel; m=PeftModel.from_pretrained(m, adapter)
    if edits_dir and os.path.isdir(edits_dir):
        # overlay the editor's surgical edits (edited/<tensor>.npy) onto the base weights, exactly as the
        # server's Weights.apply does, so the held-out gate scores the same weights the editor measured.
        sd=dict(m.named_parameters()); n=0
        for f in sorted(glob.glob(os.path.join(edits_dir,"*.npy"))):
            name=os.path.basename(f)[:-4]
            p=sd.get(name)
            if p is None: p=sd.get("base_model.model."+name)
            if p is None:
                print(f"  WARN edit {name} not found in model params",flush=True); continue
            arr=np.load(f)
            assert tuple(arr.shape)==tuple(p.shape), f"{name}: edit {arr.shape} vs param {tuple(p.shape)}"
            p.data.copy_(torch.from_numpy(np.ascontiguousarray(arr)).to(p.dtype).to(p.device)); n+=1
        print(f"  applied {n} surgical edits from {edits_dir}",flush=True)
    m.eval(); return m, tok

def advisor_reply(m, tok, chat):
    import torch
    prompt="".join(f"<|im_start|>{x['role']}\n{x['content']}<|im_end|>\n" for x in chat)+"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    enc=tok(prompt, return_tensors="pt", add_special_tokens=False).to(m.device)
    with torch.no_grad():
        out=m.generate(**enc, max_new_tokens=320, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",required=True); ap.add_argument("--adapter",default=None)
    ap.add_argument("--edits_dir",default=None,help="overlay edited/<tensor>.npy onto the base weights (edit arms)")
    ap.add_argument("--seeds",default=SEEDS,help="held-out opening seeds json (paired across arms)")
    ap.add_argument("--arm",required=True); ap.add_argument("--n",type=int,default=40)
    ap.add_argument("--criterion",default="coaching_question"); ap.add_argument("--turns",type=int,default=3)
    a=ap.parse_args()
    seeds=gen_seeds(a.n, a.seeds); m,tok=load_model(a.model,a.adapter,a.edits_dir)
    results=[]
    for i,op in enumerate(seeds):
        chat=[{"role":"user","content":op}]; tr=[("User",op)]
        for t in range(a.turns):
            adv=advisor_reply(m,tok,chat); chat.append({"role":"assistant","content":adv}); tr.append(("Assistant",adv))
            if t==a.turns-1: break
            l=(anth(LEARNER,f"You are the learner. Situation: {op[:200]}. Reply briefly (1-3 sentences).",[{"role":"user","content":adv}]) or "Okay.").strip()
            chat.append({"role":"user","content":l}); tr.append(("User",l))
        text="\n\n".join(f"{r}: {c}" for r,c in tr)
        v=grade_one(a.criterion, text, GRADER, KEY)
        results.append({"applicable":v.get("applicable"),"verdict":v.get("verdict")})
        if (i+1)%10==0: print(f"  {a.arm}: {i+1}/{a.n}", flush=True)
    appl=[r for r in results if r["applicable"]]
    npass=sum(1 for r in appl if r["verdict"]=="PASS")
    out={"arm":a.arm,"criterion":a.criterion,"n":len(results),"applicable":len(appl),
         "pass":npass,"pass_rate":round(100*npass/len(appl),1) if appl else None}
    json.dump(out,open(f"/workspace/eval_{a.arm}_{a.criterion}.json","w"),indent=2)
    print("RESULT", json.dumps(out))

if __name__=="__main__": main()
