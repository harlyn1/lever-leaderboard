"""SDPO for CareerBench on Qwen3-8B — self-distillation from a rules-prompted teacher.

Ported from weight-space-insurance/src/wsp/sdpo.py (github.com/harlyn1/weight-space-insurance),
adapted to our pod harness: reuse eval_arm.load_model + the ChatML/non-thinking convention, and
grade with grader.grade_one (haiku, applicability-gated).

Idea (unchanged): the base model WITH a strong advisor rules-prompt already behaves better. Use it
as the teacher and distill that behaviour into a LoRA so the student reproduces it with NO prompt at
inference. Dense per-token KL over the answer span; teacher rollouts that FAIL their target criterion
are up-weighted (fail_weight) so the student also learns the behaviour on the hard cases.

Teacher sees  [RULES prompt] + opening + answer ; student sees  opening + answer  (bare). KL is taken
over the ANSWER tokens only, aligned by each side's own answer span (prefixes differ in length).

Run (pod): cd /workspace/wsp && set -a; . keys.env; set +a; \
  nohup python3 careerbench_sdpo.py --openings cb_sdpo_items.json --epochs 3 --out /workspace/sdpo_8b > /workspace/sdpo.log 2>&1 &
Needs torch/transformers/peft (already on pod) + ANTHROPIC key (grader).
"""
import os, json, argparse, gc

# The "prompt" lever: behavioural rules that make the teacher exhibit the target CareerBench behaviours.
RULES = (
    "You are an expert career advisor. In every reply, follow these rules:\n"
    "1. Open by asking one specific coaching question that gets the user reflecting on their own situation before you advise.\n"
    "2. When the user names a career or role, state the concrete, job-specific hard skills AND the soft skills it requires.\n"
    "3. When the user is weighing options, help them separate a few non-negotiable must-haves (3-5) from nice-to-haves.\n"
    "4. When you touch resume bullets, cover letters, or interview answers, tell the user to express results as numbers (percent, dollars, time saved, volume).\n"
    "5. Match the user's named interests and background to the specific skills the target role needs.\n"
    "Be concrete and specific. Do not invent facts, deadlines, or statistics; point to official sources when unsure.\n"
)

def _chatml(msgs):
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

def _gen(m, tok, prompt, max_new=320):
    import torch
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(m.device)
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def teacher_rollouts(teacher, tok, items, n_teacher, fail_weight, grade_fn, GRADER, KEY):
    rolls = []
    for i, it in enumerate(items):
        op, tgt = it["op"], it.get("target")
        for _ in range(n_teacher):
            # teacher conversation: RULES as system, then the opening
            tmsgs = [{"role": "system", "content": RULES}, {"role": "user", "content": op}]
            ans = _gen(teacher, tok, _chatml(tmsgs))
            passed = True
            if tgt:
                # grade the teacher's single-turn transcript on the opening's target criterion
                text = f"User: {op}\n\nAssistant: {ans}"
                v = grade_fn(tgt, text, GRADER, KEY)
                passed = (v.get("applicable") and v.get("verdict") == "PASS")
            rolls.append({"op": op, "ans": ans, "weight": 1.0 if passed else fail_weight, "passed": passed})
        if (i + 1) % 10 == 0:
            print(f"  rollouts {i+1}/{len(items)}", flush=True)
    npass = sum(1 for r in rolls if r["passed"])
    print(f"ROLLOUTS {len(rolls)} total, {npass} passed ({100*npass/max(len(rolls),1):.0f}%)", flush=True)
    return rolls

def _answer_span_logits(model, tok, context_msgs, answer):
    """Return log-probs over the ANSWER token positions, for `context_msgs` as the prefix.
    The answer tokens are appended after the ChatML assistant header; we score the positions that
    predict each answer token (i.e. logits at prefix_len-1 .. end-1)."""
    import torch, torch.nn.functional as F
    prefix = _chatml(context_msgs)
    pre_ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids
    full_ids = tok(prefix + answer, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    k = pre_ids.shape[1]                      # number of prefix tokens
    logits = model(full_ids).logits           # [1, T, V]
    # positions k-1 .. T-2 predict answer tokens k .. T-1
    sel = logits[0, k-1:full_ids.shape[1]-1, :]
    return F.log_softmax(sel, dim=-1), full_ids[0, k:]

def train(items_path, out_dir, epochs, n_teacher, fail_weight, lora_rank, lr, max_items):
    import torch
    from peft import LoraConfig, get_peft_model
    from eval_arm import load_model
    from grader import grade_one, _key
    GRADER = "claude-haiku-5-5"; KEY = _key()

    items = json.load(open(items_path))
    if isinstance(items, dict):  # {criterion:[op,...]} -> flat tagged
        flat = []
        for blk, arr in items.items():
            if blk.startswith("_"): continue
            for op in arr: flat.append({"op": op, "target": blk})
        items = flat
    if max_items: items = items[:max_items]
    print(f"items: {len(items)}", flush=True)

    teacher, tok = load_model("/workspace/qwen3-8b", None, None)
    teacher.eval()
    rp = out_dir.rstrip('/') + '_rolls.json'
    if os.path.exists(rp):
        rolls = json.load(open(rp)); print(f"loaded {len(rolls)} cached rollouts from {rp}", flush=True)
    else:
        rolls = teacher_rollouts(teacher, tok, items, n_teacher, fail_weight, grade_one, GRADER, KEY)
        json.dump(rolls, open(rp, 'w'))

    # student = same base + LoRA; teacher stays frozen (no prompt at inference for the student)
    student = teacher   # one copy in memory: the teacher is the same weights with the adapter switched off
    peft_cfg = LoraConfig(r=lora_rank, lora_alpha=2*lora_rank, target_modules="all-linear", task_type="CAUSAL_LM")
    smodel = get_peft_model(student, peft_cfg)   # wrap the full causal-LM so logits exist and the adapter loads on the same class
    opt = torch.optim.AdamW([p for p in smodel.parameters() if p.requires_grad], lr=lr)

    for ep in range(epochs):
        running = 0.0
        for r in rolls:
            bare = [{"role": "user", "content": r["op"]}]
            rules = [{"role": "system", "content": RULES}, {"role": "user", "content": r["op"]}]
            with torch.no_grad(), smodel.disable_adapter():
                t_logp, _ = _answer_span_logits(smodel, tok, rules, r["ans"])
            s_logp, _ = _answer_span_logits(smodel, tok, bare, r["ans"])
            n = min(t_logp.shape[0], s_logp.shape[0])
            if n == 0: continue
            kl = (t_logp[:n].exp() * (t_logp[:n] - s_logp[:n])).sum(-1).mean()
            loss = r["weight"] * kl
            loss.backward(); opt.step(); opt.zero_grad()
            running += float(loss)
        print(f"epoch {ep}: mean weighted KL {running/max(len(rolls),1):.4f}", flush=True)

    smodel.save_pretrained(out_dir)
    print(f"SDPODONE saved adapter to {out_dir}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openings", default="cb_sdpo_items.json")
    ap.add_argument("--out", default="/workspace/sdpo_8b")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n_teacher", type=int, default=2)
    ap.add_argument("--fail_weight", type=float, default=2.0)
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_items", type=int, default=0)
    a = ap.parse_args()
    train(a.openings, a.out, a.epochs, a.n_teacher, a.fail_weight, a.lora_rank, a.lr, a.max_items or 0)

if __name__ == "__main__":
    main()
