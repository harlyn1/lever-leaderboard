"""LoRA SFT on Qwen3 for coaching_question. Trains the model to coach (ask SOON questions)
from the generated PASS conversations, with loss masked to assistant turns only. Runs on the
pod. --smoke does a 2-step dry run to validate before the full train.

  python3 lora_train.py --model /workspace/qwen3-8b --data /workspace/sft_coaching.jsonl \
      --out /workspace/lora_8b_coaching --epochs 3 [--smoke]
"""
import argparse, json, os, inspect

def build_example(tok, messages, max_len=2048):
    """Build the ChatML sequence manually (<|im_start|>role\\ncontent<|im_end|>\\n per turn) and
    supervise only the assistant body + closing token. Avoids apply_chat_template's broken
    tokenize path and Qwen3's thinking-tag injection."""
    ids=[]; labels=[]
    for m in messages:
        role=m.get("role"); content=m.get("content","")
        header=tok(f"<|im_start|>{role}\n", add_special_tokens=False)["input_ids"]
        body=tok(content, add_special_tokens=False)["input_ids"]
        tail=tok("<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids+=header+body+tail
        if role=="assistant":
            labels+=[-100]*len(header)+body+tail
        else:
            labels+=[-100]*(len(header)+len(body)+len(tail))
    return {"input_ids":ids[:max_len],"labels":labels[:max_len]}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",required=True); ap.add_argument("--data",required=True)
    ap.add_argument("--out",required=True); ap.add_argument("--epochs",type=float,default=3)
    ap.add_argument("--lr",type=float,default=1e-4); ap.add_argument("--bs",type=int,default=1)
    ap.add_argument("--grad_accum",type=int,default=8); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model
    tok=AutoTokenizer.from_pretrained(a.model)
    rows=[json.loads(l) for l in open(a.data) if l.strip()]
    rows=[r for r in rows if r.get("messages") and r.get("verdict") in (None,"PASS")]
    if a.smoke: rows=rows[:4]
    print(f"training rows: {len(rows)}")
    data=[build_example(tok,r["messages"]) for r in rows]
    data=[d for d in data if any(x!=-100 for x in d["labels"])]
    if not data:
        print("usable examples: 0 — NO assistant tokens supervised; aborting"); raise SystemExit(3)
    print(f"usable examples: {len(data)} | median len {sorted(len(d['input_ids']) for d in data)[len(data)//2]}")

    try: model=AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    except TypeError: model=AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.enable_input_require_grads()
    lcfg=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model=get_peft_model(model, lcfg); model.print_trainable_parameters()

    def collate(batch):
        m=max(len(b["input_ids"]) for b in batch)
        pad=tok.pad_token_id or tok.eos_token_id
        ii=[b["input_ids"]+[pad]*(m-len(b["input_ids"])) for b in batch]
        ll=[b["labels"]+[-100]*(m-len(b["labels"])) for b in batch]
        am=[[1]*len(b["input_ids"])+[0]*(m-len(b["input_ids"])) for b in batch]
        return {"input_ids":torch.tensor(ii),"labels":torch.tensor(ll),"attention_mask":torch.tensor(am)}

    # defensively filter TrainingArguments kwargs (3.14-era removed some)
    want=dict(output_dir=a.out, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=(1 if a.smoke else a.epochs), learning_rate=a.lr, bf16=True, logging_steps=5,
        save_strategy="no", report_to="none", lr_scheduler_type="cosine", warmup_ratio=0.03, max_steps=(2 if a.smoke else -1))
    ok=set(inspect.signature(TrainingArguments.__init__).parameters)
    targs=TrainingArguments(**{k:v for k,v in want.items() if k in ok})
    tr=Trainer(model=model, args=targs, train_dataset=data, data_collator=collate)
    tr.train()
    if not a.smoke:
        model.save_pretrained(a.out); tok.save_pretrained(a.out)
        print("SAVED_ADAPTER", a.out)
    print("TRAINDONE")

if __name__=="__main__": main()
