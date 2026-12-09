#!/usr/bin/env python3
# Multi-lever generation. Same mechanics as gen_levers.py, but supports MORE THAN ONE adapter,
# which gen_levers.py cannot do (it takes a single --adapter). Needed for the non-edit stacks
# sft+sdpo and sft+sdpo+prompt, and for edit+sft+* .
#
# Load order matters and is deliberate:
#   1. .npy edit tensors are COPIED over raw parameters (same as gen_levers.py: copy_, not add_ --
#      these files hold replacement weights, not deltas).
#   2. each adapter is loaded then merge_and_unload'ed before the next, so parameter names stay
#      unprefixed and the next load sees a plain model. This is what avoids the 2026-12-03
#      load-order bug where a PEFT wrap hid the parameters from the edit overlay.
#   3. an arm that declares edits but overlays zero tensors ABORTS rather than silently emitting
#      what would look like an un-edited arm.
import os, sys, json, argparse, time
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--base', default='/workspace/qwen3-8b')
ap.add_argument('--adapters', default='')     # comma separated, merged in order
ap.add_argument('--edits_dir', default=None)
ap.add_argument('--sysfile', default=None)
ap.add_argument('--openings', default='/workspace/wsp/cb_matched_openings.json')
ap.add_argument('--only_crit', default='')
ap.add_argument('--tag', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--max_new', type=int, default=320)
a = ap.parse_args()

tk = AutoTokenizer.from_pretrained(a.base)
model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map='cuda')

n_edits = 0
if a.edits_dir:
    sd = dict(model.named_parameters())
    for fn in sorted(os.listdir(a.edits_dir)):
        if not fn.endswith('.npy'):
            continue
        name = fn[:-4]
        if name not in sd:
            print('MISSING param for edit ' + name, flush=True)
            continue
        p = sd[name]
        arr = np.load(os.path.join(a.edits_dir, fn))
        with torch.no_grad():
            p.copy_(torch.from_numpy(arr).to(p.dtype).to(p.device))
        n_edits += 1
        print('overlaid ' + name, flush=True)
    if n_edits == 0:
        print('FATAL: edits_dir given but 0 tensors overlaid; refusing to emit', flush=True)
        sys.exit(2)

adapters = [x for x in a.adapters.split(',') if x]
if adapters:
    from peft import PeftModel
    for ad in adapters:
        model = PeftModel.from_pretrained(model, ad)
        model = model.merge_and_unload()
        print('merged adapter ' + ad, flush=True)

model.eval()
sysmsg = open(a.sysfile).read() if a.sysfile else None
op = json.load(open(a.openings))
crits = [a.only_crit] if a.only_crit else sorted(k for k in op.keys() if not k.startswith('_'))

def build(opening):
    msgs = ([{'role': 'system', 'content': sysmsg}] if sysmsg else []) + [{'role': 'user', 'content': opening}]
    kw = dict(add_generation_prompt=True, return_tensors='pt', return_dict=True)
    try:
        enc = tk.apply_chat_template(msgs, enable_thinking=False, **kw)
    except TypeError:
        enc = tk.apply_chat_template(msgs, **kw)
    if not hasattr(enc, 'keys'):
        enc = {'input_ids': enc}
    return {k: v.to('cuda') for k, v in enc.items()}

n = 0
w = open(a.out, 'w')
for crit in crits:
    for i, opening in enumerate(op[crit]):
        enc = build(opening)
        inlen = enc['input_ids'].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tk.eos_token_id)
        gen = out[0][inlen:]
        text = tk.decode(gen, skip_special_tokens=True).strip()
        rec = {'tag': a.tag, 'criterion': crit, 'idx': i, 'opening': opening, 'output': text,
               'gen_tokens': int(len(gen)), 'hit_cap': int(len(gen) >= a.max_new),
               'max_new': a.max_new, 'edits_dir': a.edits_dir, 'n_edits': n_edits,
               'adapters': adapters, 'sysprompt': bool(sysmsg)}
        w.write(json.dumps(rec) + chr(10))
        w.flush()
        n += 1
        print('gen ' + a.tag + ' ' + crit + ' ' + str(i) + ' len ' + str(len(text)), flush=True)
w.close()
print('DONE ' + a.tag + ' n= ' + str(n), flush=True)
