"""Train selected Qwen3-8B tensors in Theta's latent space, following notebooks/train.ipynb of weightspacelabs/theta:
weights = w0 + decode(shell(z)) - decode(shell(z0)); Adam on z; latents projected back onto the shell after each
step (the notebook does this for its first 1500 steps); Theta frozen; model decoder called directly so it is
differentiable. The comparison run is Adam directly on the same weights with the same data, loss and batches.
Loss: cross-entropy of the bare (no system prompt) model on teacher replies that PASSED the grader.
usage: latent_train.py --mode latent|weights --keys k1,k2 --rolls R.json --items I.json --target crit|all
                       --lr 0.03 --steps 150 --backbone theta-200M --out DIR"""
import sys, os, json, time, math, argparse, random, torch, numpy as np
import torch.nn.functional as F
sys.path.insert(0, '/workspace/wsp/theta')
from tlib import base_tensor
ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True); ap.add_argument('--keys', required=True)
ap.add_argument('--rolls', default='/workspace/sdpo_inti_rolls.json'); ap.add_argument('--items', default='/workspace/wsp/cbj/sdpo_items_inti.json')
ap.add_argument('--target', default='need_to_haves_vs_nice_to_haves'); ap.add_argument('--lr', type=float, required=True)
ap.add_argument('--steps', type=int, default=150); ap.add_argument('--batch', type=int, default=4); ap.add_argument('--eval_every', type=int, default=5)
ap.add_argument('--backbone', default='theta-200M'); ap.add_argument('--chunk', type=int, default=8); ap.add_argument('--out', required=True)
ap.add_argument('--n_teacher', type=int, default=2); ap.add_argument('--save_at', default='best')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = 'cuda'; SEED = 2001
keys = a.keys.split(',')
# ---- data: passed teacher replies for the target criterion, split by opening
items = json.load(open(a.items)); rolls = json.load(open(a.rolls))
ex = []
for i, r in enumerate(rolls):
    it = items[i // a.n_teacher]; assert it['op'] == r['op']
    if r['passed'] and (a.target == 'all' or it['target'] == a.target): ex.append((it['op'], r['ans']))
ops = sorted(set(o for o, _ in ex)); random.Random(SEED).shuffle(ops)
val_ops = set(ops[: max(1, len(ops) // 4)])
train = [e for e in ex if e[0] not in val_ops]; val = [e for e in ex if e[0] in val_ops]
print('examples', len(ex), 'train', len(train), 'val', len(val), 'distinct openings', len(ops), flush=True)
# ---- Qwen
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.func import functional_call
tok = AutoTokenizer.from_pretrained('/workspace/qwen3-8b')
model = AutoModelForCausalLM.from_pretrained('/workspace/qwen3-8b', dtype=torch.bfloat16, device_map='cuda').eval()
model.requires_grad_(False)
def chatml(op): return f"<|im_start|>user\n{op}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def enc(e):
    pre = tok(chatml(e[0]), add_special_tokens=False).input_ids; full = tok(chatml(e[0]) + e[1], add_special_tokens=False).input_ids[:900]
    return torch.tensor(full), len(pre)
TR = [enc(e) for e in train]; VA = [enc(e) for e in val]
def loss_on(batch, weights):
    tot = 0.0; n = 0
    for ids, k in batch:
        ids = ids.to(dev)[None]
        logits = functional_call(model, weights, (ids,)).logits[0, k - 1:-1].float()
        tot = tot + F.cross_entropy(logits, ids[0, k:], reduction='sum'); n += ids.shape[1] - k
    return tot / n
w0 = {k: base_tensor(k).to(dev) for k in keys}
def as_model(W): return {k: v.to(torch.bfloat16) for k, v in W.items()}
@torch.no_grad()
def val_loss(W): return float(loss_on(VA, as_model(W)))
# ---- parameterisation
if a.mode == 'latent':
    from theta import WeightSpacePipeline
    from theta.windowing import Window, to_state_dict
    pipeline = WeightSpacePipeline.from_pretrained(f"weightspacelabs/{a.backbone}").to(dev)
    pipeline.model.requires_grad_(False)
    state_dict = {k: w0[k].cpu() for k in keys}
    windows = pipeline.prepare_state(state_dict)
    assert all(bool(w.mask.all()) for w in windows), 'expected tensors that fill whole windows'
    positions = torch.stack([w.pos for w in windows]).to(dev)
    signals = {n: torch.stack([w.signals[n] for w in windows]).to(dev) for n in windows[0].signals}
    with torch.no_grad():
        z0 = torch.stack([x.float() for x in pipeline.model.encode([w.tokens for w in windows], [w.pos for w in windows], signals=[w.signals for w in windows], batch_size=a.chunk)]).to(dev)
    RADIUS = z0.shape[-1] ** 0.5
    def shell(z): return RADIUS * F.normalize(z, dim=-1)
    sizes = [w0[k].numel() // 256 for k in keys]; offs = np.cumsum([0] + sizes)
    def tokens_to_weights(tokens):      # tokens [n_windows, 2048, 256] -> {key: tensor}; row-major, checked against the library below
        flat = tokens.reshape(-1, 256); return {k: flat[offs[i]:offs[i + 1]].reshape(w0[k].shape) for i, k in enumerate(keys)}
    def decode_chunk(z, s, e): return pipeline.model.decode(shell(z[s:e]), positions[s:e], signals={n: v[s:e] for n, v in signals.items()}).float().to(dev)
    @torch.no_grad()
    def decode_all(z): return torch.cat([decode_chunk(z, s, min(s + a.chunk, len(windows))) for s in range(0, len(windows), a.chunk)])
    d0 = decode_all(z0)
    lib = to_state_dict([Window(t.cpu(), w.mask, w.pos) for t, w in zip(d0, windows)], state_dict, pipeline.tokenizer)
    mine = tokens_to_weights(d0)
    assert all(torch.allclose(lib[k].float(), mine[k].cpu(), atol=1e-5) for k in keys), 'token layout differs from the library detokenizer'
    base = {k: w0[k] - mine[k] for k in keys}
    z = torch.nn.Parameter(shell(z0).clone()); params = [z]
    print('latent mode', a.backbone, 'windows', len(windows), 'radius %.2f' % RADIUS, 'decode(z0) rel err %.3f' % float((mine[keys[0]] - w0[keys[0]]).norm() / w0[keys[0]].norm()), flush=True)
    def current(): return {k: base[k] + v for k, v in tokens_to_weights(decode_all(z)).items()}
else:
    P = {k: torch.nn.Parameter(w0[k].clone()) for k in keys}; params = list(P.values())
    def current(): return {k: v.detach() for k, v in P.items()}
opt = torch.optim.Adam(params, lr=a.lr)
gen = torch.Generator().manual_seed(SEED); order = []; curve = []
v0 = val_loss(w0); best = (v0, 0); print('step 0 val %.4f' % v0, flush=True); curve.append((0, v0, None, 0.0))
t0 = time.time()
for step in range(1, a.steps + 1):
    if len(order) < a.batch: order = torch.randperm(len(TR), generator=gen).tolist()
    batch = [TR[i] for i in order[:a.batch]]; order = order[a.batch:]
    W = {k: v.clone().requires_grad_(True) for k, v in current().items()}
    loss = loss_on(batch, as_model(W)); G = torch.autograd.grad(loss, list(W.values()))
    opt.zero_grad(set_to_none=True)
    if a.mode == 'latent':
        Gtok = torch.cat([g.reshape(-1, 256) for g in G]).reshape(len(windows), -1, 256)
        for s in range(0, len(windows), a.chunk):
            e = min(s + a.chunk, len(windows))
            (decode_chunk(z, s, e) * Gtok[s:e]).sum().backward()      # chain rule: dL/dz = dL/dW . dW/dz, window by window
        opt.step()
        with torch.no_grad(): z.copy_(shell(z))                        # keep on shell (the notebook's first-1500-steps rule)
    else:
        for p, g in zip(params, G): p.grad = g
        opt.step()
    if step % a.eval_every == 0 or step == a.steps:
        Wc = current(); v = val_loss(Wc)
        rel = float(sum((Wc[k] - w0[k]).norm() ** 2 for k in keys) ** 0.5 / sum(w0[k].norm() ** 2 for k in keys) ** 0.5)
        curve.append((step, v, float(loss), rel)); print('step %d train %.4f val %.4f rel_change %.5f  %.1fs/step' % (step, float(loss), v, rel, (time.time() - t0) / step), flush=True)
        if v < best[0]:
            best = (v, step)
            for k in keys: np.save(os.path.join(a.out, k + '.npy'), Wc[k].float().cpu().numpy())
json.dump({'args': vars(a), 'curve': curve, 'best': best, 'val0': v0, 'n_train': len(TR), 'n_val': len(VA), 'sec_per_step': (time.time() - t0) / a.steps}, open(os.path.join(a.out, 'curve.json'), 'w'))
print('LT_DONE best val %.4f at step %d (start %.4f)' % (best[0], best[1], v0), flush=True)
