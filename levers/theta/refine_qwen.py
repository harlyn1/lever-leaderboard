"""Latent refinement on a Qwen3-8B tensor, following notebooks/refine.ipynb of weightspacelabs/theta (cell 6):
Adam on each window's latents, lr 0.05, loss = sum of per-window masked relative squared errors, Theta frozen.
usage: refine_qwen.py <backbone> <tensor key> [steps] [windows_per_batch]"""
import sys, time, json, torch
sys.path.insert(0, '/workspace/wsp/theta')
from tlib import base_tensor, relerr
from theta import WeightSpacePipeline, EncodedModel
device = "cuda"
BACKBONE = sys.argv[1]; key = sys.argv[2]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
WINDOWS_PER_BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 8
t0 = time.time()
pipeline = WeightSpacePipeline.from_pretrained(f"weightspacelabs/{BACKBONE}").to(device)
pipeline.model.requires_grad_(False)  # Frozen Theta Pipeline
W = base_tensor(key); state_dict = {key: W}
windows = pipeline.prepare_state(state_dict)
with torch.no_grad():
    latents = pipeline.model.encode([w.tokens for w in windows], [w.pos for w in windows], signals=[w.signals for w in windows], batch_size=WINDOWS_PER_BATCH)
encoded = EncodedModel(latents=latents, state_dict=state_dict)
dec0 = pipeline.decode(encoded, batch_size=WINDOWS_PER_BATCH).state_dict[key]
e0, c0 = relerr(W, dec0)
print(BACKBONE, key, 'windows', len(windows), 'decoded baseline: rel err %.4f (squared %.4f) cos %.4f' % (e0, e0 * e0, c0), 'setup %.0fs' % (time.time() - t0), flush=True)
refined = []; per_step = [0.0] * STEPS; nb = 0; t1 = time.time()
for start in range(0, len(windows), WINDOWS_PER_BATCH):
    batch = windows[start:start + WINDOWS_PER_BATCH]
    tokens = torch.stack([w.tokens for w in batch]).float()
    mask = torch.stack([w.mask for w in batch])
    positions = torch.stack([w.pos for w in batch])
    signals = {name: torch.stack([w.signals[name] for w in batch]) for name in batch[0].signals}
    z = torch.stack([latent.float() for latent in encoded.latents[start:start + WINDOWS_PER_BATCH]]).to(device).requires_grad_()
    optimizer = torch.optim.Adam([z], lr=0.05)
    for s in range(STEPS):
        decoded = pipeline.model.decode(z, positions, signals=signals)
        errors = ((decoded.float().cpu() - tokens) ** 2 * mask).sum((1, 2)) / ((tokens ** 2) * mask).sum((1, 2))
        loss = errors.sum()  # Sum of per-window masked relative squared errors.
        per_step[s] += float(errors.mean())
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    refined.extend(z.detach().cpu().unbind(0)); nb += 1
    if nb == 1: print('  first batch: %.1fs per step, peak GPU %.1f GB' % ((time.time() - t1) / STEPS, torch.cuda.max_memory_allocated() / 1e9), flush=True)
dec1 = pipeline.decode(EncodedModel(latents=refined, state_dict=state_dict), batch_size=WINDOWS_PER_BATCH).state_dict[key]
e1, c1 = relerr(W, dec1)
print('mean relative squared error before each step', [round(x / nb, 4) for x in per_step], flush=True)
print(BACKBONE, key, 'after %d refinement steps: rel err %.4f (squared %.4f) cos %.4f' % (STEPS, e1, e1 * e1, c1), 'refine time %.0fs' % (time.time() - t1), flush=True)
json.dump({'backbone': BACKBONE, 'key': key, 'steps': STEPS, 'rel_err_before': e0, 'cos_before': c0, 'rel_err_after': e1, 'cos_after': c1, 'per_step_sq_err': [x / nb for x in per_step]},
          open('/workspace/keep/theta/refine_%s_%s_%d.json' % (BACKBONE, key.replace('model.layers.', 'L').replace('.weight', ''), STEPS), 'w'), indent=1)
print('REFINE_DONE', flush=True)
