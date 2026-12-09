import sys, time, json, torch
sys.path.insert(0, '/workspace/wsp/theta')
from tlib import *
name = sys.argv[1] if len(sys.argv) > 1 else 'weightspacelabs/theta-3B'
pipe = load_pipe(name)
store = pipe.lape_resolver.store
print('lape store entries', len(store.index) if store is not None else None, flush=True)
if store is not None:
    q = [s for s in store.index if 'o_proj' in s][:3]; print('store sample', q)
    print('qwen3-8b style keys in store', sum(1 for s in store.index if '(4096, 4096)' in s), sum(1 for s in store.index if '12288' in s))
print('config', {k: pipe.config[k] for k in ('window_config', 'signal_dims', 'use_amp')})
res = {}
for key in ['model.layers.15.self_attn.o_proj.weight', 'model.layers.22.mlp.down_proj.weight']:
    W = base_tensor(key); sd = {key: W}
    t = time.time(); lape, info = lape_for(pipe, sd); free_embedder()
    print(key, tuple(W.shape), 'lape', info, '%.0fs' % (time.time() - t), flush=True)
    t = time.time(); z, pos, rec = roundtrip(pipe, sd, lape)
    e, c = relerr(W, rec[key])
    # baseline for scale: error of replacing W by zeros is 1.0; by its rank-64 SVD approximation:
    print(key, 'tokens', tuple(z.shape), 'roundtrip %.0fs' % (time.time() - t), 'rel err %.3f cos %.3f' % (e, c), 'latent mean norm %.3f' % float(z.mean(0).norm()), flush=True)
    res[key] = {'tokens': list(z.shape), 'rel_err': e, 'cos': c}
    # sensitivity: does a small edit move the latents? perturb 1 percent of rows by 5 percent of their norm
    W2 = W.clone(); rows = torch.randperm(W.shape[0])[: max(1, W.shape[0] // 100)]
    W2[rows] += 0.05 * W[rows].norm(dim=1, keepdim=True) * torch.randn_like(W[rows]) / (W.shape[1] ** 0.5)
    z2, _, _ = encode_sd(pipe, {key: W2}, lape)
    d = (z2 - z).norm(dim=1); rowid = pos[:, 1]
    touched = torch.isin(rowid, rows.to(rowid.dtype))
    print(key, 'latent shift on touched tokens %.4f, on untouched %.6f, typical token latent norm %.3f' % (float(d[touched].mean()), float(d[~touched].mean()), float(z.norm(dim=1).mean())), flush=True)
    res[key].update({'shift_touched': float(d[touched].mean()), 'shift_untouched': float(d[~touched].mean()), 'tok_norm': float(z.norm(dim=1).mean())})
json.dump(res, open('/workspace/keep/theta/probe_%s.json' % name.split('/')[-1], 'w'), indent=1)
print('PROBE_DONE', flush=True)
