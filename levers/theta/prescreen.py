"""Theta item 1: do Theta embeddings of edited tensors separate good edits from bad ones?
Pooling follows notebooks/embed.ipynb: one 128-d latent per token, model embedding = mean over valid tokens.
For every edit (a folder of replacement tensors <param name>.npy) and every tensor in it: encode base and edited
tensor with Theta-3B, then report distance of the pooled embeddings, mean token-latent shift, share of tokens
that moved, and the plain relative weight change for comparison."""
import sys, os, json, glob, time, torch, numpy as np
sys.path.insert(0, '/workspace/wsp/theta')
from tlib import *
L = '/workspace/keep/theta/lt'; S = '/workspace/keep/edit_snaps/nh_inti_trace'
edits = {}
for n in ('z4_200M', 'w4_lr1e-5', 'w4_lr3e-5', 'w4_lr1e-4', 'w4_lr3e-4'):
    fs = sorted(glob.glob(os.path.join(L, n, '*.npy')))
    if fs: edits['train:' + n] = {os.path.basename(f)[:-4]: f for f in fs}
if os.path.exists(os.path.join(S, 'manifest.jsonl')):
    for l in open(os.path.join(S, 'manifest.jsonl')):
        m = json.loads(l)
        if m['files']: edits['editor:state%d_pass%s' % (m['state'], m['passes_used'])] = {k: os.path.join(S, 'store', h + '.npy') for k, h in m['files'].items()}
fin = sorted(glob.glob('/workspace/keep/edits/nh_inti_trace/*.npy')) or sorted(glob.glob('/workspace/wsp/runs/nh_inti_trace/edited/*.npy'))
if fin: edits['editor:final'] = {os.path.basename(f)[:-4]: f for f in fin}
print('edits', {k: len(v) for k, v in edits.items()}, flush=True)
pipe = load_pipe('weightspacelabs/theta-3B')
base = {}; out = []
def enc(key, W):
    lape, _ = lape_for(pipe, {key: W}); z, pos, _ = encode_sd(pipe, {key: W}, lape); return z
for name, files in edits.items():
    rows = []
    for key, f in sorted(files.items()):
        t = time.time(); W0 = base_tensor(key)
        if key not in base: base[key] = enc(key, W0)
        z0 = base[key]; W = torch.from_numpy(np.load(f)).float(); z = enc(key, W)
        e0, e = z0.mean(0), z.mean(0); d = (z - z0).norm(dim=1)
        rows.append({'key': key, 'rel_change': float((W - W0).norm() / W0.norm()), 'pooled_l2': float((e - e0).norm()),
                     'pooled_cos_dist': float(1 - torch.nn.functional.cosine_similarity(e, e0, dim=0)),
                     'tok_shift_mean': float(d.mean()), 'tok_shift_p99': float(d.quantile(0.99)) if d.numel() < 1.6e7 else float(d.kthvalue(int(0.99 * d.numel())).values),
                     'tok_moved_share': float((d > 0.5).float().mean()), 'tok_norm': float(z0.norm(dim=1).mean()), 'sec': time.time() - t})
    m = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k not in ('key',)}
    out.append({'edit': name, 'mean': m, 'rows': rows})
    print(name, {k: round(v, 5) for k, v in m.items()}, flush=True)
    json.dump(out, open('/workspace/keep/theta/prescreen.json', 'w'), indent=1)
print('PRESCREEN_DONE', flush=True)
