"""Where do two LoRA adapters move the model?  usage: adapters.py nameA=pathA nameB=pathB [--theta]
Part 1 (all modules, plain weight space): size of each update relative to the base tensor, by layer and by
module type, and the cosine between the two adapters' updates on the same tensor.
Part 2 (--theta, a subset of modules): Theta-3B token latents of base, base+A, base+B; how far each adapter
moves the latents and whether the two move them in the same direction."""
import sys, json, time, torch, collections
sys.path.insert(0, '/workspace/wsp/theta')
from tlib import *
from safetensors.torch import load_file
args = [a for a in sys.argv[1:] if '=' in a]; use_theta = '--theta' in sys.argv
def load_lora(path):
    cfg = json.load(open(path + '/adapter_config.json')); sd = load_file(path + '/adapter_model.safetensors')
    scale = cfg['lora_alpha'] / cfg['r']; out = {}
    for k in sd:
        if '.lora_A' in k:
            name = k.split('base_model.model.', 1)[1].split('.lora_A')[0] + '.weight'
            out[name] = (sd[k.replace('lora_A', 'lora_B')].float(), sd[k].float(), scale)
    return out, cfg
ad = {}
for a in args:
    n, p = a.split('=', 1); ad[n], cfg = load_lora(p)
    print(n, 'modules', len(ad[n]), 'r', cfg['r'], 'alpha', cfg['lora_alpha'], 'targets', cfg.get('target_modules'), flush=True)
names = sorted(ad)
common = sorted(set.intersection(*[set(ad[n]) for n in names]))
print('modules in all adapters', len(common), flush=True)
def delta(n, key):
    B, A, s = ad[n][key]; return (s * (B.cuda() @ A.cuda()))
def mtype(key): return key.split('.')[-2]
def layer(key): return int(key.split('.')[2])
rows = []
t0 = time.time()
for i, key in enumerate(common):
    W = base_tensor(key).cuda(); wn = float(W.norm()); rec = {'key': key, 'layer': layer(key), 'type': mtype(key), 'w_norm': wn}
    ds = {n: delta(n, key) for n in names}
    for n in names:
        rec['rel_' + n] = float(ds[n].norm()) / wn
        rec['cos_w_' + n] = float(torch.nn.functional.cosine_similarity(ds[n].flatten(), W.flatten(), dim=0))
    if len(names) >= 2:
        a, b = ds[names[0]], ds[names[1]]
        rec['cos_ab'] = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
    rows.append(rec)
    if (i + 1) % 60 == 0: print('  weight-space', i + 1, '/', len(common), '%.0fs' % (time.time() - t0), flush=True)
out = {'names': names, 'rows': rows}
def agg(field, by):
    d = collections.defaultdict(list)
    for r in rows: d[r[by]].append(r[field])
    return {k: sum(v) / len(v) for k, v in sorted(d.items())}
for n in names:
    print(n, 'mean relative update (x1000) by type', {k: round(1000 * v, 2) for k, v in agg('rel_' + n, 'type').items()}, flush=True)
    print(n, 'mean relative update (x1000) by layer', [round(1000 * v, 1) for v in agg('rel_' + n, 'layer').values()], flush=True)
    top = sorted(rows, key=lambda r: -r['rel_' + n])[:5]
    print(n, 'top', [(r['key'].replace('model.layers.', 'L').replace('.weight', ''), round(1000 * r['rel_' + n], 1)) for r in top], flush=True)
if len(names) >= 2:
    print('cosine between the two updates: mean %.4f' % (sum(r['cos_ab'] for r in rows) / len(rows)), 'by type', {k: round(v, 4) for k, v in agg('cos_ab', 'type').items()}, flush=True)
    print('cosine by layer', [round(v, 3) for v in agg('cos_ab', 'layer').values()], flush=True)
    import statistics
    xs = [r['rel_' + names[0]] for r in rows]; ys = [r['rel_' + names[1]] for r in rows]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    corr = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    print('correlation of per-module update size between adapters: %.3f' % corr, flush=True)
json.dump(out, open('/workspace/keep/theta/adapters_weightspace_%s.json' % '_'.join(names), 'w'))
print('PART1_DONE', flush=True)
if use_theta:
    pipe = load_pipe('weightspacelabs/theta-3B')
    sub = [k for k in common if layer(k) in (2, 8, 15, 22, 29, 35) and mtype(k) in ('q_proj', 'o_proj', 'down_proj')]
    trows = []
    for key in sub:
        t = time.time(); W = base_tensor(key); lape, _ = lape_for(pipe, {key: W})
        z0, pos, _ = encode_sd(pipe, {key: W}, lape)
        rec = {'key': key, 'layer': layer(key), 'type': mtype(key), 'tok_norm': float(z0.norm(dim=1).mean())}; sh = {}
        for n in names:
            z, _, _ = encode_sd(pipe, {key: W + delta(n, key).cpu()}, lape); sh[n] = z - z0
            rec['shift_' + n] = float(sh[n].norm(dim=1).mean())
        if len(names) >= 2:
            a, b = sh[names[0]], sh[names[1]]
            rec['tok_cos_ab'] = float(torch.nn.functional.cosine_similarity(a, b, dim=1).mean())
            rec['mean_cos_ab'] = float(torch.nn.functional.cosine_similarity(a.mean(0), b.mean(0), dim=0))
        r0 = next(r for r in rows if r['key'] == key); rec.update({k: r0[k] for k in r0 if k.startswith('rel_') or k == 'cos_ab'})
        trows.append(rec)
        print(key.replace('model.layers.', 'L').replace('.weight', ''), {k: round(v, 4) for k, v in rec.items() if isinstance(v, float)}, '%.0fs' % (time.time() - t), flush=True)
        json.dump({'names': names, 'rows': trows}, open('/workspace/keep/theta/adapters_theta_%s.json' % '_'.join(names), 'w'))
    print('PART2_DONE', flush=True)
