"""Can a decode DIFFERENCE carry an edit? (pre-test for latent search). No API keys needed."""
import sys, time, json, torch
sys.path.insert(0, '/workspace/wsp/theta')
from tlib import *
from theta.pipeline_weight_space import EncodedModel
torch.manual_seed(0)
pipe = load_pipe('weightspacelabs/theta-3B')
key = 'model.layers.15.self_attn.o_proj.weight'
W = base_tensor(key); sd = {key: W}
lape, _ = lape_for(pipe, sd)
def enc(T):
    z, pos, lat = encode_sd(pipe, {key: T}, lape); return z, pos, lat
@torch.inference_mode()
def dec(lat):
    return pipe.decode(EncodedModel(latents=lat, state_dict={key: W}), lape=lape, batch_size=16).state_dict[key].float()
def cos(a, b): return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
res = {}
z0, pos, lat0 = enc(W); z0b, _, lat0b = enc(W)
res['encode_noise'] = float((z0 - z0b).norm(dim=1).mean()); print('same-input latent shift', res['encode_noise'], flush=True)
R0 = dec(lat0); R0b = dec(lat0b)
res['decode_noise_rel'] = float((R0 - R0b).norm() / W.norm()); print('same-input decode difference / |W|', res['decode_noise_rel'], flush=True)
wn = float(W.norm())
u = torch.randn(4096, 1); v = torch.randn(1, 4096)
deltas = {
  'rank1_1pct': (u @ v) / float((u @ v).norm()) * 0.01 * wn,
  'rank1_5pct': (u @ v) / float((u @ v).norm()) * 0.05 * wn,
  'dense_noise_1pct': torch.randn_like(W) / float(torch.randn_like(W).norm()) * 0.01 * wn,
}
rows = torch.randperm(4096)[:41]; D = torch.zeros_like(W); D[rows] = torch.randn(41, 4096); deltas['rows41_1pct'] = D / float(D.norm()) * 0.01 * wn
for name, D in deltas.items():
    t = time.time(); z2, _, lat2 = enc(W + D); R2 = dec(lat2); Dh = R2 - R0
    out = {'latent_shift_mean': float((z2 - z0).norm(dim=1).mean()), 'cos_delta': cos(Dh, D), 'norm_ratio': float(Dh.norm() / D.norm())}
    # half-way and double steps in latent space: is the decoded change linear in the latent step?
    for tt in (0.5, 2.0):
        latt = [a + tt * (b - a) for a, b in zip(lat0, lat2)]
        Dt = dec(latt) - R0
        out['t%.1f' % tt] = {'cos_delta': cos(Dt, D), 'norm_ratio': float(Dt.norm() / D.norm()), 'cos_with_t1': cos(Dt, Dh)}
    res[name] = out; print(name, json.dumps(out), '%.0fs' % (time.time() - t), flush=True)
json.dump(res, open('/workspace/keep/theta/probe2_delta.json', 'w'), indent=1)
print('PROBE2_DONE', flush=True)
