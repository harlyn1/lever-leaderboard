"""Control for the adapter comparison: is the shared direction of the fine-tune and SDPO latent shifts specific
to them, or does any rank-16 change of the same size move Theta's token latents the same way?
For each module: random rank-16 updates R1, R2 with the same Frobenius norm as the fine-tune update; report the
token-latent shift sizes and the token-wise cosine between shifts for (sft, sdpo), (sft, R1), (sdpo, R1), (R1, R2)."""
import sys, json, time, torch
sys.path.insert(0, '/workspace/wsp/theta')
from tlib import *
from safetensors.torch import load_file
def load_lora(path):
    cfg = json.load(open(path + '/adapter_config.json')); sd = load_file(path + '/adapter_model.safetensors'); s = cfg['lora_alpha'] / cfg['r']; out = {}
    for k in sd:
        if '.lora_A' in k: out[k.split('base_model.model.', 1)[1].split('.lora_A')[0] + '.weight'] = s * (sd[k.replace('lora_A', 'lora_B')].float() @ sd[k].float())
    return out
sft = load_lora('/workspace/wsp/cbj/lora_inti'); sdpo = load_lora('/workspace/sdpo_inti')
pipe = load_pipe('weightspacelabs/theta-3B'); torch.manual_seed(1); res = []
cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=1).mean())
for key in ['model.layers.15.self_attn.o_proj.weight', 'model.layers.22.self_attn.q_proj.weight', 'model.layers.29.self_attn.o_proj.weight']:
    t = time.time(); W = base_tensor(key); lape, _ = lape_for(pipe, {key: W}); z0, _, _ = encode_sd(pipe, {key: W}, lape)
    def rnd(n):
        R = torch.randn(W.shape[0], 16) @ torch.randn(16, W.shape[1]); return R / R.norm() * n
    ups = {'sft': sft[key], 'sdpo': sdpo[key], 'rand1': rnd(float(sft[key].norm())), 'rand2': rnd(float(sft[key].norm())), 'rand_sdpo_size': rnd(float(sdpo[key].norm()))}
    sh = {n: encode_sd(pipe, {key: W + d}, lape)[0] - z0 for n, d in ups.items()}
    rec = {'key': key, 'shift': {n: float(v.norm(dim=1).mean()) for n, v in sh.items()},
           'tok_cos': {'sft_sdpo': cos(sh['sft'], sh['sdpo']), 'sft_rand1': cos(sh['sft'], sh['rand1']), 'sdpo_rand1': cos(sh['sdpo'], sh['rand1']), 'rand1_rand2': cos(sh['rand1'], sh['rand2']), 'sdpo_randsdposize': cos(sh['sdpo'], sh['rand_sdpo_size'])}}
    res.append(rec); print(key, json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in rec.items() if k != 'key'}), '%.0fs' % (time.time() - t), flush=True)
    json.dump(res, open('/workspace/keep/theta/adapters_control.json', 'w'), indent=1)
print('CONTROL_DONE', flush=True)
