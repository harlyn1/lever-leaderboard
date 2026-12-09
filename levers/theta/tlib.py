"""Shared helpers for the Theta experiments (run with /workspace/venv_theta/bin/python)."""
import os, json, time, glob, torch
from safetensors import safe_open
BASE = '/workspace/qwen3-8b'
CACHE = '/workspace/keep/theta/lape_cache.pt'
_idx = None
def base_tensor(name):
    global _idx
    if _idx is None:
        _idx = {}
        for f in sorted(glob.glob(os.path.join(BASE, '*.safetensors'))):
            with safe_open(f, 'pt') as h:
                for k in h.keys(): _idx[k] = f
    with safe_open(_idx[name], 'pt') as h:
        return h.get_tensor(name).float()
def base_keys():
    base_tensor('lm_head.weight') if False else None
    global _idx
    if _idx is None:
        try: base_tensor('model.norm.weight')
        except Exception: pass
    return sorted(_idx)
def load_pipe(name='weightspacelabs/theta-3B', amp=True):
    from theta import WeightSpacePipeline
    t = time.time()
    p = WeightSpacePipeline.from_pretrained(name, use_amp=amp).to('cuda')
    print('pipeline', name, 'loaded in %.0fs' % (time.time() - t), 'params %.2fB' % (sum(x.numel() for x in p.model.parameters()) / 1e9), flush=True)
    return p
_emb = None
def lape_for(pipe, sd):
    """LAPE vectors for every key of sd: bundled store first, then a local Qwen3-Embedding-8B, cached on disk."""
    from theta.lape import LAYER_PROMPT, layer_string
    strings = {k: layer_string(k, tuple(v.shape)) for k, v in sd.items()}
    cache = torch.load(CACHE) if os.path.exists(CACHE) else {}
    store = pipe.lape_resolver.store
    found = store.lookup(sorted(set(strings.values()))) if store is not None else {}
    out, need = {}, []
    for k, s in strings.items():
        if s in found: out[k] = found[s].float()
        elif s in cache: out[k] = cache[s]
        else: need.append(s)
    need = sorted(set(need))
    if need:
        global _emb
        from transformers import AutoTokenizer, AutoModel
        if _emb is None:
            tk = AutoTokenizer.from_pretrained('Qwen/Qwen3-Embedding-8B', padding_side='left')
            m = AutoModel.from_pretrained('Qwen/Qwen3-Embedding-8B', dtype=torch.bfloat16, device_map='cuda').eval()
            _emb = (tk, m)
        tk, m = _emb
        for i in range(0, len(need), 16):
            b = need[i:i + 16]
            enc = tk([LAYER_PROMPT + s for s in b], padding=True, truncation=True, max_length=512, return_tensors='pt').to('cuda')
            with torch.no_grad():
                h = m(**enc).last_hidden_state
            v = h[:, -1].float().cpu()          # last-token pooling (left padding), not normalised
            for s, x in zip(b, v): cache[s] = x
        torch.save(cache, CACHE)
        for k, s in strings.items():
            if k not in out: out[k] = cache[s]
    return out, {'from_store': sum(1 for s in strings.values() if s in found), 'computed': len(need), 'keys': len(strings)}
def free_embedder():
    global _emb
    _emb = None
    import gc; gc.collect(); torch.cuda.empty_cache()
@torch.inference_mode()
def encode_sd(pipe, sd, lape, batch_size=16):
    """Returns (latents [n_tokens,128] float32 for valid tokens, positions [n_tokens,3], windows)."""
    sd = {k: v.detach().float().cpu() for k, v in sd.items()}
    windows = pipe.prepare_state(sd, lape)
    dev = next(pipe.model.parameters()).device
    with torch.autocast(dev.type, enabled=pipe.config['use_amp'], dtype=getattr(torch, pipe.config['amp_dtype'])):
        lat = pipe.model.encode([w.tokens for w in windows], [w.pos for w in windows], signals=[w.signals for w in windows], batch_size=batch_size)
    zs, ps = [], []
    for z, w in zip(lat, windows):
        keep = w.mask.any(dim=-1)
        zs.append(z[keep.to(z.device)].float().cpu()); ps.append(w.pos[keep])
    return torch.cat(zs), torch.cat(ps), lat
@torch.inference_mode()
def roundtrip(pipe, sd, lape, batch_size=16):
    from theta.pipeline_weight_space import EncodedModel
    sd = {k: v.detach().float().cpu() for k, v in sd.items()}
    z, pos, lat = encode_sd(pipe, sd, lape, batch_size)
    dec = pipe.decode(EncodedModel(latents=lat, state_dict=sd), lape=lape, batch_size=batch_size)
    return z, pos, dec.state_dict
def relerr(a, b):
    a = a.float().flatten(); b = b.float().flatten()
    return float((a - b).norm() / a.norm()), float(torch.nn.functional.cosine_similarity(a, b, dim=0))
