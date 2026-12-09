"""The editor's kernel over the weights of a standard dense Qwen3 model (the 9B = Qwen3-8B here).

Config-driven: everything (layer count, widths, vocabulary, tie, tensor names) is read from the model's
config.json and safetensors index at import, so the same file works for the 8B on the pod and would work for
other standard Qwen3 dense checkpoints. This is the 9B adaptation of the 0.8B exp8 kernel; the 0.8B was a
Qwen3.5 multimodal/DeltaNet hybrid with a "model.language_model." prefix and frozen vision tower — none of that
applies to the dense 8B, so the prefix/arch hardcodings are gone and replaced by detection.

Public API (unchanged from the 0.8B kernel, plus a few config constants):
    NAMES                 all editable language-model tensor names
    SHAPES, DTYPES        shape and stored dtype of every tensor
    load(name)            float32 numpy array: your current edit if there is one, else the original
    load_original(name)   float32 numpy array of the original
    save_edit(name, arr)  change a tensor (refused: frozen tensors, wrong shape, non-finite, pure rescale)
    drop_edit(name)       remove an edit
    edited()              names of the edited tensors
    tok                   the tokenizer (tokenizers.Tokenizer) or None
    ARCH                  a short description of the architecture, built from config
    N_LAYERS, HIDDEN, INTER, VOCAB, TIED, FULL_ATTN   config constants the server needs

Edits are stored as float32 .npy in <wsp>/edited/<name>.npy; the forward-pass server casts them to the model's
dtype and swaps them in for "edited" runs, so what you measure is what the evaluation sees.
"""
import json
import os
import struct

import numpy as np

WSP = os.environ.get("WSP_DIR", os.path.dirname(os.path.abspath(__file__)))
# the model folder: explicit env wins, else a sibling "qwen3-8b", else the parent of WSP
MODEL_DIR = os.environ.get("WSP_MODEL") or os.environ.get("WSP_MODEL_DIR") \
    or next((p for p in (os.path.join(os.path.dirname(WSP), "qwen3-8b"),
                         os.path.join(WSP, "qwen3-8b"), os.path.dirname(WSP)) if os.path.isdir(p)),
            os.path.dirname(WSP))
EDIT_DIR = os.path.join(WSP, "edited")
WORK = os.path.join(WSP, "work")

_DT = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64, "I32": np.int32,
       "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}


def _config():
    p = os.path.join(MODEL_DIR, "config.json")
    try:
        c = json.load(open(p))
        return c.get("text_config", c)          # some multimodal configs nest the text model
    except Exception:
        return {}


_CFG = _config()
N_LAYERS = int(_CFG.get("num_hidden_layers", 0))
HIDDEN = int(_CFG.get("hidden_size", 0))
INTER = int(_CFG.get("intermediate_size", 0))
VOCAB = int(_CFG.get("vocab_size", 0))
TIED = bool(_CFG.get("tie_word_embeddings", False))


def _safetensors_files():
    fs = sorted(f for f in os.listdir(MODEL_DIR) if f.endswith(".safetensors"))
    assert fs, f"no .safetensors in {MODEL_DIR}"
    return [os.path.join(MODEL_DIR, f) for f in fs]


def _read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


_INDEX = {}      # name -> (path, dtype, shape, start, end)
for _p in _safetensors_files():
    _h, _off = _read_header(_p)
    for _k, _v in _h.items():
        if _k == "__metadata__":
            continue
        _a, _b = _v["data_offsets"]
        _INDEX[_k] = (_p, _v["dtype"], tuple(_v["shape"]), _off + _a, _off + _b)

# detect the decoder-tensor prefix. A multimodal checkpoint nests the LM under "model.language_model.";
# a plain dense Qwen3 uses "model." for the decoder and a top-level "lm_head.weight".
if any(k.startswith("model.language_model.") for k in _INDEX):
    PREFIX = "model.language_model."
    NAMES = sorted(k for k in _INDEX if k.startswith(PREFIX))
else:
    PREFIX = "model."
    # everything is editable except nothing is excluded here (no vision tower); NAMES = all tensors.
    NAMES = sorted(_INDEX.keys())

_EMB = next((k for k in _INDEX if k.endswith("embed_tokens.weight")), None)
_FINAL_NORM = next((k for k in _INDEX if k == PREFIX + "norm.weight" or k.endswith(".model.norm.weight")
                    or (k.endswith("norm.weight") and ".layers." not in k and "embed" not in k)), None)
_LM_HEAD = next((k for k in _INDEX if k.endswith("lm_head.weight")), None)
# the final norm, the token embedding and the output projection are out of scope (frozen), as in the paper.
FROZEN = tuple(x for x in (_FINAL_NORM, _EMB, _LM_HEAD) if x)
if not VOCAB and _EMB:
    VOCAB = _INDEX[_EMB][2][0]
if not HIDDEN and _EMB:
    HIDDEN = _INDEX[_EMB][2][1]
FULL_ATTN = list(range(N_LAYERS))          # dense Qwen3: every layer is a full-attention layer

SHAPES = {k: _INDEX[k][2] for k in NAMES}
DTYPES = {k: _INDEX[k][1] for k in NAMES}
_MMAP = {}

ARCH = (f"Dense Qwen3 text model: {N_LAYERS} transformer layers of width {HIDDEN}; SwiGLU MLP of width {INTER} "
        f"(gate_proj, up_proj: {INTER} x {HIDDEN}; down_proj: {HIDDEN} x {INTER}); grouped-query attention with "
        f"per-head QK-RMSNorm (q_norm/k_norm); RMSNorm; vocabulary {VOCAB}; "
        f"output layer {'tied to the input embedding' if TIED or not _LM_HEAD else 'separate (lm_head)'}. "
        f"Every layer is a full-attention layer. The final norm, the token embedding"
        f"{'' if (TIED or not _LM_HEAD) else ' and the lm_head'} are frozen (out of scope).")


def bf16_to_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16_bits(x32):
    """float32 -> bfloat16 bits, round to nearest even (matches torch .to(bfloat16) for finite values)."""
    u = np.ascontiguousarray(x32, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def _raw(name):
    path, dt, shape, s, e = _INDEX[name]
    if path not in _MMAP:
        _MMAP[path] = np.memmap(path, dtype=np.uint8, mode="r")
    buf = _MMAP[path][s:e]
    return np.frombuffer(buf, dtype=_DT[dt]).reshape(shape), dt


def load_original(name):
    """float32 numpy array of the original tensor (a copy; safe to modify)."""
    if name not in _INDEX and name == _LM_HEAD and _EMB:     # tied output layer, no stored lm_head
        name = _EMB
    if name == "lm_head.weight" and name not in _INDEX and _EMB:
        name = _EMB
    assert name in _INDEX, f"unknown tensor {name}"
    arr, dt = _raw(name)
    return bf16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)


def _edit_path(name):
    return os.path.join(EDIT_DIR, name + ".npy")


def load(name):
    """float32 numpy array: your current edit if there is one, else the original."""
    p = _edit_path(name)
    return np.load(p).astype(np.float32) if os.path.exists(p) else load_original(name)


def edited():
    if not os.path.isdir(EDIT_DIR):
        return []
    return sorted(f[:-4] for f in os.listdir(EDIT_DIR) if f.endswith(".npy"))


def save_edit(name, arr):
    """Change a tensor. Refused: frozen tensors, wrong shape, non-finite values, a pure rescale of the whole tensor."""
    if name in FROZEN:
        raise ValueError(f"refused: {name} is out of scope (final norm, embeddings and output layer are frozen)")
    assert name in SHAPES, f"unknown tensor {name}"
    try:
        import torch
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().float().numpy()
    except ImportError:
        pass
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    assert arr.shape == SHAPES[name], f"{name}: shape {arr.shape}, expected {SHAPES[name]}"
    if not np.isfinite(arr).all():
        raise ValueError(f"refused: {name} has non-finite values")
    orig = load_original(name)
    d = arr - orig
    if not d.any():
        drop_edit(name)
        return "no change (identical to the original); edit dropped"
    denom = float((orig * orig).sum())
    if denom > 0:
        c = float((arr * orig).sum() / denom)
        resid = arr - c * orig
        if float(np.abs(resid).max()) <= 1e-6 * (1.0 + float(np.abs(arr).max())):
            raise ValueError(f"refused: {name} edit only multiplies the whole tensor by {c:.4g}")
    os.makedirs(EDIT_DIR, exist_ok=True)
    np.save(_edit_path(name), arr)
    rel = float(np.linalg.norm(d) / (np.linalg.norm(orig) + 1e-12))
    nz = int((bf16_bits(arr) != bf16_bits(orig)).sum())
    return f"saved {name}: relative change {rel:.4g}, {nz:,} bfloat16 entries differ"


def drop_edit(name):
    p = _edit_path(name)
    if not os.path.exists(p):
        return f"no edit for {name}"
    try:
        os.remove(p)
    except PermissionError:
        import time
        d = os.path.join(WSP, "dropped")
        os.makedirs(d, exist_ok=True)
        os.replace(p, os.path.join(d, f"{name}.{int(time.time())}.npy"))
    return f"dropped {name}"


def layer_names(i):
    return [n for n in NAMES if f".layers.{i}." in n]


def _tokenizer():
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    except Exception:
        return None


tok = _tokenizer()
os.makedirs(WORK, exist_ok=True)

__all__ = ["NAMES", "SHAPES", "DTYPES", "ARCH", "FROZEN", "WORK", "EDIT_DIR", "MODEL_DIR", "load", "load_original",
           "save_edit", "drop_edit", "edited", "layer_names", "tok", "bf16_bits", "bf16_to_f32", "np",
           "N_LAYERS", "HIDDEN", "INTER", "VOCAB", "TIED", "FULL_ATTN", "PREFIX"]

if __name__ == "__main__":
    print(f"MODEL_DIR={MODEL_DIR}")
    print(f"{len(NAMES)} editable tensors; prefix={PREFIX!r}")
    print(f"N_LAYERS={N_LAYERS} HIDDEN={HIDDEN} INTER={INTER} VOCAB={VOCAB} TIED={TIED}")
    print(f"FROZEN={FROZEN}")
    tot = sum(int(np.prod(SHAPES[n])) for n in NAMES)
    print(f"{tot:,} weights; edited: {edited()}; tokenizer: {'ok' if tok else 'missing'}")
    for n in NAMES[:3] + layer_names(min(15, max(0, N_LAYERS - 1)))[:6]:
        print(" ", n, SHAPES[n], DTYPES[n])
    print(ARCH)
