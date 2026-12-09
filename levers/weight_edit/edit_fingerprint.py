"""Edit fingerprint: diff an editor's edits (edited/<tensor>.npy) against the base weights and emit an
editor-tagged record of WHAT and HOW MUCH it changed — the basis for the Sonnet-vs-Neon "edits differently"
comparison. Uses the kernel (same memmap base the editor measured against), so it is exact and needs no API.

  cd /workspace/wsp && WSP_MODEL_DIR=/workspace/qwen3-8b python3 edit_fingerprint.py \
      --editor sonnet --edited runs/sonnet/edited_partial --out provenance/fingerprint_sonnet.json

If --edited is given, those .npy files are diffed; otherwise the live edited/ is used. Captures, per tensor and
in aggregate: scalars changed (bf16 entries that differ), delta L2 / Linf, and a per-layer / per-type histogram.
"""
import argparse, json, os, glob, re, sys

def layer_of(name):
    m=re.search(r'layers?\.(\d+)', name)
    return int(m.group(1)) if m else -1

def kind_of(name):
    for k in ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj",
              "q_norm","k_norm","input_layernorm","post_attention_layernorm","embed_tokens","norm","lm_head"):
        if k in name: return k
    return "other"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--editor",required=True)
    ap.add_argument("--edited",default=None,help="a dir of <tensor>.npy edits; default = live edited/")
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    sys.path.insert(0, os.environ.get("WSP_DIR","/workspace/wsp"))
    import kernel as K
    import numpy as np
    if a.edited:
        files=sorted(glob.glob(os.path.join(a.edited,"*.npy")))
        names=[os.path.basename(f)[:-4] for f in files]
        loader=lambda n: np.load(os.path.join(a.edited, n+".npy")).astype(np.float32)
    else:
        names=K.edited(); loader=K.load
    rec={"editor":a.editor,"model":K.MODEL_DIR,"arch":{"layers":K.N_LAYERS,"hidden":K.HIDDEN,"inter":K.INTER},
         "params":[],"n_params_touched":0,"n_scalars_touched":0,"delta_l2_total":0.0,"delta_linf_global":0.0,
         "layer_hist":{},"type_hist":{}}
    for n in names:
        base=K.load_original(n); ed=loader(n)
        if base.shape!=ed.shape:
            print(f"  WARN {n}: shape {ed.shape} vs base {base.shape}; skipping"); continue
        d=ed-base
        nz=int((K.bf16_bits(ed)!=K.bf16_bits(base)).sum())   # entries that actually differ in bf16 (what the model sees)
        if nz==0: continue
        l2=float(np.linalg.norm(d)); linf=float(np.abs(d).max()); L=layer_of(n); kd=kind_of(n)
        rel=l2/(float(np.linalg.norm(base))+1e-12)
        rec["params"].append({"name":n,"layer":L,"kind":kd,"shape":list(ed.shape),
                              "scalars_touched":nz,"delta_l2":round(l2,6),"delta_linf":round(linf,6),
                              "rel_change":round(rel,6)})
        rec["n_params_touched"]+=1; rec["n_scalars_touched"]+=nz
        rec["delta_l2_total"]+=l2*l2; rec["delta_linf_global"]=max(rec["delta_linf_global"],linf)
        rec["layer_hist"][str(L)]=rec["layer_hist"].get(str(L),0)+nz
        rec["type_hist"][kd]=rec["type_hist"].get(kd,0)+nz
    rec["delta_l2_total"]=round(rec["delta_l2_total"]**0.5,6)
    rec["params"].sort(key=lambda p:-p["scalars_touched"])
    os.makedirs(os.path.dirname(a.out) or ".",exist_ok=True)
    json.dump(rec,open(a.out,"w"),indent=2)
    print(f"{a.editor}: {rec['n_params_touched']} tensors, {rec['n_scalars_touched']:,} bf16 scalars touched, "
          f"L2={rec['delta_l2_total']}, layers touched={sorted(int(k) for k in rec['layer_hist'])}")
    print(f"  by type: {rec['type_hist']}")
    print("wrote",a.out)

if __name__=="__main__": main()
