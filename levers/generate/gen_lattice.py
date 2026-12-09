#!/usr/bin/env python3
"""Full lever-combination lattice on Qwen3-8B.

Four levers: edit (surgical weight overlay), sft (LoRA), sdpo (LoRA), prompt (RULES system msg).
16 combinations = 2^4. Each arm regenerated under ONE generation budget so every cell is
comparable to every other.

Two defects from earlier runs are fixed BY CONSTRUCTION here:
  1. Load-order bug: edit tensors are overlaid on the RAW model before any PEFT wrap, and each
     adapter is merge_and_unload'ed so the next load sees plain parameter names. An arm that
     declares an edit and applies 0 tensors ABORTS -- it never silently degrades into the
     no-edit arm (that is exactly what voided edit+sdpo on 2026-12-03).
  2. Provenance: every output row records what was actually loaded, so no one has to infer an
     arm's composition from its name again.

Usage:
  python3 gen_lattice.py --out OUT.jsonl [--arms a,b,c] [--max_new 768] [--only_crit nh]
"""
import os, json, argparse, gc, time, sys

EDITS = {  # criterion -> edit tensor dir on the pod
    "need_to_haves_vs_nice_to_haves": "/workspace/wsp/edits/nh",
    "quantify_results":               "/workspace/wsp/edits/qr",
    "skill_alignment":                "/workspace/wsp/edits/sa",
}
ADAPTERS = {"sft": "/workspace/sft_inti_8b", "sdpo": "/workspace/sdpo_8b"}
BASE = "/workspace/qwen3-8b"
RULES_FILE = "/workspace/wsp/cbj/rules.txt"

# the 16-cell lattice; order within a tuple is the load order
LATTICE = [
    ("base",                 []),
    ("edit",                 ["edit"]),
    ("sft",                  ["sft"]),
    ("sdpo",                 ["sdpo"]),
    ("prompt",               ["prompt"]),
    ("edit_sft",             ["edit", "sft"]),
    ("edit_sdpo",            ["edit", "sdpo"]),
    ("edit_prompt",          ["edit", "prompt"]),
    ("sft_sdpo",             ["sft", "sdpo"]),
    ("sft_prompt",           ["sft", "prompt"]),
    ("sdpo_prompt",          ["sdpo", "prompt"]),
    ("edit_sft_sdpo",        ["edit", "sft", "sdpo"]),
    ("edit_sft_prompt",      ["edit", "sft", "prompt"]),
    ("edit_sdpo_prompt",     ["edit", "sdpo", "prompt"]),
    ("sft_sdpo_prompt",      ["sft", "sdpo", "prompt"]),
    ("all",                  ["edit", "sft", "sdpo", "prompt"]),
]
LAT = dict(LATTICE)


def apply_edits(model, edits_dir):
    """Overlay edit tensors on a RAW (unwrapped) model. Returns count applied."""
    import torch, glob
    sd = dict(model.named_parameters())
    n = 0
    for fp in sorted(glob.glob(os.path.join(edits_dir, "*.pt"))):
        name = os.path.basename(fp)[:-3].replace("__", ".")
        tgt = sd.get(name)
        if tgt is None:                       # tolerate a wrapped model's prefix, but we never wrap first
            tgt = sd.get("base_model.model." + name)
        if tgt is None:
            print(f"  WARN edit tensor {name} not found in model params", flush=True)
            continue
        delta = torch.load(fp, map_location="cpu").to(tgt.dtype).to(tgt.device)
        with torch.no_grad():
            tgt.add_(delta)
        n += 1
    return n


def build_model(levers, crit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda")
    prov = {"edits_applied": 0, "adapters": [], "edit_dir": None}

    # 1. edits FIRST, on raw parameter names
    if "edit" in levers:
        ed = EDITS[crit]
        n = apply_edits(model, ed)
        prov["edits_applied"] = n
        prov["edit_dir"] = ed
        if n == 0:
            raise SystemExit(f"FATAL: arm declares 'edit' but applied 0 tensors from {ed}. "
                             f"Refusing to emit outputs that would masquerade as an edited arm.")
        print(f"  applied {n} surgical edit tensors from {ed}", flush=True)

    # 2. each adapter merged down before the next loads, so names stay plain
    from peft import PeftModel
    for lv in levers:
        if lv not in ADAPTERS:
            continue
        model = PeftModel.from_pretrained(model, ADAPTERS[lv])
        model = model.merge_and_unload()
        prov["adapters"].append(ADAPTERS[lv])
        print(f"  merged adapter {lv} ({ADAPTERS[lv]})", flush=True)

    model.eval()
    return model, tk, prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="")
    ap.add_argument("--openings", default="/workspace/wsp/cbj/openings_matched.json")
    ap.add_argument("--max_new", type=int, default=768)
    ap.add_argument("--only_crit", default="")
    a = ap.parse_args()

    arms = [x for x in a.arms.split(",") if x] or [k for k, _ in LATTICE]
    unknown = [x for x in arms if x not in LAT]
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}")

    OP = json.load(open(a.openings))
    crits = [a.only_crit] if a.only_crit else sorted(OP.keys())
    sysmsg = open(RULES_FILE).read().strip() if os.path.exists(RULES_FILE) else ""
    if not sysmsg:
        raise SystemExit(f"FATAL: RULES prompt not found at {RULES_FILE}")

    done = set()
    if os.path.exists(a.out):                          # resumable
        for line in open(a.out):
            if line.strip():
                r = json.loads(line)
                done.add((r["tag"], r["criterion"], r["idx"]))
        print(f"resuming: {len(done)} rows already present", flush=True)

    w = open(a.out, "a")
    for arm in arms:
        levers = LAT[arm]
        for crit in crits:
            todo = [i for i in range(len(OP[crit])) if (arm, crit, i) not in done]
            if not todo:
                print(f"[{arm} / {crit}] already complete", flush=True)
                continue
            t0 = time.time()
            print(f"[{arm} / {crit}] levers={levers} building model...", flush=True)
            model, tk, prov = build_model(levers, crit)
            use_prompt = "prompt" in levers
            for i in todo:
                opening = OP[crit][i]
                msgs = ([{"role": "system", "content": sysmsg}] if use_prompt else []) + [{"role": "user", "content": opening}]
                kw = dict(add_generation_prompt=True, return_tensors="pt", return_dict=True)
                try:
                    enc = tk.apply_chat_template(msgs, enable_thinking=False, **kw)
                except TypeError:
                    enc = tk.apply_chat_template(msgs, **kw)
                if not hasattr(enc, "keys"):
                    enc = {"input_ids": enc}
                enc = {k: v.to("cuda") for k, v in enc.items()}
                inlen = enc["input_ids"].shape[1]
                import torch
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                         pad_token_id=tk.eos_token_id)
                gen_ids = out[0][inlen:]
                text = tk.decode(gen_ids, skip_special_tokens=True).strip()
                hit_cap = int(len(gen_ids) >= a.max_new)      # bug-4 instrumentation, per row
                w.write(json.dumps({
                    "tag": arm, "criterion": crit, "idx": i, "opening": opening, "output": text,
                    "levers": levers, "prompt_used": use_prompt, "max_new": a.max_new,
                    "gen_tokens": int(len(gen_ids)), "hit_cap": hit_cap,
                    "edits_applied": prov["edits_applied"], "edit_dir": prov["edit_dir"],
                    "adapters": prov["adapters"],
                }) + chr(10))
                w.flush()
            ncap = 0
            print(f"[{arm} / {crit}] {len(todo)} outputs in {time.time()-t0:.0f}s", flush=True)
            del model
            gc.collect()
            import torch; torch.cuda.empty_cache()
    w.close()
    print("LATTICE DONE", flush=True)


if __name__ == "__main__":
    main()
