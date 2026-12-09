# Model artifacts

The weights are not in this repository. Four archives from the second pod are kept offline by the
repository owner. The first pod's artifacts no longer exist (see `PROVENANCE.md`).

| Archive | Bytes | SHA-256 | Contents |
|---|---|---|---|
| `inti_pod2_lt_latent4_edit.tar` | 268,462,080 | `de6bd5c00eb2532925420b77df28a09da1ee3e0f05744f8a8bfe8998cb954b42` | **Theta-trained edit.** Four replacement tensors, `model.layers.{15,16,17,18}.self_attn.o_proj.weight.npy` (float32), with the training curve and log. Run name `z4_200M`. |
| `inti_pod2_adapters_2026-12-09.tar` | 361,185,280 | `c154e5b50bc415cdb449838e1fb1b6d51c099afda92e12ad9ecdde31153887d9` | The SDPO adapter built on the second pod (`sdpo_inti`, LoRA rank 16 on all linear layers), the retrained fine-tune adapter (`lora_inti`), the SDPO log, and the cached teacher rollouts. The rollouts are data derived from Project Inti. |
| `inti_pod2_nh_inti_trace_edit.tar` | 1,554,268,160 | `5b679cdecaf7ac0907dfa7d7ff2dd0f433be1d7f9a1caab3367070b26cc9f995` | The third need-to-haves editor edit: four replacement tensors, `model.layers.{32,33,34,35}.mlp.down_proj.weight.npy`, with the editor's notes, final answer, state, held-out results and run logs. |
| `inti_pod2_theta_results.tar` | 645,120 | `e3adcc7cb67d853672b7dfa20578248f03759728651dcaa27edb5253a6a32172` | The Theta measurements and logs (copied into `data/theta/`) and seven reply files (the base and prompt control replies are in `data/outputs/pod2_controls/`; the others duplicate `data/outputs/pod2/`). |

**Not archived off the pod:** the Direct-trained edit that is a row on the page (run `w4_lr1e-4`) and the
other direct-training runs. Their tensors are on the pod's network volume under `keep/theta/lt/` and
nowhere else. `levers/theta/latent_train.py --mode weights` rebuilds them in about two minutes of GPU
time, given the held-back teacher rollouts.

## Using an edit

An edit is a folder of `<parameter name>.npy` files. Each file replaces the tensor of that name.

```
python3 levers/generate/gen_multi.py --edits_dir <folder> --tag my_arm --out my_arm.jsonl
python3 levers/generate/gen_multi.py --edits_dir <folder> --sysfile levers/prompt/rules.txt --tag my_arm_prompt --out my_arm_prompt.jsonl
```

`gen_multi.py` copies the edit tensors into the base model first, then merges each adapter given with
`--adapters`, then adds the system prompt at inference. An arm that names an edit folder and applies no
tensor stops with an error.
