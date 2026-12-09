#!/bin/bash
export USE_HUB_KERNELS=NO
cd /workspace/wsp/theta; P=/workspace/venv_theta/bin/python
$P latent_train.py --mode latent --keys model.layers.16.self_attn.o_proj.weight --rolls /workspace/mech_rolls.json --items /workspace/mech_items.json --target all --n_teacher 1 --lr 0.03 --steps 4 --batch 2 --eval_every 2 --backbone theta-200M --out /workspace/mech_latent > /workspace/mech_latent.log 2>&1
$P latent_train.py --mode weights --keys model.layers.16.self_attn.o_proj.weight --rolls /workspace/mech_rolls.json --items /workspace/mech_items.json --target all --n_teacher 1 --lr 0.00003 --steps 4 --batch 2 --eval_every 2 --out /workspace/mech_weights > /workspace/mech_weights.log 2>&1
