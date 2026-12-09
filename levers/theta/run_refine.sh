#!/bin/bash
cd /workspace/wsp/theta; P=/workspace/venv_theta/bin/python; K=model.layers.15.self_attn.o_proj.weight
$P refine_qwen.py theta-200M $K 10 8 > /workspace/keep/theta/refine_200M.log 2>&1
$P refine_qwen.py theta-3B $K 10 4 > /workspace/keep/theta/refine_3B.log 2>&1
$P refine_qwen.py theta-3B $K 50 4 > /workspace/keep/theta/refine_3B_50.log 2>&1
