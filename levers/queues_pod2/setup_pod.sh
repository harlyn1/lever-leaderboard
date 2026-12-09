#!/bin/bash
# One-time setup on a fresh pod. Everything lives under /workspace (the network volume), so it survives the pod.
#   bash /workspace/wsp/cbj/setup_pod.sh > /workspace/setup.log 2>&1
set -u
cd /workspace/wsp
echo "### [$(date -u +%H:%M:%S)] setup start"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
df -h /workspace | tail -1
python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
pip install -q "transformers>=4.51" peft accelerate safetensors tokenizers anthropic openai huggingface_hub hf_transfer numpy 2>&1 | tail -3
python3 -c "import transformers,peft;print('transformers',transformers.__version__,'peft',peft.__version__)"
if [ ! -f /workspace/qwen3-8b/config.json ] || [ "$(ls /workspace/qwen3-8b/*.safetensors 2>/dev/null | wc -l)" -lt 1 ]; then
  echo "### [$(date -u +%H:%M:%S)] downloading Qwen/Qwen3-8B"
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY'
from huggingface_hub import snapshot_download
p=snapshot_download("Qwen/Qwen3-8B", local_dir="/workspace/qwen3-8b", allow_patterns=["*.json","*.safetensors","*.txt","*.jinja","tokenizer*","vocab*","merges*"])
print("downloaded to",p)
PY
fi
ls -la /workspace/qwen3-8b | awk '{print $5,$9}'
[ -d /workspace/evals ] || ln -s /workspace/wsp/evals /workspace/evals
mkdir -p /workspace/keep /workspace/heldout requests work edited runs provenance eval/heldout
python3 editor_setup.py
# the Inti arm must see ONLY the Inti practice set
sed -i 's#practice/nh_practice.jsonl#practice/nh_practice_inti.jsonl#g' run_arm_need_to_haves_vs_nice_to_haves.sh
grep -n "nh_practice" run_arm_need_to_haves_vs_nice_to_haves.sh
python3 kernel.py | tail -3
python3 grader.py --smoke | tail -2
# key check: one tiny grader call, prints only the status
python3 - <<'PY'
from grader import _key, call_anthropic
k=_key()
print("key present:", bool(k))
try:
    call_anthropic("claude-haiku-5-5","Say OK",k,max_tokens=5); print("KEY_OK")
except Exception as e:
    print("KEY_FAIL", str(e)[:80])
PY
echo "### [$(date -u +%H:%M:%S)] SETUP_DONE"
