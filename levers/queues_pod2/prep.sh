#!/bin/bash
echo "### $(date -u +%H:%M:%S) pip"
pip install -q "transformers>=4.51" peft accelerate safetensors tokenizers anthropic openai huggingface_hub hf_transfer 2>&1 | tail -3
python3 -c "import transformers,peft;print('transformers',transformers.__version__,'peft',peft.__version__)"
echo "### $(date -u +%H:%M:%S) download"
HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY'
from huggingface_hub import snapshot_download
p=snapshot_download("Qwen/Qwen3-8B", local_dir="/workspace/qwen3-8b", allow_patterns=["*.json","*.safetensors","*.txt","*.jinja","tokenizer*","vocab*","merges*"])
print("downloaded to",p)
PY
ls -la /workspace/qwen3-8b | awk '{print $5,$9}'
echo "### $(date -u +%H:%M:%S) PREP_DONE"
