#!/bin/bash
cd /workspace/wsp; set -a; . ./keys.env; set +a
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
rm -rf /workspace/sdpo_smoke /workspace/sdpo_smoke_rolls.json
python3 careerbench_sdpo.py --openings cbj/sdpo_items_inti.json --max_items 2 --n_teacher 1 --epochs 1 --out /workspace/sdpo_smoke > /workspace/sdpo_smoke.log 2>&1; echo "train exit $?" >> /workspace/sdpo_smoke.log
python3 -c "import json;json.dump({'quantify_results':['Can you draft some resume bullets for my internship where I ran social media for a nonprofit?']},open('/workspace/one_opening.json','w'))"
python3 cbj/gen_multi.py --adapters /workspace/sdpo_smoke --openings /workspace/one_opening.json --tag smoke --out /workspace/sdpo_smoke_gen.jsonl >> /workspace/sdpo_smoke.log 2>&1; echo "gen exit $?" >> /workspace/sdpo_smoke.log
