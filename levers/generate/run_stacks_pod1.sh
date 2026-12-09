#!/bin/bash
# Missing lever combinations: the two NON-EDIT stacks (sft+sdpo, sft+sdpo+prompt) that nothing
# has ever measured, plus the three remaining edit-bearing combinations, all on the composed
# edit so they line up with the existing compose_* family.
# Waits for the GPU to be free (big.DONE = more.sh chain finished; arm_nh.DONE = editor arm done).
cd /workspace/wsp/cbj
while [ ! -f big.DONE ]; do sleep 30; done
while [ ! -f arm_nh.DONE ]; do sleep 60; done
rm -f stacks.DONE
rm -f stacks_status.txt
LI=/workspace/wsp/cbj/lora_inti
SD=/workspace/sdpo_8b
CE=/workspace/wsp/runs/compose_edits
RU=/workspace/wsp/cbj/rules.txt

python3 gen_multi.py --adapters $LI,$SD --tag sft_sdpo --out out_sft_sdpo.jsonl > gen_s1.log 2>&1
echo "sft_sdpo exit $?" >> stacks_status.txt
python3 gen_multi.py --adapters $LI,$SD --sysfile $RU --tag sft_sdpo_prompt --out out_sft_sdpo_prompt.jsonl > gen_s2.log 2>&1
echo "sft_sdpo_prompt exit $?" >> stacks_status.txt
python3 gen_multi.py --edits_dir $CE --adapters $LI --tag compose_sft --out out_compose_sft.jsonl > gen_s3.log 2>&1
echo "compose_sft exit $?" >> stacks_status.txt
python3 gen_multi.py --edits_dir $CE --adapters $LI --sysfile $RU --tag compose_sft_prompt --out out_compose_sft_prompt.jsonl > gen_s4.log 2>&1
echo "compose_sft_prompt exit $?" >> stacks_status.txt
python3 gen_multi.py --edits_dir $CE --adapters $LI,$SD --tag compose_sft_sdpo --out out_compose_sft_sdpo.jsonl > gen_s5.log 2>&1
echo "compose_sft_sdpo exit $?" >> stacks_status.txt
python3 gen_multi.py --edits_dir $CE --adapters $LI,$SD --sysfile $RU --tag compose_all --out out_compose_all.jsonl > gen_s6.log 2>&1
echo "compose_all exit $?" >> stacks_status.txt
touch stacks.DONE
