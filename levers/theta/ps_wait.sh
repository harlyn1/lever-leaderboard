#!/bin/bash
while ! grep -q "ADAPTERS_DONE" /workspace/keep/theta/lt/status.txt; do sleep 30; done
while [ ! -f /workspace/wsp/cbj/queue_b.DONE ]; do sleep 30; done
cd /workspace/wsp/theta && /workspace/venv_theta/bin/python prescreen.py > /workspace/keep/theta/prescreen.log 2>&1
