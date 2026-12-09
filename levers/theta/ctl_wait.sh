#!/bin/bash
while ! grep -q "PRESCREEN_DONE" /workspace/keep/theta/prescreen.log 2>/dev/null; do sleep 30; done
cd /workspace/wsp/theta && /workspace/venv_theta/bin/python adapters_control.py > /workspace/keep/theta/adapters_control.log 2>&1
