#!/bin/bash
while kill -0 16489 2>/dev/null; do sleep 15; done
echo "### [$(date -u +%H:%M:%S)] end z4_200M (queue restarted) $(grep -a LT_DONE /workspace/keep/theta/lt/z4_200M.log | cut -c1-80)" >> /workspace/keep/theta/lt/status.txt
