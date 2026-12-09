#!/bin/bash
# Waits for the bundle in /workspace/drop, checks it is the expected file, unpacks it, runs setup,
# and starts queue A and queue B. Prints no secrets. Never stops the pod.
WANT=8c7bc14d2c5294b7
L=/workspace/auto.log
echo "waiting for bundle $(date -u +%H:%M:%S)" >> $L
while true; do f=$(ls /workspace/drop/*.tar.gz 2>/dev/null | head -1); [ -n "$f" ] && break; sleep 5; done
s1=-1; while true; do s2=$(stat -c %s "$f"); [ "$s1" = "$s2" ] && [ "$s2" -gt 1000 ] && break; s1=$s2; sleep 4; done
GOT=$(sha256sum "$f" | cut -c1-16)
echo "bundle seen $(date -u +%H:%M:%S) size $s2 sha $GOT" >> $L
if [ "$GOT" != "$WANT" ]; then echo "AUTO_STOP: bundle checksum differs from the expected one; nothing started" >> $L; exit 2; fi
tar xzf "$f" -C /workspace && echo "unpacked" >> $L
chmod 600 /workspace/wsp/keys.env
bash /workspace/wsp/cbj/setup_pod.sh > /workspace/setup.log 2>&1
if grep -q KEY_OK /workspace/setup.log && grep -q SETUP_DONE /workspace/setup.log; then
  cd /workspace/wsp
  setsid nohup bash cbj/queue_a.sh > /workspace/queue_a.log 2>&1 < /dev/null &
  sleep 2
  setsid nohup bash cbj/queue_b.sh > /workspace/queue_b.log 2>&1 < /dev/null &
  echo "AUTO_STARTED $(date -u +%H:%M:%S)" >> $L
else
  echo "AUTO_STOP: setup did not finish cleanly (see /workspace/setup.log); nothing started" >> $L
fi
