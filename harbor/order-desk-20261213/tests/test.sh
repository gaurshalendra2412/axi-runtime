#!/bin/bash
# Verifier of the order-desk task: scores the run from the desk's log and writes /logs/verifier/reward.txt (0.0 to 1.0) and details.json.
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /logs/verifier
python3 "$HERE/verify.py" || echo "0.0" > /logs/verifier/reward.txt
