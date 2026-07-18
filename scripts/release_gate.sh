#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR=${K3_MODEL_DIR:?set K3_MODEL_DIR to the immutable checkpoint directory}
PROFILE=${K3_PROFILE:-configs/k3-release-gates.yaml}
OUT=${K3_ARTIFACT_DIR:-artifacts}
mkdir -p "$OUT"
k3ctl inspect "$MODEL_DIR" --output "$OUT/k3-inventory.json"
k3ctl validate-checkpoint "$MODEL_DIR" --profile "$PROFILE" --output "$OUT/k3-gate.json"
k3ctl plan configs/k3-nvl72.yaml --inventory "$OUT/k3-inventory.json" --output "$OUT/k3-plan.json"
echo "release gates passed; artifacts are in $OUT"
