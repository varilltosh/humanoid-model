#!/bin/bash
# Export a training checkpoint to a deploy bundle (+ IR9 copy) and clip goal tables, with ONNX-vs-PyTorch parity.
#
#   bash comp/export.sh <ckpt.pt> [name] [clip ...]
#     name  default <run dir>_<ckpt stem>, e.g. logs/comp_dance/ckpt_0305000.pt -> comp_dance_ckpt_0305000
#     clip  goal tables to export (default: $CLIP, else combo_c4_full_vc_b15f20); looked up in $NPZ_DIR
#   Env: NPZ_DIR (npz dir of the clips; default: first of data/npz/custom_combo, data/npz/custom_dance that has the clip)
#
# Output: deploy_artifacts/<name>/{policy.onnx, policy_ir9.onnx, deploy_config.json, export_report.json},
#         deploy_artifacts/ckpts/<name>.pt, deploy_artifacts/clips/<clip>.npz
# On PC2 (old onnxruntime) copy policy_ir9.onnx over policy.onnx (docs/DEPLOY_G1.md).
# Does not need BONES-SEED: robot constants come from data/npz/custom_dance/stand_idle.npz (see comp/_export.py).
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
unset PYTHONPATH

CK=${1:?usage: comp/export.sh <ckpt.pt> [name] [clip ...]}
NAME=${2:-$(basename "$(dirname "$CK")")_$(basename "$CK" .pt)}
shift $(( $# >= 2 ? 2 : 1 ))
CLIPS=("$@"); [ ${#CLIPS[@]} -eq 0 ] && CLIPS=("${CLIP:-combo_c4_full_vc_b15f20}")

if [ -z "${NPZ_DIR:-}" ]; then
  for d in data/npz/custom_combo data/npz/custom_dance data/npz/comp; do
    [ -f "$d/${CLIPS[0]}.npz" ] && { NPZ_DIR=$d; break; }
  done
fi
: "${NPZ_DIR:?cannot find ${CLIPS[0]}.npz; set NPZ_DIR}"
for c in "${CLIPS[@]}"; do [ -f "$NPZ_DIR/$c.npz" ] || [ -f "deploy_artifacts/clips/$c.npz" ] || { echo "missing $NPZ_DIR/$c.npz" >&2; exit 1; }; done

echo "export $CK -> deploy_artifacts/$NAME (clips: ${CLIPS[*]} from $NPZ_DIR)"
uv run ${UV_RUN_WITH---with onnxruntime} python comp/_export.py --ckpt "$CK" --name "$NAME" --clips "${CLIPS[@]}" --npz-dir "$NPZ_DIR"
ls -la "deploy_artifacts/$NAME"
