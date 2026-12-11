#!/bin/bash
# Container entry: wire the user-supplied model files (mounted read-only under /assets, never baked into the image:
# GVHMR weights and SMPL/SMPL-X have their own licenses) into the places GVHMR and GMR expect, then run the command.
#   /assets/gvhmr_checkpoints/{gvhmr,hmr2,vitpose,yolo}/...   /assets/smplx/SMPLX_*.npz   /assets/smpl/SMPL_*.pkl
set -euo pipefail
need() { [ -e "$1" ] || { echo "[entrypoint] missing $1 ($2)" >&2; exit 1; }; }
case "${1:-}" in *run.sh) ;; *) exec "$@" ;; esac   # only the pipeline needs the model files
# first run with a writable assets folder (docker compose mounts ./assets): fetch the GVHMR weights if missing
G=/assets/gvhmr_checkpoints
if [ ! -s "$G/gvhmr/gvhmr_siga24_release.ckpt" ] || [ ! -s "$G/hmr2/epoch=10-step=25000.ckpt" ] \
   || [ ! -s "$G/vitpose/vitpose-h-multi-coco.pth" ] || [ ! -s "$G/yolo/yolov8x.pt" ]; then
  if mkdir -p "$G" 2>/dev/null && [ -w "$G" ]; then
    echo "[entrypoint] GVHMR weights missing: downloading into assets/gvhmr_checkpoints (~5 GB, first run only)"
    FETCH_DIR=$G bash /opt/humanoid_model/pipeline/fetch_gvhmr_weights.sh || {
      echo "[entrypoint] download failed (Hugging Face mirror and Google Drive). Rerun to resume, or download in a browser:" >&2
      echo "  https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD" >&2
      echo "  and put gvhmr/gvhmr_siga24_release.ckpt hmr2/epoch=10-step=25000.ckpt vitpose/vitpose-h-multi-coco.pth yolo/yolov8x.pt under assets/gvhmr_checkpoints/" >&2
      exit 1; }
  fi
fi
need() { [ -e "$1" ] || { echo "[entrypoint] missing assets/${1#/assets/} ($2)" >&2; exit 1; }; }
need /assets/gvhmr_checkpoints/gvhmr/gvhmr_siga24_release.ckpt "GVHMR weights"
need /assets/smplx/SMPLX_NEUTRAL.npz "register at https://smpl-x.is.tue.mpg.de, put SMPLX_{NEUTRAL,MALE,FEMALE}.npz in assets/smplx/"
need /assets/smpl/SMPL_NEUTRAL.pkl "register at https://smpl.is.tue.mpg.de, put SMPL_{NEUTRAL,MALE,FEMALE}.pkl in assets/smpl/"
C=/opt/GVHMR/inputs/checkpoints
mkdir -p "$C/body_models" /opt/GMR/assets/body_models
for d in gvhmr hmr2 vitpose yolo; do ln -sfn "/assets/gvhmr_checkpoints/$d" "$C/$d"; done
ln -sfn /assets/smplx "$C/body_models/smplx"
ln -sfn /assets/smpl "$C/body_models/smpl"
ln -sfn /assets/smplx /opt/GMR/assets/body_models/smplx
exec "$@"
