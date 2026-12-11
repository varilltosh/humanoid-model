#!/bin/bash
# Download the GVHMR pretrained models (official Google Drive folder of GVHMR docs/INSTALL.md; by downloading you
# agree to their licences) into /assets_rw (= <assets>/gvhmr_checkpoints on the host), laid out as
#   gvhmr/gvhmr_siga24_release.ckpt  hmr2/epoch=10-step=25000.ckpt  vitpose/vitpose-h-multi-coco.pth  yolo/yolov8x.pt
# Each file is fetched on its own (only the four needed; dpvo is skipped): first from the Hugging Face mirror of the
# same folder (no rate limit), then from Google Drive by file id. Interrupted downloads resume on the next run.
# If both fail, download the Drive folder in a browser and put the four files in place by hand.
set -uo pipefail
HF=${GVHMR_HF_URL:-https://huggingface.co/camenduru/GVHMR/resolve/main}
D=${FETCH_DIR:-/assets_rw}
GDOWN=/opt/venvs/gvhmr/bin/gdown
# path  google-drive-file-id  (ids of the official folder 1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD)
FILES=(
  "gvhmr/gvhmr_siga24_release.ckpt 1c9iCeKFN4Kr6cMPJ9Ss6Jdc3SZFnO5NP"
  "hmr2/epoch=10-step=25000.ckpt 1X5hvVqvqI9tvjUCb2oAlZxtgIKD9kvsc"
  "vitpose/vitpose-h-multi-coco.pth 1sR8xZD9wrZczdDVo6zKscNLwvarIRhP5"
  "yolo/yolov8x.pt 1_HGm-lqIH83-M1ML4bAXaqhm_eT2FKo5"
)
# a real checkpoint, not an HTML error page
valid() { [ -s "$1" ] && [ "$(stat -c %s "$1")" -gt 1000000 ] && ! head -c 512 "$1" | grep -qi "<html\|<!doctype"; }
ok=1
for e in "${FILES[@]}"; do
  read -r f id <<<"$e"
  out=$D/$f; part=$out.part
  valid "$out" && continue
  mkdir -p "$(dirname "$out")"
  echo "[fetch] $f  (Hugging Face mirror)"
  url=$HF/$(dirname "$f")/$(basename "$f" | sed 's/=/%3D/g')
  if curl -fL --retry 5 --retry-delay 5 -C - --progress-bar -o "$part" "$url" && valid "$part"; then
    mv "$part" "$out"; echo "got $f"; continue
  fi
  rm -f "$part"
  echo "[fetch] $f  (Google Drive)"
  if "$GDOWN" -q "$id" -O "$part" && valid "$part"; then mv "$part" "$out"; echo "got $f"; continue; fi
  rm -f "$part"; echo "MISSING $f"; ok=0
done
[ $ok = 1 ]
