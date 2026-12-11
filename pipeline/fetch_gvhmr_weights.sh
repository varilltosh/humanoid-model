#!/bin/bash
# Download the GVHMR pretrained models (official Google Drive folder of GVHMR docs/INSTALL.md; by downloading you
# agree to their licences) into /assets_rw (= <assets>/gvhmr_checkpoints on the host), laid out as
#   gvhmr/gvhmr_siga24_release.ckpt  hmr2/epoch=10-step=25000.ckpt  vitpose/vitpose-h-multi-coco.pth  yolo/yolov8x.pt
# Google Drive often refuses scripted downloads of popular files ("too many users"): then download the folder in a
# browser and put the four files in place by hand (train.sh prints the paths).
set -uo pipefail
URL=${GVHMR_DRIVE_URL:-https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD}
D=${FETCH_DIR:-/assets_rw}
mkdir -p "$D/_download"
/opt/venvs/gvhmr/bin/gdown --folder "$URL" -O "$D/_download" --remaining-ok 2>&1 | grep -vE "%\||it/s" || true
ok=1
for f in gvhmr/gvhmr_siga24_release.ckpt hmr2/epoch=10-step=25000.ckpt vitpose/vitpose-h-multi-coco.pth yolo/yolov8x.pt; do
  [ -s "$D/$f" ] && continue
  src=$(find "$D/_download" -type f -name "$(basename "$f")" -size +1k | head -1)
  if [ -n "$src" ]; then mkdir -p "$D/$(dirname "$f")"; mv "$src" "$D/$f"; echo "got $f"; else echo "MISSING $f"; ok=0; fi
done
rm -rf "$D/_download"
[ $ok = 1 ]
