#!/bin/bash
# Host entry: video in -> both methods trained -> best ONNX of each + metric table out.
#
#   ./train.sh <video.mp4> [name]
#
# Host needs only: NVIDIA driver, Docker, NVIDIA Container Toolkit. Everything else runs in the image, which is
# built on the first run (needs internet, ~1 h) or loaded from IMAGE_TAR (made with: docker save humanoid_model:latest -o humanoid_model.tar).
#
# Model files (licensed; not in the image, mounted read-only), default folder ./assets:
#   assets/smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz      register + download: https://smpl-x.is.tue.mpg.de
#   assets/smpl/SMPL_{NEUTRAL,MALE,FEMALE}.pkl         register + download: https://smpl.is.tue.mpg.de (SMPL_*.pkl names)
#   assets/gvhmr_checkpoints/{gvhmr,hmr2,vitpose,yolo}/...   downloaded automatically on the first run when missing
# Output: $OUT_DIR/<name>/results/{compare.md, compare.csv, compare.json, supermimic/policy.onnx, tracker/policy.onnx}
# (full layout: pipeline/run.sh). Rerunning the same command continues where it stopped.
#
# Options (env): OUT_DIR (./outputs)  ASSETS_DIR (./assets)  GVHMR_CKPT_DIR SMPLX_DIR SMPL_DIR (override single folders)
#   IMAGE (humanoid_model:latest)  IMAGE_TAR (load the image from this file if missing)  BUILD=1 (rebuild)
#   METHOD (both | ppo | supermimic)  STEPS ("motion supermimic tracker compare", overrides METHOD)  GPU_MEM_PCT (88)
#   SM_ITERS (14000)  SM_ENVS (auto from GPU memory)  SM_MAX_HOURS (6)  SM_EVAL_LAST (4)
#   TRACKER_ITERS (4000)  TRACKER_ENVS (auto)  TRACKER_SEED (42)  TRACKER_EVAL_EVERY (1000)
#   EVAL_WORKERS (CPU count - 4)  ALLOW_MOTION_FAIL (0)  PREVIEW (1)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
die() { echo; echo "[train.sh] $*" >&2; exit 1; }
VIDEO=$(realpath "${1:?usage: ./train.sh <video.mp4> [name]}" 2>/dev/null) && [ -f "$VIDEO" ] || die "no such video: $1"
NAME=${2:-$(basename "${VIDEO%.*}" | tr -c 'A-Za-z0-9_\n' '_')}
IMAGE=${IMAGE:-humanoid_model:latest}
OUT_DIR=$(mkdir -p "${OUT_DIR:-$PWD/outputs}" && realpath "${OUT_DIR:-$PWD/outputs}")
ASSETS_DIR=$(mkdir -p "${ASSETS_DIR:-$HERE/assets}" && realpath "${ASSETS_DIR:-$HERE/assets}")
first_dir() { for d in "$@"; do [ -d "$d" ] && { echo "$d"; return; }; done; echo "$1"; }
GVHMR_CKPT_DIR=${GVHMR_CKPT_DIR:-$(first_dir "$ASSETS_DIR/gvhmr_checkpoints" "$HOME/hmr/GVHMR/inputs/checkpoints")}
SMPLX_DIR=${SMPLX_DIR:-$(first_dir "$ASSETS_DIR/smplx" "$HOME/v2m_inputs/smplx")}
SMPL_DIR=${SMPL_DIR:-$(first_dir "$ASSETS_DIR/smpl" "$HOME/v2m_inputs/smpl")}

# ---- host checks (nothing is installed by this script)
command -v docker >/dev/null || die "Docker is not installed (https://docs.docker.com/engine/install/)."
docker info >/dev/null 2>&1 || die "Docker is not running or this user cannot use it (add the user to the docker group, then log in again)."
command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 || die "No working NVIDIA driver (nvidia-smi failed)."
docker info 2>/dev/null | grep -qi nvidia || die "NVIDIA Container Toolkit missing (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)."

# ---- image
if [ "${BUILD:-0}" = 1 ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  if [ "${BUILD:-0}" != 1 ] && [ -n "${IMAGE_TAR:-}" ]; then docker load -i "$IMAGE_TAR"
  else echo "[train.sh] building $IMAGE (first run only, ~1 h, needs internet)"; docker build -t "$IMAGE" "$HERE"; fi
fi

# ---- model files
GV_FILES=(gvhmr/gvhmr_siga24_release.ckpt hmr2/epoch=10-step=25000.ckpt vitpose/vitpose-h-multi-coco.pth yolo/yolov8x.pt)
gv_missing() { for f in "${GV_FILES[@]}"; do [ -f "$(realpath "$GVHMR_CKPT_DIR/$f" 2>/dev/null)" ] || return 0; done; return 1; }
if gv_missing; then
  GVHMR_CKPT_DIR=$ASSETS_DIR/gvhmr_checkpoints; mkdir -p "$GVHMR_CKPT_DIR"
  echo "[train.sh] downloading the GVHMR weights into $GVHMR_CKPT_DIR (~5 GB, first run only)"
  docker run --rm --user "$(id -u):$(id -g)" -v "$GVHMR_CKPT_DIR:/assets_rw" "$IMAGE" \
    bash /opt/humanoid_model/pipeline/fetch_gvhmr_weights.sh || true
  gv_missing && die "GVHMR weights still missing (Google Drive limits scripted downloads; retry later, or download in a browser):
  folder: https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD
  put these files under $GVHMR_CKPT_DIR/ : ${GV_FILES[*]}"
fi
mounts=()
for f in "${GV_FILES[@]}"; do mounts+=(-v "$(realpath "$GVHMR_CKPT_DIR/$f"):/assets/gvhmr_checkpoints/$f:ro"); done
add_models() {   # <dir> <container dir> <files...>
  local dir=$1 cdir=$2 f src; shift 2
  for f in "$@"; do
    src=$(realpath "$dir/$f" 2>/dev/null) && [ -f "$src" ] || die "missing $dir/$f
  SMPL-X: register at https://smpl-x.is.tue.mpg.de, download the SMPL-X model (npz), put SMPLX_{NEUTRAL,MALE,FEMALE}.npz in $ASSETS_DIR/smplx/
  SMPL:   register at https://smpl.is.tue.mpg.de, download SMPL for Python, rename to SMPL_{NEUTRAL,MALE,FEMALE}.pkl in $ASSETS_DIR/smpl/"
    mounts+=(-v "$src:$cdir/$f:ro")
  done
}
add_models "$SMPLX_DIR" /assets/smplx SMPLX_NEUTRAL.npz SMPLX_MALE.npz SMPLX_FEMALE.npz
add_models "$SMPL_DIR" /assets/smpl SMPL_NEUTRAL.pkl SMPL_MALE.pkl SMPL_FEMALE.pkl

envs=()
for v in METHOD GPU_MEM_PCT STEPS SM_ITERS SM_ENVS SM_MAX_HOURS SM_EVAL_LAST TRACKER_ITERS TRACKER_ENVS TRACKER_SEED TRACKER_EVAL_EVERY \
         EVAL_WORKERS ALLOW_MOTION_FAIL PREVIEW; do
  [ -n "${!v:-}" ] && envs+=(-e "$v=${!v}")
done

VEXT=${VIDEO##*.}
echo "[train.sh] video $VIDEO -> $OUT_DIR/$NAME"
exec docker run --rm --gpus all --shm-size 8g --user "$(id -u):$(id -g)" \
  -v "$VIDEO:/in/video.$VEXT:ro" -v "$OUT_DIR:/out" "${mounts[@]}" "${envs[@]}" \
  "$IMAGE" /opt/humanoid_model/pipeline/run.sh "/in/video.$VEXT" "$NAME"
