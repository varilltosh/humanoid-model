#!/bin/bash
# Competition video -> G1 motion -> padded training clip -> library, with the docs/VIDEO_TO_MOTION.md quality checks.
#
#   bash comp/video_to_motion.sh <video.mp4> <name>
#   CSV=<existing 36-col 30 fps csv> bash comp/video_to_motion.sh - <name>     # skip GVHMR/GMR, start from a CSV
#
# Steps:
#   1. tools/video2motion/run_pipeline.sh (GVHMR -s -> GMR -> csv_drift + csv_constant + preview)   [skipped with CSV=]
#   2. csv_drift/<name>.csv -> data/raw/comp/<name>.csv -> scripts/data/csv_to_npz_batch.py --input-fps 30 -> data/npz/comp_src/<name>.npz
#   3. scripts/deploy/cap_joint_velocity.py -> data/npz/comp_src/<name>_vc.npz
#   4. scripts/deploy/make_combo_clip.py stand_idle <name>_vc stand_idle --blend-s 2.0 --end-settle-s 1.0
#        -> data/npz/comp/<name>_pad.npz   (this is the clip to train, gate and deploy)
#   5. scripts/data/build_library.py -> data/library/comp_<name>.pt (the _pad clip; EXTRA_NPZ="a.npz b.npz" adds clips)
#   6. comp/motion_check.py on the raw, capped and padded clips (joint limits, foot penetration, joint-velocity p99 /
#      spikes / knee, root speed, pelvis tilt, yaw rate)
#
# Env: V2M_HOME ($HOME/v2m)  GVHMR_ROOT ($V2M_HOME/GVHMR)  GMR_ROOT ($V2M_HOME/GMR)
#      GMR_PY (default $GMR_ROOT/.venv/bin/python if it exists, else conda env gmr)  GVHMR_ENV (gvhmr)
#      SHOTS=1 (video has hard cuts)  RETARGET_ARGS (default of run_pipeline.sh)  PREVIEW (1)
#      FLOOR=drift|constant (which CSV to use, default drift)
# If ffmpeg is not installed system-wide, the ffmpeg binary bundled with imageio-ffmpeg is put on PATH.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
unset PYTHONPATH
REPO=$(pwd)

VIDEO=${1:?usage: comp/video_to_motion.sh <video.mp4|-> <name>}
NAME=${2:?usage: comp/video_to_motion.sh <video.mp4|-> <name>}
[[ "$NAME" =~ ^[A-Za-z0-9_]+$ ]] || { echo "name must be [A-Za-z0-9_]+" >&2; exit 1; }
V2M_HOME=${V2M_HOME:-$HOME/v2m}
export GVHMR_ROOT=${GVHMR_ROOT:-$V2M_HOME/GVHMR} GMR_ROOT=${GMR_ROOT:-$V2M_HOME/GMR}
export V2M_WORK=${V2M_WORK:-$REPO/work/video2motion}
FLOOR=${FLOOR:-drift}
if [ -z "${GMR_PY:-}" ] && [ -x "$GMR_ROOT/.venv/bin/python" ]; then export GMR_PY=$GMR_ROOT/.venv/bin/python; fi

if ! command -v ffmpeg >/dev/null; then
  FF=$(uv run --quiet --with imageio-ffmpeg python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
  mkdir -p "$REPO/work/bin" && ln -sf "$FF" "$REPO/work/bin/ffmpeg"
  export PATH=$REPO/work/bin:$PATH
  echo "[info] no system ffmpeg; using imageio-ffmpeg's $FF"
fi

# ---- 1. video -> csv
if [ -n "${CSV:-}" ]; then
  SRC_CSV=$CSV
  echo "== 1. using existing CSV $SRC_CSV (GVHMR/GMR skipped)"
else
  [ -f "$VIDEO" ] || { echo "no video $VIDEO" >&2; exit 1; }
  mkdir -p "$V2M_WORK/input"
  ext=${VIDEO##*.}
  cp -f "$VIDEO" "$V2M_WORK/input/$NAME.$ext"     # run_pipeline names outputs after the file stem
  echo "== 1. run_pipeline.sh ($V2M_WORK/input/$NAME.$ext)"
  tools/video2motion/run_pipeline.sh "$V2M_WORK/input/$NAME.$ext"
  SRC_CSV=$V2M_WORK/csv_$FLOOR/$NAME.csv
  echo "   preview: $V2M_WORK/preview/$NAME.mp4 (contains source video frames: do not distribute)"
fi
[ -f "$SRC_CSV" ] || { echo "missing $SRC_CSV" >&2; exit 1; }
ncol=$(head -1 "$SRC_CSV" | awk -F, '{print NF}')
[ "$ncol" = 36 ] || { echo "$SRC_CSV has $ncol columns, expected 36 (no header)" >&2; exit 1; }

# ---- 2. csv -> 50 Hz npz
echo "== 2. csv -> npz"
mkdir -p data/raw/comp data/npz/comp_src data/npz/comp data/library
cp -f "$SRC_CSV" "data/raw/comp/$NAME.csv"
uv run python scripts/data/csv_to_npz_batch.py --input-dir data/raw/comp --output-dir data/npz/comp_src --input-fps 30 \
  --pattern "$NAME.csv" --overwrite 2>&1 | grep -v -i warn | tail -2
[ -f data/npz/comp_src/stand_idle.npz ] || {
  [ -f data/npz/custom_dance/stand_idle.npz ] || { mkdir -p data/raw/custom_dance;
    head -n 30 motions/custom_dance/shanshenbu_combo4.csv > data/raw/custom_dance/stand_idle.csv;
    uv run python scripts/data/csv_to_npz_batch.py --input-dir data/raw/custom_dance --output-dir data/npz/custom_dance \
      --input-fps 30 --pattern stand_idle.csv | tail -1; }
  ln -sf ../custom_dance/stand_idle.npz data/npz/comp_src/stand_idle.npz; }

# ---- 3. joint-velocity cap (robot constants only; any deploy_config.json works)
echo "== 3. cap joint velocity"
DC=${DEPLOY_CONFIG:-deploy_artifacts/e13i_0291000/deploy_config.json}
uv run python scripts/deploy/cap_joint_velocity.py --src "data/npz/comp_src/$NAME.npz" --dst "data/npz/comp_src/${NAME}_vc.npz" \
  --deploy-config "$DC" 2>&1 | grep -v -i warn | tail -6

# ---- 4. pad with stand_idle at both ends (e24 recipe)
echo "== 4. pad: stand_idle ${NAME}_vc stand_idle (--blend-s 2.0 --end-settle-s 1.0)"
uv run python scripts/deploy/make_combo_clip.py --npz-dir data/npz/comp_src --out-dir data/npz/comp \
  --clips stand_idle "${NAME}_vc" stand_idle --name "${NAME}_pad" --blend-s 2.0 --end-settle-s 1.0 --overwrite \
  2>&1 | grep -v -i warn | tail -4

# ---- 5. library
echo "== 5. library"
LIBDIR=data/npz/lib_comp_$NAME
rm -rf "$LIBDIR" && mkdir -p "$LIBDIR"
ln -sf "../comp/${NAME}_pad.npz" "$LIBDIR/${NAME}_pad.npz"
for f in ${EXTRA_NPZ:-}; do ln -sf "$(realpath "$f")" "$LIBDIR/$(basename "$f")"; done
uv run python scripts/data/build_library.py --npz-dir "$LIBDIR" --out "data/library/comp_$NAME.pt" --workers 8 2>&1 | grep -v -i warn | tail -1

# ---- 6. checks
echo "== 6. quality checks (docs/VIDEO_TO_MOTION.md)"
set +e
uv run python comp/motion_check.py "data/npz/comp_src/$NAME.npz" "data/npz/comp_src/${NAME}_vc.npz" "data/npz/comp/${NAME}_pad.npz" \
  --json "comp/results/motion_check_$NAME.json" 2>&1 | grep -v -i "warning:"
rc=${PIPESTATUS[0]}
set -e
echo
echo "clip:    data/npz/comp/${NAME}_pad.npz   (train / gate / export this one)"
echo "library: data/library/comp_$NAME.pt"
echo "next:    PARENT_CKPT=comp/best_base.pt LIBRARY=data/library/comp_$NAME.pt TOTAL_ITERS=<parent iter + 14000> bash comp/finetune.sh"
[ $rc -ne 0 ] && echo "!! motion_check reported FAIL: fix the motion (cap/edit) before training on it" && exit 2
exit 0
