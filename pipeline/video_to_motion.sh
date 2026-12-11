#!/bin/bash
# Video -> G1 reference motion, shared by both methods:
#   GVHMR (static camera, world-frame SMPL-X) -> GMR retarget to the G1 -> CSV -> 50 Hz mjlab npz -> joint-velocity cap
#   -> stand_idle + clip + stand_idle (2 s blends, 1 s end settle) -> quality checks
# (SuperMimic comp/video_to_motion.sh, unchanged logic), then the two method-specific forms of the same clip:
#   $OUT/motion/<name>_pad.npz    SuperMimic/mjlab motion (SuperMimic training clip)
#   $OUT/motion/<name>_mjlab.npz  same, 7 standard keys (tracker training clip)
#   $OUT/motion/<name>_qpos.npz   qpos form for eval/evaluate.py (reference of the metrics)
#
#   pipeline/video_to_motion.sh <video> <name>
# Env: OUT  SM_HOME  HM  ALLOW_MOTION_FAIL (0: stop when the motion check reports FAIL)  PREVIEW (1)  SHOTS (0)
set -euo pipefail
VIDEO=${1:?video}; NAME=${2:?name}
: "${OUT:?}"
SM_HOME=${SM_HOME:-/opt/SuperMimic}; HM=${HM:-/opt/humanoid_model}
source "$HM/pipeline/common.sh"
mkdir -p "$OUT/motion" "$OUT/work" "$SM_HOME/comp/results"
cd "$SM_HOME"
export GVHMR_ROOT=${GVHMR_ROOT:-/opt/GVHMR} GMR_ROOT=${GMR_ROOT:-/opt/GMR}
export GVHMR_PY=${GVHMR_PY:-/opt/venvs/gvhmr/bin/python} GMR_PY=${GMR_PY:-/opt/GMR/.venv/bin/python}
export SMPLX_BODY_MODELS=${SMPLX_BODY_MODELS:-/opt/GMR/assets/body_models}
export V2M_WORK=$OUT/work/video2motion

rc=0
run_logged "$OUT/motion/video_to_motion.log" "^==|WARN|FAIL|preview|Traceback|Error" bash comp/video_to_motion.sh "$VIDEO" "$NAME" || rc=$?
if [ $rc -eq 2 ] && [ "${ALLOW_MOTION_FAIL:-0}" != 1 ]; then
  echo "[stop] the motion check reported FAIL (see $OUT/motion/video_to_motion.log and motion_check_$NAME.json)."
  echo "       Fix the video/motion, or rerun with ALLOW_MOTION_FAIL=1 to train on it anyway."
  cp -f "comp/results/motion_check_$NAME.json" "$OUT/motion/" 2>/dev/null || true
  exit 2
elif [ $rc -ne 0 ] && [ $rc -ne 2 ]; then
  exit $rc
fi
cp -f "comp/results/motion_check_$NAME.json" "data/npz/comp/${NAME}_pad.npz" "data/raw/comp/$NAME.csv" "$OUT/motion/"
[ -f "$V2M_WORK/preview/$NAME.mp4" ] && cp -f "$V2M_WORK/preview/$NAME.mp4" "$OUT/motion/${NAME}_preview.mp4"
"$SM_HOME/.venv/bin/python" "$HM/pipeline/mjlab_to_qpos.py" "data/npz/comp/${NAME}_pad.npz" \
  "$OUT/motion/${NAME}_qpos.npz" "$OUT/motion/${NAME}_mjlab.npz"
