#!/bin/bash
# In-container pipeline: video -> motion -> train both methods (one after the other, GPU never shared) -> best ONNX of
# each -> metrics comparison.
#
#   pipeline/run.sh <video> <name>
#
# Output ($OUT = /out/<name>):
#   motion/      reference clip in the three forms, quality-check json, retarget preview
#   supermimic/  run (checkpoints, logs), exported policies, eval runs, checkpoints.csv, best.json
#   tracker/     same for the dancing_humanoid tracker
#   results/     supermimic/policy.onnx (+ policy_ir9.onnx, deploy_config.json, goal_table.npz, checkpoint.pt)
#                tracker/policy.onnx (+ policy.json, parity.md, checkpoint)
#                compare.md / compare.csv / compare.json   <- the metric table
# Every stage skips work that is already done, so rerunning the same command after a crash continues.
#
# Env: METHOD (both | ppo | supermimic)  STEPS ("motion supermimic tracker compare", overrides METHOD)  and the per-stage variables of the stage scripts:
#      GPU_MEM_PCT (88) | SM_ITERS SM_ENVS SM_MAX_HOURS SM_EVAL_LAST | TRACKER_ITERS TRACKER_ENVS TRACKER_SEED TRACKER_EVAL_EVERY | EVAL_WORKERS
set -euo pipefail
VIDEO=${1:?usage: run.sh <video> [name]}
if [ -d "$VIDEO" ]; then   # docker compose without VIDEO=: use the only video in ./videos
  mapfile -t vids < <(find "$VIDEO" -maxdepth 1 -type f -size +0 ! -name '.*' \
    -iregex '.*\.\(mp4\|mov\|avi\|mkv\|webm\|m4v\)' | sort)
  if [ ${#vids[@]} = 1 ]; then VIDEO=${vids[0]}; echo "[run] using ${VIDEO##*/}"
  else echo "videos/ holds ${#vids[@]} videos: pick one with VIDEO=dance.mp4 docker compose up (no < >)" >&2; exit 1; fi
fi
[ -f "$VIDEO" ] || { echo "no such video: $VIDEO (docker compose: put the video in ./videos and run e.g. VIDEO=dance.mp4 docker compose up, without < >)" >&2; exit 1; }
NAME=${2:-$(basename "${VIDEO%.*}" | tr -c 'A-Za-z0-9_\n' '_')}
[[ "$NAME" =~ ^[A-Za-z0-9_]+$ ]] || { echo "name must be [A-Za-z0-9_]+" >&2; exit 1; }
HM=${HM:-/opt/humanoid_model}
export OUT=${OUT:-/out/$NAME}
# METHOD picks what to train when STEPS is not set: ppo (= the tracker, PPO from scratch) | supermimic | both
case ${METHOD:-both} in
  ppo|tracker) DEF_STEPS="motion tracker compare" ;;
  supermimic)  DEF_STEPS="motion supermimic compare" ;;
  both|"")     DEF_STEPS="motion supermimic tracker compare" ;;
  *) echo "METHOD must be ppo, supermimic or both (got: $METHOD)" >&2; exit 1 ;;
esac
STEPS=${STEPS:-$DEF_STEPS}
mkdir -p "$OUT/results"
# SuperMimic writes its clips/library under data/: keep them in the output folder so a rerun can skip the motion stage
SM_HOME=${SM_HOME:-/opt/SuperMimic}
if [ ! -L "$SM_HOME/data" ]; then
  mkdir -p "$OUT/sm_data"; cp -rn "$SM_HOME/data/." "$OUT/sm_data/" 2>/dev/null || true
  rm -rf "$SM_HOME/data"; ln -s "$OUT/sm_data" "$SM_HOME/data"
fi
env | grep -E "^(METHOD|SM_|TRACKER_|EVAL_|STEPS|ALLOW_MOTION_FAIL|PREVIEW|GPU_MEM_PCT)" | sort > "$OUT/run_env.txt" || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
# Env counts from the GPU memory (fits ~88 % of it; measured on an 8 GB RTX 4060: tracker 0.885 MiB/env + 300 MiB,
# SuperMimic 4.9 MiB/env + 600 MiB -> 7800 / 1344 envs at about 7.2 GB). Set TRACKER_ENVS / SM_ENVS to override.
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
GPU_MEM_PCT=${GPU_MEM_PCT:-88}   # share of GPU memory the auto env counts may fill
BUDGET=$(( TOTAL * GPU_MEM_PCT / 100 ))
export TRACKER_ENVS=${TRACKER_ENVS:-$(( (BUDGET - 300) * 1000 / 885 / 100 * 100 ))}
export SM_ENVS=${SM_ENVS:-$(( (BUDGET - 600) * 10 / 49 / 64 * 64 ))}
[ "$TRACKER_ENVS" -ge 512 ] && [ "$SM_ENVS" -ge 128 ] || { echo "GPU memory ${TOTAL} MiB is too small (need about 4 GB)" >&2; exit 1; }
echo "GPU ${TOTAL} MiB -> SM_ENVS=$SM_ENVS TRACKER_ENVS=$TRACKER_ENVS" | tee -a "$OUT/gpu.txt"

stage() { echo; echo "=================== $1   $(date '+%F %T')"; }
for s in $STEPS; do
  case $s in
    motion)
      if [ -f "$OUT/motion/${NAME}_qpos.npz" ]; then echo "motion: done ($OUT/motion)"
      else stage "1/4 video -> motion"; bash "$HM/pipeline/video_to_motion.sh" "$VIDEO" "$NAME"; fi ;;
    supermimic) stage "2/4 SuperMimic fine-tune + eval"; bash "$HM/pipeline/train_supermimic.sh" "$NAME" ;;
    tracker)    stage "3/4 dancing_humanoid tracker (SuperMimic DR) + eval"; bash "$HM/pipeline/train_tracker.sh" "$NAME" ;;
    compare)
      stage "4/4 compare"
      dirs=(); for m in supermimic tracker; do [ -f "$OUT/$m/best.json" ] && dirs+=("$OUT/$m"); done
      /opt/SuperMimic/.venv/bin/python "$HM/pipeline/results.py" compare "$OUT/results" "${dirs[@]}" ;;
    *) echo "unknown step $s" >&2; exit 1 ;;
  esac
done
echo; echo "done: $OUT/results (compare.md, supermimic/policy.onnx, tracker/policy.onnx)"
