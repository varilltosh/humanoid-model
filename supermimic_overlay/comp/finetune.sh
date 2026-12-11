#!/bin/bash
# Competition fine-tune: resume a SuperMimic checkpoint on a motion library at a constant lr.
# Based on scripts/train/train_lean35kfs_e24.sh, parameterized for any clip / library.
#
#   PARENT_CKPT=comp/best_base.pt LIBRARY=data/library/<name>.pt TOTAL_ITERS=<parent iter + N> \
#   NUM_ENVS=512 MAX_HOURS=10 RUN_NAME=comp_dance bash comp/finetune.sh [extra sm-train flags...]
#
# Required:  PARENT_CKPT  LIBRARY  TOTAL_ITERS  (TOTAL_ITERS counts from the resumed step: parent iteration + N)
# Optional:  NUM_ENVS (512)  BATCH_SIZE (= NUM_ENVS, policy-trainer batch)  REPLAY_CAPACITY (1000, steps per env)
#            MAX_HOURS (10)  RUN_NAME (comp_ft)  LR (1e-5)  CKPT_INTERVAL (1000)
#            WM_BATCH (wm-trainer batch, default = sm-train default 2048)
#   Fail-point resets (opt-in):  FAIL_RESET_LIST=<csv clip_name,fail_step | eval json>  FAIL_RESET_FRAC (0.35)
#                                FAIL_RESET_WINDOW_S (3.0)          -> see comp/fail_list.py
#   Pelvis push DR (opt-in):     PUSH_PROB=<p>  PUSH_FRAMES="A B"  PUSH_CLIPS="<name substr> ..."
#   Real-G1 model flags (default ON, set to 0 to drop a group):
#     REAL_G1_WAIST=1   --env.waist-coupling --env.waist-roll-range 0.72 --env.dr-waist-roll-damping 0 3.6 --env.dr-waist-roll-friction 0 2
#     REAL_G1_IMU=1     --env.imu-sat-prob 0.75 --env.yaw-rate-hinge-weight 0.1 --env.yaw-rate-hinge-thr 7.5
#   DRY_RUN=1 prints the command only.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
unset PYTHONPATH   # a ROS PYTHONPATH in the user's shell breaks the uv env

: "${PARENT_CKPT:?set PARENT_CKPT (training .pt to resume)}"
: "${LIBRARY:?set LIBRARY (packed library .pt from build_library.py)}"
: "${TOTAL_ITERS:?set TOTAL_ITERS (= parent iteration + fine-tune iterations)}"
NUM_ENVS=${NUM_ENVS:-512}
BATCH_SIZE=${BATCH_SIZE:-$NUM_ENVS}
REPLAY_CAPACITY=${REPLAY_CAPACITY:-1000}
MAX_HOURS=${MAX_HOURS:-10}
RUN_NAME=${RUN_NAME:-comp_ft}
LR=${LR:-1e-5}
CKPT_INTERVAL=${CKPT_INTERVAL:-1000}

args=(
  --run-name "$RUN_NAME"
  --data.library "$LIBRARY"
  --env.num-envs "$NUM_ENVS" --policy-trainer.batch-size "$BATCH_SIZE" --env.replay-capacity "$REPLAY_CAPACITY"
  --resume "$PARENT_CKPT" --resume-reset-sampler
  --schedule.lr-constant "$LR" --schedule.total-iterations "$TOTAL_ITERS" --schedule.max-hours "$MAX_HOURS"
  --schedule.checkpoint-interval "$CKPT_INTERVAL"
  # reset sampler: the defaults, written out
  --env.sampler-gmax-mode horizon --env.sampler-softmax-temp 25 --env.sampler-count-warmstart
  # tilt hinge as in e13i (real runner aborts at 20 deg tilt error)
  --env.tilt-hinge-weight -24 --env.tilt-hinge-knee 0.17
  # PD stiffness scale / torso mass DR (sim2sim G2 axes)
  --env.dr-kp-range 0.8 1.2 --env.dr-torso-mass-add 0.0 2.5
  # command latency 0..20 ms
  --env.dr-action-delay-substeps 4
  # imagined-reward torque penalty (waist / knee heating) and knee speed hinge (real abort at 16 rad/s)
  --env.joint-torque-weight -0.2
  --env.joint-vel-hinge-weight -0.1 --env.joint-vel-hinge-thr 12.0
)
[ -n "${WM_BATCH:-}" ] && args+=(--wm-trainer.batch-size "$WM_BATCH")
if [ "${REAL_G1_WAIST:-1}" = 1 ]; then
  args+=(--env.waist-coupling --env.waist-roll-range 0.72 --env.dr-waist-roll-damping 0.0 3.6 --env.dr-waist-roll-friction 0.0 2.0)
fi
if [ "${REAL_G1_IMU:-1}" = 1 ]; then
  args+=(--env.imu-sat-prob 0.75 --env.yaw-rate-hinge-weight 0.1 --env.yaw-rate-hinge-thr 7.5)
fi
if [ -n "${FAIL_RESET_LIST:-}" ]; then
  args+=(--env.fail-reset-frac "${FAIL_RESET_FRAC:-0.35}" --env.fail-reset-list "$FAIL_RESET_LIST"
         --env.fail-reset-window-s "${FAIL_RESET_WINDOW_S:-3.0}")
fi
if [ -n "${PUSH_PROB:-}" ]; then
  : "${PUSH_FRAMES:?PUSH_PROB needs PUSH_FRAMES=\"A B\"}"
  # shellcheck disable=SC2206
  pf=($PUSH_FRAMES); args+=(--env.dr-push-prob "$PUSH_PROB" --env.dr-push-frames "${pf[@]}")
  # shellcheck disable=SC2206
  [ -n "${PUSH_CLIPS:-}" ] && { pc=($PUSH_CLIPS); args+=(--env.dr-push-clips "${pc[@]}"); }
fi

mkdir -p logs
echo "+ uv run sm-train ${args[*]} $*"
[ "${DRY_RUN:-0}" = 1 ] && exit 0
exec uv run sm-train "${args[@]}" "$@"
