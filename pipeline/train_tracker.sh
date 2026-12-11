#!/bin/bash
# Method B: dancing_humanoid tracker (unitree_rl_mjlab BeyondMimic G1 tracking, PPO, trained from scratch) with
# SuperMimic's domain randomization (tracker/smdr_variant.py), then export checkpoints to ONNX (+ parity checks),
# score them with eval/evaluate.py and keep the best.
#
#   pipeline/train_tracker.sh <name>        (called by pipeline/run.sh)
#
# Env: OUT  HM (/opt/humanoid_model)  UNITREE_RL_MJLAB (/opt/unitree_rl_mjlab)  SM_HOME (/opt/SuperMimic, its venv runs both)
#      TRACKER_ITERS (4000)  TRACKER_ENVS (7800)  TRACKER_SEED (42)  TRACKER_EVAL_EVERY (1000)  EVAL_WORKERS
set -euo pipefail
NAME=${1:?name}
: "${OUT:?}"
HM=${HM:-/opt/humanoid_model}; SM_HOME=${SM_HOME:-/opt/SuperMimic}
export UNITREE_RL_MJLAB=${UNITREE_RL_MJLAB:-/opt/unitree_rl_mjlab}
TRACKER_ITERS=${TRACKER_ITERS:-4000}; TRACKER_ENVS=${TRACKER_ENVS:-7800}; TRACKER_SEED=${TRACKER_SEED:-42}
TRACKER_EVAL_EVERY=${TRACKER_EVAL_EVERY:-1000}
EVAL_WORKERS=${EVAL_WORKERS:-$(( $(nproc) > 6 ? $(nproc) - 4 : 2 ))}
PY=$SM_HOME/.venv/bin/python
source "$HM/pipeline/common.sh"
TASK=Unitree-G1-Tracking-No-State-Estimation-SMDR
MDIR=$OUT/tracker; RUN=${NAME}_tracker
mkdir -p "$MDIR/runs" "$MDIR/policies" "$MDIR/evals"
# the trainer writes <cwd>/logs/rsl_rl/g1_tracking/<stamp>_<run>; keep it in the output folder
if [ ! -L "$UNITREE_RL_MJLAB/logs" ]; then rm -rf "$UNITREE_RL_MJLAB/logs"; ln -s "$MDIR/runs" "$UNITREE_RL_MJLAB/logs"; fi
find_run() { ls -d "$MDIR/runs/rsl_rl/g1_tracking/"*_"$RUN" 2>/dev/null | tail -1; }

# ---- train (skipped when a finished run exists)
R=$(find_run || true)
if [ -z "$R" ] || [ ! -f "$R/model_$TRACKER_ITERS.pt" ]; then
  T0=$(date +%s); echo "$T0" > "$MDIR/train_start_epoch"
  run_logged "$MDIR/train.log" "Learning iteration [0-9]+000/|Traceback|Error" \
    "$PY" "$HM/tracker/train.py" "$TASK" --motion-file "$OUT/motion/${NAME}_mjlab.npz" --agent.run-name "$RUN" \
    --env.scene.num-envs "$TRACKER_ENVS" --agent.seed "$TRACKER_SEED" --agent.max-iterations $((TRACKER_ITERS + 1))
  date +%s > "$MDIR/train_end_epoch"
  R=$(find_run)
fi
T0=$(cat "$MDIR/train_start_epoch"); T1=$(cat "$MDIR/train_end_epoch" 2>/dev/null || date +%s)

echo "iteration,train_hours" > "$MDIR/checkpoint_hours.csv"
for f in "$R"/model_[0-9]*.pt; do
  it=$(basename "$f" .pt | sed 's/model_//')
  echo "$it,$(python3 -c "print(round(($(stat -c %Y "$f") - $T0) / 3600, 3))")" >> "$MDIR/checkpoint_hours.csv"
done

# ---- export + score every TRACKER_EVAL_EVERY iterations (and the last checkpoint)
LAST_IT=$(ls "$R" | grep -E '^model_[0-9]+\.pt$' | sed 's/model_//; s/\.pt//' | sort -n | tail -1)
for it in $(seq "$TRACKER_EVAL_EVERY" "$TRACKER_EVAL_EVERY" "$LAST_IT") "$LAST_IT"; do
  [ -f "$R/model_$it.pt" ] || continue
  ls -d "$MDIR/evals/${RUN}_it${it}_"* >/dev/null 2>&1 && continue
  P=$MDIR/policies/it$it
  rm -rf "$P"
  run_logged "$P.export.log" "^- [ABC] |Traceback" \
    "$PY" "$HM/tracker/export.py" --run-dir "$R" --ckpt "model_$it.pt" --out "$P" --motion "$OUT/motion/${NAME}_qpos.npz" --device cuda:0
  run_logged "$P.eval.log" "HEADLINE|Traceback" \
    "$PY" "$HM/eval/evaluate.py" --policy "$P" --name "${RUN}_it$it" --workers "$EVAL_WORKERS" --out-dir "$MDIR/evals"
done

cat > "$MDIR/method.json" <<EOF
{"name": "dancing_humanoid (SuperMimic DR)", "init": "from scratch (PPO, unitree_rl_mjlab BeyondMimic tracker)",
 "train_hours_total": $(python3 -c "print(round(($T1 - $T0) / 3600, 3))"), "iterations": $TRACKER_ITERS, "num_envs": $TRACKER_ENVS,
 "task": "$TASK"}
EOF
"$PY" "$HM/pipeline/results.py" summarize "$MDIR"
B=$("$PY" -c "import json; print(json.load(open('$MDIR/best.json'))['iteration'])")
rm -rf "$OUT/results/tracker"; mkdir -p "$OUT/results/tracker"
cp -r "$MDIR/policies/it$B"/. "$OUT/results/tracker/"
"$PY" - <<EOF
import json; p = "$MDIR/method.json"; m = json.load(open(p)); m["result_onnx"] = "results/tracker/policy.onnx"; json.dump(m, open(p, "w"), indent=1)
EOF
echo "tracker best: iteration $B -> $OUT/results/tracker"
