#!/bin/bash
# Method A: SuperMimic fine-tune from the released e13i checkpoint on the user's clip (library = clip + stand_idle),
# then export the last checkpoints to ONNX, score each with eval/evaluate.py and keep the best.
#
#   pipeline/train_supermimic.sh <name>        (called by pipeline/run.sh; needs $OUT/motion/<name>_* from video_to_motion)
#
# Env: OUT  SM_HOME (/opt/SuperMimic)  HM (/opt/humanoid_model)  SM_ITERS (14000)  SM_ENVS (1344)  SM_MAX_HOURS (6)
#      SM_EVAL_LAST (4: how many of the last 1000-iteration checkpoints to score)  EVAL_WORKERS
set -euo pipefail
NAME=${1:?name}
: "${OUT:?}"
SM_HOME=${SM_HOME:-/opt/SuperMimic}; HM=${HM:-/opt/humanoid_model}
SM_ITERS=${SM_ITERS:-14000}; SM_ENVS=${SM_ENVS:-1344}; SM_MAX_HOURS=${SM_MAX_HOURS:-6}; SM_EVAL_LAST=${SM_EVAL_LAST:-4}
EVAL_WORKERS=${EVAL_WORKERS:-$(( $(nproc) > 6 ? $(nproc) - 4 : 2 ))}
PY=$SM_HOME/.venv/bin/python
source "$HM/pipeline/common.sh"
MDIR=$OUT/supermimic; RUN=${NAME}_sm; CLIP=${NAME}_pad
PARENT=$SM_HOME/deploy_artifacts/e13i_0291000/ckpt_e13i_0291000.pt; PARENT_IT=291000
mkdir -p "$MDIR/runs" "$MDIR/policies" "$MDIR/evals"
cd "$SM_HOME"

# ---- train (skipped if the run already reached its last iteration: re-running the container resumes the pipeline)
LAST=$((PARENT_IT + SM_ITERS))
if [ ! -f "$MDIR/runs/$RUN/ckpt_$(printf %07d $LAST).pt" ]; then
  T0=$(date +%s); echo "$T0" > "$MDIR/train_start_epoch"
  run_logged "$MDIR/train.log" "^it [0-9]+000 |Traceback|Error|max_hours" \
    env PARENT_CKPT=$PARENT LIBRARY=data/library/comp_$NAME.pt TOTAL_ITERS=$LAST NUM_ENVS=$SM_ENVS MAX_HOURS=$SM_MAX_HOURS \
    CKPT_INTERVAL=1000 RUN_NAME=$RUN bash comp/finetune.sh --log-root "$MDIR/runs"
  date +%s > "$MDIR/train_end_epoch"
fi
T0=$(cat "$MDIR/train_start_epoch"); T1=$(cat "$MDIR/train_end_epoch" 2>/dev/null || date +%s)

# ---- checkpoint -> hours since training start
echo "iteration,train_hours" > "$MDIR/checkpoint_hours.csv"
for f in "$MDIR/runs/$RUN"/ckpt_[0-9]*.pt; do
  it=$(basename "$f" .pt | sed 's/ckpt_0*//')
  echo "$it,$(python3 -c "print(round(($(stat -c %Y "$f") - $T0) / 3600, 3))")" >> "$MDIR/checkpoint_hours.csv"
done

# ---- export + score the last SM_EVAL_LAST checkpoints
for f in $(ls "$MDIR/runs/$RUN"/ckpt_[0-9]*.pt | sort | tail -n "$SM_EVAL_LAST"); do
  it=$(basename "$f" .pt | sed 's/ckpt_0*//'); P=$MDIR/policies/it$it
  ls -d "$MDIR/evals/${RUN}_it${it}_"* >/dev/null 2>&1 && continue
  EX=${RUN}_it$it
  run_logged "$P.export.log" "PARITY" bash comp/export.sh "$f" "$EX" "$CLIP"
  mkdir -p "$P"
  cp deploy_artifacts/"$EX"/{policy.onnx,policy_ir9.onnx,deploy_config.json,export_report.json} "$P/"
  cp "deploy_artifacts/clips/$CLIP.npz" "$P/goal_table.npz"
  cat > "$P/policy.json" <<EOF
{"type": "supermimic_onnx", "model_xml": "$HM/eval/models/mjlab_g1/scene.xml", "motion": "$OUT/motion/${NAME}_qpos.npz",
 "goal_table": "goal_table.npz", "supermimic_core": "$SM_HOME/src/supermimic/deploy/core.py", "checkpoint": "$f"}
EOF
  run_logged "$P.eval.log" "HEADLINE|Traceback" \
    "$PY" "$HM/eval/evaluate.py" --policy "$P" --name "${RUN}_it$it" --workers "$EVAL_WORKERS" --out-dir "$MDIR/evals"
done

cat > "$MDIR/method.json" <<EOF
{"name": "SuperMimic", "init": "e13i_0291000 (released, pre-trained on BONES-SEED + 4 dances)",
 "train_hours_total": $(python3 -c "print(round(($T1 - $T0) / 3600, 3))"), "iterations": $SM_ITERS, "num_envs": $SM_ENVS}
EOF
"$PY" "$HM/pipeline/results.py" summarize "$MDIR"
B=$("$PY" -c "import json; print(json.load(open('$MDIR/best.json'))['iteration'])")
rm -rf "$OUT/results/supermimic"; mkdir -p "$OUT/results/supermimic"
cp "$MDIR/policies/it$B"/* "$OUT/results/supermimic/"
cp "$MDIR/runs/$RUN/ckpt_$(printf %07d "$B").pt" "$OUT/results/supermimic/checkpoint.pt"
"$PY" - <<EOF
import json; p = "$MDIR/method.json"; m = json.load(open(p)); m["result_onnx"] = "results/supermimic/policy.onnx"; json.dump(m, open(p, "w"), indent=1)
EOF
echo "SuperMimic best: iteration $B -> $OUT/results/supermimic"
