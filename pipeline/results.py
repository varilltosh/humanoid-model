"""Checkpoint ranking and the final method comparison, from eval/evaluate.py run folders.

  python pipeline/results.py summarize <method_dir>
      <method_dir>/evals/<name>_it<N>_<stamp>/metrics.csv  +  <method_dir>/checkpoint_hours.csv (iteration,train_hours)
      -> <method_dir>/checkpoints.csv (one row per evaluated checkpoint) and <method_dir>/best.json
  python pipeline/results.py compare <out_dir> <method_dir> [<method_dir> ...]
      -> <out_dir>/compare.md, compare.csv, compare.json

Best checkpoint = highest HEADLINE score (condition dr, protocol start_zero), ties broken by dr success, then by
lower MPJPE. Metric groups (all from the same dr / start_zero cell unless marked):
  accuracy   MPJPE = Empjpe_mrad (joint angle), MPKPE = Empbpe_mm (pelvis-relative body position),
             global MPKPE = Eg_mpbpe_mm (world frame, includes drift)
  smoothness velocity error = Evel_rad_s, jerk_rms (reference jerk_ref_rms), act_rate_rms (reference ref_vel_rms)
  balance    success, completion; plus success in the nominal (no DR) condition
"""
import csv
import glob
import json
import os
import re
import sys

HEAD = ("dr", "start_zero")
ROWS = [
    ("accuracy", "MPJPE joint angle error [mrad]", "Empjpe_mrad", "low"),
    ("accuracy", "MPKPE body position error, pelvis-relative [mm]", "Empbpe_mm", "low"),
    ("accuracy", "global body position error (with drift) [mm]", "Eg_mpbpe_mm", "low"),
    ("smoothness", "joint velocity error [rad/s]", "Evel_rad_s", "low"),
    ("smoothness", "jerk RMS [rad/s^3]", "jerk_rms", "low"),
    ("smoothness", "action rate RMS [rad/s]", "act_rate_rms", "low"),
    ("balance", "success rate (DR + 0-40 ms latency)", "success", "high"),
    ("balance", "completion (DR + 0-40 ms latency)", "completion", "high"),
    ("balance", "success rate (nominal physics)", "nominal_success", "high"),
    ("score", "HEADLINE score (0.5 acc + 0.25 smooth + 0.25 completion)", "score", "high"),
]


def read_cells(run_dir):
    with open(os.path.join(run_dir, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    return {(r["condition"], r["protocol"]): {k: (float(v) if re.fullmatch(r"-?[0-9.eE+-]+", v or "") else v)
                                             for k, v in r.items()} for r in rows}


def summarize(mdir):
    hours = {}
    hp = os.path.join(mdir, "checkpoint_hours.csv")
    if os.path.exists(hp):
        with open(hp) as f:
            hours = {int(r["iteration"]): float(r["train_hours"]) for r in csv.DictReader(f)}
    out = []
    for run in sorted(glob.glob(os.path.join(mdir, "evals", "*_it*_*"))):
        m = re.search(r"_it(\d+)_\d{8}_\d{6}$", run)
        if not m or not os.path.exists(os.path.join(run, "metrics.csv")):
            continue
        it = int(m.group(1))
        cells = read_cells(run)
        h = dict(cells[HEAD])
        h["nominal_success"] = cells.get(("nominal", "start_zero"), {}).get("success", float("nan"))
        out.append(dict(iteration=it, train_hours=hours.get(it, float("nan")), eval_dir=run, policy_dir=os.path.join(mdir, "policies", f"it{it}"),
                        jerk_ref_rms=h.get("jerk_ref_rms"), ref_vel_rms=h.get("ref_vel_rms"),
                        **{key: h[key] for _, _, key, _ in ROWS}))
    if not out:
        sys.exit(f"no evaluated checkpoints under {mdir}/evals")
    out.sort(key=lambda r: r["iteration"])
    keys = list(out[0].keys())
    with open(os.path.join(mdir, "checkpoints.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)
    best = max(out, key=lambda r: (r["score"], r["success"], -r["Empjpe_mrad"]))
    with open(os.path.join(mdir, "best.json"), "w") as f:
        json.dump(best, f, indent=1)
    print(f"{mdir}: {len(out)} checkpoints, best it {best['iteration']} score {best['score']:.3f} success {best['success']:.3f}")
    return best


def compare(out_dir, mdirs):
    os.makedirs(out_dir, exist_ok=True)
    methods = []
    for d in mdirs:
        with open(os.path.join(d, "best.json")) as f:
            b = json.load(f)
        meta_p = os.path.join(d, "method.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        methods.append(dict(name=meta.get("name", os.path.basename(d.rstrip("/"))), best=b, meta=meta))
    names = [m["name"] for m in methods]
    lines = ["# Method comparison (eval/evaluate.py, dr_v1, same clip / seeds / robot model)", "",
             "Best checkpoint of each method (highest headline score). Cell = dr / start_zero unless marked.", "",
             "| group | metric | " + " | ".join(names) + " | better |", "|---|---|" + "---|" * len(names) + "---|"]
    table = []
    for grp, label, key, sense in ROWS:
        vals = [m["best"][key] for m in methods]
        good = max(vals) if sense == "high" else min(vals)
        cells = []
        for v in vals:
            s = f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
            cells.append(f"**{s}**" if v == good and len(vals) > 1 else s)
        winner = names[vals.index(good)] if vals.count(good) == 1 else "tie"
        lines.append(f"| {grp} | {label} | " + " | ".join(cells) + f" | {winner} |")
        table.append(dict(group=grp, metric=label, key=key, better=sense, winner=winner, **dict(zip(names, vals))))
    ref = methods[0]["best"]
    lines += ["", f"Reference clip context: jerk_ref_rms {ref['jerk_ref_rms']:.1f}, ref_vel_rms {ref['ref_vel_rms']:.3f} "
              "(a perfectly smooth copy of the dance has jerk and action rate near these).", "",
              "| method | best iteration | training hours to best | training hours total | start | policy |", "|---|---|---|---|---|---|"]
    for m in methods:
        b, meta = m["best"], m["meta"]
        lines.append(f"| {m['name']} | {b['iteration']} | {b['train_hours']:.2f} | {meta.get('train_hours_total', float('nan')):.2f} | "
                     f"{meta.get('init', '')} | `{meta.get('result_onnx', b['policy_dir'])}` |")
    with open(os.path.join(out_dir, "compare.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    with open(os.path.join(out_dir, "compare.json"), "w") as f:
        json.dump(dict(methods=methods, table=table), f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
