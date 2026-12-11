"""Quality checks of a G1 reference motion (50 Hz training npz), thresholds from docs/VIDEO_TO_MOTION.md
("Output format and checks") plus the real-robot limits the runner enforces.

    uv run python comp/motion_check.py data/npz/comp/<clip>.npz [more.npz ...] [--json out.json]

Checks (per clip):
  joint limits      no value outside the mjlab G1 MJCF range; WARN if a joint sits within 0.02 rad of a limit > 3 % of frames
  foot penetration  lowest point of the foot collision geoms >= -1 cm (doc threshold; WARN below, FAIL below -3 cm:
                    the real-robot-proven e24 clip has -2.0 cm and e13i's gouxiong_duosuomao -1.1 cm)
  joint velocity    p99 of |dq| over all joints in ~8-16 rad/s is normal; WARN p99 > 16; spikes > 15 rad/s counted (WARN);
                    FAIL if any knee |dq| > 16 rad/s (= the real runner's abort at 0.8 x velocity limit; cap it with
                    scripts/deploy/cap_joint_velocity.py)
  root speed        max pelvis linear speed < 3 m/s (FAIL above)
  pelvis tilt       max angle between pelvis z and world z; WARN > 30 deg (large lean = high real-robot risk; the e24 spin
                    dance was edited down to 31 deg), FAIL > 45 deg
  yaw rate          max |pelvis yaw rate|; WARN > 6 rad/s (real pelvis gyro saturates at 8.73 rad/s; e24 clip capped at 6)
Exit code 1 if any clip has a FAIL.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

from supermimic.data.motion_convert import g1_xml_path

FOOT_RE = re.compile(r"^(robot/)?(left|right)_foot[1-7]_collision$")


def quat_to_zaxis(q: np.ndarray) -> np.ndarray:  # wxyz -> body z axis in world
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def check(path: Path, model: mujoco.MjModel) -> dict:
    z = np.load(path)
    fps = float(z["fps"][0]) if "fps" in z else 50.0
    q = z["joint_pos"].astype(np.float64)
    dq = z["joint_vel"].astype(np.float64)
    names = [str(n) for n in z["joint_names"]]
    bnames = [str(n) for n in z["body_names"]]
    pel = bnames.index("pelvis")
    rpos = z["body_pos_w"][:, pel].astype(np.float64)
    rquat = z["body_quat_w"][:, pel].astype(np.float64)
    rvel = z["body_lin_vel_w"][:, pel].astype(np.float64)
    rang = z["body_ang_vel_w"][:, pel].astype(np.float64)
    T = q.shape[0]
    res: dict = {"clip": path.stem, "frames": T, "seconds": round(T / fps, 2), "fail": [], "warn": []}

    # joint limits (model order == csv order, asserted by supermimic.data.motion_convert.load_g1_model)
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    rng = model.jnt_range[jids]
    over = np.maximum(q - rng[:, 1], rng[:, 0] - q)
    res["joint_limit_max_violation_rad"] = float(over.max())
    near = ((rng[:, 1] - q) < 0.02) | ((q - rng[:, 0]) < 0.02)
    frac = near.mean(0)
    res["joints_near_limit_gt3pct"] = {names[j]: round(float(frac[j]), 3) for j in np.where(frac > 0.03)[0]}
    if over.max() > 1e-3:
        res["fail"].append(f"joint limit violated by {over.max():.3f} rad ({names[int(over.max(0).argmax())]})")
    if res["joints_near_limit_gt3pct"]:
        res["warn"].append(f"joints within 0.02 rad of a limit on >3% of frames: {res['joints_near_limit_gt3pct']}")

    # foot penetration (FK on the mjlab G1)
    d = mujoco.MjData(model)
    gids = [g for g in range(model.ngeom) if FOOT_RE.match(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
    lowest = np.empty(T)
    for t in range(T):
        d.qpos[:3] = rpos[t]
        d.qpos[3:7] = rquat[t]
        d.qpos[7:] = q[t]
        mujoco.mj_kinematics(model, d)
        lo = np.inf
        for g in gids:
            c = d.geom_xpos[g]; r = model.geom_size[g, 0]  # noqa: E702
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * model.geom_size[g, 1]
                lo = min(lo, min(c[2] + ax[2], c[2] - ax[2]) - r)
            else:
                lo = min(lo, c[2] - r)
        lowest[t] = lo
    res["foot_lowest_m"] = float(lowest.min()) if gids else None
    if gids and lowest.min() < -0.03:
        res["fail"].append(f"foot penetration {lowest.min() * 100:.1f} cm < -3 cm (frame {int(lowest.argmin())})")
    elif gids and lowest.min() < -0.01:
        res["warn"].append(f"foot penetration {lowest.min() * 100:.1f} cm < -1 cm doc threshold (frame {int(lowest.argmin())})")

    # joint velocity
    adq = np.abs(dq)
    res["joint_vel_p99"] = float(np.percentile(adq, 99))
    res["joint_vel_max"] = float(adq.max())
    res["joint_vel_max_joint"] = names[int(adq.max(0).argmax())]
    spikes = np.argwhere(adq > 15.0)
    res["joint_vel_spikes_gt15"] = int(len(spikes))
    knees = [i for i, n in enumerate(names) if "knee" in n]
    res["knee_vel_max"] = float(adq[:, knees].max())
    if res["joint_vel_p99"] > 16:
        res["warn"].append(f"joint-velocity p99 {res['joint_vel_p99']:.1f} rad/s > 16")
    if len(spikes):
        js = sorted({names[j] for _, j in spikes})
        res["warn"].append(f"{len(spikes)} joint-velocity samples > 15 rad/s ({', '.join(js)}); max {adq.max():.1f}")
    if res["knee_vel_max"] > 16:
        res["fail"].append(f"knee speed {res['knee_vel_max']:.1f} rad/s > 16 (real abort): run cap_joint_velocity.py")

    # root speed, tilt, yaw rate
    sp = np.linalg.norm(rvel, axis=1)
    res["root_speed_max"] = float(sp.max())
    if sp.max() >= 3.0:
        res["fail"].append(f"root speed {sp.max():.2f} m/s >= 3 m/s")
    zax = quat_to_zaxis(rquat)
    tilt = np.degrees(np.arccos(np.clip(zax[:, 2], -1, 1)))
    res["pelvis_tilt_max_deg"] = float(tilt.max())
    if tilt.max() > 45:
        res["fail"].append(f"pelvis tilt {tilt.max():.1f} deg > 45 (frame {int(tilt.argmax())})")
    elif tilt.max() > 30:
        res["warn"].append(f"pelvis tilt {tilt.max():.1f} deg > 30 (frame {int(tilt.argmax())}): high real-robot risk")
    res["yaw_rate_max"] = float(np.abs(rang[:, 2]).max())
    if res["yaw_rate_max"] > 6.0:
        res["warn"].append(f"pelvis yaw rate {res['yaw_rate_max']:.1f} rad/s > 6 (real gyro saturates at 8.7)")
    res["root_height_range_m"] = [float(rpos[:, 2].min()), float(rpos[:, 2].max())]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(g1_xml_path()))
    out, bad = [], False
    for p in a.npz:
        r = check(p, model)
        out.append(r)
        verdict = "FAIL" if r["fail"] else ("WARN" if r["warn"] else "OK")
        bad |= bool(r["fail"])
        print(f"\n== {r['clip']}: {verdict}  ({r['frames']} frames, {r['seconds']} s)")
        print(f"   joint limit max violation {r['joint_limit_max_violation_rad']:.4f} rad | foot lowest "
              f"{(r['foot_lowest_m'] or 0) * 100:.1f} cm (>= -1) | joint vel p99 {r['joint_vel_p99']:.1f} max "
              f"{r['joint_vel_max']:.1f} ({r['joint_vel_max_joint']}), spikes>15: {r['joint_vel_spikes_gt15']} | knee max "
              f"{r['knee_vel_max']:.1f} (<16) | root speed max {r['root_speed_max']:.2f} m/s (<3) | pelvis tilt max "
              f"{r['pelvis_tilt_max_deg']:.1f} deg | yaw rate max {r['yaw_rate_max']:.1f} rad/s | root z "
              f"{r['root_height_range_m'][0]:.2f}-{r['root_height_range_m'][1]:.2f} m")
        for m in r["fail"]:
            print("   FAIL:", m)
        for m in r["warn"]:
            print("   WARN:", m)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
