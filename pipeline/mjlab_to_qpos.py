"""Convert a SuperMimic/mjlab motion npz (joint_pos, body_pos_w, body_quat_w, ...) into
(1) the qpos-form reference used by eval/evaluate.py (eval/motion.py format) and
(2) a clean mjlab npz with only the 7 standard keys (training input of the tracker).

  python pipeline/mjlab_to_qpos.py <in.npz> <out_qpos.npz> <out_mjlab.npz>

Checks: robot body order of the input == the eval model's body order, and FK of the root+joint state reproduces
body_pos_w (the input must be on the same G1 model).
"""
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "eval", "models", "mjlab_g1", "scene.xml")
KEYS = ("fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")


def main(src, out_qpos, out_mjlab):
    z = np.load(src)
    m = mujoco.MjModel.from_xml_path(MODEL)
    d = mujoco.MjData(m)
    pelvis = m.body("pelvis").id
    names = [m.body(i).name for i in range(pelvis, m.nbody)]
    if "body_names" in z.files:
        assert [str(n) for n in z["body_names"]] == names, "body order differs from the eval model"
    fps = float(z["fps"].reshape(-1)[0])
    T = len(z["joint_pos"])
    qpos = np.concatenate([z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]], 1).astype(np.float64)
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    ang_b = np.zeros((T, 3))
    for t in range(T):   # free-joint qvel: linear velocity in world, angular velocity in the body (pelvis) frame
        qi = qpos[t, 3:7].copy()
        qi[1:] *= -1
        mujoco.mju_rotVecQuat(ang_b[t], z["body_ang_vel_w"][t, 0].astype(np.float64), qi)
    qvel = np.concatenate([z["body_lin_vel_w"][:, 0], ang_b, z["joint_vel"]], 1).astype(np.float64)

    err = 0.0
    for t in np.linspace(0, T - 1, 5).astype(int):
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(m, d)
        err = max(err, float(np.abs(d.xpos[pelvis:] - z["body_pos_w"][t]).max()))
    assert err < 1e-4, f"FK mismatch {err:.2e} m: motion not made for this G1 model"

    os.makedirs(os.path.dirname(os.path.abspath(out_qpos)), exist_ok=True)
    np.savez(out_qpos, qpos=qpos, qvel=qvel, fps=np.float64(fps), contacts=np.zeros((T, 2), bool),
             video_offset_s=np.float64(0.0), source=np.str_(os.path.abspath(src)))
    np.savez(out_mjlab, **{k: z[k] for k in KEYS})
    print(f"{src}: {T} frames, {fps:.0f} fps, {(T - 1) / fps:.2f} s, FK err {err:.1e} m -> {out_qpos}, {out_mjlab}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
