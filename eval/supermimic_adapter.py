"""Adapter: evaluate a SuperMimic policy (SuperMimic-Repro-Sim2Real, exported ONNX) with eval/evaluate.py.

Policy folder (made by pipeline/train_supermimic.sh):
  policy.onnx          SuperMimic ONNX (inputs obs[930], goal[680] -> action[29])
  deploy_config.json   robot constants dumped from the SuperMimic training model (default pose, action scale, gains)
  goal_table.npz       SuperMimic goal table of the reference clip (supermimic.deploy.export)
  policy.json          {"type": "supermimic_onnx", "model_xml": ..., "motion": <our qpos npz>, "goal_table": "goal_table.npz",
                        "supermimic_core": <path to supermimic/deploy/core.py>}

Robot model: the same frozen mjlab G1 (eval/models/mjlab_g1/scene.xml) as the mjlab ONNX adapter. Checked identical to
the SuperMimic training model: joint order, kp, kd, armature, effort limits, joint ranges, 5 ms x 4.

Runtime: SuperMimic's own deploy code path (supermimic/deploy/core.py DeployCore, numpy only), as on the real robot:
obs frame (93) = [q - q0, dq, pelvis gyro, pelvis projected gravity, last action], history 10;
goal = goal-table rows k+1..k+10 at clip frame k; target = q0 + scale * a with the default deploy torque clamp
(1.5 x effort limit). DeployCore's own abort checks are ignored: falls are judged by the harness rule only.
dr_v1 obs noise: qpos, qvel, ang_vel (gyro) and gravity (this policy observes projected gravity).
"""
import importlib.util
import json
import os
import sys

import numpy as np


def _load_core(path):
    spec = importlib.util.spec_from_file_location("supermimic_deploy_core", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["supermimic_deploy_core"] = mod
    spec.loader.exec_module(mod)
    return mod


class SuperMimicOnnxAdapter:
    def __init__(self, policy_dir, motion=None, env_cls=None, dr=None):
        with open(os.path.join(policy_dir, "policy.json")) as f:
            cfg = json.load(f)
        assert cfg["type"] == "supermimic_onnx"
        self.DR = dr
        core = _load_core(os.path.expanduser(cfg["supermimic_core"]))
        self.core_mod = core
        self.motion_path = motion or cfg["motion"]
        self.env = env_cls(cfg["model_xml"], self.motion_path, False)
        m = self.env.model
        dc = core.DeployConfig.load(os.path.join(policy_dir, "deploy_config.json"))
        jn = [m.joint(i).name for i in range(1, m.njnt)]
        assert jn == list(dc.joint_names), "deploy_config joint order != model joint order"
        assert np.allclose(m.actuator_gainprm[:, 0], dc.kp) and np.allclose(-m.actuator_biasprm[:, 2], dc.kd), \
            "model PD gains differ from the SuperMimic training gains"
        clip = core.Clip.load(os.path.join(policy_dir, cfg.get("goal_table", "goal_table.npz")))
        self.fps = 1.0 / dc.control_dt
        assert abs(self.env.dt - dc.control_dt) < 1e-9
        self.policy_file = os.path.join(policy_dir, "policy.onnx")
        self.dc = core.DeployCore(cfg=dc, policy=core.OnnxPolicy(self.policy_file, threads=1), clip=clip)
        self._q = self._dq = None
        self.info = dict(type="supermimic_onnx", policy_json=cfg, clip=clip.name, clip_frames=clip.num_frames,
                         obs_noise_applied="dr_v1 qpos/qvel/ang_vel/gravity",
                         runtime="supermimic.deploy.core.DeployCore (torque clamp 1.5x, no soft-limit clamp, aborts ignored)")

    def reset(self):
        self.dc.reset(start_frame=int(round(self.env.t * self.fps)))

    def obs(self, rng, noise, joint_offset):
        d, c = self.env.data, self.dc
        q = d.qpos[7:] - joint_offset
        dq = d.qvel[6:].copy()
        gyro = d.qvel[3:6].copy()            # free-joint angular velocity = pelvis body frame
        quat = d.qpos[3:7] / np.linalg.norm(d.qpos[3:7])
        self._q, self._dq = q.copy(), dq.copy()   # sensed state (the deploy torque clamp uses it)
        f = c.obs_frame(q, dq, gyro, quat)
        if noise:
            n = self.DR["obs_noise"]
            for sl, key in ((slice(0, 29), "qpos"), (slice(29, 58), "qvel"), (slice(58, 61), "ang_vel"), (slice(61, 64), "gravity")):
                f[sl] += rng.uniform(-n[key], n[key], f[sl].shape)
        c.hist = np.repeat(f[None], c.hist.shape[0] if c.hist is not None else self.core_mod.HISTORY, 0) if c.hist is None \
            else np.concatenate([c.hist[1:], f[None]], 0)
        parts, o = [], 0
        for _, dim in self.core_mod.OBS_TERMS:
            parts.append(c.hist[:, o:o + dim].reshape(-1))
            o += dim
        return np.concatenate(parts)

    def act(self, o):
        return np.asarray(self.dc.policy(o, self.dc.goal()), float)

    def target(self, a, t_next):
        q_t, _ = self.dc.targets(a, self._q, self._dq)
        return q_t

    def after_step(self, a):
        self.dc.last_action = a.copy()
        self.dc.frame += 1
