"""Reference motion in qpos form (free joint + 29 joints) with linear interpolation at any clip time t.

File format (npz): qpos (T, 36) [root pos, root quat wxyz, 29 joints], qvel (T, 35) [root lin vel world,
root ang vel body, 29 joint vel], fps (scalar). Made from a SuperMimic/mjlab motion npz by pipeline/mjlab_to_qpos.py.
"""
import numpy as np


class Motion:
    def __init__(self, path):
        d = np.load(path)
        self.qpos, self.qvel, self.fps = d["qpos"], d["qvel"], float(d["fps"])
        self.n = len(self.qpos)
        self.duration = (self.n - 1) / self.fps

    def get(self, t):
        f = np.clip(t * self.fps, 0, self.n - 1)
        i = int(np.floor(f))
        j = min(i + 1, self.n - 1)
        a = f - i
        q = (1 - a) * self.qpos[i] + a * self.qpos[j]
        q[3:7] /= np.linalg.norm(q[3:7])
        v = (1 - a) * self.qvel[i] + a * self.qvel[j]
        return q, v
