"""Entry = unitree_rl_mjlab scripts/train.py with the SuperMimic-DR task variant registered first.
Run from the unitree_rl_mjlab checkout (UNITREE_RL_MJLAB, default /opt/unitree_rl_mjlab). Same CLI as scripts/train.py:

  python tracker/train.py Unitree-G1-Tracking-No-State-Estimation-SMDR --motion-file <mjlab npz> \
      --agent.run-name <name> --env.scene.num-envs 7800 --agent.seed 42 --agent.max-iterations 4001
"""
import os
import sys

TRAINER = os.environ.get("UNITREE_RL_MJLAB", "/opt/unitree_rl_mjlab")
os.chdir(TRAINER)
sys.path.insert(0, TRAINER)                                       # src.tasks, scripts
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))    # smdr_variant
import smdr_variant  # noqa: E402,F401
from scripts.train import main  # noqa: E402

if __name__ == "__main__":
    main()
