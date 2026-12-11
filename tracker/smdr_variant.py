"""dancing_humanoid tracker (unitree_rl_mjlab BeyondMimic G1 tracking, no state estimation) with SuperMimic's
domain randomization, registered as a new task without editing the trainer repo.

Task id: Unitree-G1-Tracking-No-State-Estimation-SMDR

Same policy interface as the base task (actor obs names/dims, action = default + scale * a), so the base-task export
(tracker/export.py) and the eval adapter work unchanged. What differs from the base task is the training world, set to
the SuperMimic fine-tune config (SuperMimic envs/tracking_env_cfg.py + comp/finetune.sh), reusing SuperMimic's own code:

  events (removed: push_robot, which SuperMimic does not use)
    base_com          startup  torso_link COM offset x U(-0.025, 0.025), y/z U(-0.05, 0.05) m
    encoder_bias      reset    U(-0.01, 0.01) rad
    foot_friction     reset    abs U(0.3, 1.2), shared, geoms (left|right)_foot[1-7]_collision
    pd_gains          reset    kp x U(0.8, 1.2), kd x 1
    torso_mass        reset    torso_link + U(0, 2.5) kg
    waist_roll_damp   reset    abs U(0, 3.6)
    waist_roll_fric   reset    abs U(0, 2.0)
  action              SuperMimic NoisyJointPositionAction: execution noise N(0, 0.1^2) on the normalized action,
                      per-episode command latency U{0..4} physics substeps (0-20 ms)
  robot model         real-G1 waist roll/pitch coupling tendons (k 1.4, c 0.95), waist roll range +-0.72 with the
                      nominal soft limits kept
  observation         saturating IMU gyro (+-8.727 rad/s) in 75 % of episodes (SuperMimic imu_model); the tracker has
                      no projected-gravity input, so only the gyro part applies. Obs noise ranges already equal.
  reset noise         unchanged (identical to SuperMimic: pose / velocity ranges, joint pos +-0.1)

Constants are module-level so tests can read them; change them here, not in the trainer.
"""
import dataclasses

import torch

import src.tasks  # noqa: F401  (registers the base tasks of unitree_rl_mjlab)
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls, register_mjlab_task

from supermimic.deploy.waist_coupling import add_waist_coupling
from supermimic.deploy.waist_roll import set_waist_roll_range
from supermimic.envs.actions import NoisyJointPositionActionCfg
from supermimic.envs.imu_model import _ImuObsTerm
from supermimic.envs.tracking_env_cfg import FOOT_GEOM_REGEX, keep_nominal_waist_roll_soft_limits

BASE = "Unitree-G1-Tracking-No-State-Estimation"
TASK = BASE + "-SMDR"

ACTION_NOISE_STD = 0.1
ACTION_DELAY_SUBSTEPS = 4
KP_RANGE = (0.8, 1.2)
TORSO_MASS_ADD = (0.0, 2.5)
WAIST_ROLL_DAMPING = (0.0, 3.6)
WAIST_ROLL_FRICTION = (0.0, 2.0)
WAIST_COUPLING = (1.4, 0.95)
WAIST_ROLL_RANGE = 0.72
IMU = dict(prob=0.75, gyro_limit=8.727, accel_k_max=0.5)


class SensorImuAngVel(_ImuObsTerm):
    """Tracker base_ang_vel (imu_ang_vel site sensor) through SuperMimic's saturating-IMU model; owns the per-episode
    resampling (the tracker has no projected-gravity term that would do it)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sensor = env.scene[cfg.params["sensor_name"]]

    def reset(self, env_ids=None) -> None:
        self.model.resample(env_ids)

    def __call__(self, env, **_) -> torch.Tensor:
        return self.model.gyro(self.sensor.data)


def _keep_soft_limits(env, env_ids=None):
    keep_nominal_waist_roll_soft_limits(env)


def with_supermimic_dr(cfg):
    ev = cfg.events
    ev.pop("push_robot", None)
    ev["base_com"].params["ranges"] = {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)}
    ev["encoder_bias"].mode = "reset"
    ev["foot_friction"].mode = "reset"
    ev["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_REGEX
    ev["foot_friction"].params["ranges"] = (0.3, 1.2)
    ev["pd_gains"] = EventTermCfg(mode="reset", func=dr.pd_gains, params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)), "kp_range": KP_RANGE, "kd_range": (1.0, 1.0)})
    ev["torso_mass"] = EventTermCfg(mode="reset", func=dr.body_mass, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)), "operation": "add", "ranges": TORSO_MASS_ADD})
    ev["waist_roll_damping"] = EventTermCfg(mode="reset", func=dr.joint_damping, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=("waist_roll_joint",)), "operation": "abs",
        "ranges": WAIST_ROLL_DAMPING})
    ev["waist_roll_friction"] = EventTermCfg(mode="reset", func=dr.joint_friction, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=("waist_roll_joint",)), "operation": "abs",
        "ranges": WAIST_ROLL_FRICTION})
    ev["keep_waist_roll_soft_limits"] = EventTermCfg(mode="startup", func=_keep_soft_limits, params={})

    a = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = NoisyJointPositionActionCfg(
        entity_name=a.entity_name, actuator_names=a.actuator_names, scale=a.scale,
        use_default_offset=a.use_default_offset, clip=a.clip,
        noise_std=ACTION_NOISE_STD, delay_substeps_max=ACTION_DELAY_SUBSTEPS)

    robot = cfg.scene.entities["robot"]
    base_spec_fn = robot.spec_fn
    k, c = WAIST_COUPLING
    robot.spec_fn = lambda: set_waist_roll_range(add_waist_coupling(base_spec_fn(), k, c), WAIST_ROLL_RANGE)

    av = cfg.observations["actor"].terms["base_ang_vel"]
    sensor_name = av.params["sensor_name"]
    cfg.observations["actor"].terms["base_ang_vel"] = dataclasses.replace(
        av, func=SensorImuAngVel, params={"sensor_name": sensor_name, **IMU})
    return cfg


register_mjlab_task(
    task_id=TASK,
    env_cfg=with_supermimic_dr(load_env_cfg(BASE)),
    play_env_cfg=load_env_cfg(BASE, play=True),
    rl_cfg=load_rl_cfg(BASE),
    runner_cls=load_runner_cls(BASE),
)
