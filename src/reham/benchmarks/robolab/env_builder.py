"""Official DROID joint-position environments with depth on the three policy cameras."""
from __future__ import annotations


def _with_policy_sensors(official_cfg):
    """Adapt a fresh Gym config, retaining the official DROID registration and recorder."""
    def build():
        cfg = official_cfg()
        # Keep RGB in the official observation/recording groups. Policy depth is
        # read directly at the same timestamp, without the live pose observation
        # terms that RoboLab would otherwise add for its "depth" camera preset.
        # Sensor timestamps accumulate in float32. A midpoint threshold fires
        # at exactly substep 8, even late in long episodes.
        update_period = (cfg.decimation - 0.5) * cfg.sim.dt
        for name in ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam"):
            camera = getattr(cfg.scene, name)
            camera.data_types = ["rgb", "distance_to_image_plane"]
            camera.update_period = update_period
        cfg.scene.egocentric_mirrored_camera.update_period = update_period
        return cfg
    return build


def register_robolab_droid_envs(task_dirs=None, task=None):
    """Use the official scene IDs, physics, images, proprioception and viewport."""
    import gymnasium as gym
    from robolab.constants import DEFAULT_TASK_SUBFOLDERS
    from robolab.core.environments.factory import get_envs
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
    from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT

    auto_register_droid_envs(
        task_dirs=DEFAULT_TASK_SUBFOLDERS if task_dirs is None else task_dirs,
        task=task,
        cameras=WRIST_LEFT_RIGHT,
        lazy_sensor_update=False,
        object_state_obs=False,
    )
    for scene in get_envs(task=task):
        kwargs = gym.spec(scene).kwargs
        kwargs["env_cfg_entry_point"] = _with_policy_sensors(kwargs["env_cfg_entry_point"])
