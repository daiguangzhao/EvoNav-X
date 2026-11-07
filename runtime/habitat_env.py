"""Habitat-Sim 0.1.7 environment for R2R-CE, built the same way as the paper runs.

Sensors: the frontal 224x224 RGB / 256x256 metric depth pair (HFOV 90, height 1.25 m), eleven more RGB-D pairs every
30 deg of yaw for the one-time start panorama, and four wide RGB cameras (960x540, HFOV 135, 1.2 m high, pitched
30 deg down) facing front, left, right and back. Actions: STOP, MOVE_FORWARD 0.25 m, TURN_LEFT / TURN_RIGHT 15 deg.
"""
import math
from pathlib import Path

import numpy as np

from .contracts import require

ROOT = Path(__file__).resolve().parents[1]
TASK_CONFIG = ROOT / 'configs/r2r_ce_100.yaml'
WIDE_CAMERAS = (('RGB_WIDE', 0.0), ('RGB_WIDE_LEFT', 90.0), ('RGB_WIDE_RIGHT', -90.0), ('RGB_WIDE_BACK', 180.0))


def make_config(episode_id, max_steps=250, seed=0, dataset=None, scenes_dir=None):
    """Task config for one episode. The step cap counts primitive actions; the env allows one more for the final STOP."""
    from habitat_extensions.config.default import get_extended_config
    config = get_extended_config().clone()
    config.defrost()
    config.merge_from_file(str(TASK_CONFIG))
    config.SEED = seed
    config.SIMULATOR.SEED = seed
    config.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = 0      # the GPU is chosen with CUDA_VISIBLE_DEVICES
    config.ENVIRONMENT.MAX_EPISODE_STEPS = max_steps + 1
    config.DATASET.DATA_PATH = str(dataset or ROOT / config.DATASET.DATA_PATH)
    config.DATASET.SCENES_DIR = str(scenes_dir or ROOT / config.DATASET.SCENES_DIR)
    config.DATASET.EPISODES_ALLOWED = [str(episode_id)]
    sensors = ['RGB_SENSOR', 'DEPTH_SENSOR']
    for modality in ('RGB', 'DEPTH'):                     # start panorama: rotated copies of the frontal pair
        original = getattr(config.SIMULATOR, modality + '_SENSOR')
        for yaw in range(30, 360, 30):
            name = '%s_%.1f' % (modality, yaw)
            sensor = original.clone()
            sensor.ORIENTATION = [0.0, math.radians(yaw), 0.0]
            sensor.UUID = name.lower()
            setattr(config.SIMULATOR, name, sensor)
            sensors.append(name)
    wide = config.SIMULATOR.RGB_SENSOR.clone()
    wide.WIDTH, wide.HEIGHT, wide.HFOV = 960, 540, 135
    wide.POSITION = [0.0, 1.2, 0.0]
    for name, yaw in WIDE_CAMERAS:
        camera = wide.clone()
        camera.ORIENTATION, camera.UUID = [math.radians(-30.0), math.radians(yaw), 0.0], name.lower()
        setattr(config.SIMULATOR, name, camera)
        sensors.append(name)
    config.SIMULATOR.AGENT_0.SENSORS = sensors
    rgb, depth = config.SIMULATOR.RGB_SENSOR, config.SIMULATOR.DEPTH_SENSOR
    require(rgb.HFOV == depth.HFOV == 90 and rgb.POSITION == depth.POSITION and rgb.ORIENTATION == depth.ORIENTATION,
            'frontal RGB-D optical axes differ')
    require((rgb.WIDTH, rgb.HEIGHT, depth.WIDTH, depth.HEIGHT) == (224, 224, 256, 256) and not depth.NORMALIZE_DEPTH,
            'frontal sensor resolution / metric depth changed')
    require(config.SIMULATOR.FORWARD_STEP_SIZE == 0.25 and config.SIMULATOR.TURN_ANGLE == 15, 'action scale changed')
    config.freeze()
    return config


def environment_worker(config):
    """Runs in the VectorEnv child process."""
    import habitat
    import habitat_extensions  # noqa: F401  (registers the VLN-CE dataset, simulator and measures)
    dataset = habitat.make_dataset(config.DATASET.TYPE, config=config.DATASET)
    require([str(e.episode_id) for e in dataset.episodes] == list(config.DATASET.EPISODES_ALLOWED), 'episode not in the split')
    env = VLNCEEnv(config, dataset)
    try:
        env.seed(config.SEED)
    except BaseException:
        env.close()
        raise
    return env


def make_environment(config):
    import habitat
    envs = habitat.VectorEnv(make_env_fn=environment_worker, env_fn_args=((config,),), auto_reset_done=False)
    require(envs._auto_reset_done is False, 'terminal frames need auto_reset_done=False')
    return envs


def reset(envs, config, episode_id):
    """Reset to the episode and wrap it in the adapter the method uses."""
    from .adapter import HabitatAdapter
    observations = envs.reset()
    episodes = envs.current_episodes()
    require(len(episodes) == len(observations) == 1 and str(episodes[0].episode_id) == str(episode_id), 'episode reset mismatch')
    depth = config.SIMULATOR.DEPTH_SENSOR
    env = HabitatAdapter(envs, observations[0], str(episode_id), config.TASK.POSSIBLE_ACTIONS,
                         auto_reset_done=envs._auto_reset_done, normalized_depth=depth.NORMALIZE_DEPTH,
                         min_depth_m=depth.MIN_DEPTH, max_depth_m=depth.MAX_DEPTH,
                         native_forward_m=config.SIMULATOR.FORWARD_STEP_SIZE,
                         native_turn_deg=config.SIMULATOR.TURN_ANGLE, hfov_deg=config.SIMULATOR.RGB_SENSOR.HFOV)
    return env, episodes[0]


def _env_class():
    import habitat
    from habitat.tasks.utils import cartesian_to_polar
    from habitat.utils.geometry_utils import quaternion_rotate_vector

    class _VLNCEEnv(habitat.RLEnv):
        """habitat.RLEnv for VLN-CE (from VLN-CE / Open-Nav VLNCEDaggerEnv, only the calls the adapter makes)."""

        def __init__(self, config, dataset=None):
            super().__init__(config, dataset)

        def get_reward_range(self):
            return (0.0, 0.0)

        def get_reward(self, observations):
            return 0.0

        def get_done(self, observations):
            return self._env.episode_over

        def get_info(self, observations):
            return self.habitat_env.get_metrics()

        def get_agent_info(self):
            agent_state = self._env.sim.get_agent_state()
            heading_vector = quaternion_rotate_vector(agent_state.rotation.inverse(), np.array([0, 0, -1]))
            heading = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
            return {'position': agent_state.position.tolist(), 'heading': heading, 'stop': self._env.task.is_stop_called}

        def get_previous_step_collided(self):
            return bool(self._env.sim.previous_step_collided)

    return _VLNCEEnv


def VLNCEEnv(config, dataset=None):
    return _env_class()(config, dataset)
