"""Habitat environment adapter used by the method (from EvoNav-X evo_v2/adapters.py).

The method sees only what this adapter returns: the frontal RGB-D frame, the start panorama and the
raw sensor dict. Metrics are read only after the episode is over."""

import hashlib
import math
import re

import numpy as np

from .contracts import ACTIONS, Frame, Receipt, angle_delta, require


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def metric_depth(raw, normalized, minimum, maximum):
    array = np.asarray(raw, dtype=np.float32).copy()
    if normalized:
        require(maximum > minimum >= 0, "invalid depth calibration")
        finite = array[np.isfinite(array)]
        require(not finite.size or (float(finite.min()) >= 0 and float(finite.max()) <= 1), "normalized depth outside [0,1]")
        array = minimum + array * (maximum - minimum)
    return array


def make_frame(episode_id, step, raw, pose, path_m, normalized=False, minimum=0.0, maximum=10.0):
    require("rgb" in raw and "depth" in raw, "frontal RGB-D missing")
    rgb = np.asarray(raw["rgb"], dtype=np.uint8).copy()
    require(rgb.ndim == 3 and rgb.shape[2] == 3, "RGB must be HxWx3")
    depth = metric_depth(raw["depth"], normalized, minimum, maximum)
    require(depth.squeeze().ndim == 2 and min(depth.squeeze().shape) > 0, "depth must be nonempty HxW")
    rgb.setflags(write=False)
    depth.setflags(write=False)
    heading = math.degrees(float(pose["heading"])) % 360
    position = pose["position"]
    return Frame(str(episode_id), step, rgb, depth, heading, path_m, float(position[0]), float(position[2]),
                 hashlib.sha256(rgb.tobytes()).hexdigest())


class HabitatAdapter:
    """Uses an ALREADY CREATED, non-auto-reset single Habitat VectorEnv.

    runtime.py creates the real boundary after launch authorization. Offline
    acceptance supplies a deterministic double of the same VectorEnv methods.
    """
    def __init__(self, envs, initial_observation, episode_id, possible_actions,
                 *, auto_reset_done, normalized_depth, min_depth_m, max_depth_m,
                 native_forward_m, native_turn_deg, hfov_deg):
        require(auto_reset_done is False, "auto-reset may destroy terminal receipts")
        require(set(ACTIONS) <= set(possible_actions) and len(set(possible_actions)) == len(possible_actions),
                "native action mapping missing/duplicated")
        require(native_forward_m == 0.25 and native_turn_deg == 15 and hfov_deg == 90,
                "simulator action/sensor configuration mismatch")
        require(type(normalized_depth) is bool, "explicit depth calibration required")
        self.envs, self.raw = envs, initial_observation
        self.episode_id = str(episode_id)
        self.actions = tuple(possible_actions)
        self.depth_config = (normalized_depth, min_depth_m, max_depth_m)
        self.frame = None
        self.started = False
        self.done = False
        self._info = {}

    def _identity(self):
        episodes = self.envs.current_episodes()
        require(len(episodes) == 1 and str(episodes[0].episode_id) == self.episode_id, "environment episode changed")

    def start(self):
        require(not self.started, "environment adapter already started")
        self.started = True
        self._identity()
        pose = self.envs.call_at(0, "get_agent_info", {})
        self.frame = make_frame(self.episode_id, 0, self.raw, pose, 0.0, *self.depth_config)
        panorama = {}
        for yaw in range(0, 360, 30):
            pair = []
            for modality in ("rgb", "depth"):
                candidates = [key for key in self.raw if key == modality and yaw == 0 or
                              re.fullmatch(modality + r"_(-?\d+(?:\.\d+)?)", key) and
                              int(round(float(key.split("_", 1)[1]))) % 360 == yaw]
                require(len(candidates) == 1, "missing/duplicate panorama sensor")
                value = self.raw[candidates[0]]
                pair.append(metric_depth(value, *self.depth_config) if modality == "depth" else np.asarray(value).copy())
            panorama[yaw] = tuple(pair)
        after = self.envs.call_at(0, "get_agent_info", {})
        require(np.allclose(pose["position"], after["position"], atol=1e-7, rtol=0) and
                abs(float(pose["heading"]) - float(after["heading"])) < 1e-7, "bootstrap observation moved agent")
        return self.frame, panorama

    def step(self, proposal):
        require(self.started and not self.done, "environment is not executable")
        self._identity()
        before = self.frame
        require((proposal.episode_id, proposal.step_id) == (self.episode_id, before.step_id), "adapter action key mismatch")
        pose_before = self.envs.call_at(0, "get_agent_info", {})
        require(math.hypot(float(pose_before["position"][0]) - before.x_m,
                           float(pose_before["position"][2]) - before.z_m) < 1e-5 and
                abs(angle_delta(math.degrees(float(pose_before["heading"])), before.heading_deg)) < 1e-4,
                "environment moved outside the runner")
        output = self.envs.step([{"action": {"action": self.actions.index(proposal.action)}}])[0]
        raw, _, done, info = output
        self._identity()
        pose_after = self.envs.call_at(0, "get_agent_info", {})
        moved = float(np.linalg.norm(np.asarray(pose_after["position"]) - np.asarray(pose_before["position"])))
        after = make_frame(self.episode_id, before.step_id + 1, raw, pose_after, before.path_m + moved, *self.depth_config)
        collided = bool(self.envs.call_at(0, "get_previous_step_collided", {}))
        receipt = Receipt(self.episode_id, before.step_id, proposal.task_id, proposal.revision, proposal.action,
                          proposal.source, before, after, moved, angle_delta(after.heading_deg, before.heading_deg), collided, bool(done))
        self.frame, self.raw, self.done, self._info = after, raw, bool(done), dict(info)
        return receipt

    def final_metrics(self):
        require(self.done, "metrics cannot enter the online decision loop")
        return _plain(self._info)
