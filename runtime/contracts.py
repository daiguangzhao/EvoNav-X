"""Value objects passed between the method and the environment adapter (from EvoNav-X evo_v2/contracts.py)."""

import math
from dataclasses import dataclass, field
from typing import Any


ACTIONS = ("MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP")


class ContractError(ValueError):
    """An input or receipt cannot safely be used for this decision."""


def require(condition, reason):
    if not condition:
        raise ContractError(reason)


def angle_delta(target, current):
    return (float(target) - float(current) + 180.0) % 360.0 - 180.0


def number(value, name, lower=None, upper=None):
    require(type(value) in (int, float) and math.isfinite(value), name + ": finite number required")
    require(lower is None or value >= lower, name + ": below range")
    require(upper is None or value <= upper, name + ": above range")
    return float(value)


def flag(value, name):
    require(type(value) is bool, name + ": boolean required")
    return value


@dataclass(frozen=True)
class Frame:
    episode_id: str
    step_id: int
    rgb: Any = field(repr=False, compare=False)
    depth_m: Any = field(repr=False, compare=False)
    heading_deg: float = 0.0
    path_m: float = 0.0
    x_m: float = 0.0
    z_m: float = 0.0
    visual_hash: str = ""

    def __post_init__(self):
        require(bool(self.episode_id), "frame: episode missing")
        require(type(self.step_id) is int and self.step_id >= 0, "frame: invalid step")
        for key in ("heading_deg", "path_m", "x_m", "z_m"):
            number(getattr(self, key), key)
        require(self.path_m >= 0, "negative accumulated path")
        require(self.rgb is not None and self.depth_m is not None, "RGB-D required")

    def reference(self):
        return "%s:%d" % (self.episode_id, self.step_id)


@dataclass(frozen=True)
class Proposal:
    episode_id: str
    step_id: int
    revision: int
    task_id: str
    action: str
    source: str
    reason: str

    def __post_init__(self):
        require(self.action in ACTIONS, "illegal native action")


@dataclass(frozen=True)
class Receipt:
    episode_id: str
    step_id: int
    task_id: str
    revision: int
    action: str
    source: str
    before: Frame
    after: Frame
    translation_m: float
    yaw_deg: float
    collided: bool
    done: bool = False

    def __post_init__(self):
        require(self.action in ACTIONS, "receipt: illegal action")
        require(self.before.episode_id == self.after.episode_id == self.episode_id, "cross-episode receipt")
        require(self.before.step_id == self.step_id and self.after.step_id == self.step_id + 1, "receipt frame order")
        number(self.translation_m, "translation", 0)
        number(self.yaw_deg, "yaw", -180, 180)
        flag(self.collided, "collided")
        flag(self.done, "done")
        require(abs(self.after.path_m - self.before.path_m - self.translation_m) < 1e-5, "receipt path mismatch")
        require(abs(angle_delta(self.after.heading_deg, self.before.heading_deg) - self.yaw_deg) < 1e-4, "receipt yaw mismatch")

    def summary(self):
        return {"step_id": self.step_id, "task_id": self.task_id, "revision": self.revision,
                "action": self.action, "source": self.source, "translation_m": self.translation_m,
                "yaw_deg": self.yaw_deg, "collided": self.collided, "done": self.done,
                "before_frame": self.before.step_id, "after_frame": self.after.step_id}
