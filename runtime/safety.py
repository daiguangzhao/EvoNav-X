"""Metric-depth feasibility only. Action selection lives in the runner."""

import numpy as np

from .contracts import require


class DepthSafety:
    def __init__(self, settings):
        self.settings = settings

    def summarize(self, depth_m):
        cfg = self.settings
        array = np.asarray(depth_m, dtype=np.float32).squeeze()
        require(array.ndim == 2 and min(array.shape) > 0, "depth must be nonempty HxW metres")
        height, width = array.shape
        top = int(round(height * (1 - cfg.safety_lower_fraction)))
        span = max(1, int(round(width * cfg.safety_center_fraction)))
        start = max(0, (width - span) // 2)
        region = array[top:, start:start + span]
        values = region[np.isfinite(region) & (region > 0)]
        if values.size:
            clearance = float(np.percentile(values, cfg.safety_percentile))
            near = float(np.mean(values < cfg.min_clearance_m))
        else:
            clearance, near = 0.0, 1.0
        third = max(1, width // 3)
        return {"forward_allowed": clearance >= cfg.min_clearance_m and near < cfg.near_fraction,
                "center_clearance_m": clearance, "near_fraction": near,
                "valid_fraction": float(values.size) / max(1, region.size),
                "left_clearance_m": self._clearance(array[top:, :third]),
                "right_clearance_m": self._clearance(array[top:, -third:]), "depth_unit": "metres"}

    def _clearance(self, region):
        values = region[np.isfinite(region) & (region > 0)]
        return float(np.percentile(values, self.settings.safety_percentile)) if values.size else 0.0
