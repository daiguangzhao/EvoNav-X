"""e_v2 geometry: monocular-depth candidates, self-built top-down map, rendering.

Only the agent's own observations are used: forward RGB-D, the start panorama, and
the per-step motion receipts (translation, yaw). No dataset/simulator pose, no GT.
Conventions: yaw/bearing positive = turn LEFT (same sign as receipt yaw_deg).
Camera: depth 256x256, RGB 224x224, HFOV 90 deg, height 1.25 m (habitat_config).
V1.4w: the model additionally sees a wide RGB camera (HSGM official spec: 960x540, HFOV 135 deg, 30 deg down,
height 1.2 m, sensor rgb_wide); all depth geometry (candidates, map, safety) stays on the standard depth camera.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 14)
    SMALL = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 11)
    WFONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
    WSMALL = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 17)
except OSError:
    FONT = SMALL = WFONT = WSMALL = ImageFont.load_default()
WIDE_W, WIDE_H, WIDE_HFOV, WIDE_H_CAM, WIDE_PITCH_DOWN = 960, 540, 135.0, 1.2, 30.0

H_CAM = 1.25
CLEAR = 0.15                      # lateral clearance each side of a ray (robot radius 0.1 + margin)
BEARINGS = np.arange(-40, 41, 5)  # degrees, positive = left
MAX_CAND_M = 2.0                  # V1.1: 3.0 -> 2.0 m (V1 overshot the goal in 7/20 episodes)
CELL = 0.1
HALF = 25.0
N = int(2 * HALF / CELL)


def depth2d(depth):
    z = np.asarray(depth, dtype=np.float32)
    if z.ndim == 3:
        z = z[..., 0]
    z = z.copy()
    z[~np.isfinite(z) | (z <= 0.05) | (z >= 9.9)] = np.nan     # invalid or clipped at 10 m: never an obstacle
    return z


def points(depth):
    z = depth2d(depth)
    h_px, w_px = z.shape
    f, c = (w_px / 2.0) / math.tan(math.radians(45)), (w_px - 1) / 2.0
    v, u = np.mgrid[0:h_px, 0:w_px]
    ok = np.isfinite(z)
    Z = z[ok]; X = (u[ok] - c) / f * Z; h = H_CAM - (v[ok] - c) / f * Z
    floor = np.abs(h) < 0.08
    obst = (h > 0.20) & (h < 1.60)
    return X[floor], Z[floor], X[obst], Z[obst]


def free_profile(depth):
    """Free distance per bearing: first obstacle within lateral clearance, capped by the
    farthest seen floor (+0.25); the ~1.25 m floor blind zone under the 90deg view counts as
    free when no obstacle is seen there."""
    fx, fz, ox, oz = points(depth)
    out = []
    for b in BEARINGS:
        t = math.radians(b); s, c = math.sin(t), math.cos(t)
        a_o = -ox * s + oz * c; l_o = np.abs(ox * c + oz * s)
        blk = np.sort(a_o[(a_o > 0) & (l_o < CLEAR)])
        r_obs = blk[min(4, len(blk) - 1)] if len(blk) >= 5 else 10.0
        a_f = -fx * s + fz * c; l_f = np.abs(fx * c + fz * s)
        fl = a_f[(a_f > 0) & (l_f < CLEAR)]
        r_floor = (np.percentile(fl, 98) + 0.25) if len(fl) >= 5 else 0.0
        out.append(max(0.0, min(r_obs, max(r_floor, 1.0))))
    return np.array(out)


def candidates(depth, max_n=5, sep=15, rmin=0.75):
    """[(bearing_deg, distance_m)] local-maximum free directions plus straight ahead."""
    r = free_profile(depth)
    idx = [i for i in range(len(r)) if r[i] >= rmin and r[i] >= r[max(i - 1, 0)] and r[i] >= r[min(i + 1, len(r) - 1)]]
    idx.sort(key=lambda i: -r[i])
    out = []
    i0 = int(np.where(BEARINGS == 0)[0][0])
    if r[i0] >= 0.5:
        out.append(i0)
    for i in idx:
        if all(abs(BEARINGS[i] - BEARINGS[j]) >= sep for j in out):
            out.append(i)
        if len(out) >= max_n:
            break
    out.sort(key=lambda i: -BEARINGS[i])        # number from left to right
    return [(int(BEARINGS[i]), float(max(0.25, min(r[i] - 0.25, MAX_CAND_M)))) for i in out], r


def panorama_candidates(views, max_n=8, sep=30, rmin=1.25):
    """views: {yaw_deg: depth}. One 360-degree free profile (each direction taken from the view
    whose centre is nearest), then at most max_n local-maximum directions >= sep apart.
    Returns [(view_yaw, bearing_in_view, global_bearing, distance)]."""
    prof = {y: free_profile(d) for y, d in views.items()}
    glob_r = {}
    for g in range(0, 360, 5):
        y = min(views, key=lambda v: abs(((g - v + 180) % 360) - 180))
        b = ((g - y + 180) % 360) - 180
        glob_r[g] = (prof[y][int(np.argmin(np.abs(BEARINGS - b)))], y, b)
    gs = sorted(glob_r)
    peaks = [g for i, g in enumerate(gs) if glob_r[g][0] >= rmin and
             glob_r[g][0] >= glob_r[gs[i - 1]][0] and glob_r[g][0] >= glob_r[gs[(i + 1) % len(gs)]][0]]
    peaks.sort(key=lambda g: -glob_r[g][0])
    out = []
    for g in peaks:
        if all(abs(((g - h + 180) % 360) - 180) >= sep for h in out):
            out.append(g)
        if len(out) >= max_n:
            break
    out.sort(key=lambda g: (glob_r[g][1], -glob_r[g][2]))
    return [(glob_r[g][1], glob_r[g][2], ((g + 180) % 360) - 180, float(min(glob_r[g][0] - 0.25, MAX_CAND_M))) for g in out]


def ahead_clearance(depth):
    """Distance to the nearest obstacle in the central 20 deg (for the stop check text)."""
    _, _, ox, oz = points(depth)
    m = (np.abs(ox) < np.maximum(oz, 0.1) * math.tan(math.radians(10))) & (oz > 0)
    return float(np.percentile(oz[m], 5)) if m.sum() >= 5 else None


class Pose:
    """Dead reckoning from the agent's own motion receipts only."""
    def __init__(self):
        self.x = self.z = self.yaw = 0.0
        self.trail = [(0.0, 0.0)]

    def update(self, translation_m, yaw_deg):
        self.yaw += math.radians(yaw_deg or 0.0)
        t = translation_m or 0.0
        self.x += -t * math.sin(self.yaw); self.z += -t * math.cos(self.yaw)
        if t > 0.02:
            self.trail.append((self.x, self.z))

    def ahead(self, bearing_deg, dist):
        a = self.yaw + math.radians(bearing_deg)
        return self.x - dist * math.sin(a), self.z - dist * math.cos(a)

    def visited(self, wx, wz, radius=0.8, skip_last=4):
        old = self.trail[:-skip_last] if len(self.trail) > skip_last else []
        return any((wx - a) ** 2 + (wz - b) ** 2 < radius ** 2 for a, b in old)


def _to_world(X, Z, x, z, yaw):
    fx, fz = -math.sin(yaw), -math.cos(yaw)
    rx, rz = math.cos(yaw), -math.sin(yaw)
    return x + Z * fx + X * rx, z + Z * fz + X * rz


class TopDownMap:
    def __init__(self):
        self.free = np.zeros((N, N), np.float32)
        self.obst = np.zeros((N, N), np.float32)
        self.blocked = []          # (x, z, yaw) where a forward motion collided / was refused

    def _add(self, grid, wx, wz):
        i = ((wx + HALF) / CELL).astype(int); j = ((wz + HALF) / CELL).astype(int)
        ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
        np.add.at(grid, (j[ok], i[ok]), 1)

    def integrate(self, depth, x, z, yaw):
        fx, fz, ox, oz = points(depth)
        self._add(self.obst, *_to_world(ox, oz, x, z, yaw))
        zz = depth2d(depth)
        w = zz.shape[1]; f, c = (w / 2.0) / math.tan(math.radians(45)), (w - 1) / 2.0
        for u in range(0, w, 2):                 # carve free space along each image column
            t = (u - c) / f
            lo = np.abs(ox / np.maximum(oz, 1e-3) - t) < 2.0 / f
            lf = np.abs(fx / np.maximum(fz, 1e-3) - t) < 2.0 / f
            reach = np.min(oz[lo]) if lo.any() else (np.max(fz[lf]) if lf.any() else 1.0)
            reach = min(reach - 0.1, 5.0)
            if reach <= 0.2:
                continue
            d = np.arange(0.2, reach, CELL / 2)
            self._add(self.free, *_to_world(d * t, d, x, z, yaw))

    def render(self, pose, cands=(), cand_world=(), visited=(), size_px=448, span_m=12.0, stop_ring=False):
        """Egocentric map: agent at centre facing up."""
        res = span_m / size_px
        v, u = np.mgrid[0:size_px, 0:size_px]
        ex = (u - size_px / 2) * res; ey = (size_px / 2 - v) * res
        wx, wz = _to_world(ex, ey, pose.x, pose.z, pose.yaw)
        i = ((wx + HALF) / CELL).astype(int); j = ((wz + HALF) / CELL).astype(int)
        ok = (i >= 0) & (i < N) & (j >= 0) & (j < N)
        F = np.zeros_like(ex); O = np.zeros_like(ex)
        F[ok] = self.free[j[ok], i[ok]]; O[ok] = self.obst[j[ok], i[ok]]
        img = np.full((size_px, size_px, 3), 255, np.uint8)
        img[(F > 0) & (F >= O)] = (205, 205, 205)
        img[(O >= 2) & (O > F * 0.5)] = (40, 40, 40)
        im = Image.fromarray(img); dr = ImageDraw.Draw(im)

        def ego(px, pz):
            dx, dz = px - pose.x, pz - pose.z
            fx, fz = -math.sin(pose.yaw), -math.cos(pose.yaw)
            rx, rz = math.cos(pose.yaw), -math.sin(pose.yaw)
            return size_px / 2 + (dx * rx + dz * rz) / res, size_px / 2 - (dx * fx + dz * fz) / res
        for k in range(-6, 7):                   # 1 m grid
            g = size_px / 2 + k / res
            dr.line([g, 0, g, size_px], fill=(235, 235, 235)); dr.line([0, g, size_px, g], fill=(235, 235, 235))
        if len(pose.trail) > 1:
            dr.line([ego(a, b) for a, b in pose.trail], fill=(220, 30, 30), width=3)
        sx, sy = ego(0.0, 0.0)
        dr.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=(30, 110, 230))
        for bx, bz, byaw in self.blocked:
            px, py = ego(bx, bz)
            dr.line([px - 5, py - 5, px + 5, py + 5], fill=(255, 140, 0), width=3)
            dr.line([px - 5, py + 5, px + 5, py - 5], fill=(255, 140, 0), width=3)
        if stop_ring:
            r = 1.0 / res
            dr.ellipse([size_px / 2 - r, size_px / 2 - r, size_px / 2 + r, size_px / 2 + r], outline=(30, 110, 230), width=2)
        for k, (wxk, wzk) in enumerate(cand_world, 1):
            px, py = ego(wxk, wzk)
            col = (230, 40, 40) if visited and visited[k - 1] else (255, 255, 255)
            dr.ellipse([px - 11, py - 11, px + 11, py + 11], fill=col, outline=(0, 0, 0), width=2)
            dr.text((px, py), str(k), fill=(0, 0, 0), font=FONT, anchor='mm')
        c = size_px / 2
        dr.polygon([(c, c - 14), (c - 9, c + 9), (c + 9, c + 9)], fill=(0, 170, 0), outline=(0, 0, 0))
        dr.text((6, size_px - 18), '1 grid = 1 m', fill=(90, 90, 90), font=SMALL)
        return im


def project(bearing, dist, w=224):
    f, c = (w / 2.0) / math.tan(math.radians(45)), (w - 1) / 2.0
    t = math.radians(bearing); X = -dist * math.sin(t); Z = dist * math.cos(t)
    u = c + f * X / Z; v = c + f * H_CAM / Z
    return u, min(v, w - 10), v > w - 10


def view_overlay(rgb, cands, visited, label=None, scale=2, first=1):
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert('RGB')
    w = im.width
    im = im.resize((w * scale, w * scale))
    dr = ImageDraw.Draw(im)
    for k, (b, d) in enumerate(cands, first):
        u, v, near = project(b, d, w)
        u, v = u * scale, v * scale
        col = (230, 40, 40) if visited[k - first] else (255, 255, 255)
        dr.ellipse([u - 13, v - 13, u + 13, v + 13], fill=col, outline=(0, 0, 0), width=2)
        dr.text((u, v), str(k), fill=(0, 0, 0), font=FONT, anchor='mm')
        dr.text((u, v + 20), '%.1fm' % d, fill=(255, 255, 0), font=SMALL, anchor='mm', stroke_width=2, stroke_fill=(0, 0, 0))
    if label:
        dr.rectangle([0, 0, w * scale, 18], fill=(0, 0, 0)); dr.text((4, 2), label, fill=(255, 255, 255), font=FONT)
    return im


def project_wide(bearing, dist):
    """V1.4w: floor point at (bearing deg, positive = left; dist m) -> pixel in the wide camera (pinhole, pitched down)."""
    f = (WIDE_W / 2.0) / math.tan(math.radians(WIDE_HFOV / 2)); cx, cy = (WIDE_W - 1) / 2.0, (WIDE_H - 1) / 2.0
    t, p = math.radians(bearing), math.radians(WIDE_PITCH_DOWN)
    x, y, z = -dist * math.sin(t), WIDE_H_CAM, dist * math.cos(t)          # camera frame before pitch: x right, y down, z forward
    yc, zc = y * math.cos(p) - z * math.sin(p), y * math.sin(p) + z * math.cos(p)
    u, v = cx + f * x / zc, cy + f * yc / zc
    return u, min(v, WIDE_H - 16), v > WIDE_H - 16


def wide_overlay(rgb, cands, visited, first=1, label=None):
    """V1.4w: numbered candidates drawn on the native-resolution wide view (no resizing). V1.13: first/label for side views."""
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3]).convert('RGB')
    assert im.size == (WIDE_W, WIDE_H), im.size
    dr = ImageDraw.Draw(im)
    for k, (b, d) in enumerate(cands, first):
        u, v, near = project_wide(b, d)
        col = (230, 40, 40) if visited[k - first] else (255, 255, 255)
        dr.ellipse([u - 16, v - 16, u + 16, v + 16], fill=col, outline=(0, 0, 0), width=2)
        dr.text((u, v), str(k), fill=(0, 0, 0), font=WFONT, anchor='mm')
        dr.text((u, v + 26), '%.1fm' % d, fill=(255, 255, 0), font=WSMALL, anchor='mm', stroke_width=2, stroke_fill=(0, 0, 0))
    if label:
        dr.rectangle([0, 0, WIDE_W, 30], fill=(0, 0, 0)); dr.text((8, 4), label, fill=(255, 255, 255), font=WFONT)
    return im
