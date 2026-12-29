import math
import os

import numpy as np
import yaml
from PIL import Image

ARM_OFFSET = math.pi / 2  # base yaw minus arm pointing direction
REACH = 0.85  # max grasp distance from base center (m)
ARM_MIN = 0.39  # min grasp distance with arm retracted (m)
SLIDES = [0.0, 0.05, -0.05, 0.10, -0.10, 0.15, -0.15, 0.20, -0.20, 0.25, -0.25, 0.30, -0.30]
EDGE_MARGIN = 0.08
ROBOT_RADIUS = 0.22
COVER_CELL = 0.05
MIN_GAIN = 0.04
TURN_CLEARANCE = 0.26
TURN_STANDOFFS = (0.26, 0.30, 0.34, 0.38, 0.42, 0.46, 0.50)
AIM_MARGIN = 0.02


def reaches(w, x, y):
    return ARM_MIN <= math.hypot(x - w.x, y - w.y) <= REACH


def top_cells(footprint, cell=COVER_CELL):
    from .kb import point_in_polygon
    pts = np.array(footprint, dtype=float)
    xs = np.arange(pts[:, 0].min() + cell / 2, pts[:, 0].max(), cell)
    ys = np.arange(pts[:, 1].min() + cell / 2, pts[:, 1].max(), cell)
    out = [(x, y) for x in xs for y in ys if point_in_polygon(x, y, footprint)]
    return np.array(out, dtype=float).reshape(-1, 2)


def edge_distance(x, y, footprint):
    from .kb import point_in_polygon
    if point_in_polygon(x, y, footprint):
        return 0.0
    p = np.array((x, y), float)
    pts = np.array(footprint, float)
    best = math.inf
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p - a - t * (b - a))))
    return best


def reachable_mask(occupancy, radius=ROBOT_RADIUS, start=None):
    from scipy import ndimage
    blocked = ndimage.distance_transform_edt(~occupancy.occupied) * occupancy.resolution <= radius
    ok = occupancy.free & ~blocked
    labels, n = ndimage.label(ok)
    if n == 0:
        return ok
    keep = 0
    if start is not None:
        c, r = occupancy.cell(*start)
        if 0 <= r < labels.shape[0] and 0 <= c < labels.shape[1]:
            keep = labels[r, c]
    if keep == 0:
        keep = int(np.argmax(np.bincount(labels.ravel())[1:])) + 1
    return labels == keep


class OccupancyMap:

    def __init__(self, yaml_path):
        with open(yaml_path) as f:
            info = yaml.safe_load(f)
        image_path = info['image']
        if not image_path.startswith('/'):
            image_path = os.path.join(os.path.dirname(yaml_path), image_path)
        img = np.array(Image.open(image_path))
        self.resolution = info['resolution']
        self.origin = info['origin']
        # 254 is free, 0 is occupied, 205 is unknown, and row 0 is max y
        self.free = img[::-1] > 250
        self.occupied = img[::-1] < 50

    def cell(self, x, y):
        return int((x - self.origin[0]) / self.resolution), int((y - self.origin[1]) / self.resolution)

    def is_clear(self, x, y, radius):
        c, r = self.cell(x, y)
        n = int(math.ceil(radius / self.resolution))
        h, w = self.free.shape
        if not (n <= r < h - n and n <= c < w - n):
            return False
        patch_free = self.free[r - n:r + n + 1, c - n:c + n + 1]
        patch_occ = self.occupied[r - n:r + n + 1, c - n:c + n + 1]
        return bool(patch_free[n, n]) and not patch_occ.any()


def _edges(footprint):
    pts = np.array(footprint, dtype=float)
    center = pts.mean(axis=0)
    out = []
    for k in range(len(pts)):
        a, b = pts[k], pts[(k + 1) % len(pts)]
        edge = b - a
        length = np.linalg.norm(edge)
        if length < 0.2:
            continue
        direction = edge / length
        normal = np.array([direction[1], -direction[0]])
        if np.dot(normal, (a + b) / 2 - center) < 0:
            normal = -normal
        facing = math.atan2(-normal[1], -normal[0])
        yaw = math.atan2(math.sin(facing + ARM_OFFSET), math.cos(facing + ARM_OFFSET))
        out.append((a, direction, length, normal, yaw))
    return out


def make_waypoints(kb, occupancy=None):
    from .kb import centroid, point_in_polygon
    standoff = 0.35
    clearance = 0.18
    approach = 0.35
    staging_clearance = 0.45

    mask = reachable_mask(occupancy) if occupancy is not None else None
    added = 0

    def is_reachable(x, y):
        if mask is None:
            return True
        c, r = occupancy.cell(x, y)
        return 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and bool(mask[r, c])

    for f in list(kb.furniture.values()):
        if f.handle:
            continue  # drawers get their waypoint from the handle position

        outer = None
        for g in kb.furniture.values():
            if g.id != f.id and not g.handle and all(point_in_polygon(x, y, g.footprint) for x, y in f.footprint):
                outer = g
                break

        if outer is not None:
            # Sinks sit inside a counter footprint, so stand outside the counter facing the sink
            q = np.asarray(centroid(f.footprint), dtype=float)
            for a, direction, length, normal, yaw in _edges(outer.footprint):
                t = float(np.clip(np.dot(q - a, direction), 0.0, length))
                p0 = a + direction * t + normal * standoff
                x0, y0 = float(p0[0]), float(p0[1])
                toward = yaw - ARM_OFFSET
                side = (math.cos(yaw), math.sin(yaw))
                for slide in SLIDES:
                    x, y = x0 + slide * side[0], y0 + slide * side[1]
                    if not any(point_in_polygon(x + r * math.cos(toward), y + r * math.sin(toward), f.footprint)
                               for r in np.arange(standoff, REACH, 0.05)):
                        continue
                    if occupancy is not None and not occupancy.is_clear(x, y, clearance):
                        continue
                    sx, sy = x - approach * math.cos(toward), y - approach * math.sin(toward)
                    if not (is_reachable(sx, sy) or is_reachable(x, y)):
                        continue
                    if any(point_in_polygon(x, y, g.footprint) for g in kb.furniture.values()):
                        continue
                    kb.add_waypoint(round(x, 3), round(y, 3), round(yaw, 3), [f.id])
                    added += 1
                    break
            continue

        cells = top_cells(f.footprint)
        edges = _edges(f.footprint)
        valid = []
        # Sample along each edge and slightly past the corners (-0.2) at several standoffs
        for out in TURN_STANDOFFS:
            for margin in (EDGE_MARGIN, -0.2):
                for a, direction, length, normal, yaw in edges:
                    usable = length - 2 * margin
                    n = max(1, int(usable // 0.04) + 1) if usable > 0 else 1
                    ts = [length / 2] if n == 1 else list(np.linspace(margin, length - margin, n))
                    toward = yaw - ARM_OFFSET
                    for t in ts:
                        p = a + direction * t + normal * out
                        x, y = float(p[0]), float(p[1])
                        if occupancy is not None and not occupancy.is_clear(x, y, TURN_CLEARANCE):
                            continue
                        if any(edge_distance(x, y, g.footprint) < TURN_CLEARANCE - 1e-6
                               for g in kb.furniture.values() if not g.handle):
                            continue
                        sx, sy = x - approach * math.cos(toward), y - approach * math.sin(toward)
                        if occupancy is not None and not occupancy.is_clear(sx, sy, staging_clearance):
                            continue
                        if not is_reachable(sx, sy):
                            continue
                        d = np.hypot(cells[:, 0] - x, cells[:, 1] - y)
                        env = (d >= ARM_MIN + AIM_MARGIN) & (d <= REACH - AIM_MARGIN)
                        if env.any():
                            valid.append((x, y, yaw, out, env))

        covered = np.zeros(len(cells), bool)
        min_cells = max(1, int(MIN_GAIN / COVER_CELL ** 2))
        chosen = []
        while valid:
            best_i = -1
            best_key = (-1, -1, -1.0)
            for i, (_, _, _, out, env) in enumerate(valid):
                gain = int((env & ~covered).sum())
                key = (gain, int(env.sum()), out)
                if key > best_key:
                    best_key = key
                    best_i = i
            if best_key[0] == 0 or (chosen and best_key[0] < min_cells):
                break
            x, y, yaw, _, env = valid.pop(best_i)
            covered |= env
            chosen.append((x, y, yaw))

        for x, y, yaw in chosen:
            kb.add_waypoint(round(x, 3), round(y, 3), round(yaw, 3), [f.id])
            added += 1
    return added
