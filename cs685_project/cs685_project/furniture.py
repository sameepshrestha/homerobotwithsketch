import math
import os

import numpy as np

VOXEL = 0.025
ZBIN = 0.02
MIN_Z, MAX_Z = 0.25, 2.2
MAX_RANGE = 4.0
ROBOT_RADIUS = 0.45
DRAWER_STANDOFF = 0.815

ITEM_TYPES = ['water_bottle', 'milk_carton', 'jam_jar']

# (type, top height range, short side range, long side range) in meters; first match wins
TYPES = [
    ('counter', (0.80, 1.02), (0.40, 1.30), (0.50, 8.0)),
    ('sofa', (0.33, 0.72), (0.40, 1.10), (1.20, 3.50)),
    ('nightstand', (0.40, 0.80), (0.25, 0.75), (0.25, 0.80)),
    ('bed', (0.30, 0.85), (0.85, 2.30), (1.70, 2.60)),
    ('coffee_table', (0.30, 0.67), (0.40, 1.20), (0.80, 1.80)),
    ('table', (0.67, 0.82), (0.60, 1.40), (0.80, 3.00)),
]

ORDER = ['counter', 'table', 'coffee_table', 'nightstand', 'bed', 'sofa', 'bookshelf']


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class View:
    def __init__(self, rgb, depth, K, T_map_cam, name=''):
        self.rgb = rgb
        self.depth = depth
        self.K = K
        self.T_map_cam = T_map_cam
        self.name = name


class Surface:
    def __init__(self, footprint, center, yaw, long_, short, top, tilt_deg, cells, fill, type_=None, voted=None):
        self.footprint = footprint
        self.center = center
        self.yaw = yaw
        self.long = long_
        self.short = short
        self.top = top
        self.tilt_deg = tilt_deg
        self.cells = cells
        self.fill = fill
        self.type = type_
        self.voted = voted


class Drawer:
    def __init__(self, handle, pull, front, footprint, height_range, width, counter):
        self.handle = handle
        self.pull = pull
        self.front = front
        self.footprint = footprint
        self.height_range = height_range
        self.width = width
        self.counter = counter


class Sink:
    def __init__(self, footprint, center, yaw, long_, short, rim, floor, counter):
        self.footprint = footprint
        self.center = center
        self.yaw = yaw
        self.long = long_
        self.short = short
        self.rim = rim
        self.floor = floor
        self.counter = counter


def load_views(folder):
    views = []
    for f in sorted(os.listdir(folder)):
        if f.endswith('.npz'):
            z = np.load(os.path.join(folder, f))
            views.append(View(z['rgb'], z['depth'].astype(np.float32), z['K'], z['T_map_cam'], f))
    return views


def view_points(view, stride=2, max_range=MAX_RANGE, with_index=False):
    d = view.depth[::stride, ::stride].astype(np.float64)
    h, w = d.shape
    K = view.K
    v, u = np.mgrid[0:h, 0:w] * stride
    ok = np.isfinite(d) & (d > 0.1) & (d < max_range)
    d = np.where(ok, d, np.nan)
    P = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], -1)
    R, t = view.T_map_cam[:3, :3], view.T_map_cam[:3, 3]
    P = P @ R.T + t
    n = np.full_like(P, np.nan)
    dx = P[1:-1, 2:] - P[1:-1, :-2]
    dy = P[2:, 1:-1] - P[:-2, 1:-1]
    c = np.cross(dx, dy)
    norm = np.linalg.norm(c, axis=-1, keepdims=True)
    c = c / np.where(norm > 0, norm, np.nan)
    lim = 0.03 * stride * d[1:-1, 1:-1] + 0.01
    edge = (np.linalg.norm(dx, axis=-1) > lim) | (np.linalg.norm(dy, axis=-1) > lim)
    c[edge] = np.nan
    to_cam = t - P[1:-1, 1:-1]
    c[np.sum(c * to_cam, -1) < 0] *= -1
    n[1:-1, 1:-1] = c
    P, n = P.reshape(-1, 3), n.reshape(-1, 3)
    keep = np.isfinite(P).all(1)
    idx = np.flatnonzero(keep)
    P, n = P[keep], n[keep]
    far = np.hypot(P[:, 0] - t[0], P[:, 1] - t[1]) > ROBOT_RADIUS
    if with_index:
        return P[far], n[far], idx[far]
    return P[far], n[far]


def calibrated(views):
    # Correct depth camera focal scale and z-offset using floor planes across views
    def fit_floor(view, scale=1.0):
        K = view.K.copy()
        K[0, 0] *= scale
        K[1, 1] *= scale
        P, n = view_points(View(view.rgb, view.depth, K, view.T_map_cam, view.name), stride=4, max_range=6.0)
        C = view.T_map_cam[:3, 3]
        Q = P[np.isfinite(n[:, 2]) & (n[:, 2] > 0.9) & (np.abs(P[:, 2]) < 0.12)]
        if len(Q) < 300:
            return None
        A = np.c_[Q[:, 0] - C[0], Q[:, 1] - C[1], np.ones(len(Q))]
        p = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
        return math.hypot(p[0], p[1]), float(p[2])

    floor_views = [v for v in views if fit_floor(v) is not None]
    if len(floor_views) < 8:
        return list(views)
    sample = floor_views[::max(1, len(floor_views) // 60)]
    scales = np.arange(0.95, 1.0601, 0.004)
    slopes = []
    for sc in scales:
        vals = []
        for v in sample:
            res = fit_floor(v, sc)
            if res is not None:
                vals.append(res[0])
        slopes.append(float(np.mean(vals)))
    slopes = np.array(slopes)
    best_scale = float(scales[int(np.argmin(slopes))])
    i1 = int(np.argmin(np.abs(scales - 1.0)))

    rows, cs = [], []
    for v in sample:
        res = fit_floor(v, best_scale)
        if res is not None:
            rows.append(v.T_map_cam[2, :3])
            cs.append(res[1])
    offset = np.linalg.lstsq(np.array(rows), -np.array(cs), rcond=1e-2)[0]
    if slopes[i1] - slopes.min() <= 0.002 and np.linalg.norm(offset) <= 0.005:
        return list(views)

    M = np.eye(4)
    M[:3, 3] = offset
    out = []
    for v in views:
        K = v.K.copy()
        K[0, 0] *= best_scale
        K[1, 1] *= best_scale
        out.append(View(v.rgb, v.depth, K, v.T_map_cam @ M, v.name))
    return out


def _reduce(keys, weights):
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    return uk, np.stack([np.bincount(inv, weights=weights[:, i], minlength=len(uk))
                         for i in range(weights.shape[1])], 1)


class Cloud:

    def __init__(self):
        self._top, self._full = [], []
        self._top_cache = None

    def add(self, P, n, rgb=None):
        up = np.isfinite(n[:, 2]) & (n[:, 2] > 0.95) & (P[:, 2] > MIN_Z) & (P[:, 2] < MAX_Z)
        Q = P[up]
        keys = np.stack([np.floor(Q[:, 0] / VOXEL), np.floor(Q[:, 1] / VOXEL), np.floor(Q[:, 2] / ZBIN)], 1)
        col = np.asarray(rgb, np.float64)[up] if rgb is not None else np.full((len(Q), 3), np.nan)
        known = np.isfinite(col).all(1).astype(np.float64)[:, None]
        self._top.append(_reduce(keys.astype(np.int64),
                                 np.hstack([np.ones((len(Q), 1)), Q[:, 2:3], known, np.nan_to_num(col) * known])))
        self._top_cache = None
        sel = (P[:, 2] > 0.05) & (P[:, 2] < 1.2)
        Q, m = P[sel], np.nan_to_num(n[sel])
        self._full.append(_reduce(np.floor(Q / 0.01).astype(np.int64), np.hstack([np.ones((len(Q), 1)), m, Q])))

    def _merged_tops(self):
        if self._top_cache is None:
            if not self._top:
                self._top_cache = (np.zeros((0, 3), np.int64), np.zeros((0, 6)))
            else:
                self._top_cache = _reduce(np.vstack([p[0] for p in self._top]),
                                          np.vstack([p[1] for p in self._top]))
        return self._top_cache

    def tops(self):
        k, v = self._merged_tops()
        if len(k) == 0:
            return k, np.zeros(0), np.zeros(0)
        return k, v[:, 0], v[:, 1] / v[:, 0]

    def top_colors(self):
        k, v = self._merged_tops()
        if len(k) == 0:
            return k, np.zeros((0, 3))
        with np.errstate(invalid='ignore', divide='ignore'):
            return k, v[:, 3:6] / v[:, 2:3]

    def full_array(self):
        if not self._full:
            return np.zeros((0, 7))
        k, v = _reduce(np.vstack([p[0] for p in self._full]), np.vstack([p[1] for p in self._full]))
        if len(k) == 0:
            return np.zeros((0, 7))
        return np.hstack([v[:, 4:7] / v[:, :1], v[:, :1], v[:, 1:4] / v[:, :1]])


def ransac_plane(xyz, iters=200, tol=0.012, seed=0):
    rng = np.random.default_rng(seed)
    n = len(xyz)
    A = np.c_[xyz[:, 0], xyz[:, 1], np.ones(n)]
    if n < 3:
        c = float(np.median(xyz[:, 2])) if n else 0.0
        return 0.0, 0.0, c, np.ones(n, bool)
    best, best_in = None, None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            p = np.linalg.solve(A[idx], xyz[idx, 2])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(A @ p - xyz[:, 2]) < tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = p, inl
    if best is None:
        return 0.0, 0.0, float(np.median(xyz[:, 2])), np.ones(n, bool)
    p = np.linalg.lstsq(A[best_in], xyz[best_in, 2], rcond=None)[0]
    return float(p[0]), float(p[1]), float(p[2]), np.abs(A @ p - xyz[:, 2]) < tol


def largest_rectangle(mask):
    h, w = mask.shape
    heights = np.zeros(w, int)
    best = (0, (0, 0, 0, 0))
    for r in range(h):
        heights = np.where(mask[r], heights + 1, 0)
        stack = []
        for c in range(w + 1):
            hc = heights[c] if c < w else 0
            start = c
            while stack and stack[-1][1] >= hc:
                s, hs = stack.pop()
                area = hs * (c - s)
                if area > best[0]:
                    best = (area, (r - hs + 1, r + 1, s, c))
                start = s
            stack.append((start, hc))
    return best[1], best[0]


def orientation(xy, cell=VOXEL):
    from scipy import ndimage
    lo = xy.min(0)
    ij = np.round((xy - lo) / cell).astype(int)
    mask = np.zeros(ij.max(0) + 7, float)
    mask[ij[:, 0] + 3, ij[:, 1] + 3] = 1.0
    mask = ndimage.gaussian_filter(mask, 1.0)
    gx, gy = ndimage.sobel(mask, 0), ndimage.sobel(mask, 1)
    mag = np.hypot(gx, gy).ravel()
    ang = np.mod(np.arctan2(gy, gx).ravel(), math.pi / 2)
    hist, edges = np.histogram(ang, bins=360, range=(0, math.pi / 2), weights=mag)
    hist = ndimage.gaussian_filter1d(hist, 4, mode='wrap')
    k = int(np.argmax(hist))
    return float((edges[k] + edges[k + 1]) / 2)


def grow(mask, r0, r1, c0, c1, min_share=0.7):
    h, w = mask.shape
    changed = r1 > r0 and c1 > c0
    while changed:
        changed = False
        if r0 > 0 and mask[r0 - 1, c0:c1].mean() >= min_share:
            r0 -= 1
            changed = True
        if r1 < h and mask[r1, c0:c1].mean() >= min_share:
            r1 += 1
            changed = True
        if c0 > 0 and mask[r0:r1, c0 - 1].mean() >= min_share:
            c0 -= 1
            changed = True
        if c1 < w and mask[r0:r1, c1].mean() >= min_share:
            c1 += 1
            changed = True
    return r0, r1, c0, c1


def rectangles(xy, cell=VOXEL, min_side=0.25, min_area=0.08, max_parts=6):
    from scipy import ndimage
    if len(xy) < 10:
        return []
    th = orientation(xy, cell)
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, s], [-s, c]])
    uv = xy @ R.T
    lo = uv.min(0)
    ij = np.round((uv - lo) / cell).astype(int)
    mask = np.zeros(ij.max(0) + 1, bool)
    mask[ij[:, 0], ij[:, 1]] = True
    obs = mask.copy()
    k = int(round(0.15 / cell))
    padded = np.pad(mask, k)
    closed = ndimage.binary_closing(padded, np.ones((3, 3), bool), iterations=k)
    mask = ndimage.binary_fill_holes(closed[k:-k, k:-k] | obs)
    out = []
    for _ in range(max_parts):
        (r0, r1, c0, c1), _ = largest_rectangle(mask)
        r0, r1, c0, c1 = grow(mask, r0, r1, c0, c1)
        su, sv = (r1 - r0) * cell, (c1 - c0) * cell
        if min(su, sv) < min_side or su * sv < min_area:
            break
        mask[r0:r1, c0:c1] = False
        center = R.T @ (lo + np.array([(r0 + r1) / 2, (c0 + c1) / 2]) * cell)
        inside = int(obs[r0:r1, c0:c1].sum())
        if su >= sv:
            yaw, long_, short = th, su, sv
        else:
            yaw, long_, short = th + math.pi / 2, sv, su
        out.append((center, _wrap(yaw), long_, short, inside))
    return out


def rect_corners(cx, cy, yaw, long_, short):
    from .kb import rectangle
    return [[round(x, 3), round(y, 3)] for x, y in rectangle(cx, cy, long_, short, yaw)]


def find_surfaces(tops, min_count=2, min_area=0.08):
    from scipy import ndimage
    keys, counts, zmean = tops
    keep = counts >= min_count
    keys, zmean = keys[keep], zmean[keep]
    if len(keys) == 0:
        return []
    lo = keys.min(0)
    idx = keys - lo
    grid = np.zeros(idx.max(0) + 1, bool)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    labels, n = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    lab = labels[idx[:, 0], idx[:, 1], idx[:, 2]]
    out = []
    for k in range(1, n + 1):
        sel = lab == k
        if sel.sum() * VOXEL * VOXEL < min_area:
            continue
        xyz = np.c_[(keys[sel, :2] + 0.5) * VOXEL, zmean[sel]]
        a, b, c, inl = ransac_plane(xyz)
        tilt = math.degrees(math.atan(math.hypot(a, b)))
        xyz = xyz[inl]
        xy = (np.unique(np.floor(xyz[:, :2] / VOXEL).astype(int), axis=0) + 0.5) * VOXEL
        for center, yaw, long_, short, inside in rectangles(xy):
            top = a * center[0] + b * center[1] + c
            fill = inside * VOXEL * VOXEL / (long_ * short)
            out.append(Surface(rect_corners(center[0], center[1], yaw, long_, short),
                               [round(float(center[0]), 3), round(float(center[1]), 3)], round(yaw, 3),
                               round(long_, 3), round(short, 3), round(float(top), 3), round(tilt, 2),
                               inside, round(fill, 2)))
    return out


def in_rect(xyz, center, yaw, long_, short, margin=0.0, z=None):
    c, sn = math.cos(yaw), math.sin(yaw)
    rel = xyz[:, :2] - np.asarray(center)
    u = rel @ np.array([c, sn])
    v = rel @ np.array([-sn, c])
    sel = (np.abs(u) <= long_ / 2 + margin) & (np.abs(v) <= short / 2 + margin)
    if z is not None:
        sel &= (xyz[:, 2] > z[0]) & (xyz[:, 2] < z[1])
    return sel


def _point_in_surface(xy, s, margin=0.10):
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    dx, dy = xy[0] - s.center[0], xy[1] - s.center[1]
    u = dx * c + dy * sn
    v = -dx * sn + dy * c
    return abs(u) <= s.long / 2 + margin and abs(v) <= s.short / 2 + margin


def _side_frames(s):
    pts = np.array(s.footprint)
    center = pts.mean(0)
    out = []
    for k in range(4):
        a, b = pts[k], pts[(k + 1) % 4]
        L = np.linalg.norm(b - a)
        along = (b - a) / L
        normal = np.array([along[1], -along[0]])
        if np.dot(normal, (a + b) / 2 - center) < 0:
            normal = -normal
        out.append(((a + b) / 2, along, normal, L / 2))
    return out


def _counter_fronts(surfaces):
    out = []
    for si, s in enumerate(surfaces):
        if s.type != 'counter':
            continue
        long_dir = np.array([math.cos(s.yaw), math.sin(s.yaw)])
        for mid, along, normal, half in _side_frames(s):
            if half < 0.2:
                continue
            depth = s.short if abs(np.dot(along, long_dir)) > 0.7 else s.long
            out.append({'mid': mid, 'along': along, 'normal': normal, 'half': half, 'top': s.top,
                        'depth': depth, 'counter': si})
    return out


def _front_planes(xyz, cnt, nrm, min_area=0.15):
    from scipy import ndimage
    vert = (np.abs(nrm[:, 2]) < 0.3) & (np.hypot(nrm[:, 0], nrm[:, 1]) > 0.8) & (xyz[:, 2] > 0.05)
    if not vert.any():
        return []
    az = np.arctan2(nrm[:, 1], nrm[:, 0])
    hist, edges = np.histogram(az[vert], bins=360, range=(-math.pi, math.pi), weights=cnt[vert])
    hist = ndimage.gaussian_filter1d(hist, 2, mode='wrap')
    used = np.zeros(360, bool)
    min_vox = min_area / 1e-4
    planes = []
    for k in np.argsort(-hist):
        if hist[k] < 0.02 * hist.sum():
            break
        if used[k]:
            continue
        used[np.arange(k - 20, k + 21) % 360] = True
        th = (edges[k] + edges[k + 1]) / 2
        diff = np.abs((az - th + math.pi) % (2 * math.pi) - math.pi)
        sel = vert & (diff < math.radians(8))
        n = np.average(nrm[sel, :2], axis=0, weights=cnt[sel])
        n /= np.linalg.norm(n)
        a = np.array([-n[1], n[0]])
        s = xyz[sel, :2] @ n
        t = xyz[sel, :2] @ a
        lo = math.floor(s.min() / 0.01)
        counts = np.bincount(np.floor(s / 0.01).astype(int) - lo)
        tri = np.convolve(counts, np.ones(3), 'same')
        for b in np.flatnonzero(tri >= min_vox):
            if tri[b] < tri[max(b - 1, 0):b + 2].max() or (b > 0 and tri[b - 1] == tri[b]):
                continue
            s0 = (b + lo + 0.5) * 0.01
            on = np.abs(s - s0) < 0.015
            ts = np.sort(t[on])
            cuts = np.flatnonzero(np.diff(ts) > 0.15)
            for p in np.split(ts, cuts + 1):
                if len(p) < min_vox / 2 or p[-1] - p[0] < 0.3:
                    continue
                mid = n * s0 + a * (p[0] + p[-1]) / 2
                planes.append((mid, a, n, (p[-1] - p[0]) / 2))
    return planes


def _wquantile(x, w, q):
    order = np.argsort(x)
    cum = np.cumsum(w[order])
    return float(x[order][min(int(np.searchsorted(cum, q * cum[-1])), len(x) - 1)])


def _outer_plane(d, w, edges, share=0.3):
    hist, _ = np.histogram(d, bins=edges, weights=w)
    j = int(np.flatnonzero(hist >= share * hist.max())[-1])
    m = (d >= edges[j] - 0.004) & (d < edges[j + 1] + 0.004)
    return float(np.average(d[m], weights=w[m]))


def _local_front(along_t, dist_d, z, cnt, body, half, default):
    n = int(2 * half / 0.05) + 1
    nz = int(math.ceil(1.25 / 0.05))
    out = np.full((n, nz), default)
    tb, db, zb, cb = along_t[body], dist_d[body], z[body], cnt[body]
    edges = np.arange(-0.25, 0.03, 0.005)
    order = np.argsort(tb)
    tb, db, zb, cb = tb[order], db[order], zb[order], cb[order]
    for k in range(n):
        tc = -half + (k + 0.5) * 0.05
        i0, i1 = np.searchsorted(tb, [tc - 0.15, tc + 0.15])
        if cb[i0:i1].sum() < 50:
            continue
        dd, zz, cc = db[i0:i1], zb[i0:i1], cb[i0:i1]
        out[k, :] = _outer_plane(dd, cc, edges)
        for j in range(nz):
            sel = np.abs(zz - (j + 0.5) * 0.05) < 0.12
            if cc[sel].sum() >= 30:
                out[k, j] = _outer_plane(dd[sel], cc[sel], edges)
    return out


def _panel_half_width(along_t, out_of, z, sel, tc, bottom, top, wt):
    h = top - bottom
    m = sel & (z > bottom + 0.01) & (z < top - 0.01) & (np.abs(along_t - tc) < 0.8)
    if m.sum() < 50 or h < 0.06:
        return None
    ti = np.floor((along_t[m] - tc + 0.8) / 0.01).astype(int)
    zi = np.clip(np.floor((z[m] - bottom) / 0.01).astype(int), 0, None)
    nt, nz = 161, zi.max() + 1
    flat = ti * nz + zi
    num = np.bincount(flat, minlength=nt * nz).reshape(nt, nz)
    tot = np.bincount(flat, weights=out_of[m], minlength=nt * nz).reshape(nt, nz)
    seen = num > 0
    rec = seen & (tot < -0.005 * np.maximum(num, 1))
    ns = seen.sum(1)
    col = (rec.sum(1) >= 0.15 * np.maximum(ns, 1)) & (ns >= 3)
    c = 80
    hidden = int(round(wt / 0.02)) + 2
    lo = hi = None
    for step in (-1, 1):
        k, last, miss = c, None, 0
        while 0 <= k < nt:
            if col[k]:
                last, miss = k, 0
            elif abs(k - c) > hidden:
                miss += 1
                if miss >= 2:
                    break
            k += step
        if last is None:
            return None
        if step < 0:
            lo = last
        else:
            hi = last
    if not (lo < c - wt / 0.02 and hi > c + wt / 0.02):
        return None
    rows = rec[lo:hi + 1].sum(0) >= 0.5 * np.maximum(seen[lo:hi + 1].sum(0), 1)
    rows &= seen[lo:hi + 1].sum(0) >= 3
    if not rows.any():
        return None
    r = np.flatnonzero(rows)
    panel_h = (r.max() - r.min() + 1) * 0.01
    frame = (h - panel_h) / 2
    center = (lo + hi + 1) / 2 * 0.01 - 0.8
    width = (hi - lo + 1) * 0.01 + 2 * frame
    if not (0.0 <= frame <= 0.15) or abs(center) > 0.05 or width < 2 * wt:
        return None
    return width / 2


def _vertical_seams(along_t, dist_d, z, facing, front_d, half, slab_bottom, handles):
    sel = facing & (np.abs(dist_d - front_d) < 0.04) & (z < slab_bottom - 0.02) & (z > 0.1)
    if sel.sum() == 0:
        return []
    ti = np.floor((along_t[sel] + half) / 0.01).astype(int)
    zi = np.floor(z[sel] / 0.01).astype(int)
    deep = (front_d - dist_d[sel]) > 0.008
    nt, nz = ti.max() + 1, zi.max() + 1
    seen = np.zeros((nt, nz), bool)
    gap = np.zeros((nt, nz), bool)
    seen[ti, zi] = True
    np.logical_or.at(gap, (ti, zi), deep)
    skip = np.zeros(nz, bool)
    for h in handles:
        lo, hi = int((h[2] - 0.05) / 0.01), int((h[2] + 0.05) / 0.01)
        skip[max(lo, 0):max(hi, 0)] = True
    rows = ~skip
    share = (gap[:, rows].sum(1)) / np.maximum(seen[:, rows].sum(1), 1)
    cols = np.where((share >= 0.6) & (seen[:, rows].sum(1) >= 5))[0]
    seams = []
    for c in cols:
        x = (c + 0.5) * 0.01 - half
        if seams and x - seams[-1][-1] < 0.025:
            seams[-1].append(x)
        else:
            seams.append([x])
    return [float(np.mean(s)) for s in seams]


def _learned_handle_kind(lc, front_types, kind, xyz, normal):
    n = np.array([normal[0], normal[1]])
    along = np.array([-n[1], n[0]])
    h = np.array(xyz[:2])

    def near_handle(pts):
        rel = pts[:, :2] - h
        return (np.abs(rel @ along) < 0.15) & (np.abs(rel @ n) < 0.08) & (np.abs(pts[:, 2] - xyz[2]) < 0.08)

    score, _ = lc.score(near_handle)
    if any(score[t] >= 0.05 for t in front_types):
        return 'drawer'
    return kind


def _find_front_handles(fr, along_t, dist_d, z, cnt, facing, near, out_of, zcap, min_points, taken, learned):
    from scipy import ndimage
    mid, along, normal, half = fr['mid'], fr['along'], fr['normal'], fr['half']
    hsel = near & (out_of > 0.012) & (out_of < 0.08) & (z < zcap) & (z > 0.05)
    if hsel.sum() < min_points:
        return [], []
    ti = np.floor((along_t[hsel] + half) / 0.01).astype(int)
    zi = np.floor(z[hsel] / 0.01).astype(int)
    grid = np.zeros((ti.max() + 2, zi.max() + 2), bool)
    grid[ti, zi] = True
    grown = ndimage.binary_dilation(grid, np.ones((5, 1), bool))
    lab, n_comp = ndimage.label(grown, structure=np.ones((3, 3), bool))

    found, knobs = [], []
    for k in range(1, n_comp + 1):
        comp_mask = (lab == k) & grid
        comp = np.argwhere(comp_mask)
        if len(comp) < min_points:
            continue
        handle_w = (comp[:, 0].max() - comp[:, 0].min() + 1) * 0.01
        handle_h = (comp[:, 1].max() - comp[:, 1].min() + 1) * 0.01
        in_comp = comp_mask[ti, zi]
        tc = float(np.mean(along_t[hsel][in_comp]))
        zc = float(np.mean(z[hsel][in_comp]))
        dc = float(np.mean(dist_d[hsel][in_comp]))
        hxy = mid + along * tc + normal * dc
        if handle_w <= 1.2 and handle_h <= 0.45:
            knobs.append((tc, zc, comp[:, 1].min() * 0.01))
        if any(_point_in_surface(hxy, s) for s in fr.get('soft', [])):
            continue
        if any(_point_in_surface(hxy, s) and zc > s.top - 0.10 for s in fr.get('tops', [])):
            continue
        if any(math.dist((hxy[0], hxy[1], zc), h) < 0.05 for h in taken):
            continue
        if handle_h >= 2 * handle_w and handle_h >= 0.06:
            kind = 'door'
        elif handle_w >= 0.06 and handle_w >= 2 * handle_h and handle_h <= 0.06:
            kind = 'drawer'
            t_lo = comp[:, 0].min() * 0.01 - half
            t_hi = (comp[:, 0].max() + 1) * 0.01 - half
            row = facing & (out_of < 0.012) & (out_of > -0.04) & (np.abs(z - zc) < 0.03)
            ends = [int((row & (along_t > t_hi + 0.01) & (along_t < t_hi + 0.08)).sum()),
                    int((row & (along_t < t_lo - 0.01) & (along_t > t_lo - 0.08)).sum())]
            span = facing & (along_t > t_lo) & (along_t < t_hi)
            zt, zb = comp[:, 1].max() * 0.01 + 0.01, comp[:, 1].min() * 0.01
            rings = [span & (z > zt + 0.01) & (z < zt + 0.05), span & (z < zb - 0.01) & (z > zb - 0.05)]
            flat = [int((r & (out_of < 0.012)).sum()) for r in rings]
            proud = [int((r & (out_of >= 0.012)).sum()) for r in rings]
            bar_out = _wquantile(out_of[hsel][in_comp], cnt[hsel][in_comp], 0.5)
            around = (facing & (out_of > -0.04) & (out_of < 0.08)
                      & (along_t > t_lo - 0.1) & (along_t < t_hi + 0.1) & (np.abs(z - zc) < 0.1)
                      & ~((along_t >= t_lo) & (along_t <= t_hi) & (np.abs(z - zc) <= handle_h / 2 + 0.01)))
            spread = _wquantile(out_of[around], cnt[around], 0.9) if around.sum() > 20 else 0.0
            if bar_out < 0.02 or bar_out < spread + 0.005:
                continue
            if min(ends) < 3 or any(p > f for p, f in zip(proud, flat)):
                kind = 'trim'
        else:
            continue
        if learned is not None:
            lc, front_types = learned
            kind = _learned_handle_kind(lc, front_types, kind, [float(hxy[0]), float(hxy[1]), zc], normal)
        found.append((kind, tc, zc, dc, handle_w, handle_h))
    for _, tc, zc, dc, _, _ in found:
        hxy = mid + along * tc + normal * dc
        taken.append((float(hxy[0]), float(hxy[1]), zc))
    return found, knobs


def _fit_front_drawers(fr, along_t, dist_d, z, facing, front_d, local, out_of, slab_bottom, found, knobs):
    mid, along, normal, half = fr['mid'], fr['along'], fr['normal'], fr['half']
    on_front = facing & (np.abs(out_of) < 0.01)
    bars = [f for f in found if f[0] == 'drawer']
    seams = _vertical_seams(along_t, dist_d, z, facing, front_d, half,
                            slab_bottom if slab_bottom is not None else 1.2, found)
    drawers = []
    zmax = float(z[on_front].max()) if on_front.any() else 0.0
    for _, tc, zc, dc, handle_w, handle_h in bars:
        hx, hy = mid + along * tc + normal * dc
        col = on_front & (np.abs(along_t - tc) < max(handle_w / 2, 0.1))
        base_z = float(np.percentile(z[col], 1)) if col.sum() > 20 else 0.05
        ceiling = slab_bottom
        if ceiling is None and col.sum() > 20:
            ceiling = float(np.percentile(z[col], 99))
            if ceiling > zmax - 0.03 and zmax > 1.1:
                ceiling = None
        options = []
        if ceiling is not None:
            above = [b[2] for b in bars if abs(b[1] - tc) < 0.05 and zc + 0.05 < b[2] < ceiling]
            if not above:
                top = ceiling
            else:
                z_above = min(above)
                col_bars = sorted([b[2] for b in bars if abs(b[1] - tc) < 0.05 and z_above - 1e-6 <= b[2] < ceiling],
                                  reverse=True)
                cur_top = ceiling
                top = 2 * z_above - cur_top
                for zb in col_bars:
                    bottom_b = 2 * zb - cur_top
                    if abs(zb - z_above) < 1e-6:
                        top = bottom_b
                        break
                    cur_top = bottom_b
            options.append((max(2 * zc - top, 0.0), top))
        below = sorted(b[2] for b in bars if abs(b[1] - tc) < 0.05 and b[2] < zc - 0.05)
        bottom = base_z
        for zb in below:
            bottom = 2 * zb - bottom
        options.append((bottom, 2 * zc - bottom))
        ok = [o for o in options if max(2 * handle_h, 0.12) <= o[1] - o[0] <= 0.45 and o[0] >= base_z - 0.03]
        if not ok:
            continue
        bottom, top = ok[0]
        if slab_bottom is None and base_z > 0.20:
            continue

        # Estimate drawer width from recessed panel, symmetric vertical seams, or neighboring handles
        half_w = _panel_half_width(along_t, out_of, z, on_front | (facing & (out_of < 0) & (out_of > -0.03)),
                                   tc, bottom, top, handle_w)
        if half_w is None:
            for x in sorted(seams, key=lambda x: abs(x - tc)):
                hw = abs(x - tc)
                if 1.5 * handle_w <= hw <= 0.6 and any(abs(abs(o - tc) - hw) < 0.03 and (o - tc) * (x - tc) < 0
                                                       for o in seams):
                    half_w = hw
                    break
        row = local[:, int(np.clip(zc / 0.05, 0, local.shape[1] - 1))]
        if half_w is None:
            k0 = int(np.clip((tc + half) / 0.05, 0, len(row) - 1))
            lo_idx = hi_idx = k0
            while lo_idx > 0 and abs(row[lo_idx - 1] - row[k0]) < 0.01:
                lo_idx -= 1
            while hi_idx < len(row) - 1 and abs(row[hi_idx + 1] - row[k0]) < 0.01:
                hi_idx += 1
            piece_lo, piece_hi = -half + lo_idx * 0.05, -half + (hi_idx + 1) * 0.05
            nb = [b[1] for b in found if abs(b[1] - tc) > handle_w / 2 and abs(b[2] - zc) < 0.05]
            half_w = min([abs(x - tc) / 2 for x in nb] + [tc - piece_lo, piece_hi - tc, 0.6])
        half_w = min(half_w, tc + half, half - tc)

        # Skip long upper bars with no handle below them (oven / dishwasher doors)
        if bottom > base_z + 0.08:
            under = [k for k in knobs if abs(k[0] - tc) <= max(half_w, handle_w / 2) + 0.05
                     and k[1] < bottom and k[2] > base_z + 0.03]
            if not under and handle_w >= 0.40:
                continue
        ahead = ((np.abs(along_t - tc) < handle_w / 2) & (out_of > 0.10) & (out_of < 0.40)
                 & (z > bottom + 0.02) & (z < top - 0.02))
        if ahead.sum() > 30:
            continue
        t0, t1 = tc - half_w, tc + half_w
        fd = float(np.interp(tc, -half + (np.arange(len(row)) + 0.5) * 0.05, row)) if fr['top'] is None else 0.0
        p0 = mid + along * t0 + normal * fd
        p1 = mid + along * t1 + normal * fd
        back = -normal * fr['depth']
        fp = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in (p0, p1, p1 + back, p0 + back)]
        drawers.append(Drawer([round(float(hx), 3), round(float(hy), 3), round(zc, 3)],
                              [round(float(normal[0]), 3), round(float(normal[1]), 3)],
                              [round(t0, 3), round(t1, 3), round(bottom, 3), round(top, 3)],
                              fp, [round(bottom + 0.06, 3), round(top - 0.03, 3)],
                              round(t1 - t0, 3), fr['counter']))
    return drawers


def find_drawers(surfaces, full, min_points=8, learned=None):
    if len(full) == 0:
        return []
    xyz, cnt, nrm = full[:, :3], full[:, 3], full[:, 4:7]
    fronts = _counter_fronts(surfaces)
    soft = [s for s in surfaces if s.type in ('bed', 'sofa')]
    for mid, along, normal, half in _front_planes(xyz, cnt, nrm):
        fronts.append({'mid': mid + 0.05 * normal, 'along': along, 'normal': normal, 'half': half, 'top': None,
                       'depth': 0.55, 'counter': -1, 'soft': soft, 'tops': surfaces})
    taken, drawers = [], []
    for fr in fronts:
        mid, along, normal, half = fr['mid'], fr['along'], fr['normal'], fr['half']
        rel = xyz[:, :2] - mid
        along_t = rel @ along
        dist_d = rel @ normal
        z = xyz[:, 2]
        ztop = fr['top'] - 0.01 if fr['top'] is not None else np.inf
        near = (np.abs(along_t) <= half) & (dist_d > -0.25) & (dist_d < 0.05) & (z < ztop)
        if near.sum() < 50:
            continue
        facing = near & (nrm @ np.r_[normal, 0.0] > 0.9)
        if fr['top'] is not None:
            slab = facing & (np.abs(dist_d) < 0.015) & (z > fr['top'] - 0.08)
            slab_bottom = float(np.percentile(z[slab], 2)) if slab.sum() > 20 else fr['top'] - 0.03
        else:
            slab_bottom = None
        zcap = slab_bottom - 0.02 if slab_bottom is not None else np.inf
        body = facing & (z < zcap) & (dist_d < 0.03)
        if cnt[body].sum() < 100:
            continue
        front_d = _outer_plane(dist_d[body], cnt[body], np.arange(-0.25, 0.03, 0.005))
        local = _local_front(along_t, dist_d, z, cnt, body, half, front_d)
        ki = np.clip(((along_t + half) / 0.05).astype(int), 0, local.shape[0] - 1)
        zi_loc = np.clip((z / 0.05).astype(int), 0, local.shape[1] - 1)
        out_of = dist_d - local[ki, zi_loc]
        found, knobs = _find_front_handles(fr, along_t, dist_d, z, cnt, facing, near, out_of, zcap,
                                           min_points, taken, learned)
        if found:
            drawers += _fit_front_drawers(fr, along_t, dist_d, z, facing, front_d, local, out_of,
                                          slab_bottom, found, knobs)
    return drawers


def find_sinks(surfaces, tops, full, min_count=2, learned=None):
    from scipy import ndimage
    keys, counts, zmean = tops
    if len(keys) == 0 or len(full) == 0:
        return []
    cxy = (keys[:, :2] + 0.5) * VOXEL
    fxyz, fn = full[:, :3], full[:, 6]
    sinks = []
    for si, s in enumerate(surfaces):
        if s.type != 'counter':
            continue
        c, sn = math.cos(s.yaw), math.sin(s.yaw)
        R = np.array([[c, sn], [-sn, c]])
        half = np.array([s.long, s.short]) / 2
        nu, nv = int(round(s.long / VOXEL)), int(round(s.short / VOXEL))
        uv = (cxy - s.center) @ R.T
        sel = (counts >= min_count) & (np.abs(zmean - s.top) < 0.03) & (np.abs(uv) < half).all(1)
        ij = np.clip(np.floor((uv[sel] + half) / VOXEL).astype(int), 0, [nu - 1, nv - 1])
        obs = np.zeros((nu, nv), bool)
        obs[ij[:, 0], ij[:, 1]] = True
        hole = ndimage.binary_opening(~obs, np.ones((3, 3), bool))
        lab, n = ndimage.label(hole)
        fuv = (fxyz[:, :2] - s.center) @ R.T
        for k in range(1, n + 1):
            comp = lab == k
            if comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any():
                continue
            (r0, r1, c0, c1), _ = largest_rectangle(comp)
            r0, r1, c0, c1 = grow(comp, r0, r1, c0, c1, min_share=0.6)
            su, sv = (r1 - r0) * VOXEL, (c1 - c0) * VOXEL
            if not (0.25 <= min(su, sv) and max(su, sv) <= 1.0):
                continue
            lo = np.array([r0, c0]) * VOXEL - half
            hi = np.array([r1, c1]) * VOXEL - half
            mid = R.T @ ((lo + hi) / 2) + s.center
            inner = (fuv > lo - 0.01).all(1) & (fuv < hi + 0.01).all(1) & (fxyz[:, 2] < s.top - 0.03)
            if learned is not None:
                lc, sink_types = learned
                long_, short = hi - lo
                score, _ = lc.score(lambda p: in_rect(p, mid, s.yaw, long_, short, 0.03, (s.top - 0.40, s.top + 0.10)))
                best = max(sink_types, key=lambda t: score[t]) if sink_types else None
                if best is None or score[best] < 0.05:
                    continue
            elif int(inner.sum()) < 20:
                continue
            basin = inner & (fxyz[:, 2] > s.top - 0.40)
            z = np.sort(fxyz[basin, 2]) if basin.any() else np.array([s.top - 0.18])
            floor = float(z[min(2, len(z) - 1)])
            up = basin & (fn > 0.9) & (fxyz[:, 2] < floor + 0.015)
            if up.sum() >= 5:
                floor = float(np.median(fxyz[up, 2]))
            else:
                floor = min(floor, s.top - 0.18)
            if not (0.06 <= s.top - floor <= 0.40):
                continue
            yaw, long_, short = (s.yaw, su, sv) if su >= sv else (s.yaw + math.pi / 2, sv, su)
            sinks.append(Sink(rect_corners(mid[0], mid[1], _wrap(yaw), long_, short),
                              [round(float(mid[0]), 3), round(float(mid[1]), 3)], round(_wrap(yaw), 3),
                              round(long_, 3), round(short, 3), round(s.top, 3), round(floor, 3), si))
    return sinks


def split_at_inserts(surfaces, top_colors, sinks=()):
    keys, rgb = top_colors
    if len(keys) == 0:
        return list(surfaces)
    cxy = (keys[:, :2] + 0.5) * VOXEL
    cz = (keys[:, 2] + 0.5) * ZBIN
    lum = rgb.mean(1)
    out = []
    for s in surfaces:
        if s.type != 'counter':
            out.append(s)
            continue
        along = np.array([math.cos(s.yaw), math.sin(s.yaw)])
        across = np.array([-along[1], along[0]])
        rel = cxy - s.center
        u, v = rel @ along, rel @ across
        sel = (np.abs(u) < s.long / 2) & (np.abs(v) < s.short / 2) & (np.abs(cz - s.top) < 0.03) & np.isfinite(lum)
        if sel.sum() < 20:
            out.append(s)
            continue
        ref = float(np.median(lum[sel]))
        dark = sel & (lum < 0.5 * ref)
        nb = int(math.ceil(s.long / VOXEL))
        bi = np.clip(((u + s.long / 2) / VOXEL).astype(int), 0, nb - 1)
        seen = np.bincount(bi[sel], minlength=nb)
        drk = np.bincount(bi[dark], minlength=nb)
        known = seen >= 0.25 * (s.short / VOXEL)
        dark_s = known & (drk >= 0.6 * np.maximum(seen, 1))
        light_s = known & ~dark_s
        band = dark_s.copy()
        for i in range(nb):
            if known[i]:
                continue
            lo = np.flatnonzero(known[:i])
            hi = np.flatnonzero(known[i + 1:])
            if lo.size and hi.size and dark_s[lo[-1]] and dark_s[i + 1 + hi[0]]:
                band[i] = True
        for i in range(1, nb - 1):
            if not band[i] and band[i - 1] and band[i + 1]:
                band[i] = True
        band &= ~light_s

        cuts = []
        i = 0
        while i < nb:
            if not band[i]:
                i += 1
                continue
            start = i
            while i < nb and band[i]:
                i += 1
            length = (i - start) * VOXEL
            if not (0.30 <= length <= 1.20):
                continue
            u0, u1 = -s.long / 2 + start * VOXEL, -s.long / 2 + i * VOXEL
            c = np.array(s.center) + along * (u0 + u1) / 2
            hu, hv = (u1 - u0) / 2, s.short / 2
            near_sink = False
            for sk in sinks:
                p = np.array(sk.footprint) - c
                pu, pv = p @ along, p @ across
                if pu.min() <= hu + 0.10 and pu.max() >= -hu - 0.10 and pv.min() <= hv + 0.10 and pv.max() >= -hv - 0.10:
                    near_sink = True
                    break
            if not near_sink:
                cuts.append((u0, u1))

        if not cuts:
            out.append(s)
            continue
        spans = []
        cur = -s.long / 2
        for u0, u1 in cuts:
            spans.append((cur, u0))
            cur = u1
        spans.append((cur, s.long / 2))
        for a0, a1 in spans:
            if a1 - a0 < 0.30:
                continue
            c = np.array(s.center) + along * (a0 + a1) / 2
            L = a1 - a0
            yaw, long_, short = (s.yaw, L, s.short) if L >= s.short else (s.yaw + math.pi / 2, s.short, L)
            yaw = _wrap(yaw)
            part = (np.abs(u - (a0 + a1) / 2) < L / 2) & sel
            out.append(Surface(rect_corners(c[0], c[1], yaw, long_, short),
                               [round(float(c[0]), 3), round(float(c[1]), 3)], round(yaw, 3),
                               round(long_, 3), round(short, 3), s.top, s.tilt_deg, int(part.sum()),
                               round(float(part.sum()) * VOXEL * VOXEL / (long_ * short), 2), s.type))
    return out


def has_backrest(s, full, min_share=0.6):
    if full is None or len(full) == 0:
        return False
    xyz = full[:, :3]
    along = np.array([math.cos(s.yaw), math.sin(s.yaw)])
    side = np.array([-along[1], along[0]])
    rel = xyz[:, :2] - np.array(s.center)
    t, d = rel @ along, rel @ side
    band = (xyz[:, 2] > s.top + 0.12) & (xyz[:, 2] < s.top + 0.45) & (np.abs(t) < s.long / 2)
    for sign in (1, -1):
        dd = sign * d - s.short / 2
        sel = band & (dd > -0.1) & (dd < 0.35)
        bins = np.unique(np.floor((t[sel] + s.long / 2) / 0.05))
        if len(bins) * 0.05 >= min_share * s.long:
            return True
    return False


def classify(s, full=None):
    for type_, top, short, long_ in TYPES:
        if top[0] <= s.top <= top[1] and short[0] <= s.short <= short[1] and long_[0] <= s.long <= long_[1]:
            if type_ == 'sofa' and not has_backrest(s, full):
                continue
            return type_
    return None


def _overlap(a, b):
    from .kb import point_in_polygon
    small, big = (a, b) if a.long * a.short <= b.long * b.short else (b, a)
    pts = np.array(small.footprint)
    ins = n = 0
    for u in np.linspace(0.1, 0.9, 5):
        for v in np.linspace(0.1, 0.9, 5):
            p = pts[0] + u * (pts[1] - pts[0]) + v * (pts[3] - pts[0])
            n += 1
            ins += point_in_polygon(p[0], p[1], big.footprint)
    return ins / n


def find_shelves(surfaces):
    narrow = [s for s in surfaces if s.type is None and s.short <= 0.50 and s.long >= 0.3]
    used, shelves = set(), []
    for i, s in enumerate(narrow):
        if i in used:
            continue
        group = [i]
        for j, o in enumerate(narrow):
            if j != i and j not in used and _overlap(s, o) > 0.6 and abs(o.top - s.top) > 0.1:
                group.append(j)
        levels = sorted({round(narrow[j].top, 1) for j in group})
        if len(levels) >= 2:
            used.update(group)
            widest = max((narrow[j] for j in group), key=lambda o: o.long * o.short)
            top = max(narrow[j].top for j in group)
            shelves.append(Surface(widest.footprint, widest.center, widest.yaw, widest.long, widest.short,
                                   round(top, 3), widest.tilt_deg, widest.cells, widest.fill, 'bookshelf'))
    return shelves, [narrow[j] for j in used]


def map_check(s, occupancy, near_free):
    if occupancy is None:
        return True
    pts = np.array(s.footprint)
    n = reach = free = 0
    h, w = near_free.shape
    for u in np.linspace(0.05, 0.95, 10):
        for v in np.linspace(0.05, 0.95, 10):
            p = pts[0] + u * (pts[1] - pts[0]) + v * (pts[3] - pts[0])
            c, r = occupancy.cell(*p)
            n += 1
            if 0 <= r < h and 0 <= c < w:
                reach += near_free[r, c]
                free += occupancy.free[r, c]
    return reach / n >= 0.5 and not (s.type == 'counter' and free / n > 0.8)


def _frame_extent(s, th):
    c, sn = math.cos(th), math.sin(th)
    uv = np.array(s.footprint) @ np.array([[c, -sn], [sn, c]])
    return uv.min(0), uv.max(0)


def _union_box(a, b, th):
    la, ha = _frame_extent(a, th)
    lb, hb = _frame_extent(b, th)
    lo, hi = np.minimum(la, lb), np.maximum(ha, hb)
    L, S = hi - lo
    c, sn = math.cos(th), math.sin(th)
    center = np.array([[c, -sn], [sn, c]]) @ ((lo + hi) / 2)
    if L < S:
        th, L, S = th + math.pi / 2, S, L
    return center, _wrap(th), float(L), float(S)


def merge_adjacent(surfaces, max_gap=0.15, min_fill=0.8):
    out = list(surfaces)
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if abs(a.top - b.top) > 0.03:
                    continue
                if abs((a.yaw - b.yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4) > math.radians(5):
                    continue
                th = a.yaw if a.long * a.short >= b.long * b.short else b.yaw
                la, ha = _frame_extent(a, th)
                lb, hb = _frame_extent(b, th)
                gap = np.maximum(0, np.maximum(lb - ha, la - hb)).max()
                lo, hi = np.minimum(la, lb), np.maximum(ha, hb)
                L, S = hi - lo
                inter = np.prod(np.maximum(0, np.minimum(ha, hb) - np.maximum(la, lb)))
                fill = (a.long * a.short + b.long * b.short - inter) / (L * S)
                if gap > max_gap or fill < min_fill:
                    continue
                center, th, L, S = _union_box(a, b, th)
                cells = a.cells + b.cells
                merged = Surface(rect_corners(center[0], center[1], th, L, S),
                                 [round(float(center[0]), 3), round(float(center[1]), 3)], round(th, 3),
                                 round(L, 3), round(S, 3),
                                 round((a.top * a.cells + b.top * b.cells) / max(cells, 1), 3),
                                 max(a.tilt_deg, b.tilt_deg), cells, round(cells * VOXEL * VOXEL / (L * S), 2))
                out = [o for k, o in enumerate(out) if k not in (i, j)] + [merged]
                changed = True
                break
            if changed:
                break
    return out


def classify_learned(s, lc, types):
    score, _ = lc.score(lambda p: in_rect(p, s.center, s.yaw, s.long, s.short, -0.02, (s.top - 0.05, s.top + 0.05)))
    ranked = sorted(score.items(), key=lambda kv: -kv[1])
    voted = ranked[0][0] if ranked and ranked[0][1] >= 0.005 else None

    cand = {}
    for t, v in score.items():
        spec = types[t]
        if spec.get('role') != 'surface':
            continue
        ok = True
        for key, val in (('top', s.top), ('short', s.short), ('long', s.long)):
            r = spec.get(key)
            if r is not None and not (r[0] <= val <= r[1]):
                ok = False
                break
        if ok:
            cand[t] = v

    # Roll up votes from broader size-rejected types (e.g. 'table' -> 'side table')
    for t in cand:
        t_prompts = [q.lower() for q in types[t].get('prompts', [])]
        for p, spec in types.items():
            if p == t or p in cand or spec.get('role') != 'surface':
                continue
            matched = False
            for q in t_prompts:
                for name in spec.get('prompts', []):
                    if q.endswith(' ' + name.lower()):
                        matched = True
                        break
                if matched:
                    break
            if matched:
                cand[t] += score.get(p, 0.0)
    if not cand:
        return None, voted
    best = max(cand, key=cand.get)
    return (best if cand[best] >= 0.005 else None), voted


def merge_parts(surfaces, types):
    out = list(surfaces)
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                t = a.type or b.type
                if t is None or abs(a.top - b.top) < 0.05:
                    continue
                la, ha = _frame_extent(a, a.yaw)
                lb, hb = _frame_extent(b, a.yaw)
                if float(np.maximum(0, np.maximum(lb - ha, la - hb)).max()) > 0.10:
                    continue
                if (a.type or a.voted) != t or (b.type or b.voted) != t:
                    continue
                big = a if a.long * a.short >= b.long * b.short else b
                center, th, L, S = _union_box(a, b, big.yaw)
                highest = types.get(t, {}).get('parts') == 'highest'
                typed = [x for x in (a, b) if x.type]
                top = max(x.top for x in typed) if highest else max(typed, key=lambda x: x.long * x.short).top
                cells = a.cells + b.cells
                merged = Surface(rect_corners(center[0], center[1], th, L, S),
                                 [round(float(center[0]), 3), round(float(center[1]), 3)], round(th, 3),
                                 round(L, 3), round(S, 3), round(top, 3), big.tilt_deg,
                                 cells, round(cells * VOXEL * VOXEL / (L * S), 2), t)
                out = [o for k, o in enumerate(out) if k not in (i, j)] + [merged]
                changed = True
                break
            if changed:
                break
    return out


def detect(views, occupancy=None, stride=2, labels='geometry', labeler=None):
    if labels not in ('geometry', 'learned'):
        raise ValueError("labels must be 'geometry' or 'learned'")
    views = calibrated(views)
    cloud = Cloud()
    lc = None
    step_k = 1
    if labels == 'learned':
        from .furniture_ov import LABEL_STRIDE, LabelCloud, Labeler
        if stride % LABEL_STRIDE:
            raise ValueError('stride must be a multiple of %d for learned labels' % LABEL_STRIDE)
        if labeler is None:
            labeler = Labeler()
        step_k = stride // LABEL_STRIDE
        lc = LabelCloud(labeler.type_names)

    for v in views:
        P, n, idx = view_points(v, stride, with_index=True)
        rgb = v.rgb[::stride, ::stride]
        cols = rgb.reshape(-1, rgb.shape[2])[idx, :3] if (rgb.ndim == 3 and rgb.shape[:2] == v.depth[::stride, ::stride].shape) else None
        cloud.add(P, n, cols)
        if lc is not None:
            votes = labeler.label(v)[:, ::step_k, ::step_k].astype(np.float32)
            lc.add(P, votes.reshape(len(votes), -1)[:, idx].T)

    tops = cloud.tops()
    raw = merge_adjacent(find_surfaces(tops))
    full = cloud.full_array()
    drawer_learned = sink_learned = None
    if lc is not None:
        for s in raw:
            s.type, s.voted = classify_learned(s, lc, labeler.types)
        raw = merge_parts(raw, labeler.types)
        shelves, shelf_parts = [], []
        front_types = [t for t, v in labeler.types.items() if v.get('role') == 'front']
        sink_types = [t for t, v in labeler.types.items() if v.get('role') == 'container']
        drawer_learned = (lc, front_types)
        sink_learned = (lc, sink_types)
    else:
        for s in raw:
            s.type = classify(s, full)
        shelves, shelf_parts = find_shelves(raw)

    near_free = None
    if occupancy is not None:
        from scipy import ndimage
        near_free = ndimage.distance_transform_edt(~occupancy.free) * occupancy.resolution <= 1.0
    kept = [s for s in raw if s.type and not any(s is p for p in shelf_parts)]
    surfaces = [s for s in kept + shelves if map_check(s, occupancy, near_free)]
    pre_sinks = find_sinks(surfaces, tops, full, learned=sink_learned)
    surfaces = split_at_inserts(surfaces, cloud.top_colors(), pre_sinks)
    surfaces.sort(key=lambda s: (ORDER.index(s.type) if s.type in ORDER else len(ORDER), s.type,
                                 round(s.center[0], 1), round(s.center[1], 1)))
    drawers = find_drawers(surfaces, full, learned=drawer_learned)
    drawers.sort(key=lambda d: (d.counter, round(d.handle[0], 2), round(d.handle[1], 2), -d.handle[2]))
    sinks = find_sinks(surfaces, tops, full, learned=sink_learned)
    sinks.sort(key=lambda sk: (sk.counter, round(sk.center[0], 1), round(sk.center[1], 1)))
    return surfaces, drawers, sinks


def build_from_views(views, occupancy=None, rooms=None, min_handle_z=0.45, items=None, labels='geometry', labeler=None):
    from .kb import KnowledgeBase
    from .waypoints import make_waypoints
    surfaces, drawers, sinks = detect(views, occupancy, labels=labels, labeler=labeler)
    kb = KnowledgeBase()
    kb.rooms = dict(rooms or {})
    for s in surfaces:
        kb.add_furniture(s.type, s.footprint, s.top, label_source='detector')
    for sk in sinks:
        kb.add_furniture('sink', sk.footprint, sk.floor, state='open', height_range=[sk.floor, sk.rim],
                         label_source='detector')
    for d in drawers:
        if d.handle[2] < min_handle_z:
            continue
        kb.add_furniture('drawer', d.footprint, d.height_range[0], state='closed', height_range=d.height_range,
                         label_source='detector', handle=d.handle, pull=d.pull)
    make_waypoints(kb, occupancy)
    for f in kb.furniture.values():
        if f.type != 'drawer':
            continue
        hx, hy, _ = f.handle
        px, py = f.pull
        x, y = hx + px * DRAWER_STANDOFF, hy + py * DRAWER_STANDOFF
        yaw = _wrap(math.atan2(-py, -px) + math.pi / 2)
        if occupancy is not None and not occupancy.is_clear(x, y, 0.18):
            continue
        kb.add_waypoint(round(x, 3), round(y, 3), round(yaw, 3), [f.id], id_='wp_%s_1' % f.id)
    for t in (ITEM_TYPES if items is None else items):
        kb.add_item(t)
    return kb


def main():
    import rclpy
    from rclpy.node import Node
    from .waypoints import OccupancyMap
    rclpy.init()
    node = Node('detect_furniture')
    node.declare_parameter('views', [os.path.expanduser('~/cs685_views_survey')])
    node.declare_parameter('map', '')
    node.declare_parameter('out', 'detected_house_kb.json')
    node.declare_parameter('min_handle_z', 0.45)
    node.declare_parameter('labels', 'geometry')
    views = []
    for d in node.get_parameter('views').value:
        views += load_views(os.path.expanduser(d))
    map_path = node.get_parameter('map').value
    occ = OccupancyMap(map_path) if map_path else None
    kb = build_from_views(views, occ, min_handle_z=node.get_parameter('min_handle_z').value,
                          labels=node.get_parameter('labels').value)
    out = node.get_parameter('out').value
    kb.save(out)
    counts = {}
    for f in kb.furniture.values():
        counts[f.type] = counts.get(f.type, 0) + 1
    node.get_logger().info('%d views -> %s, %d waypoints -> %s' % (len(views), counts, len(kb.waypoints), out))
    rclpy.shutdown()
