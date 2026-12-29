import math

import numpy as np


def quat_to_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotate_about(point, pivot, axis, angle):
    p = np.asarray(point, float) - np.asarray(pivot, float)
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    c, s = math.cos(angle), math.sin(angle)
    rotated = p * c + np.cross(k, p) * s + k * np.dot(k, p) * (1 - c)
    return rotated + np.asarray(pivot, float)


def wrist_yaw_for_shift(grasp, pivot, axis, dx, limit=0.45, tol=1e-4):
    def shift(a):
        return rotate_about(grasp, pivot, axis, a)[0] - grasp[0] - dx
    lo, hi = -limit, limit
    f_lo, f_hi = shift(lo), shift(hi)
    if f_lo * f_hi > 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        f_mid = shift(mid)
        if abs(f_mid) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


# Gripper housing offset behind and below the grasp point when level
BODY_BEHIND, BODY_BELOW = 0.129, 0.045
BODY_CLEARANCE = 0.01
PAD_ABOVE_SURFACE = 0.035
PAD_BELOW_TOP = 0.025
PITCH_MARGIN = 0.15
MAX_PITCH = 0.6


def min_pitch_down(grasp_z, obstacle_z):
    need = obstacle_z + BODY_CLEARANCE - grasp_z
    if -BODY_BELOW >= need:
        return 0.0
    for i in range(1, 157):
        a = i * 0.01
        if -BODY_BELOW * math.cos(a) + BODY_BEHIND * math.sin(a) >= need:
            return a
    return None


def grasp_plan(center_z, top_z, surface_z, obstacle_z=None):
    obstacle_z = surface_z if obstacle_z is None else max(obstacle_z, surface_z)
    lo = surface_z + PAD_ABOVE_SURFACE
    hi = max(lo, top_z - PAD_BELOW_TOP)
    z = min(max(center_z, lo), hi)
    best = None
    while True:
        need = min_pitch_down(z, obstacle_z)
        if need is not None:
            pitch = 0.0 if need == 0.0 else min(need + PITCH_MARGIN, MAX_PITCH)
            if best is None or pitch < best[1]:
                best = (z, pitch)
            if need + PITCH_MARGIN <= MAX_PITCH or need == 0.0:
                return z, -pitch
        if z >= hi - 1e-9:
            break
        z = min(hi, z + 0.005)
    if best is None:
        return hi, -MAX_PITCH
    return best[0], -best[1]


# Lowest hand/arm height per downward pitch: (behind_from, behind_to, min_z)
HAND_PROFILE = {
    0.00: [(-0.01, 0.04, -0.020), (0.04, 0.12, -0.013), (0.12, 0.24, -0.051), (0.24, 0.30, -0.035),
           (0.30, 0.39, 0.023), (0.39, math.inf, 0.064)],
    0.15: [(-0.02, 0.04, -0.021), (0.04, 0.10, -0.010), (0.10, 0.24, -0.031), (0.24, 0.30, 0.006),
           (0.30, 0.38, 0.063), (0.38, math.inf, 0.104)],
    0.31: [(-0.02, 0.05, -0.021), (0.05, 0.24, -0.009), (0.24, 0.29, 0.043), (0.29, 0.37, 0.104),
           (0.37, math.inf, 0.145)],
    0.45: [(-0.02, 0.05, -0.021), (0.05, 0.19, -0.008), (0.19, 0.23, 0.011), (0.23, 0.28, 0.074),
           (0.28, 0.35, 0.137), (0.35, math.inf, 0.179)],
    0.60: [(-0.02, 0.05, -0.021), (0.05, 0.18, -0.007), (0.18, 0.22, 0.032), (0.22, 0.26, 0.106),
           (0.26, 0.33, 0.170), (0.33, math.inf, 0.212)],
}


def hand_low(pitch_down, behind_from, behind_to):
    pitches = sorted(HAND_PROFILE)
    p = min(max(pitch_down, pitches[0]), pitches[-1])
    near = []
    for i, q in enumerate(pitches):
        if abs(q - p) < 1e-6:
            near = [q]
            break
        if q > p:
            near = [pitches[i - 1], q]
            break
    low = math.inf
    for q in near:
        for a, b, z in HAND_PROFILE[q]:
            if a < behind_to and b > behind_from:
                low = min(low, z)
    return low


def release_grasp_z(pitch_down, floor_z, held_above_bottom, front_behind, front_top, gap=0.01):
    lowest = floor_z + gap + held_above_bottom
    over_front = front_top + BODY_CLEARANCE - hand_low(pitch_down, *front_behind)
    z = max(lowest, over_front)
    return z, z - held_above_bottom - floor_z


ITEM_GAP = 0.02


def measure_item(points_base, surface_z, min_points=30):
    p = np.asarray(points_base, float)
    if p.ndim != 2 or len(p) == 0:
        return None
    p = p[p[:, 2] > surface_z + 0.005]
    if len(p) < min_points:
        return None
    # Cut off background points at the first gap behind the front face.
    ys = np.sort(p[:, 1])[::-1]
    front = np.percentile(p[:, 1], 98)
    ys = ys[ys <= front + 1e-9]
    gaps = np.nonzero(-np.diff(ys) > ITEM_GAP)[0]
    if len(gaps):
        p = p[p[:, 1] > ys[gaps[0]] - ITEM_GAP / 2]
        if len(p) < min_points:
            return None
    x_lo, x_hi = np.percentile(p[:, 0], [2, 98])
    y_lo, y_hi = np.percentile(p[:, 1], [2, 98])
    width = float(x_hi - x_lo)
    depth = max(width, float(y_hi - y_lo))
    return {
        'center_x': float((x_lo + x_hi) / 2),
        'center_y': float(y_hi - depth / 2),
        'front_y': float(y_hi),
        'width': width,
        'depth': depth,
        'top': float(np.percentile(p[:, 2], 98)),
    }


def grasp_past_center(pitch_down):
    # Closing pulls the pads back toward the wrist, while steeper approaches need palm clearance.
    return float(np.interp(abs(pitch_down), (0.0, 0.31, 0.60), (0.025, 0.015, 0.0)))


HANDLE_MAX_FIX_XY = 0.08
HANDLE_MAX_FIX_Z = 0.035
HANDLE_PROUD = (0.02, 0.08)
HANDLE_FACE_DEPTH = 0.004


def fit_handle(points_base, expected):
    p = np.asarray(points_base, float).reshape(-1, 3) - np.asarray(expected, float)
    a, d, z = p[:, 0], p[:, 1], p[:, 2]
    near = (np.abs(a) < 0.2) & (np.abs(z) < 0.09)
    band = near & (d > -0.13) & (d < 0.04)
    if band.sum() < 500:
        return None, 'only %d points around the handle' % band.sum()
    hist, edges = np.histogram(d[band], bins=34, range=(-0.13, 0.04))
    peak = edges[np.argmax(hist)] + 0.0025
    A = np.c_[a, z, np.ones(len(a))]
    on = band & (np.abs(d - peak) < 0.012)
    for tol in (0.008, 0.005):
        if on.sum() < 500:
            return None, 'no flat drawer front'
        plane = np.linalg.lstsq(A[on], d[on], rcond=None)[0]
        on = band & (np.abs(d - A @ plane) < tol)
    proud = d - A @ plane
    cand = near & (proud > HANDLE_PROUD[0]) & (proud < HANDLE_PROUD[1])
    if not cand.any():
        return None, 'nothing stands out of the front'
    rows = np.unique(np.floor(z[cand] / 0.005).astype(int))
    bars = []
    for run in np.split(rows, np.nonzero(np.diff(rows) > 2)[0] + 1):
        sel = cand & (z >= run[0] * 0.005) & (z < (run[-1] + 1) * 0.005)
        if sel.sum() < 100:
            continue
        a_lo, a_hi = np.percentile(a[sel], [0.5, 99.5])
        z_lo, z_hi = np.percentile(z[sel], [1, 99])
        if a_hi - a_lo < 0.06 or z_hi - z_lo > 0.04:
            continue
        zc = (z_lo + z_hi) / 2
        if abs(zc) <= 0.06:
            face = np.percentile(d[sel], 90)
            bars.append(np.array([(a_lo + a_hi) / 2, face - HANDLE_FACE_DEPTH, zc]))
    if len(bars) != 1:
        return None, '%d bars in the window' % len(bars)
    fix = bars[0]
    if abs(fix[0]) > HANDLE_MAX_FIX_XY or abs(fix[1]) > HANDLE_MAX_FIX_XY or abs(fix[2]) > HANDLE_MAX_FIX_Z:
        return None, 'correction (%.3f %.3f %.3f) is too large' % tuple(fix)
    return fix + np.asarray(expected, float), None
