import argparse
import json
import math
import os
import shlex
import subprocess
import sys

import numpy as np

from .nav_map import stamp

HEAD_PAN_RANGE = (-3.9, 1.5)
TILTS = (-0.35, -0.75)
SECTORS = 8

PKG_DIR = os.path.expanduser('~/ament_ws/src/cs685_project')
SETUP = 'source $HOME/ament_ws/install/setup.bash'
DEFAULT_START = {'start_x': '3.04', 'start_y': '-3.0', 'start_yaw': 'model'}


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def visible_cells(see_through, r, c, max_cells, n_rays=360):
    h, w = see_through.shape
    ang = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    steps = np.arange(0, max_cells, 0.5)
    rr = np.floor(r + 0.5 + np.outer(np.sin(ang), steps)).astype(int)
    cc = np.floor(c + 0.5 + np.outer(np.cos(ang), steps)).astype(int)
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    rr_c, cc_c = np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)
    blocked = ~see_through[rr_c, cc_c] | ~inside
    before = np.cumsum(blocked, axis=1) - blocked
    seen = (before == 0) & inside
    mask = np.zeros_like(see_through, dtype=bool)
    mask[rr_c[seen], cc_c[seen]] = True
    return mask


def _component_at(mask, r, c, structure):
    from scipy import ndimage
    labels, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return np.zeros_like(mask)
    h, w = mask.shape
    if 0 <= r < h and 0 <= c < w and labels[r, c]:
        return labels == labels[r, c]
    rs, cs = np.nonzero(labels)
    k = int(np.argmin((rs - r) ** 2 + (cs - c) ** 2))
    return labels == labels[rs[k], cs[k]]


def _geodesic(passable, sources):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    h, w = passable.shape
    idx = np.arange(h * w).reshape(h, w)
    edges = [
        (passable[:, :-1] & passable[:, 1:], idx[:, :-1], idx[:, 1:], 1.0),
        (passable[:-1, :] & passable[1:, :], idx[:-1, :], idx[1:, :], 1.0),
        (passable[:-1, :-1] & passable[1:, 1:], idx[:-1, :-1], idx[1:, 1:], math.sqrt(2)),
        (passable[:-1, 1:] & passable[1:, :-1], idx[:-1, 1:], idx[1:, :-1], math.sqrt(2)),
    ]
    rows, cols, wts = [], [], []
    for both, a, b, wt in edges:
        rows.append(a[both])
        cols.append(b[both])
        wts.append(np.full(int(both.sum()), wt))
    g = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w, h * w))
    return dijkstra(g.tocsr(), directed=False, indices=[r * w + c for r, c in sources])


def _block_best(mask, dist, step):
    h, w = mask.shape
    found = []
    for rb in range(0, h, step):
        for cb in range(0, w, step):
            block = np.where(mask[rb:rb + step, cb:cb + step], dist[rb:rb + step, cb:cb + step], -1.0)
            r, c = np.unravel_index(np.argmax(block), block.shape)
            if block[r, c] > 0:
                found.append((float(block[r, c]), rb + r, cb + c))
    return found


def tour_order(D):
    n = len(D)
    todo = [k for k in range(1, n) if np.isfinite(D[0, k])]
    order, here = [], 0
    while todo:
        k = min(todo, key=lambda idx: D[here, idx])
        todo.remove(k)
        order.append(k)
        here = k
    route = [0] + order
    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 1):
            for j in range(i + 1, len(route)):
                a, b, c = route[i - 1], route[i], route[j]
                d = route[j + 1] if j + 1 < len(route) else None
                old = D[a, b] + (D[c, d] if d is not None else 0.0)
                new = D[a, c] + (D[b, d] if d is not None else 0.0)
                if new < old - 1e-6:
                    route[i:j + 1] = route[i:j + 1][::-1]
                    improved = True
    return route[1:]


def viewpoints(occ, start):
    from scipy import ndimage
    spacing = 1.2
    clearance = 0.40
    pass_clearance = 0.25
    min_clearance = 0.30
    view_range = 3.0
    min_coverage = 0.97
    min_gain_m2 = 0.10
    max_extra = 40
    min_sector_cells = 8

    res = occ.resolution
    free = occ.free & ~occ.occupied
    dist = ndimage.distance_transform_edt(free) * res
    c0, r0 = occ.cell(start[0], start[1])
    eight = np.ones((3, 3), bool)
    reach = _component_at(dist >= pass_clearance, r0, c0, eight)
    if not reach.any():
        raise ValueError('no free space with %.2f m clearance in the map' % pass_clearance)
    house = _component_at(free, r0, c0, eight)
    targets = house | (occ.occupied & ndimage.binary_dilation(house, eight))
    n_targets = int(targets.sum())
    max_cells = view_range / res

    # Initial spread across open space
    good = reach & (dist >= clearance)
    h, w = free.shape
    found = _block_best(good, dist, max(1, int(round(spacing / res))))
    chosen = []
    for _, r, c in sorted(found, reverse=True):
        if all(math.hypot(r - pr, c - pc) * res >= 0.75 * spacing for pr, pc in chosen):
            chosen.append((r, c))
    seen = {}
    covered = np.zeros_like(free)
    for rc in chosen:
        seen[rc] = visible_cells(free, rc[0], rc[1], max_cells) & targets
        covered |= seen[rc]

    # Greedy fill for corners and narrow corridors missed by the grid
    pool = [(r, c) for _, r, c in _block_best(reach & (dist >= min_clearance), dist, max(1, int(round(0.3 / res))))
            if (r, c) not in chosen]
    pool_seen = {}
    min_gain = min_gain_m2 / res ** 2
    extra = 0
    while covered.sum() < min_coverage * n_targets and extra < max_extra and pool:
        best, gain = None, 0
        for p in pool:
            if p not in pool_seen:
                pool_seen[p] = visible_cells(free, p[0], p[1], max_cells) & targets
            g = int((pool_seen[p] & ~covered).sum())
            if g > gain:
                best, gain = p, g
        if best is None or gain < min_gain:
            break
        chosen.append(best)
        seen[best] = pool_seen.pop(best)
        pool.remove(best)
        covered |= seen[best]
        extra += 1

    # Order viewpoints into a short tour using geodesic map distances
    rs, cs = np.nonzero(reach)
    k0 = int(np.argmin((rs - r0) ** 2 + (cs - c0) ** 2))
    nodes = [(int(rs[k0]), int(cs[k0]))] + chosen
    path = _geodesic(reach, nodes) * res
    D = path[:, [r * w + c for r, c in nodes]]
    xy = [(occ.origin[0] + (c + 0.5) * res, occ.origin[1] + (r + 0.5) * res) for r, c in nodes]
    xy[0] = (start[0], start[1])
    order = tour_order(D)

    tour = []
    x, y, yaw = start
    for k in order:
        px, py = xy[k]
        if math.hypot(px - x, py - y) > 0.05:
            yaw = math.atan2(py - y, px - x)
        x, y = px, py
        tour.append(nodes[k] + (px, py, yaw))

    lo_pan, hi_pan = HEAD_PAN_RANGE
    out = []
    for n, (r, c, px, py, vyaw) in enumerate(tour):
        rs, cs = np.nonzero(seen[(r, c)])
        bearing = np.arctan2(rs - r, cs - c)
        sector = np.round(bearing / (2 * np.pi / SECTORS)).astype(int) % SECTORS
        counts = np.bincount(sector, minlength=SECTORS)
        looks = []
        for s in range(SECTORS):
            if counts[s] < min_sector_cells:
                continue
            p = _wrap(s * 2 * math.pi / SECTORS - vyaw)
            pan = None
            for q in (p, p - 2 * math.pi, p + 2 * math.pi):
                if lo_pan <= q <= hi_pan:
                    pan = round(q, 3)
                    break
            if pan is None:
                pan = round(lo_pan if abs(_wrap(p - lo_pan)) < abs(_wrap(p - hi_pan)) else hi_pan, 3)
            for tilt in TILTS:
                looks.append([pan, tilt])
        out.append({'id': 'vp_%03d' % n, 'x': round(px, 3), 'y': round(py, 3), 'yaw': round(vyaw, 3),
                    'clearance': round(float(dist[r, c]), 2), 'looks': looks})
    return {'viewpoints': out, 'coverage': round(float(covered.sum()) / max(1, n_targets), 4)}


def build_kb(outdir, labels='geometry'):
    from .furniture import build_from_views, load_views
    from .kb import centroid
    from .rooms import segment_and_label
    from .waypoints import OccupancyMap
    occ = OccupancyMap(os.path.join(outdir, 'map.yaml'))
    views = load_views(os.path.join(outdir, 'views'))
    if not views:
        raise RuntimeError('no views in %s/views' % outdir)
    kb = build_from_views(views, occ, rooms={}, labels=labels)
    try:
        rooms = segment_and_label(occ, kb)
    except Exception as e:
        print('rooms: segment_and_label failed (%r), falling back to single room' % e)
        rooms = None
    if not rooms:
        h, w = occ.free.shape
        x0, y0 = occ.origin[0], occ.origin[1]
        x1, y1 = x0 + w * occ.resolution, y0 + h * occ.resolution
        kb.rooms = {'house': [[float(x0), float(y0)], [float(x1), float(y0)],
                              [float(x1), float(y1)], [float(x0), float(y1)]]}
        for f in kb.furniture.values():
            f.room = kb.room_at(*centroid(f.footprint))
        rooms = kb.rooms
    kb.save(os.path.join(outdir, 'kb_furniture.json'))
    counts = {}
    for f in kb.furniture.values():
        counts[f.type] = counts.get(f.type, 0) + 1
    print('kb_furniture: %d views -> %s, %d waypoints, rooms=%s' % (
        len(views), counts, len(kb.waypoints), sorted(rooms)), flush=True)
    return kb


def start_pose(launch_args):
    a = dict(DEFAULT_START)
    for s in launch_args:
        k, _, v = s.partition(':=')
        a[k] = v
    yaw = math.pi / 2 if a['start_yaw'] == 'model' else float(a['start_yaw'])
    return float(a['start_x']), float(a['start_y']), yaw


def _run(cmd, log=None):
    print('$ ' + cmd + (' > ' + log if log else ''), flush=True)
    if log:
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, 'a') as f:
            return subprocess.call(['bash', '-c', cmd], stdout=f, stderr=subprocess.STDOUT)
    return subprocess.call(['bash', '-c', cmd])


def sim_up(mode, outdir, launch_args, sim_state):
    if mode == 'slam':
        map_arg = 'slam'
    elif os.path.exists(os.path.join(outdir, 'map_nav.yaml')):
        map_arg = os.path.join(outdir, 'map_nav.yaml')
    else:
        map_arg = os.path.join(outdir, 'map.yaml')
    if sim_state['running'] == (mode, map_arg):
        return
    args = ' '.join(shlex.quote(a) for a in launch_args)
    _run('%s/tools/stop_sim.sh' % PKG_DIR)
    log_dir = os.path.join(outdir, 'logs', 'sim_' + mode)
    rc = _run('MAP=%s %s/tools/sim_up.sh %s %s' % (shlex.quote(map_arg), PKG_DIR, log_dir, args))
    if rc != 0:
        raise RuntimeError('sim_up (%s) failed' % mode)
    sim_state['running'] = (mode, map_arg)


def stage_map(outdir, launch_args, explore_min, sim_state):
    map_yaml = os.path.join(outdir, 'map.yaml')
    if os.path.exists(map_yaml):
        print('[1 map] skipped: %s exists' % map_yaml)
        return
    sim_up('slam', outdir, launch_args, sim_state)
    log = os.path.join(outdir, 'logs', 'map_house.log')
    _run('%s && ros2 run cs685_project map_house --ros-args -p map_path:=%s -p timeout_min:=%s'
         % (SETUP, os.path.join(outdir, 'map'), explore_min), log)
    if not os.path.isfile(map_yaml):
        raise RuntimeError('stage 1: no map saved (see %s)' % log)
    _run('%s/tools/stop_sim.sh' % PKG_DIR)
    sim_state['running'] = None


def stage_views(outdir, launch_args, sim_state):
    complete_flag = os.path.join(outdir, 'views', 'COMPLETE')
    if os.path.exists(complete_flag):
        print('[2 views] skipped: %s exists' % complete_flag)
        return
    vp_path = os.path.join(outdir, 'viewpoints.json')
    if not os.path.exists(vp_path):
        from .waypoints import OccupancyMap
        vp = viewpoints(OccupancyMap(os.path.join(outdir, 'map.yaml')), start_pose(launch_args))
        with open(vp_path, 'w') as f:
            json.dump(vp, f, indent=1)
        print('%d viewpoints, coverage %.1f%% -> %s' % (
            len(vp['viewpoints']), 100 * vp['coverage'], vp_path), flush=True)
    sim_up('map', outdir, launch_args, sim_state)
    empty = os.path.join(outdir, 'kb_empty.json')
    from .kb import KnowledgeBase
    KnowledgeBase().save(empty)
    log = os.path.join(outdir, 'logs', 'collect_views.log')
    _run('%s && ros2 run cs685_project collect_views --ros-args -p kb:=%s -p poses:=%s -p out:=%s'
         % (SETUP, empty, vp_path, os.path.join(outdir, 'views')), log)
    if not os.path.exists(complete_flag):
        raise RuntimeError('stage 2: views not complete (rerun to resume; see %s)' % log)


def stage_furniture(outdir, labels):
    kb_furn = os.path.join(outdir, 'kb_furniture.json')
    if os.path.exists(kb_furn):
        print('[3 furniture] skipped: %s exists' % kb_furn)
    else:
        build_kb(outdir, labels=labels)
    if not os.path.exists(os.path.join(outdir, 'map_nav.yaml')):
        stamp(os.path.join(outdir, 'map.yaml'), kb_furn)


def stage_items(outdir, launch_args, sim_state):
    kb_path = os.path.join(outdir, 'kb.json')
    if os.path.exists(kb_path):
        print('[4 items] skipped: %s exists' % kb_path)
        return
    sim_up('map', outdir, launch_args, sim_state)
    log = os.path.join(outdir, 'logs', 'scan_items.log')
    _run('%s && export PYTHONPATH=$HOME/.local/yoloe_pkgs:$PYTHONPATH && ros2 run cs685_project scan_items '
         '--ros-args -p kb:=%s -p out:=%s' % (SETUP, os.path.join(outdir, 'kb_furniture.json'), kb_path), log)
    if not os.path.isfile(kb_path):
        raise RuntimeError('stage 4: no kb.json (see %s)' % log)


def main(argv=None):
    argv = [a for a in (sys.argv[1:] if argv is None else argv) if a != '--ros-args']
    ap = argparse.ArgumentParser(prog='prepare_house', description='Map a house and build its knowledge base.')
    ap.add_argument('outdir')
    ap.add_argument('launch_args', nargs='*', help='optional launch args as name:=value')
    ap.add_argument('--stages', default='1,2,3,4', help='stages to run: 1=map, 2=views, 3=furniture, 4=items')
    ap.add_argument('--explore-min', type=float, default=150.0, help='map_house exploration timeout (minutes)')
    ap.add_argument('--labels', default='geometry', help="furniture labeling mode: 'geometry' or 'learned'")
    ap.add_argument('--keep-sim', action='store_true', help='leave the simulator running at the end')
    a = ap.parse_intermixed_args(argv)
    bad = [s for s in a.launch_args if ':=' not in s]
    if bad:
        ap.error('launch args must be name:=value, got %s' % bad)
    outdir = os.path.abspath(os.path.expanduser(a.outdir))
    launch_args = [s for s in a.launch_args if not s.startswith('map:=')]
    stages = [int(s) for s in a.stages.split(',') if s.strip()]
    os.makedirs(os.path.join(outdir, 'logs'), exist_ok=True)
    sim_state = {'running': None}
    try:
        for s in stages:
            print('==== stage %d ====' % s, flush=True)
            if s == 1:
                stage_map(outdir, launch_args, a.explore_min, sim_state)
            elif s == 2:
                stage_views(outdir, launch_args, sim_state)
            elif s == 3:
                stage_furniture(outdir, a.labels)
            elif s == 4:
                stage_items(outdir, launch_args, sim_state)
            else:
                raise ValueError('unknown stage: %d' % s)
    finally:
        if sim_state['running'] and not a.keep_sim:
            _run('%s/tools/stop_sim.sh' % PKG_DIR)
    print('ready: MAP=%s KB=%s tools/run_e2e.sh <rundir> "<command>" %s'
          % (os.path.join(outdir, 'map_nav.yaml'), os.path.join(outdir, 'kb.json'), ' '.join(launch_args)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
