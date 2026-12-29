import heapq

import cv2
import numpy as np
from scipy import ndimage

SAME_ROOM = 0.6  # merge adjacent basins if passage width >= this fraction of wider basin
PEAK_WINDOW = 0.5
MIN_PEAK = 0.25
DOOR_MAX = 1.5
WALL_MAX = 0.4
DOOR_SHARE = 0.75
HALLWAY_ASPECT = 2.5
VOTE_RING = 0.30
FILL = 0.60
SIMPLIFY = 0.05

ROOM_VOTES = {
    'bed': ('bedroom', 3), 'nightstand': ('bedroom', 2), 'wardrobe': ('bedroom', 2),
    'sofa': ('living_room', 3), 'coffee_table': ('living_room', 2), 'bookshelf': ('living_room', 1),
    'tv_stand': ('living_room', 2),
    'counter': ('kitchen', 2), 'sink': ('kitchen', 3), 'drawer': ('kitchen', 1), 'stove': ('kitchen', 3),
    'fridge': ('kitchen', 3), 'dining_table': ('kitchen', 1),
}
N8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _footprint_pts(occ, f):
    res, ox, oy = occ.resolution, occ.origin[0], occ.origin[1]
    return np.array([[(x - ox) / res, (y - oy) / res] for x, y in f.footprint], np.int32)


def _wall_angle(obstacle):
    m = obstacle.astype(np.float32)
    gx, gy = cv2.Sobel(m, cv2.CV_32F, 1, 0), cv2.Sobel(m, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    sel = mag > 0
    if not sel.any():
        return 0.0
    a = np.mod(np.arctan2(gy[sel], gx[sel]), np.pi / 2)
    hist, edges = np.histogram(a, bins=90, range=(0, np.pi / 2), weights=mag[sel])
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)
    return float(edges[int(np.argmax(hist))] + (edges[1] - edges[0]) / 2)


def _line_kernel(length, angle):
    n = int(length) | 1
    k = np.zeros((n, n), np.uint8)
    h = (n - 1) / 2.0
    dx, dy = np.cos(angle) * h, np.sin(angle) * h
    cv2.line(k, (int(round(h - dx)), int(round(h - dy))), (int(round(h + dx)), int(round(h + dy))), 1, 1)
    return k


def _doorways(open_space, res):
    obstacle = (~open_space).astype(np.uint8)
    angle = _wall_angle(obstacle)
    door = np.zeros(open_space.shape, bool)
    for a in (angle, angle + np.pi / 2):
        fill = cv2.morphologyEx(obstacle, cv2.MORPH_CLOSE, _line_kernel(DOOR_MAX / res, a)).astype(bool)
        fill &= open_space
        thick = cv2.morphologyEx(fill.astype(np.uint8), cv2.MORPH_OPEN,
                                 _line_kernel(WALL_MAX / res, a + np.pi / 2)).astype(bool)
        door |= fill & ~thick
    return door


def _boundary_links(labels, dist, door):
    width, hits, tot = {}, {}, {}
    H, W = labels.shape
    shifts = [
        ((slice(0, H - 1), slice(0, W)), (slice(1, H), slice(0, W)), True),
        ((slice(0, H), slice(0, W - 1)), (slice(0, H), slice(1, W)), True),
        ((slice(0, H - 1), slice(0, W - 1)), (slice(1, H), slice(1, W)), False),
        ((slice(0, H - 1), slice(1, W)), (slice(1, H), slice(0, W - 1)), False),
    ]
    for sa, sb, cardinal in shifts:
        a, b = labels[sa], labels[sb]
        m = (a > 0) & (b > 0) & (a != b)
        if not m.any():
            continue
        ws = np.minimum(dist[sa][m], dist[sb][m])
        ds = (door[sa] | door[sb])[m] if cardinal else None
        for idx, (x, y, v) in enumerate(zip(a[m], b[m], ws)):
            k = (int(min(x, y)), int(max(x, y)))
            if v > width.get(k, -1.0):
                width[k] = float(v)
            if cardinal:
                tot[k] = tot.get(k, 0) + 1
                hits[k] = hits.get(k, 0) + int(ds[idx])
    links = {}
    for k, w in width.items():
        share = hits[k] / tot[k] if k in tot else 0.0
        links[k] = (w, share >= DOOR_SHARE)
    return links


def _region_links(links, owner):
    out = {}
    for (a, b), (w, door) in links.items():
        A, B = int(owner[a]), int(owner[b])
        if A != B:
            k = (min(A, B), max(A, B))
            if w > out.get(k, (-1.0, False))[0]:
                out[k] = (w, door)
    return out


def segment(occ, kb):
    res = occ.resolution
    open_u8 = occ.free.astype(np.uint8)
    for f in (kb.furniture.values() if kb is not None else []):
        cv2.fillPoly(open_u8, [_footprint_pts(occ, f)], 1)
    open_space = open_u8.astype(bool)

    dist = cv2.distanceTransform(open_u8, cv2.DIST_L2, 5) * res
    win = int(round(PEAK_WINDOW / res)) | 1
    peak = (dist >= ndimage.maximum_filter(dist, size=win)) & (dist > MIN_PEAK)
    labels, n = ndimage.label(peak, structure=np.ones((3, 3)))

    # Watershed flood of -dist through free space
    heap = [(-dist[r, c], r, c) for r, c in zip(*np.nonzero(labels))]
    heapq.heapify(heap)
    H, W = labels.shape
    while heap:
        _, r, c = heapq.heappop(heap)
        for dr, dc in N8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and open_space[rr, cc] and labels[rr, cc] == 0:
                labels[rr, cc] = labels[r, c]
                heapq.heappush(heap, (-dist[rr, cc], rr, cc))

    links = _boundary_links(labels, dist, _doorways(open_space, res))
    peaks = {i: float(v) for i, v in enumerate(ndimage.maximum(dist, labels, range(1, n + 1)), start=1)}
    parent = list(range(n + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    widest = {}
    for (a, b), (w, _) in links.items():
        widest[a] = max(widest.get(a, 0.0), w)
        widest[b] = max(widest.get(b, 0.0), w)
    for (a, b), (w, door) in sorted(links.items(), key=lambda kv: -kv[1][0]):
        ra, rb = find(a), find(b)
        if ra != rb and not door and w >= min(widest[a], widest[b]) and w >= SAME_ROOM * max(peaks[ra], peaks[rb]):
            parent[rb] = ra
            peaks[ra] = max(peaks[ra], peaks[rb])
    return labels, dist, links, np.array([find(i) for i in range(n + 1)])


def _votes(occ, labels, kb):
    from .kb import centroid
    votes = {}
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(VOTE_RING / occ.resolution)) + 1,) * 2)
    for f in (kb.furniture.values() if kb is not None else []):
        name, w = ROOM_VOTES.get(f.type, (None, 0))
        if not name:
            continue
        fp = np.zeros(labels.shape, np.uint8)
        cv2.fillPoly(fp, [_footprint_pts(occ, f)], 1)
        around = labels[cv2.dilate(fp, ring).astype(bool) & ~fp.astype(bool)]
        around = around[around > 0]
        if len(around):
            k = int(np.bincount(around).argmax())
        else:
            c, r = occ.cell(*centroid(f.footprint))
            if not (0 <= r < labels.shape[0] and 0 <= c < labels.shape[1]) or labels[r, c] == 0:
                continue
            k = int(labels[r, c])
        v = votes.setdefault(k, {})
        v[name] = v.get(name, 0) + w
    return votes


def segment_and_label(occ, kb):
    from .kb import centroid
    basins, _, links, owner = segment(occ, kb)
    labels = owner[basins]

    furn_u8 = np.zeros(labels.shape, np.uint8)
    for f in (kb.furniture.values() if kb is not None else []):
        cv2.fillPoly(furn_u8, [_footprint_pts(occ, f)], 1)
    furniture = furn_u8.astype(bool)

    regions = [int(k) for k in np.unique(labels) if k > 0]
    # Ignore regions mostly covered by a furniture footprint
    pocket = set(k for k in regions if furniture[labels == k].mean() >= 0.5)
    vote_labels = np.where(np.isin(labels, list(pocket)), 0, labels)
    votes = _votes(occ, vote_labels, kb)

    kind = {}
    for k in regions:
        if k in votes:
            kind[k] = max(votes[k].items(), key=lambda kv: kv[1])[0]
        elif k not in pocket:
            ys, xs = np.nonzero(labels == k)
            if len(xs) >= 5:
                (_, _), (w, h), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
                aspect = max(w, h) / max(1.0, min(w, h))
            else:
                aspect = 1.0
            kind[k] = 'hallway' if aspect >= HALLWAY_ASPECT else None
        else:
            kind[k] = None

    while True:
        merged = False
        reg = _region_links(links, owner)
        # First merge touching regions with the same room label if not separated by a doorway
        for (a, b), (_, door) in sorted(reg.items(), key=lambda kv: -kv[1][0]):
            if kind.get(a) is not None and kind.get(a) == kind.get(b) and not door:
                owner[owner == b] = a
                del kind[b]
                merged = True
                break
        if merged:
            continue

        # Next absorb unlabeled pieces into their best neighbor
        for k in [k for k, v in kind.items() if v is None]:
            best_neighbor = None
            best_score = None
            for (a, b), (w, door) in reg.items():
                if a != k and b != k:
                    continue
                other = b if a == k else a
                score = (not door, kind.get(other) is not None, w)
                if best_score is None or score > best_score:
                    best_score = score
                    best_neighbor = other
            if best_neighbor is not None:
                owner[owner == k] = best_neighbor
                del kind[k]
                merged = True
                break
            if k in pocket and len(kind) > 1:
                lab = owner[basins]
                _, (ri, ci) = ndimage.distance_transform_edt((lab == 0) | (lab == k), return_indices=True)
                r, c = np.nonzero(lab == k)
                dst = int(np.bincount(lab[ri[r, c], ci[r, c]]).argmax())
                owner[owner == k] = dst
                del kind[k]
                merged = True
                break
        if not merged:
            break

    labels = owner[basins]
    names, used, unnamed = {}, {}, 0
    for k, v in sorted(kind.items()):
        if v is None:
            unnamed += 1
            v = 'room_%d' % unnamed
        used[v] = used.get(v, 0) + 1
        names[k] = v if used[v] == 1 else '%s_%d' % (v, used[v])

    # Assign nearby occupied/unknown cells to the closest room
    reach = int(round(FILL / occ.resolution))
    d, (ri, ci) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    near = (labels == 0) & (d <= reach)
    labels[near] = labels[ri[near], ci[near]]

    res, ox, oy = occ.resolution, occ.origin[0], occ.origin[1]
    rooms = {}
    for k, name in names.items():
        contours, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = cv2.approxPolyDP(max(contours, key=cv2.contourArea), SIMPLIFY / res, True)
        poly = [[float(ox + (p[0][0] + 0.5) * res), float(oy + (p[0][1] + 0.5) * res)] for p in c]
        if len(poly) >= 3:
            rooms[name] = poly

    if kb is not None:
        kb.rooms = rooms
        for f in kb.furniture.values():
            f.room = kb.room_at(*centroid(f.footprint))
    return rooms
