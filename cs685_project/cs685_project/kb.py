import json
import math
from dataclasses import asdict, dataclass, field

CONTAINER_TYPES = {'drawer', 'cabinet', 'fridge', 'sink'}

# Allow items slightly below a surface top (containers are checked first so drawers/sinks still win).
ON_HEIGHT_TOLERANCE = 0.15


@dataclass
class Furniture:
    id: str
    type: str
    kind: str  # 'surface' or 'container'
    footprint: list  # [[x, y], ...] in map frame
    top_height: float  # surface top or container interior floor
    room: str = None
    state: str = None  # 'open', 'closed', or 'unknown'
    height_range: list = None  # [bottom, top] for containers
    label_source: str = 'detector'
    handle: list = None  # closed drawer handle center [x, y, z]
    pull: list = None  # unit [x, y] drawer pull direction
    open_distance: float = 0.0

    def inside(self, x, y):
        if point_in_polygon(x, y, self.footprint):
            return True
        if self.pull and self.open_distance > 0:
            dx, dy = self.pull[0] * self.open_distance, self.pull[1] * self.open_distance
            return point_in_polygon(x - dx, y - dy, self.footprint)
        return False


@dataclass
class Item:
    id: str
    type: str
    status: str = 'not_seen'
    position: list = None
    relation: list = None  # ['on', fid], ['in', fid], ['held', ''], or None
    seen_at: float = None
    last_place: str = None


@dataclass
class Waypoint:
    id: str
    x: float
    y: float
    yaw: float
    serves: list = field(default_factory=list)


def point_in_polygon(x, y, polygon):
    inside = False
    n = len(polygon)
    for k in range(n):
        x1, y1 = polygon[k]
        x2, y2 = polygon[(k + 1) % n]
        if (y1 > y) != (y2 > y):
            if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
    return inside


class KnowledgeBase:

    def __init__(self):
        self.furniture = {}
        self.items = {}
        self.waypoints = {}
        self.rooms = {}
        self.holding = None

    def _next_id(self, prefix, existing):
        n = 1
        while '%s_%d' % (prefix, n) in existing:
            n += 1
        return '%s_%d' % (prefix, n)

    def add_furniture(self, type_, footprint, top_height, kind=None, room=None, state=None,
                      height_range=None, label_source='detector', id_=None, handle=None, pull=None):
        if kind is None:
            kind = 'container' if type_ in CONTAINER_TYPES else 'surface'
        if kind == 'container' and state is None:
            state = 'unknown'
        if room is None:
            room = self.room_at(*centroid(footprint))
        fid = id_ or self._next_id(type_, self.furniture)
        f = Furniture(fid, type_, kind, [list(p) for p in footprint], top_height, room, state,
                      height_range, label_source, handle, pull)
        self.furniture[fid] = f
        return f

    def add_waypoint(self, x, y, yaw, serves, id_=None):
        wid = id_ or self._next_id('wp_' + (serves[0] if serves else 'free'), self.waypoints)
        w = Waypoint(wid, x, y, yaw, list(serves))
        self.waypoints[wid] = w
        return w

    def add_item(self, type_, id_=None):
        iid = id_ or self._next_id(type_, self.items)
        it = Item(iid, type_)
        self.items[iid] = it
        return it

    def room_at(self, x, y):
        for name, poly in self.rooms.items():
            if point_in_polygon(x, y, poly):
                return name
        return None

    def relation_for(self, position):
        x, y, z = position
        best = None
        for f in self.furniture.values():
            if f.kind == 'container' and f.height_range and f.inside(x, y):
                lo, hi = f.height_range
                if lo - 0.02 <= z <= hi:
                    return ['in', f.id]
            if not point_in_polygon(x, y, f.footprint):
                continue
            # Items are reported at their center, so allow up to ~25 cm above the surface.
            gap = z - f.top_height
            if -ON_HEIGHT_TOLERANCE <= gap <= 0.25 and f.kind == 'surface':
                if best is None or gap < best[0]:
                    best = (gap, f.id)
        return ['on', best[1]] if best else None

    def items_of_type(self, type_):
        return [i for i in self.items.values() if i.type == type_]

    def furniture_of_type(self, type_, room=None):
        return [f for f in self.furniture.values() if f.type == type_ and (room is None or f.room == room)]

    def waypoints_for(self, fid):
        return [w for w in self.waypoints.values() if fid in w.serves]

    def observe_item(self, iid, position, stamp):
        it = self.items[iid]
        it.status = 'seen'
        it.position = list(position)
        it.relation = self.relation_for(position)
        it.seen_at = stamp
        if it.relation and it.relation[1]:
            it.last_place = it.relation[1]
        if self.holding == iid:
            self.holding = None

    def set_holding(self, iid):
        self.holding = iid
        if iid is not None:
            self.items[iid].relation = ['held', '']

    def set_container_state(self, fid, state):
        assert state in ('open', 'closed', 'unknown')
        self.furniture[fid].state = state

    def pddl_problem(self, goals, robot_at=None, name='task'):
        surfaces = sorted(f.id for f in self.furniture.values() if f.kind == 'surface')
        containers = sorted(f.id for f in self.furniture.values() if f.kind == 'container')
        waypoints = sorted(self.waypoints) + ['wp_robot']
        items = sorted(self.items)

        init = ['(robot_at %s)' % (robot_at if robot_at in self.waypoints else 'wp_robot')]
        init.append('(hand_free)' if self.holding is None else '(holding %s)' % self.holding)
        for w in sorted(self.waypoints.values(), key=lambda w: w.id):
            for fid in w.serves:
                init.append('(serves %s %s)' % (w.id, fid))
        for it in sorted(self.items.values(), key=lambda i: i.id):
            if it.status == 'seen' and it.relation and it.relation[0] in ('on', 'in'):
                pred = 'item_on' if it.relation[0] == 'on' else 'item_in'
                init.append('(%s %s %s)' % (pred, it.id, it.relation[1]))
        for cid in containers:
            state = self.furniture[cid].state
            if state == 'open':
                init.append('(is_open %s)' % cid)
            elif state == 'closed':
                init.append('(is_closed %s)' % cid)

        goal_facts = []
        for rel, iid, fid in goals:
            goal_facts.append('(%s %s %s)' % ('item_on' if rel == 'on' else 'item_in', iid, fid))

        def objs(names, type_):
            return ('    %s - %s\n' % (' '.join(names), type_)) if names else ''

        return ('(define (problem %s)\n  (:domain put_away)\n  (:objects\n%s%s%s%s  )\n'
                '  (:init\n    %s)\n  (:goal (and %s)))\n') % (
            name, objs(items, 'item'), objs(surfaces, 'surface'), objs(containers, 'container'),
            objs(waypoints, 'waypoint'), '\n    '.join(init), ' '.join(goal_facts))

    def to_dict(self):
        return {
            'rooms': self.rooms,
            'furniture': [asdict(f) for f in self.furniture.values()],
            'items': [asdict(i) for i in self.items.values()],
            'waypoints': [asdict(w) for w in self.waypoints.values()],
            'holding': self.holding,
        }

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        kb = cls()
        kb.rooms = d.get('rooms', {})
        for entry in d.get('furniture', []):
            kb.furniture[entry['id']] = Furniture(**entry)
        for entry in d.get('items', []):
            kb.items[entry['id']] = Item(**entry)
        for entry in d.get('waypoints', []):
            kb.waypoints[entry['id']] = Waypoint(**entry)
        kb.holding = d.get('holding')
        return kb


def centroid(polygon):
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def rectangle(cx, cy, width, depth, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for dx, dy in ((-width / 2, -depth / 2), (width / 2, -depth / 2), (width / 2, depth / 2), (-width / 2, depth / 2)):
        pts.append([cx + c * dx - s * dy, cy + s * dx + c * dy])
    return pts
