import collections
import copy
import math
import os

import numpy as np

DEFAULT_MODEL = os.path.expanduser('~/.cache/cs685_models/yoloe-26s-seg.pt')
MIN_CONFIDENCE = 0.3
IMGSZ = 1280  # upscaled so small objects across the room are still detected
GRIPPER_IMGSZ = 640
GRIPPER_MIN_DEPTH = 0.16  # ignore the robot's own fingertips
HEAD_VIEWS = ('side', 'lying')
GRIPPER_VIEWS = None
HEAD_MIN_DEPTH = 0.1


def load(model_path=DEFAULT_MODEL, prompts_yaml=None):
    try:
        from ultralytics import YOLOE
    except ImportError as e:
        raise ImportError('YOLOE needs ultralytics >= 8.4 (add ~/.local/yoloe_pkgs to PYTHONPATH)') from e
    model = YOLOE(model_path)
    if prompts_yaml:
        set_visual_classes(model, prompts_yaml)
    return model


def set_visual_classes(model, prompts_yaml):
    import cv2
    import torch
    import yaml
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    with open(prompts_yaml) as f:
        prompts = yaml.safe_load(f)['prompts']
    folder = os.path.dirname(prompts_yaml)
    per_class = collections.defaultdict(list)
    for p in prompts:
        img = cv2.imread(os.path.join(folder, p['image']))
        pred = YOLOEVPSegPredictor(overrides={'task': 'segment', 'mode': 'predict', 'save': False,
                                              'batch': 1, 'verbose': False})
        pred.set_prompts({'bboxes': np.array([p['box']], dtype=np.float32), 'cls': np.array([0])})
        pred.setup_model(model=model.model, verbose=False)
        per_class[(p['item'], p.get('view', 'side'))].append(pred.get_vpe(img)[0, 0])
    names = [item for item, _ in per_class]
    vecs = []
    for v in per_class.values():
        avg = torch.stack(v).mean(0)
        vecs.append(torch.nn.functional.normalize(avg, dim=-1))
    vpe = torch.stack(vecs)
    model.set_classes(names, vpe[None])
    model.predictor = None
    model.cs685_views = [view for _, view in per_class]
    model.cs685_vpe = vpe[None]
    model._view_cache = {}
    return sorted(set(n for n in names if not n.startswith('_')))


def restricted(model, views):
    if views is None or getattr(model, 'cs685_vpe', None) is None:
        return model
    key = tuple(sorted(views))
    cache = getattr(model, '_view_cache', None)
    if cache is None:
        cache = {}
        model._view_cache = cache
    if key not in cache:
        keep = [i for i, v in enumerate(model.cs685_views) if v in views or v == 'side']
        names = [model.names[i] for i in keep]
        saved_pred = model.predictor
        model.predictor = None
        model._view_cache = {}
        try:
            m2 = copy.deepcopy(model)
        finally:
            model.predictor = saved_pred
            model._view_cache = cache
        m2.set_classes(names, model.cs685_vpe[:, keep])
        m2.predictor = None
        m2.cs685_views = [model.cs685_views[i] for i in keep]
        m2.cs685_vpe = None
        cache[key] = m2
    return cache[key]


def detect(model, upright_bgr, min_confidence=MIN_CONFIDENCE, device=None, imgsz=None, views=None):
    kw = {} if device is None else {'device': device}
    model = restricted(model, views)
    r = model.predict(upright_bgr, conf=min_confidence, imgsz=imgsz or IMGSZ, agnostic_nms=True, verbose=False,
                      **kw)[0]
    out = []
    for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
        name = r.names[int(c)]
        if not name.startswith('_'):
            out.append((name, float(s), tuple(b)))
    return out


class Detection:

    def __init__(self, label, confidence, position, box, top=None, points=None):
        self.label = label
        self.confidence = confidence
        self.position = position
        self.box = box
        self.top = top
        self.points = points


def locate(model, bgr, depth, K, T_map_cam, rotate, min_depth, labels=None, min_confidence=MIN_CONFIDENCE,
           device=None, with_points=False, imgsz=None, views=None):
    h, w = bgr.shape[:2]
    upright = np.ascontiguousarray(np.rot90(bgr, 3) if rotate else bgr)
    dep = np.asarray(depth, np.float32)
    T = np.eye(4) if T_map_cam is None else np.asarray(T_map_cam, float)
    found = []
    for label, conf, ubox in detect(model, upright, min_confidence, device, imgsz, views):
        if labels and label not in labels:
            continue
        if rotate:
            ux0, uy0, ux1, uy1 = ubox
            x0, y0, x1, y1 = uy0, h - 1 - ux1, uy1, h - 1 - ux0
        else:
            x0, y0, x1, y1 = ubox
        box = [max(0, int(x0)), max(0, int(y0)), min(w - 1, int(math.ceil(x1))), min(h - 1, int(math.ceil(y1)))]
        center, top = box_point(dep, box, K, T, min_depth)
        pts = item_points(dep, box, K, T, min_depth) if with_points and center else None
        found.append(Detection(label, conf, center, box, top, pts))
    return found


def _to_map(T, cam):
    return np.asarray(cam, float) @ T[:3, :3].T + T[:3, 3]


def box_point(dep, box, K, T, min_depth):
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    x0, y0, x1, y1 = box
    # middle 40% of the box to avoid background pixels
    mx, my = (x1 - x0) * 0.3, (y1 - y0) * 0.3
    patch = dep[int(y0 + my):int(y1 - my) + 1, int(x0 + mx):int(x1 - mx) + 1]
    values = patch[np.isfinite(patch) & (patch > min_depth) & (patch < 8.0)]
    if values.size == 0:
        return None, None
    z = float(np.median(values))
    u, v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    pix = np.array([(u, v), (u, y0), (u, y1), (x0, v), (x1, v)], float)
    cam = np.stack([(pix[:, 0] - cx) * z / fx, (pix[:, 1] - cy) * z / fy, np.full(5, z)], axis=1)
    m = _to_map(T, cam)
    return m[0].tolist(), float(m[1:, 2].max())


def item_points(dep, box, K, T, min_depth, behind=0.15, max_points=4000):
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    x0, y0, x1, y1 = box
    sub = dep[y0:y1 + 1, x0:x1 + 1]
    ok = np.isfinite(sub) & (sub > min_depth) & (sub < 8.0)
    if ok.sum() < 20:
        return None
    near = float(np.percentile(sub[ok], 2))
    ok &= (sub > near - 0.01) & (sub < near + behind)
    vs, us = np.nonzero(ok)
    if vs.size > max_points:
        keep = np.linspace(0, vs.size - 1, max_points).astype(int)
        vs, us = vs[keep], us[keep]
    z = sub[vs, us]
    cam = np.stack([(us + x0 - cx) * z / fx, (vs + y0 - cy) * z / fy, z], axis=1)
    return _to_map(T, cam)
