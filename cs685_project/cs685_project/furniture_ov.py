import os

import numpy as np

MODEL_DIR = os.path.expanduser('~/.cache/cs685_models')
YOLOE_PF = os.path.join(MODEL_DIR, 'yoloe-26s-seg-pf.pt')
SAM_WEIGHTS = os.path.join(MODEL_DIR, 'mobile_sam.pt')
MIN_CONF = 0.10
VOTE_VOXEL = 0.025
LABEL_STRIDE = 2


def load_prompts(path=None):
    import yaml
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'furniture_prompts.yaml')
        if not os.path.exists(path):
            from ament_index_python.packages import get_package_share_directory
            path = os.path.join(get_package_share_directory('cs685_project'), 'config', 'furniture_prompts.yaml')
    with open(path) as f:
        cfg = yaml.safe_load(f)
    classes = []
    for t, spec in cfg['types'].items():
        classes += [(p, t) for p in spec['prompts']]
    classes += [(p, None) for p in cfg.get('distractors', [])]
    return cfg['types'], classes


class Labeler:

    def __init__(self, prompts_path=None, device=None):
        os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
        self.types, classes = load_prompts(prompts_path)
        self.type_names = list(self.types)
        self.device = device
        self._models = None
        self._classes = classes

    def _load(self):
        if self._models is not None:
            return self._models
        import torch
        from ultralytics import SAM, YOLOE
        m = YOLOE(YOLOE_PF)
        inv = {v: k for k, v in m.names.items()}
        keep = [(p, t) for p, t in self._classes if p in inv]
        idx = [inv[p] for p, _ in keep]
        # Slice the prompt-free classifier down to our prompt vocabulary
        head = m.model.model[-1]
        for layer in list(head.lrpc) + list(getattr(head, 'one2one_lrpc', [])):
            V = layer.vocab
            if isinstance(V, torch.nn.Linear):
                new = torch.nn.Linear(V.in_features, len(idx))
            else:
                new = torch.nn.Conv2d(V.in_channels, len(idx), 1)
            new.weight.data = V.weight.data[idx].clone()
            new.bias.data = V.bias.data[idx].clone()
            layer.vocab = new.to(V.weight.device)
        head.nc = len(idx)
        head.no = head.nc + head.reg_max * 4
        m.model.names = {i: p for i, (p, _) in enumerate(keep)}
        self.class_type = [self.type_names.index(t) if t is not None else -1 for _, t in keep]
        self._models = (m, SAM(SAM_WEIGHTS))
        return self._models

    def label(self, view):
        m, sam = self._load()
        up = np.ascontiguousarray(np.rot90(view.rgb, 3)[..., ::-1])  # upright BGR
        kw = {} if self.device is None else {'device': self.device}
        r = m.predict(up, conf=MIN_CONF, verbose=False, imgsz=448, **kw)[0]
        dets = []
        for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            dets.append((self.class_type[int(c)], float(s), b))
        H, W = up.shape[:2]
        votes = np.zeros((len(self.type_names), H, W), np.float32)
        if dets:
            boxes = [d[2] for d in dets]
            masks = sam.predict(up, bboxes=boxes, verbose=False, **kw)[0].masks.data.cpu().numpy().astype(bool)
            # Assign each pixel to one detection, letting smaller high-conf masks override
            area = masks.reshape(len(dets), -1).sum(1)
            top = np.zeros((H, W), np.float32)
            for i in range(len(dets)):
                top[masks[i]] = np.maximum(top[masks[i]], dets[i][1])
            owner = np.full((H, W), -1, int)
            for i in np.argsort(-area):
                owner[masks[i] & (dets[i][1] >= 0.5 * top)] = i
            for i, (t, s, _) in enumerate(dets):
                if t >= 0:
                    votes[t][owner == i] = s
        cam = np.rot90(votes, 1, axes=(1, 2))  # back to sideways head camera frame
        return np.ascontiguousarray(cam[:, ::LABEL_STRIDE, ::LABEL_STRIDE]).astype(np.float16)


class LabelCloud:

    def __init__(self, type_names):
        self.type_names = list(type_names)
        self._parts = []
        self._k = None

    def add(self, P, votes):
        from .furniture import _reduce
        keys = np.floor(P / VOTE_VOXEL).astype(np.int64)
        self._parts.append(_reduce(keys, np.hstack([np.ones((len(P), 1)), votes.astype(np.float64)])))
        self._k = None

    def _merged(self):
        if self._k is None:
            from .furniture import _reduce
            if not self._parts:
                self._k = np.zeros((0, 3), np.int64)
                self._v = np.zeros((0, 1 + len(self.type_names)))
            else:
                self._k, self._v = _reduce(np.vstack([p[0] for p in self._parts]),
                                           np.vstack([p[1] for p in self._parts]))
                self._parts = [(self._k, self._v)]
            self._xyz = (self._k + 0.5) * VOTE_VOXEL
        return self._xyz, self._v

    def score(self, sel_fn):
        xyz, v = self._merged()
        if len(xyz) == 0:
            return {t: 0.0 for t in self.type_names}, 0
        sel = sel_fn(xyz)
        seen = float(v[sel, 0].sum())
        if seen == 0:
            return {t: 0.0 for t in self.type_names}, 0
        s = v[sel, 1:].sum(0) / seen
        return {t: float(s[k]) for k, t in enumerate(self.type_names)}, int(seen)
