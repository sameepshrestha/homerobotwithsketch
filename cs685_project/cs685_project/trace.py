import json
import os
import time


class Trace:

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.n = 0
        self.dir = None
        self.timeline = []
        self.stage('input')

    def stage(self, name):
        if self.timeline and self.timeline[-1].get('end') is None:
            self.timeline[-1]['end'] = time.time()
        safe = name.replace(' ', '_').replace('/', '_')[:60]
        self.dir = os.path.join(self.root, '%02d_%s' % (self.n, safe))
        os.makedirs(self.dir, exist_ok=True)
        self.n += 1
        self.timeline.append({'stage': name, 'folder': os.path.basename(self.dir), 'start': time.time(), 'end': None})
        self._flush()
        return self.dir

    def end(self, **info):
        if self.timeline:
            self.timeline[-1].update(info)
            self.timeline[-1]['end'] = time.time()
        self._flush()

    def json(self, name, data):
        with open(os.path.join(self.dir, name), 'w') as f:
            json.dump(data, f, indent=1, default=str)

    def text(self, name, text):
        with open(os.path.join(self.dir, name), 'w') as f:
            f.write(text)

    def _flush(self):
        with open(os.path.join(self.root, 'timeline.json'), 'w') as f:
            json.dump(self.timeline, f, indent=1, default=str)
