import io
import json
import math
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Path
from PIL import Image
from rcl_interfaces.msg import Log
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from .skills import yaw_of

LOG_KEEP = 200


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def map_png(yaml_path):
    with open(yaml_path) as f:
        info = yaml.safe_load(f)
    img_path = info['image'] if info['image'].startswith('/') else os.path.join(os.path.dirname(yaml_path), info['image'])
    img = np.array(Image.open(img_path).convert('L'))
    known = np.abs(img.astype(int) - 205) > 2
    rows, cols = np.where(known)
    m = 10
    r0, r1 = max(rows.min() - m, 0), min(rows.max() + m + 1, img.shape[0])
    c0, c1 = max(cols.min() - m, 0), min(cols.max() + m + 1, img.shape[1])
    crop = img[r0:r1, c0:c1]
    out = np.full(crop.shape, 236, np.uint8)
    out[crop > 250] = 255
    out[crop < 50] = 70
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, 'PNG')
    res = float(info['resolution'])
    ox, oy = info['origin'][0], info['origin'][1]
    meta = {'resolution': res, 'x0': ox + c0 * res, 'y0': oy + (img.shape[0] - r1) * res,
            'width': int(c1 - c0), 'height': int(r1 - r0)}
    return buf.getvalue(), meta


def run_state(trace):
    timeline = _load(os.path.join(trace, 'timeline.json')) or []
    inp = os.path.join(trace, '00_input')
    translation = _load(os.path.join(inp, 'translation.json'))
    try:
        with open(os.path.join(inp, 'command.txt')) as f:
            command = f.read().strip()
    except OSError:
        command = None

    attempts = []
    for i, e in enumerate(timeline):
        if not e['stage'].startswith('plan_attempt_'):
            continue
        plan = _load(os.path.join(trace, e['folder'], 'plan.json')) or {}
        steps = plan.get('steps') or []
        ran = []
        for f in timeline[i + 1:]:
            if f['stage'].startswith(('plan_attempt_', 'search_', 'done', 'gave_up')):
                break
            ran.append(f)
        out = []
        for k, (name, args) in enumerate(steps):
            if k < len(ran):
                f = ran[k]
                state = 'running' if f.get('end') is None else ('done' if f.get('ok') else 'failed')
                secs = round((f.get('end') or time.time()) - f['start'])
            else:
                state, secs = 'pending', None
            out.append({'name': name, 'args': args, 'state': state, 'seconds': secs})
        attempts.append({'attempt': plan.get('attempt'), 'found': plan.get('steps') is not None,
                         'plan_seconds': plan.get('seconds'), 'steps': out})

    kb = None
    for e in reversed(timeline):
        stage_dir = os.path.join(trace, e['folder'])
        kb = _load(os.path.join(stage_dir, 'kb_after.json')) or _load(os.path.join(stage_dir, 'kb_before.json'))
        if kb:
            break
    if kb is None:
        kb = _load(os.path.join(inp, 'kb_start.json'))

    last = timeline[-1] if timeline else None
    result = _load(os.path.join(trace, last['folder'], 'result.json')) if last and last['stage'] == 'done' else None
    return {
        'command': command,
        'translation': translation,
        'attempts': attempts,
        'kb': kb,
        'result': result,
        'stage': None if last is None else {'name': last['stage'], 'running': last.get('end') is None,
                                            'ok': last.get('ok')},
        'searches': [{'item': e['stage'][len('search_'):], 'running': e.get('end') is None, 'ok': e.get('ok')}
                     for e in timeline if e['stage'].startswith('search_')],
    }


class TaskUI(Node):

    def __init__(self):
        super().__init__('task_ui')
        share = get_package_share_directory('cs685_project')
        self.declare_parameter('port', 8085)
        self.declare_parameter('kb', os.path.join(share, 'config', 'known_house_kb.json'))
        self.declare_parameter('map', os.path.join(share, 'maps', 'known_house.yaml'))
        self.declare_parameter('runs', os.path.expanduser('~/cs685_runs/ui'))
        self.declare_parameter('trace', '')
        self.png, self.meta = map_png(self.get_parameter('map').value)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.lock = threading.Lock()
        self.proc = None
        self.run_dir = None
        self.trace = self.get_parameter('trace').value or None
        self.exit_code = None
        self.stopped_by_user = False
        self.log = []
        self.path = []
        self.create_subscription(Log, '/rosout', self._rosout, QoSProfile(
            depth=LOG_KEEP, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Path, '/plan', self._path, 10)

    def _rosout(self, msg):
        if msg.name != 'task':
            return
        with self.lock:
            self.log.append({'t': msg.stamp.sec + msg.stamp.nanosec * 1e-9, 'level': int(msg.level), 'msg': msg.msg})
            del self.log[:-LOG_KEEP]

    def _path(self, msg):
        pts, last = [], None
        for p in msg.poses:
            q = (p.pose.position.x, p.pose.position.y)
            if last is None or math.dist(q, last) >= 0.1:
                pts.append([round(q[0], 2), round(q[1], 2)])
                last = q
        self.path = pts

    def pose(self):
        try:
            t = self.tf.lookup_transform('map', 'base_link', Time()).transform
        except Exception:
            return None
        return [round(t.translation.x, 3), round(t.translation.y, 3), round(yaw_of(t.rotation), 3)]

    def running(self):
        if self.proc is not None and self.proc.poll() is not None:
            self.exit_code = self.proc.returncode
            self.proc = None
        return self.proc is not None

    def start(self, command):
        command = ' '.join(command.split())
        if not command:
            return 'Type a command first.'
        with self.lock:
            if self.running():
                return 'A task is already running.'
            self.run_dir = os.path.join(self.get_parameter('runs').value, time.strftime('%Y%m%d_%H%M%S'))
            os.makedirs(self.run_dir, exist_ok=True)
            self.trace = os.path.join(self.run_dir, 'trace')
            self.log, self.path, self.exit_code, self.stopped_by_user = [], [], None, False
            quoted = "'" + command.replace("'", "''") + "'"
            cmd = ['ros2', 'run', 'cs685_project', 'run_task', '--ros-args',
                   '-p', 'kb:=%s' % self.get_parameter('kb').value,
                   '-p', 'command:=%s' % quoted,
                   '-p', 'trace_dir:=%s' % self.trace,
                   '-p', 'save_kb:=%s' % os.path.join(self.run_dir, 'kb_after.json')]
            env = dict(os.environ)
            yoloe = os.path.expanduser('~/.local/yoloe_pkgs')
            if os.path.isdir(yoloe) and yoloe not in env.get('PYTHONPATH', '').split(':'):
                env['PYTHONPATH'] = yoloe + ':' + env.get('PYTHONPATH', '')
            self.proc = subprocess.Popen(cmd, stdout=open(os.path.join(self.run_dir, 'task.log'), 'w'),
                                         stderr=subprocess.STDOUT, env=env, start_new_session=True)
            self.get_logger().info(f'started run_task in {self.run_dir}: {command}')
        return None

    def stop(self):
        with self.lock:
            if not self.running():
                return
            proc = self.proc
            self.stopped_by_user = True
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)

    def state(self):
        with self.lock:
            running = self.running()
            log = list(self.log[-30:])
        run = run_state(self.trace) if self.trace and os.path.isdir(self.trace) else None
        return {'pose': self.pose(), 'running': running, 'exit_code': self.exit_code,
                'stopped_by_user': self.stopped_by_user, 'run': run,
                'run_dir': self.run_dir or self.trace, 'path': self.path, 'log': log}


class Handler(BaseHTTPRequestHandler):

    def log_message(self, *args):
        pass

    def _send(self, body, kind='application/json', code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        ui = self.server.ui
        if self.path == '/':
            with open(self.server.html_path, 'rb') as f:
                self._send(f.read(), 'text/html; charset=utf-8')
        elif self.path == '/map.png':
            self._send(ui.png, 'image/png')
        elif self.path == '/api/map':
            self._send(ui.meta)
        elif self.path == '/api/state':
            self._send(ui.state())
        else:
            self._send({'error': 'not found'}, code=404)

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        body = json.loads(self.rfile.read(n) or b'{}')
        if self.path == '/api/run':
            err = self.server.ui.start(str(body.get('command', '')))
            self._send({'error': err}, code=400 if err else 200)
        elif self.path == '/api/stop':
            self.server.ui.stop()
            self._send({})
        else:
            self._send({'error': 'not found'}, code=404)


def main():
    rclpy.init()
    ui = TaskUI()
    ex = MultiThreadedExecutor()
    ex.add_node(ui)
    threading.Thread(target=ex.spin, daemon=True).start()
    port = ui.get_parameter('port').value
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.ui = ui
    server.html_path = os.path.join(get_package_share_directory('cs685_project'), 'ui', 'index.html')
    ui.get_logger().info(f'serving task UI on http://localhost:{port}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ui.stop()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
