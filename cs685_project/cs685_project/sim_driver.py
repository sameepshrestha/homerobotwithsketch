import hashlib
import importlib.util
import os
from pathlib import Path

from ament_index_python.packages import get_package_prefix

MAX_SIDE = 1024
CACHE = Path(os.path.expanduser('~/.cache/cs685_textures'))
IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg')


def smaller_copy(path):
    if not path.lower().endswith(IMAGE_SUFFIXES) or not os.path.isfile(path):
        return path
    from PIL import Image
    key = hashlib.sha1(('%s:%d:%d' % (path, os.path.getmtime(path), MAX_SIDE)).encode()).hexdigest()[:16]
    out = CACHE / ('%s_%s.png' % (key, Path(path).stem))
    if out.exists():
        return str(out)
    with Image.open(path) as img:
        w, h = img.size
        if max(w, h) <= MAX_SIDE:
            return path
        scale = MAX_SIDE / max(w, h)
        CACHE.mkdir(parents=True, exist_ok=True)
        img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS).save(out)
    return str(out)


def main():
    prefix = get_package_prefix('cs685_fall26_materials')
    path = os.path.join(prefix, 'lib', 'cs685_fall26_materials', 'large_house_mujoco_driver.py')
    spec = importlib.util.spec_from_file_location('large_house_mujoco_driver', path)
    course = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(course)
    original = course._resolve_asset_path
    course._resolve_asset_path = lambda p, scene_dir: smaller_copy(original(p, scene_dir))
    course.main()


if __name__ == '__main__':
    main()
