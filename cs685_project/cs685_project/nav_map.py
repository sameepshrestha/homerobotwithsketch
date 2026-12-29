import json
import os
import sys

import numpy as np
import yaml
from PIL import Image, ImageDraw


def stamp(map_yaml, kb_json, out_yaml=None):
    with open(map_yaml) as f:
        info = yaml.safe_load(f)
    image = os.path.join(os.path.dirname(os.path.abspath(map_yaml)), info['image'])
    img = np.array(Image.open(image).convert('L'))
    res, (x0, y0) = info['resolution'], info['origin'][:2]
    with open(kb_json) as f:
        furniture = json.load(f)['furniture']
    if isinstance(furniture, dict):
        furniture = list(furniture.values())

    out, added = img.copy(), {}
    for item in furniture:
        if item.get('handle'):
            continue  # skip drawers (inside cabinet footprint)
        layer = Image.new('1', (img.shape[1], img.shape[0]))
        # image row 0 is the top of the map (max y)
        pixels = [((x - x0) / res, img.shape[0] - (y - y0) / res) for x, y in item['footprint']]
        ImageDraw.Draw(layer).polygon(pixels, fill=1, outline=1)
        cells = np.array(layer, dtype=bool)
        added[item['id']] = int((cells & (out >= 50)).sum())
        out[cells] = 0

    out_yaml = out_yaml or os.path.join(os.path.dirname(os.path.abspath(map_yaml)), 'map_nav.yaml')
    out_image = os.path.splitext(out_yaml)[0] + '.pgm'
    Image.fromarray(out).save(out_image)
    with open(out_yaml, 'w') as f:
        yaml.safe_dump(dict(info, image=os.path.basename(out_image)), f)
    return out_yaml, added


def main():
    path, added = stamp(*sys.argv[1:4])
    print('wrote %s' % path)
    for name, cells in sorted(added.items()):
        print('  %-20s %d cells added' % (name, cells))


if __name__ == '__main__':
    main()
