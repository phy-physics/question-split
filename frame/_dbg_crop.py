# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, '.')
import numpy as np
from PIL import Image
from add_frame2 import load_and_clean

src = r'images\IMG_20261022_103142_scan2_长图.jpg'
rgb, rowink, ocrgb, dark = load_and_clean(src)
for name, y0, y1 in [('Q2', 500, 620), ('Q3', 880, 970)]:
    crop = rgb[y0:y1, 300:700]
    Image.fromarray(crop.astype(np.uint8)).save(f'output/_crop_{name}.png')
    band = dark[y0:y1, 300:700]
    rows = [(y0 + r, int(band[r].sum())) for r in range(band.shape[0]) if band[r].sum() > 0]
    print(name, '墨迹行(y,像素数):', rows[:25])
print('saved crops')
