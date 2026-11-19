# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, '.')
from add_frame2 import load_and_clean, left_blank

src = r'images\IMG_20261022_103142_scan2_长图.jpg'
rgb, rowink, ocrgb, dark = load_and_clean(src)
for name, ys, ye, xs in [('Q2', 538, 587, 440), ('Q3', 903, 948, 412),
                         ('Q4', 1161, 1205, 402), ('Q5', 1292, 1343, 394)]:
    band = dark[max(0, ys):max(1, ye), :max(1, xs - 10)]
    cols = int((band.sum(axis=0) > 0).sum())
    print(f'{name}: y={ys}..{ye} xs={xs} 左侧墨迹列数={cols} left_blank={left_blank(dark, ys, ye, xs)}')
    inked = [x for x in range(max(1, xs - 10)) if band[:, x].sum() > 0]
    print(f'   墨迹x: {inked[:30]}{"..." if len(inked) > 30 else ""}')
