# -*- coding: utf-8 -*-
"""调试: 用真实 seen 直接调 boundary_block, 打印扫描过程。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import add_frame2 as A
from rapidocr_onnxruntime import RapidOCR

src = r'images\IMG_20261022_103802_scan2_长图.jpg'
rgb, rowink, ocrgb, dark = A.load_and_clean(src)
ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
seen = A.ocr_lines(ocrgb, ocr)

ystem, yprev = 1872, 1625
lines = sorted(l for l in seen if yprev + 40 <= l[0] < ystem - 5)
print('scan lines (bottom-up):')
for ys, ye, xs, txt in reversed(lines):
    print(' ', ys, ye, xs, repr(txt[:30]))
r = A.boundary_block(rowink, seen, ystem, yprev)
print('boundary_block ->', r)
