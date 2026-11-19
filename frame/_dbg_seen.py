# -*- coding: utf-8 -*-
"""调试: 复现真实管线的 seen, 打印指定y区间的行框。用法: python _dbg_seen.py <图> <y0> <y1>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from add_frame2 import load_and_clean, ocr_lines
from rapidocr_onnxruntime import RapidOCR

src = sys.argv[1]
y0, y1 = int(sys.argv[2]), int(sys.argv[3])
rgb, rowink, ocrgb, dark = load_and_clean(src)
ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
seen = ocr_lines(ocrgb, ocr)
for ys, ye, xs, txt in seen:
    if y0 <= ys <= y1:
        print(ys, ye, xs, repr(txt[:44]))
print('rowink %d..%d:' % (y0, y1), [int(v) for v in rowink[y0:y1]])
