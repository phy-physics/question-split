# -*- coding: utf-8 -*-
# 临时调试: 导出指定图的OCR行清单
import sys
from rapidocr_onnxruntime import RapidOCR
from add_frame2 import load_and_clean, ocr_lines

src, out = sys.argv[1], sys.argv[2]
rgb, rowink, ocrgb, dark = load_and_clean(src)
ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
seen = ocr_lines(ocrgb, ocr)
with open(out, 'w', encoding='utf-8') as f:
    for ys, ye, xs, txt in seen:
        f.write('y=%5d ye=%5d xs=%5d | %s\n' % (ys, ye, xs, txt))
print('lines:', len(seen))
