# -*- coding: utf-8 -*-
"""OCR 子进程: 独立进程里跑 RapidOCR, 结果写成 json.
用法: python ocr_worker.py <输入图片> <输出json>
即使 RapidOCR 崩溃, 也只影响本子进程, 不会带崩 GUI."""
import sys
import json
import numpy as np
import cv2


def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    img_path, out_path = sys.argv[1], sys.argv[2]
    img = imread_unicode(img_path)
    if img is None:
        json.dump({'ok': False, 'err': 'read failed'},
                  open(out_path, 'w', encoding='utf-8'))
        return
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    result, _ = ocr(img)
    items = []
    if result:
        for box, text, conf in result:
            items.append({'box': [[float(x), float(y)] for x, y in box],
                          'text': text, 'conf': float(conf)})
    json.dump({'ok': True, 'items': items},
              open(out_path, 'w', encoding='utf-8'), ensure_ascii=False)


if __name__ == '__main__':
    main()
