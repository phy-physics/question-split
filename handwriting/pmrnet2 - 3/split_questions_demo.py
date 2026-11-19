# -*- coding: utf-8 -*-
"""
题目切分 demo: RapidOCR(本地OCR) + 正则题号识别 + OpenCV 切块
不调用任何大模型 API, 纯本地运行, 开源免费.

流程:
  试卷图片 -> (可选 scan2 预处理) -> RapidOCR 得到每行文字+坐标
  -> 正则匹配题号(大题/小题) -> 确定每道题范围 -> 裁切导出 + 画预览图

用法:
  python split_questions_demo.py -i 试卷.jpg
  python split_questions_demo.py -i 试卷.jpg --pre        # 先过 scan2 摆正+增强
  python split_questions_demo.py -i 试卷.jpg -o out_dir   # 指定输出目录

依赖:  pip install rapidocr-onnxruntime opencv-python numpy
"""
import os
import sys
import re
import argparse

import numpy as np
import cv2

# ---------- 中文路径读写 ----------
def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok

# ---------- 题号正则 ----------
# 大题: 一、 二、 第三题 十、 等
PAT_BIG = re.compile(r'^\s*第?[一二三四五六七八九十百]+[、.．题]')
# 小题: 1. 1、 （1） (1) 1) ①  等
PAT_SMALL = re.compile(r'^\s*([(（]\d{1,2}[)）]|\d{1,2}[.．、)]|[①②③④⑤⑥⑦⑧⑨⑩])')

def qlevel(text):
    """返回 'big' / 'small' / None"""
    t = text.strip()
    if PAT_BIG.match(t):
        return 'big'
    if PAT_SMALL.match(t):
        return 'small'
    return None

# ---------- OCR 行聚类 ----------
def box_xyxy(box):
    # box: [[x,y],[x,y],[x,y],[x,y]]
    xs = [p[0] for p in box]; ys = [p[1] for p in box]
    return min(xs), min(ys), max(xs), max(ys)

def cluster_lines(ocr_result):
    """把 OCR 检测框按行聚类, 返回 [{y0,y1,text,boxes}] 自上而下"""
    items = []
    for box, text, _score in ocr_result:
        x1, y1, x2, y2 = box_xyxy(box)
        items.append([y1, y2, x1, x2, text])
    items.sort(key=lambda a: a[0])            # 按顶部 y 排序
    lines = []
    for y1, y2, x1, x2, text in items:
        if lines and y1 < lines[-1]['y1'] + (lines[-1]['y2'] - lines[-1]['y1']) * 0.6:
            ln = lines[-1]
            ln['y1'] = min(ln['y1'], y1); ln['y2'] = max(ln['y2'], y2)
            ln['parts'].append((x1, text))
        else:
            lines.append({'y1': y1, 'y2': y2, 'parts': [(x1, text)]})
    out = []
    for ln in lines:
        ln['parts'].sort(key=lambda p: p[0])  # 同行按 x 排序拼文字
        ln['text'] = ' '.join(t for _, t in ln['parts'])
        out.append(ln)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-i', '--input', required=True, help='试卷图片路径')
    ap.add_argument('-o', '--out', default='questions_out', help='输出目录')
    ap.add_argument('--pre', action='store_true', help='先过 scan2 预处理(摆正+增强)')
    ap.add_argument('--pad', type=int, default=8, help='切图边距(像素)')
    args = ap.parse_args()

    img = imread_unicode(args.input)
    if img is None:
        print('读取失败:', args.input); sys.exit(1)
    print('图像尺寸:', img.shape[1], 'x', img.shape[0])

    # 可选: 复用 scan2 预处理
    if args.pre:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bin'))
        from scan2 import scan2
        img = scan2(img, warp=True, camscanner=True)
        print('已过 scan2 预处理')

    # OCR
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    result, _ = ocr(img)
    if not result:
        print('OCR 未识别到任何文字'); sys.exit(0)
    print('OCR 识别到 %d 个文本框' % len(result))

    lines = cluster_lines(result)
    print('聚类为 %d 行' % len(lines))

    # 找题号起点
    markers = []                       # (行索引, 级别)
    for idx, ln in enumerate(lines):
        lv = qlevel(ln['text'])
        if lv:
            markers.append((idx, lv))
            print('  [题号] 行%d %-5s 文本: %s' % (idx, lv, ln['text'][:30]))
    if not markers:
        print('未匹配到任何题号, 整张图作为 1 题'); markers = [(0, 'big')]

    # 切题: 每题从其题号行 -> 下一题号行之前
    os.makedirs(args.out, exist_ok=True)
    H, W = img.shape[:2]
    preview = img.copy()
    qlist = []
    for i, (start, lv) in enumerate(markers):
        end = markers[i + 1][0] if i + 1 < len(markers) else len(lines)
        seg = lines[start:end]
        y1 = int(max(0, min(l['y1'] for l in seg) - args.pad))
        y2 = int(min(H, max(l['y2'] for l in seg) + args.pad))
        x1 = int(max(0, min(p[0] for l in seg for p in [(pp[0],) for pp in l['parts']]) - args.pad))
        x2 = int(min(W, max(l['parts'][-1][0] + 60 for l in seg) + args.pad))  # 粗略右侧
        x2 = int(min(W, x2))
        crop = img[y1:y2, :]            # 整行宽裁切, 保留版式
        fname = 'Q%02d_%s.jpg' % (i + 1, lv)
        imwrite_unicode(os.path.join(args.out, fname), crop)
        qlist.append((i + 1, lv, fname, (x1, y1, x2, y2), seg[0]['text'][:20]))
        # 预览图画框 (中文用 cv2 写不出, 用英文标号)
        cv2.rectangle(preview, (0, y1), (W, y2), (0, 0, 255), 2)
        cv2.putText(preview, 'Q%d' % (i + 1), (10, y1 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    imwrite_unicode(os.path.join(args.out, '_preview.jpg'), preview)
    print('\n===== 切分结果 =====')
    print('共切出 %d 道题 (大题/小题混合按题号编号)' % len(qlist))
    for n, lv, fn, box, head in qlist:
        print('  Q%-2d [%s] -> %-14s  开头: %s' % (n, lv, fn, head))
    print('\n预览图: %s' % os.path.join(args.out, '_preview.jpg'))
    print('单题图片目录: %s' % args.out)

if __name__ == '__main__':
    main()
