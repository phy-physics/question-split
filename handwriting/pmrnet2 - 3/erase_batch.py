# -*- coding: utf-8 -*-
"""erase_batch: 批量手写字迹消除 (供 output_qt "保存并消除字迹" 按钮调用)

与 annotate_gui 界面流水线同款, 但省略 scan2 预处理与人工标注环节:
  每张图 -> part_jion 分份擦除(pmrnet2 滑窗+羽化, 默认8份)
        -> scan3 清残影 -> 存同名 png

用法: python erase_batch.py --input 图片文件夹或单图 [--parts 8] [--outdir 输出目录]
"""
import os
import sys
import glob
import time
import argparse

ROOT = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(ROOT, 'bin')
for p in (ROOT, BIN):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch                      # torch 最先 import, 避免 Windows 下与 cv2 的 DLL 冲突
import numpy as np
import cv2

from scan2 import imread_unicode, imwrite_unicode
from scan3 import scan3
from part_jion import Eraser, process_parts

ap = argparse.ArgumentParser()
ap.add_argument('--input', required=True, help='图片文件夹或单张图')
ap.add_argument('--outdir', default='', help='输出目录(默认原地: 覆盖输入所在目录)')
ap.add_argument('--parts', type=int, default=8,
                help='按高度平分几份逐份擦再羽化拼回(annotate_gui 默认8; 1=整图直接擦)')
ap.add_argument('--weights', default=os.path.join(ROOT, 'checkpoints', 'best.pth'))
args = ap.parse_args()

if os.path.isdir(args.input):
    files = sorted(glob.glob(os.path.join(args.input, '*')))
    files = [f for f in files
             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
else:
    files = [args.input]
outdir = args.outdir or (args.input if os.path.isdir(args.input)
                         else os.path.dirname(args.input) or '.')
os.makedirs(outdir, exist_ok=True)

eraser = Eraser(weights=args.weights)
print('模型已加载 device=%s 分%d份擦除' % (eraser.device, args.parts), flush=True)

for f in files:
    img = imread_unicode(f)
    if img is None:
        print('skip', f, flush=True)
        continue
    t0 = time.time()
    erased = process_parts(img, eraser, n_parts=args.parts, overlap=128)
    final = scan3(erased, warp=False)          # 模型擦完后清残影(annotate_gui 同款)
    name = os.path.splitext(os.path.basename(f))[0] + '.png'
    imwrite_unicode(os.path.join(outdir, name), final)
    print('%-40s 擦除+scan3 done %.1fs -> %s'
          % (os.path.basename(f), time.time() - t0, name), flush=True)

print('all results in:', os.path.abspath(outdir), flush=True)
