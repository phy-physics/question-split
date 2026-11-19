# -*- coding: utf-8 -*-
"""
生成手写擦除数据集:
  遍历 bin-out 下所有图片 -> 背景归一化(scan2) -> PmrNet 擦除手写 -> 清残影(scan3)
  输出到 bin-out-scan, 作为干净数据集.

用法(在 pmrnet 根目录运行):
  set PYTHONDONTWRITEBYTECODE=1
  python bin/gen_dataset.py
  python bin/gen_dataset.py --src bin/bin-out --dst bin/bin-out-scan
"""
import os
import sys
import glob
import time
import argparse

import numpy as np
import cv2
import torch

# 保证能 import 同目录的 scan2/scan3, 以及上一级的 model
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from scan2 import color_normalize, imread_unicode, imwrite_unicode
from scan3 import ghost_clean
from model import PmrNet

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


# ---------- 滑窗推理(从 test.py 内联, 避免 import 触发其顶层 argparse) ----------
def _feather(t):
    ramp = np.linspace(0, 1, t // 2 + 1)
    w1d = np.concatenate([ramp[:t // 2 + 1], ramp[-2::-1]])[:t]
    return np.outer(w1d, w1d).astype(np.float32)


@torch.no_grad()
def erase_full(net, img_rgb, tile=256):
    t = tile
    stride = t // 2
    pad_h = (stride - img_rgb.shape[0] % stride) % stride + (t - stride)
    pad_w = (stride - img_rgb.shape[1] % stride) % stride + (t - stride)
    padded = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    h, w, _ = padded.shape
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w, 1), np.float32)
    feather = _feather(t)[:, :, None]
    for i in range(0, h - t + 1, stride):
        for j in range(0, w - t + 1, stride):
            block = padded[i:i + t, j:j + t]
            x = torch.from_numpy(block.transpose(2, 0, 1)[None].copy()).to(DEV)
            x = x.float() / 255.0
            y, _ = net(x)
            y = y.clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
            acc[i:i + t, j:j + t] += y * feather
            wsum[i:i + t, j:j + t] += feather
    out = (acc / np.maximum(wsum, 1e-6) * 255).astype(np.uint8)
    return out[:img_rgb.shape[0], :img_rgb.shape[1]]


def process_one(net, bgr):
    """scan2 归一化 -> 擦除 -> scan3 清残影. 返回 BGR uint8."""
    # 1. 背景归一化(保彩色). 这些图已是截图/较正的扫描件, 不做透视(warp=False 安全)
    norm = color_normalize(bgr)
    # 2. 模型擦除(模型吃 RGB)
    rgb = cv2.cvtColor(norm, cv2.COLOR_BGR2RGB)
    res = erase_full(net, rgb)
    res_bgr = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)
    # 3. 清残影
    clean = ghost_clean(res_bgr)
    return clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(HERE, 'bin-out'))
    ap.add_argument('--dst', default=os.path.join(HERE, 'bin-out-scan'))
    ap.add_argument('--weights', default=os.path.join(ROOT, 'checkpoints', 'best.pth'))
    ap.add_argument('--tile', type=int, default=256)
    args = ap.parse_args()

    net = PmrNet().to(DEV)
    net.load_state_dict(torch.load(args.weights, map_location=DEV))
    net.eval()
    print('loaded model:', args.weights, '| device:', DEV)

    os.makedirs(args.dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.src, '*')))
    files = [f for f in files if f.lower().endswith(IMG_EXTS)]
    print('found %d images in %s' % (len(files), args.src))

    for idx, f in enumerate(files, 1):
        bgr = imread_unicode(f)
        if bgr is None:
            print('[%d/%d] SKIP read fail: %s' % (idx, len(files), f))
            continue
        t0 = time.time()
        try:
            out = process_one(net, bgr)
        except Exception as e:
            print('[%d/%d] ERROR %s: %s' % (idx, len(files), os.path.basename(f), e))
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        out_path = os.path.join(args.dst, stem + '.png')
        if imwrite_unicode(out_path, out):
            print('[%d/%d] %-40s %.1fs -> %s' % (
                idx, len(files), os.path.basename(f), time.time() - t0,
                os.path.basename(out_path)))
        else:
            print('[%d/%d] WRITE FAIL: %s' % (idx, len(files), out_path))

    print('all done ->', os.path.abspath(args.dst))


if __name__ == '__main__':
    main()
