# -*- coding: utf-8 -*-
"""
part_jion: 把整图按高度平均分成 N 份, 逐份用 pmrnet2 大模型擦除, 再拼回一张.

思路(用户提出): 整图太高时模型对局部的处理效果不如只喂一部分;
  所以把图在高 h 上平分成 N 份(默认8份 -> 8张), 模型一一处理,
  最后按原样纵向拼接还原. 相邻份之间用羽化融合, 避免接缝.
不做 scan 预处理, 只用 pmrnet2 的模型擦除.

用法:
  python part_jion.py -i 输入.jpg
  python part_jion.py -i 输入.jpg -n 6            # 分成6份
  python part_jion.py -i 输入.jpg -o 输出.png
"""
import os
import sys
import math
import argparse

# torch 最先 import, 避免 Windows 下与 PyQt5/cv2 的 DLL 冲突
import torch

import numpy as np
import cv2

from model import PmrNet

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, 'checkpoints', 'best.pth')


# ================= 中文路径读写 =================
def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or '.png'
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


# ================= pmrnet2 推理 (滑窗 + 羽化融合, 与 test.py 同款) =================
def _feather(t):
    ramp = np.linspace(0, 1, t // 2 + 1)
    w1d = np.concatenate([ramp[:t // 2 + 1], ramp[-2::-1]])[:t]
    return np.outer(w1d, w1d).astype(np.float32)


class Eraser:
    """封装 pmrnet2 模型加载与全图滑窗擦除."""

    def __init__(self, weights=DEFAULT_WEIGHTS, tile=256):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = PmrNet().to(self.device)
        self.net.load_state_dict(torch.load(weights, map_location=self.device))
        self.net.eval()
        self.tile = tile

    @torch.no_grad()
    def erase_full(self, img_rgb):
        """对一张 RGB 图擦除, 返回 RGB uint8."""
        t = self.tile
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
                x = torch.from_numpy(block.transpose(2, 0, 1)[None].copy()).to(self.device)
                x = x.float() / 255.0
                y, _ = self.net(x)
                y = y.clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
                acc[i:i + t, j:j + t] += y * feather
                wsum[i:i + t, j:j + t] += feather
        out = (acc / np.maximum(wsum, 1e-6) * 255).astype(np.uint8)
        return out[:img_rgb.shape[0], :img_rgb.shape[1]]


def _vert_ramp(length, core_start, core_end):
    """生成纵向权重: 在 [core_start, core_end) 内为1, 两端线性过渡到0."""
    w = np.ones(length, np.float32)
    ramp_len = max(1, min(core_start, length - core_end))
    if core_start > 0:
        w[:core_start] = np.linspace(0, 1, core_start)
    if core_end < length:
        w[core_end:] = np.linspace(1, 0, length - core_end)
    return w


def process_parts(img_bgr, eraser, n_parts=4, overlap=128):
    """按高度平分成 n_parts 份, 逐份擦除后羽化拼接, 返回 BGR uint8.
    img_bgr : 原图 BGR
    eraser  : 已加载的 Eraser
    n_parts : 分成几份 (默认4)
    overlap : 相邻份重叠像素数, 用于羽化融合消除接缝 (默认128)
    """
    h, w = img_bgr.shape[:2]
    n = max(1, int(n_parts))
    base = h // n
    # 每份的"核心区间" [y0, y1)
    cores = []
    for i in range(n):
        y0 = i * base
        y1 = h if i == n - 1 else (i + 1) * base
        cores.append((y0, y1))

    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w, 1), np.float32)

    for (y0, y1) in cores:
        # 向上下各扩 overlap 形成处理区, 避免接缝
        a = max(0, y0 - overlap)
        b = min(h, y1 + overlap)
        strip = img_bgr[a:b, :, :]                       # BGR
        strip_rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
        res_rgb = eraser.erase_full(strip_rgb)           # 擦除这份
        res = cv2.cvtColor(res_rgb, cv2.COLOR_RGB2BGR)
        # 该份在处理区内的核心范围 -> 转成全局权重
        cs = y0 - a          # 核心起点在 strip 内的偏移
        ce = y1 - a          # 核心终点在 strip 内的偏移
        w1d = _vert_ramp(b - a, cs, ce)
        w2d = w1d[:, None, None]                            # (L,1,1)
        acc[a:b] += res.astype(np.float32) * w2d
        wsum[a:b] += w2d

    out = (acc / np.maximum(wsum, 1e-6)).clip(0, 255).astype(np.uint8)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('-i', '--image', required=True, help='输入试卷图')
    ap.add_argument('-o', '--output', default='', help='输出路径(默认 原名_parts.png)')
    ap.add_argument('-n', '--n-parts', type=int, default=8, help='高度平分成几份(默认8)')
    ap.add_argument('--overlap', type=int, default=128, help='相邻份重叠像素(羽化,默认128)')
    ap.add_argument('--weights', default=DEFAULT_WEIGHTS, help='模型权重路径')
    args = ap.parse_args()

    img = imread_unicode(args.image)
    if img is None:
        raise SystemExit('读取失败: ' + args.image)

    eraser = Eraser(weights=args.weights)
    print('模型已加载, 设备:', eraser.device, '| 分成', args.n_parts, '份')
    res = process_parts(img, eraser, n_parts=args.n_parts, overlap=args.overlap)

    out = args.output
    if not out:
        stem = os.path.splitext(os.path.basename(args.image))[0]
        out = os.path.join(os.path.dirname(args.image) or '.', stem + '_parts.png')
    if imwrite_unicode(out, res):
        print('done ->', os.path.abspath(out))
