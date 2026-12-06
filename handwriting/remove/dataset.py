# -*- coding: utf-8 -*-
"""
数据集模块: 把"带手写的原图"和"干净底图"配成对, 喂给训练.

核心做了 3 件事:
  1) 配对: 按文件名主干, 把 train/ 的输入图 和 train_label/ 的干净图 一一对应
  2) 数据增强: 训练时随机裁 256x256 小块 + 翻转 + 亮度扰动
              (等效把 1081 张放大成几万个样本, 缓解数据太少导致的死记硬背)
  3) 生成手写掩码 mask: 输入图和干净图相减, 差异大的像素 = 手写区 (0/1)
              训练时既用来给擦除损失加权, 也是掩码分支的"标准答案"
"""
import os
import glob
import random
import numpy as np
import cv2 
import torch
from torch.utils.data import Dataset


def _load_pair_files(train_dir, label_dir):
    """按文件名主干(去掉扩展名)把 输入图 与 干净标签图 配成对.
    例如 dehw_train_00001.jpg (输入) <-> dehw_train_00001.png (干净) 配成一对."""
    labels = {}
    for p in glob.glob(os.path.join(label_dir, '*')):
        stem = os.path.splitext(os.path.basename(p))[0]
        labels[stem] = p
    pairs = []
    for p in glob.glob(os.path.join(train_dir, '*')):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in labels:
            pairs.append((p, labels[stem]))
    return pairs


class EraseDataset(Dataset):
    """擦除任务数据集. 每次 __getitem__ 返回 (输入图, 干净图, 手写掩码)."""

    def __init__(self, train_dir, label_dir, crop=256, augment=True):
        self.pairs = _load_pair_files(train_dir, label_dir)
        self.crop = crop
        self.augment = augment
        if not self.pairs:
            raise RuntimeError('未找到任何配对图片, 检查目录: {} / {}'.format(train_dir, label_dir))

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _read(path):
        """读图: 用 np.fromfile + imdecode 而非 cv2.imread.
        原因: Windows 下 imread 读不了含中文/空格的路径, 这套写法兼容中文路径."""
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _random_crop(self, inp, gt):
        """从一张大图里随机剪下一块 crop x crop 的小图.
        输入图和干净图必须在同一位置裁剪, 否则就对不上了."""
        h, w, _ = inp.shape
        c = self.crop
        if h <= c or w <= c:
            inp = cv2.resize(inp, (max(w, c), max(h, c)))
            gt = cv2.resize(gt, (max(w, c), max(h, c)))
            h, w, _ = inp.shape
        i = random.randint(0, h - c)
        j = random.randint(0, w - c)
        return inp[i:i + c, j:j + c], gt[i:i + c, j:j + c]

    def __getitem__(self, idx):
        """取第 idx 个样本: 返回 (输入图张量, 干净图张量, 手写掩码张量)."""
        inp_path, gt_path = self.pairs[idx]
        inp = self._read(inp_path).astype(np.float32) / 255.0
        gt = self._read(gt_path).astype(np.float32) / 255.0

        if self.augment:
            inp, gt = self._random_crop(inp, gt)
            if random.random() < 0.5:
                inp, gt = inp[:, ::-1, :], gt[:, ::-1, :]
            if random.random() < 0.5:
                inp, gt = inp[::-1, :, :], gt[::-1, :, :]
            if random.random() < 0.3:
                b = random.uniform(0.85, 1.15)
                inp = np.clip(inp * b, 0, 1)
                gt = np.clip(gt * b, 0, 1)
        else:
            c = self.crop
            inp = cv2.resize(inp, (c, c))
            gt = cv2.resize(gt, (c, c))

        # ---- 自动生成手写区掩码 ----
        # 输入图与干净图逐像素差异: 差异大的地方就是手写笔迹所在
        # 0.06 是阈值: 差异超过它判为手写(=1), 否则为背景/印刷(=0)
        diff = np.abs(inp - gt).mean(axis=2, keepdims=True)
        mask = (diff > 0.06).astype(np.float32)

        inp = torch.from_numpy(inp.transpose(2, 0, 1).copy())
        gt = torch.from_numpy(gt.transpose(2, 0, 1).copy())
        mask = torch.from_numpy(mask.transpose(2, 0, 1).copy())
        return inp, gt, mask
