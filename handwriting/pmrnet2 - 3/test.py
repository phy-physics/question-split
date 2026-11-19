# -*- coding: utf-8 -*-
"""
推理脚本: 对图片(或整个目录)做手写擦除.

用法:
  python test.py --input 单张图.jpg --weights checkpoints/best.pth
  python test.py --input 图片目录 --weights checkpoints/best.pth --outdir results

选项:
  --tile  滑窗大小(默认256), 显存/内存大可调高

整体流程:
  读入一张试卷图 -> 转 RGB -> 切成有重叠的滑窗 tile, 逐块过模型擦除
  -> 用羽化权重把重叠块融合成一整张 -> 转回 BGR 保存.
滑窗的意义: 模型训练时吃的是小图(如256x256), 推理时整图太大无法一次进网,
  所以把整图切成小 tile 逐块推理; 块与块之间 50% 重叠 + 羽化, 是为了消除接缝.
"""
import os
import glob
import time
import argparse
import numpy as np
import cv2
import torch

from model import PmrNet

# ---------------- 命令行参数 ----------------
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, required=True, help='图片或目录')
parser.add_argument('--weights', type=str, default='checkpoints/best.pth')
parser.add_argument('--outdir', type=str, default='erase_results')
parser.add_argument('--tile', type=int, default=256)
args = parser.parse_args()

# ---------------- 加载模型 ----------------
# 有 GPU 用 GPU, 否则 CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = PmrNet().to(device)                                   # 搭好网络结构
net.load_state_dict(torch.load(args.weights, map_location=device))  # 载入训练好的权重
net.eval()                                                  # 切到推理模式(关闭 dropout 等)
print('loaded', args.weights)

os.makedirs(args.outdir, exist_ok=True)                     # 输出目录, 存在则不报错

# ---------------- 收集要处理的文件列表 ----------------
if os.path.isdir(args.input):
    # 输入是目录: 取出目录下所有图片并按名字排序
    files = sorted(glob.glob(os.path.join(args.input, '*')))
    files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
else:
    # 输入是单张图: 直接放进列表
    files = [args.input]


def _feather(t):
    """线性羽化权重图: 块中心权重高、边缘权重低, 用于重叠块融合消除接缝.

    原理: 先造一个一维的"中间高两头低"的权重 ramp, 再外积(outer)成二维,
    这样每个 tile 中心贡献最大, 边缘贡献最小; 多个重叠 tile 加权平均后,
    就不会在块边界出现生硬的接缝.
    """
    ramp = np.linspace(0, 1, t // 2 + 1)                     # 0->1 的半段斜坡
    w1d = np.concatenate([ramp[:t // 2 + 1], ramp[-2::-1]])[:t]  # 拼成中间高、两端为0的一维权重
    return np.outer(w1d, w1d).astype(np.float32)             # 外积 -> 二维权重图


@torch.no_grad()                                            # 推理不需要梯度, 省显存
def erase_full(img_rgb):
    """滑窗推理: 50% 重叠 + 羽化加权融合, 避免块接缝.
    img_rgb : HxWx3 的 RGB 图(0~255 uint8)
    返回    : 同尺寸的擦除结果 RGB uint8
    """
    t = args.tile                                           # 滑窗边长
    stride = t // 2                                         # 步长 = 边长一半 -> 50% 重叠
    # 计算需要在右/下补多少像素, 使整图能被 stride 整除且覆盖到边缘
    pad_h = (stride - img_rgb.shape[0] % stride) % stride + (t - stride)
    pad_w = (stride - img_rgb.shape[1] % stride) % stride + (t - stride)
    # 用反射填充把图补到合适尺寸(反射填充比补0更自然, 边缘不会出现黑边)
    padded = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    h, w, _ = padded.shape
    acc = np.zeros((h, w, 3), np.float32)                   # 累加每个像素的加权结果
    wsum = np.zeros((h, w, 1), np.float32)                  # 累加每个像素的权重和
    feather = _feather(t)[:, :, None]                       # 羽化权重, 扩成 (t,t,1) 便于广播
    # 双层循环遍历所有滑窗位置
    for i in range(0, h - t + 1, stride):                   # 行方向(高度)
        for j in range(0, w - t + 1, stride):               # 列方向(宽度)
            block = padded[i:i + t, j:j + t]                # 取出当前 tile
            # numpy(HWC) -> torch(NCHW), 并转到 device
            x = torch.from_numpy(block.transpose(2, 0, 1)[None].copy()).to(device)
            x = x.float() / 255.0                           # 归一化到 0~1
            y, _ = net(x)                                   # 模型输出 (图, 掩码); 推理只用图
            y = y.clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)  # 夹回0~1 -> numpy(HWC)
            acc[i:i + t, j:j + t] += y * feather            # 加权累加
            wsum[i:i + t, j:j + t] += feather               # 权重累加
    # 加权平均并转回 0~255 uint8, 再裁掉补的 padding 还原原尺寸
    out = (acc / np.maximum(wsum, 1e-6) * 255).astype(np.uint8)
    return out[:img_rgb.shape[0], :img_rgb.shape[1]]


def imread_unicode(path):
    """兼容中文路径的 imread (cv2.imread 在 Windows 下不支持中文路径)."""
    data = np.fromfile(path, dtype=np.uint8)                # 先按字节读进内存
    return cv2.imdecode(data, cv2.IMREAD_COLOR)             # 再从内存解码成图片


# ---------------- 逐个文件处理 ----------------
for f in files:
    bgr = imread_unicode(f)
    if bgr is None:
        print('skip', f)                                    # 读不出来就跳过
        continue
    t0 = time.time()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)              # cv2 默认 BGR, 模型要 RGB
    res = erase_full(rgb)                                   # 滑窗擦除
    res_bgr = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)          # 转回 BGR 供保存
    name = os.path.splitext(os.path.basename(f))[0] + '.png'
    cv2.imwrite(os.path.join(args.outdir, name), res_bgr)   # 保存为 png
    print('{:40s} done in {:.2f}s -> {}'.format(os.path.basename(f), time.time() - t0, name))

print('all results in:', os.path.abspath(args.outdir))
