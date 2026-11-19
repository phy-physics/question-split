# -*- coding: utf-8 -*-
"""
训练脚本 (AI Studio GPU / 本地均可).

【这个脚本要实现的效果】
  训练 PmrNet(+手写掩码分支), 让网络同时学会两件事:
    1) 擦除手写: 输入"带手写的图", 输出尽量接近"干净底图" (重建损失)
    2) 区分手写/印刷: 额外输出一张掩码, 精确圈出"哪些像素是手写" (掩码损失, 本次新增)
  推理时按掩码融合: 只在掩码区用擦除结果, 其余原样保留 -> 印刷字不会被误删.

AI Studio / 别人 GPU 电脑用法:
  1. 改文件顶部配置区的 DATA_DIR 指向数据集(需含 train/ 和 train_label/),
     或保持默认, 命令行 --data_dir 可临时覆盖
  2. 终端运行:  python train.py
     等价于:   python train.py --data_dir dataset --epochs 100 --batchSize 16
  3. 训练完下载 checkpoints/best.pth 回本地

本地冒烟测试:
     python train.py --data_dir "E:/试卷手写文字去除" --epochs 2 --quick
"""
import os
import time
import math
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import PmrNet        # 网络结构 (含新增的掩码分支)
from dataset import EraseDataset # 数据集加载 + 增强 (已自动生成手写区 mask 标准答案)

# ============ 配置区: 改这里即可换数据集重新训练 ============
DATA_DIR = r'E:\phy\test paper'   # 数据集根目录, 里面需有 train/ 和 train_label/
EPOCHS = 400                        # 训练轮数 (把全部数据完整过一遍 = 1 个 epoch)
BATCH_SIZE = 16                     # 批大小, 一次喂 16 张; 显存不够就调小到 8
LR = 5e-4                           # 学习率, 控制每步权重更新的幅度
# ==========================================================

# ---------- 命令行参数: 不传参时全部用上方配置区的默认值 ----------
parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', type=str, default=DATA_DIR,
                    help='含 train/ 和 train_label/ 两个子目录的根路径(默认用上方 DATA_DIR)')
parser.add_argument('--save_dir', type=str, default='checkpoints', help='权重/对比图保存目录')
parser.add_argument('--epochs', type=int, default=EPOCHS)
parser.add_argument('--batchSize', type=int, default=BATCH_SIZE)
parser.add_argument('--lr', type=float, default=LR)
parser.add_argument('--crop', type=int, default=256, help='训练时随机裁剪的块大小')
parser.add_argument('--workers', type=int, default=2, help='DataLoader 后台进程数(仅 GPU 时启用)')
parser.add_argument('--max_pairs', type=int, default=0, help='限制训练对数(0=全部), 用于CPU快速试跑')
parser.add_argument('--quick', action='store_true', help='冒烟测试: 只跑少量样本, 验证流程能跑通')


def main():
    args = parser.parse_args()

    # ===== 1. 选设备: 有 NVIDIA 显卡就用 GPU(cuda), 否则 CPU =====
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    if device.type == 'cuda':
        print('gpu:', torch.cuda.get_device_name(0))  # 打印显卡型号, 确认用的是 GPU

    # 建立输出文件夹, 用来存 best.pth / final.pth / sample3.png
    os.makedirs(args.save_dir, exist_ok=True)

    # ===== 2. 检查数据集路径 =====
    # 要求目录结构:
    #   data_dir/train/        带手写字的原图
    #   data_dir/train_label/  对应的干净底图 (文件名主干需与 train 一致)
    train_dir = os.path.join(args.data_dir, 'train')
    label_dir = os.path.join(args.data_dir, 'train_label')
    if not os.path.isdir(label_dir):
        raise SystemExit('找不到 {} / {}, 检查 --data_dir'.format(train_dir, label_dir))

    # ===== 3. 组装数据集, 并切出 训练集 / 验证集 =====
    # augment=True: 训练集每次取样本都随机裁 256x256 + 翻转 + 亮度扰动
    #               一张原图能变出无穷多样本, 防止模型死记硬背
    train_set = EraseDataset(train_dir, label_dir, crop=args.crop, augment=True)
    n_all = len(train_set)                     # 总配对数
    n_val = min(81, max(1, n_all // 10))       # 验证集: 约 1/10, 最多 81 对
    n_tr = n_all - n_val                       # 训练集 = 其余的
    if args.quick:                             # 冒烟模式: 用极少样本跑通流程
        n_tr, n_val = 8, 2
    if args.max_pairs > 0:                     # CPU 试跑: 限制训练对数
        n_tr = min(n_tr, args.max_pairs)
    train_set.pairs = train_set.pairs[:n_tr]                 # 训练集取前 n_tr 对
    val_set = EraseDataset(train_dir, label_dir, crop=args.crop, augment=False)
    val_set.pairs = val_set.pairs[n_all - n_val: n_all - n_val + n_val]  # 验证集从尾部切, 不重叠
    print('train pairs: {}, val pairs: {}'.format(len(train_set), len(val_set)))

    # ===== 4. 建 DataLoader: 自动组 batch / 打乱 / 后台多进程读图 =====
    train_loader = DataLoader(train_set, batch_size=args.batchSize, shuffle=True,
                              num_workers=args.workers if device.type == 'cuda' else 0,
                              drop_last=True,            # 丢掉凑不满一个 batch 的零头
                              pin_memory=(device.type == 'cuda'))  # 加速 内存->显存 拷贝
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)

    # ===== 5. 建网络 + 优化器 =====
    net = PmrNet().to(device)                   # 模型搬上 GPU
    print('params: {:.2f}M'.format(sum(p.numel() for p in net.parameters()) / 1e6))

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)  # 负责更新权重
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs) # 学习率平滑下降

    # ===== 6. 损失函数: 重建损失 + 掩码分类损失 =====
    # pred    : 网络输出的擦除结果图
    # gt      : 干净底图 (标准答案)
    # mask_pred: 网络预测的手写掩码 (0~1 概率)
    # mask_gt : 数据集自动生成的手写掩码标准答案 (0=非手写, 1=手写)
    def criterion(pred, gt, mask_pred, mask_gt):
        # 1) 重建损失: 输出图与干净底图的 L1 距离
        #    手写区权重 x8 -> 逼网络把重点放在"把字擦干净"
        l1 = torch.abs(pred - gt)
        weighted = l1 * (1.0 + 7.0 * mask_gt)
        rec_loss = weighted.mean() + l1.mean()
        # 2) 掩码损失(本次新增): 让网络学会"哪个像素是手写"
        #    用二分类交叉熵(BCE): 预测越接近标准答案, 这项越小
        mask_loss = nn.functional.binary_cross_entropy(mask_pred, mask_gt)
        # 两项相加: 1.0 是掩码损失的权重系数, 平衡两个任务
        return rec_loss + 1.0 * mask_loss

    # ===== 7. 训练主循环: 每个 epoch 把训练集完整过一遍 =====
    best_psnr = -1.0
    for epoch in range(args.epochs):
        net.train()                   # 切训练模式
        t0 = time.time()
        run_loss = 0.0
        # --- 7a. 逐 batch: 前向 -> 算 loss -> 反向传播 -> 更新权重 ---
        for it, (inp, gt, mask) in enumerate(train_loader):
            inp, gt, mask = inp.to(device), gt.to(device), mask.to(device)  # 数据上 GPU
            pred, m = net(inp)              # 前向: 同时拿到 输出图 和 预测掩码
            loss = criterion(pred, gt, m, mask)  # 重建损失 + 掩码损失
            opt.zero_grad()                 # 清掉上一轮的梯度
            loss.backward()                 # 反向传播: 算每个权重的梯度
            opt.step()                      # 按梯度更新权重
            run_loss += loss.item()
            if args.quick and it > 3:       # 冒烟模式: 每个 epoch 只跑 4 个 batch
                break
        sched.step()                        # 每轮结束调低一次学习率

        # --- 7b. 验证: 在没参与训练的图上算 PSNR, 越高越接近干净底图 ---
        net.eval()                          # 切评估模式
        psnr_list = []
        with torch.no_grad():               # 验证不需要梯度, 省显存提速
            for inp, gt, mask in val_loader:
                inp, gt = inp.to(device), gt.to(device)
                pred, _ = net(inp)          # 验证只看输出图, 忽略掩码
                pred = pred.clamp(0, 1)
                mse = torch.mean((pred - gt) ** 2).item()
                psnr_list.append(10 * math.log10(1.0 / max(mse, 1e-10)))
        psnr = float(np.mean(psnr_list))
        print('epoch {:3d} | loss {:.4f} | val PSNR {:.2f} dB | {:.1f}s'.format(
            epoch, run_loss / max(1, len(train_loader)), psnr, time.time() - t0))

        # --- 7c. 验证分数创新高就存 best.pth + 四联对比图 ---
        if psnr > best_psnr:
            best_psnr = psnr
            torch.save(net.state_dict(), os.path.join(args.save_dir, 'best.pth'))
            print('  -> saved best.pth (PSNR {:.2f})'.format(psnr))
            # 四联图: [输入 | 输出 | 预测掩码 | 标准答案]
            # 重点看第三栏掩码: 手写亮、印刷字和背景黑 = 学会区分了
            with torch.no_grad():
                inp, gt, _ = val_set[0]
                pred, m = net(inp.unsqueeze(0).to(device))
                pred = pred.clamp(0, 1)[0]
                inp_np = (inp.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                pred_np = (pred.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                gt_np = (gt.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                mask_np = np.repeat((m[0, 0].cpu().numpy() * 255).astype(np.uint8)[:, :, None], 3, axis=2)
                row = np.concatenate([inp_np, pred_np, mask_np, gt_np], axis=1)
                row = cv2.cvtColor(row, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(args.save_dir, 'sample3.png'), row)

    # ===== 8. 全部轮次跑完, 存最终权重 final.pth =====
    # 注意: 实际用 best.pth(验证集最优), 而不是 final.pth(最后一轮, 可能过拟合)
    torch.save(net.state_dict(), os.path.join(args.save_dir, 'final.pth'))
    print('done. best val PSNR = {:.2f} dB'.format(best_psnr))


# Windows 下 DataLoader 多进程要求主逻辑必须在 __main__ 保护内, 否则报 spawn 错
if __name__ == '__main__':
    main()
