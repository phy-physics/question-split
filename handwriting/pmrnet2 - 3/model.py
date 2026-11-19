# -*- coding: utf-8 -*-
"""
PmrNet —— 论文原版结构 (PyTorch 实现, 参考 Paddle 版代码转换)

结构: 4 级编码/解码 U-Net + 分离卷积 + 残差学习 (pred = inp + x)
  - 头尾用普通卷积, 中间全部深度可分离卷积(省计算量)
  - encoder 用 5x5 分离卷积提感受野, 下采样用 stride=2 卷积
  - decoder 用 3x3 分离卷积, 上采样用 2x2 反卷积
  - 跳连融合前先用 3x3 分离卷积对 encoder 特征做通道对齐, 再逐元素相加
输入边长需为 16 的倍数 (训练裁 256、推理滑窗 tile=256 均满足)
"""
import torch
import torch.nn as nn


class Conv2D(nn.Module):
    """卷积封装: is_seperable=True 时用深度可分离卷积; has_relu=True 时后接 ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size,
                 padding=0, stride=1, is_seperable=False, has_relu=False):
        super().__init__()
        if is_seperable:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding,
                          groups=in_channels),
                nn.Conv2d(in_channels, out_channels, 1),
            )
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.relu = nn.ReLU(inplace=True) if has_relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


def sep_conv(in_c, out_c, k):
    """KxK depthwise + 1x1 pointwise (SepConv Block)"""
    return nn.Sequential(
        nn.Conv2d(in_c, in_c, k, 1, k // 2, groups=in_c),
        nn.Conv2d(in_c, out_c, 1),
    )


class SepBlock(nn.Module):
    """SepConv -> ReLU -> SepConv -> 与输入相加 (encoder/decoder 里的残差块)"""

    def __init__(self, c, k=5):
        super().__init__()
        self.c1 = sep_conv(c, c, k)
        self.act = nn.ReLU(inplace=True)
        self.c2 = sep_conv(c, c, k)

    def forward(self, x):
        y = self.c2(self.act(self.c1(x)))
        return self.act(x + y)


class DownsampleBlock(nn.Module):
    """5x5 SepConv(stride=2) -> ReLU -> 5x5 SepConv -> 残差相加, 通道数在第一步升到 out_c"""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.c1 = nn.Sequential(
            nn.Conv2d(in_c, out_c, 5, 2, 2, groups=in_c),
            nn.Conv2d(out_c, out_c, 1))
        self.act = nn.ReLU(inplace=True)
        self.c2 = sep_conv(out_c, out_c, 5)

    def forward(self, x):
        y = self.act(self.c1(x))
        return self.act(y + self.c2(y))


class EncoderStage(nn.Module):
    """下采样 + num_blocks 个 5x5 残差块"""

    def __init__(self, in_channels, out_channels, num_blocks):
        super().__init__()
        self.down = DownsampleBlock(in_channels, out_channels)
        self.blocks = nn.Sequential(*[SepBlock(out_channels, k=5)
                                      for _ in range(num_blocks)])

    def forward(self, x):
        return self.blocks(self.down(x))


class UpsampleBlock(nn.Module):
    """2x2 反卷积上采样, 通道数 in_c -> out_c"""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, 2, stride=2)

    def forward(self, x):
        return self.up(x)


class DecoderStage(nn.Module):
    """上采样 + encoder 特征 3x3 分离卷积对齐通道后相加 + 3x3 残差块"""

    def __init__(self, in_channels, skip_in_channels, out_channels):
        super().__init__()
        self.up = UpsampleBlock(in_channels, out_channels)
        self.skip_conv = Conv2D(skip_in_channels, out_channels, 3,
                                padding=1, is_seperable=True, has_relu=True)
        self.block = SepBlock(out_channels, k=3)

    def forward(self, inputs):
        x, skip = inputs
        return self.block(self.up(x) + self.skip_conv(skip))


class PmrNet(nn.Module):
    """PmrNet + 手写掩码分支 (方案一).

    输出两个东西:
      1) clean: 擦除手写后的干净图 (重建整张图, 残差学习 inp + 残差)
      2) mask : 单通道手写掩码, 值在 0~1, 越接近 1 越像"手写区"

    推理时按掩码融合: 掩码区用 clean(擦掉笔迹), 非掩码区直接保留原图 inp.
    -> 印刷字只要被模型判成"非手写", 就一个像素都不会被改动, 彻底解决误删.
    """

    def __init__(self, in_channels=3):
        super().__init__()

        # ---- 共享编解码骨干 (与原版 PmrNet 完全一致) ----
        self.conv0 = Conv2D(in_channels, 16, kernel_size=3, padding=1, stride=1,
                            is_seperable=False, has_relu=True)
        self.enc1 = EncoderStage(16, 64, num_blocks=2)
        self.enc2 = EncoderStage(64, 128, num_blocks=2)
        self.enc3 = EncoderStage(128, 256, num_blocks=4)
        self.enc4 = EncoderStage(256, 512, num_blocks=4)

        self.encdec = Conv2D(512, 64, kernel_size=3, padding=1, stride=1,
                             is_seperable=True, has_relu=True)
        self.dec1 = DecoderStage(64, 256, 64)
        self.dec2 = DecoderStage(64, 128, 32)
        self.dec3 = DecoderStage(32, 64, 32)
        self.dec4 = DecoderStage(32, 16, 16)

        self.out0 = SepBlock(16, k=3)

        # ---- 分支一: 重建头, 输出 3 通道残差 (加上 inp 即干净图) ----
        self.out1 = Conv2D(16, in_channels, kernel_size=3, stride=1, padding=1,
                           is_seperable=False, has_relu=False)

        # ---- 分支二 (新增): 掩码头, 输出 1 通道, 经 sigmoid 变 0~1 的手写概率图 ----
        self.mask_head = Conv2D(16, 1, kernel_size=3, stride=1, padding=1,
                                is_seperable=False, has_relu=False)

    def forward(self, inp):
        # 共享特征提取
        conv0 = self.conv0(inp)
        conv1 = self.enc1(conv0)
        conv2 = self.enc2(conv1)
        conv3 = self.enc3(conv2)
        conv4 = self.enc4(conv3)
        conv5 = self.encdec(conv4)

        up3 = self.dec1((conv5, conv3))
        up2 = self.dec2((up3, conv2))
        up1 = self.dec3((up2, conv1))
        x = self.dec4((up1, conv0))
        f = self.out0(x)  # 两个分支共用的解码特征 (16 通道)

        # 分支一: 干净重建图 (残差学习)
        residual = self.out1(f)
        clean = inp + residual

        # 分支二: 手写掩码 (sigmoid 压到 0~1)
        mask = torch.sigmoid(self.mask_head(f))

        # 按掩码融合: 手写区用 clean, 其余原样保留 -> 印刷字不会被动
        out = inp * (1.0 - mask) + clean * mask

        return out, mask


if __name__ == '__main__':
    net = PmrNet()
    n = sum(p.numel() for p in net.parameters())
    print('PmrNet 参数量: {:.2f}M'.format(n / 1e6))
    out, mask = net(torch.randn(1, 3, 256, 256))
    print('输入(1,3,256,256) -> 输出图', tuple(out.shape), '掩码', tuple(mask.shape))
