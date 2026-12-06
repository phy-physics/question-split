# -*- coding: utf-8 -*-
"""切页后处理：裁长分割线 + 裁四周空白边 + 页图拼长图（独立模块，方便单独调用）
用法示例:
    from cut_bumf import cut_rule_line, trim_blank, stitch_long
    page = trim_blank(cut_rule_line(page))
    long_img = stitch_long(pages)
"""
import sys
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))  # 本目录入path, 独立调用时才能import同目录的split_2

import cv2
import numpy as np
from split_2 import ink_map


def rule_line_bounds(img, ratio=.5, top=.33, bot=.67):
    """检测贯穿页面的长分割线，返回保留区上下边界 (y0, y1)
    先腐蚀出水平笔画像素，再按连通域判定：横向跨度 > 宽*ratio 的扁长组件即为分割线
    （按连通域而非单行连续像素判定，才能容忍线的轻微倾斜与断点）；
    线在页面上部 1/3 → 只保留线以下；在下部 1/3 → 只保留线以上；中部的线不动；
    无线或判定异常返回 (0, h) 即整页保留"""
    h, w = img.shape[:2]
    ink = (ink_map(img) * 255).astype(np.uint8)
    k = max(15, w // 50)
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(horiz)
    y0, y1 = 0, h
    for i in range(1, n):
        x, y, cw, ch = stats[i, :4]
        if cw > w * ratio and ch < h * .05:
            yc = y + ch / 2
            if yc < h * top:
                y0 = max(y0, y + ch)
            elif yc > h * bot:
                y1 = min(y1, y)
    if y1 - y0 < h * .5:
        # 裁后保留区不足半页 => 判定误检(如表格长线), 整页保留不裁
        return 0, h
    return y0, y1


def cut_rule_line(img):
    """按 rule_line_bounds 的判定裁掉分割线外侧区域（兼容旧接口）"""
    y0, y1 = rule_line_bounds(img)
    return img[y0:y1, :].copy()


def trim_blank(img, min_area=20, pad_ratio=.005, lock_top=False, lock_bottom=False):
    """裁掉四周的空白边（自适应二值化 + 连通域剔背景 + 内容外接框）
    lock_top/lock_bottom：True 表示该侧边界已由分割线确定（线以上/以下已删除），
    本侧不再向内推进，防止线下方第一行小字（如选项行）被噪点过滤误判为空白而多裁；
    1) 自适应阈值二值化 + 灰度下限推白（灰度>=190 的浅灰不算墨；只用于
       判定边界，输出仍是原图裁片）；
    2) 3x3 开运算抹孤立噪点；
    3) 连通域过滤：面积<min_area 是噪点；外接框贴到图像边缘的是
       背景侵入（装订缝阴影带、桌面露在页边，都会贴边），剔除；
       填充率高且超过全图 0.5% 的大块实心斑是阴影，也剔除；
       竖长横窄的细竖条是缝阴影带/其断裂碎片，也剔除；
       横长竖扁、贯穿 60% 页宽的扁横条是纸卷阴影，也剔除；
       剩下的才是正文，取全部正文组件的外接框；
    4) 投影容差：某行/列普通墨点不足页宽/页高 2%（最少 20 个）仍算空白，
       零星噪点不挡裁剪；但饱和红色像素（红笔作答/批注）永远是正文，
       不受容差限制；外接框外扩 pad_ratio 安全边距后裁剪"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 51, 20)
    # 灰度下限推白：灰度>=190 的浅灰像素（纸面灰雾、装订灰影、淡噪点）
    # 一律抹掉不算墨；黑色印刷字（灰度远低于190）和红笔字不受影响。
    # 不能改用更大的 C（如30）：密集文字区局部均值被笔画拉低，
    # C 太大会把黑字本身推成白，导致过裁
    ink[gray >= 190] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    valid = ((stats[:, 4] >= min_area)
             & (stats[:, 0] > 0) & (stats[:, 1] > 0)
             & (stats[:, 0] + stats[:, 2] < w)
             & (stats[:, 1] + stats[:, 3] < h))
    # 再排除"大块实心"组件：填充率高(面积/外接框)且面积超过全图 0.5% 的
    # 是阴影斑块；文字笔画填充率低（空心字框、细笔画），不会误伤
    fill = stats[:, 4] / np.maximum(stats[:, 2] * stats[:, 3], 1)
    valid &= ~((fill > .7) & (stats[:, 4] > h * w * .005))
    # 再排除"竖长横窄"组件：装订缝阴影带（含断裂碎片）是高耸的细竖条；
    # 正文行永远是横宽的，分数框/涂鸦也达不到这个高宽比，不会误伤
    valid &= ~((stats[:, 3] >= h * .12) & (stats[:, 2] <= w * .06))
    # 再排除"横长竖窄"组件：上下边缘的纸卷阴影是贯穿大半页宽的扁横条；
    # 文字是逐字分离的小组件，波浪下划线/表格线也远达不到 60% 页宽
    valid &= ~((stats[:, 2] >= w * .6) & (stats[:, 3] <= h * .06))
    valid[0] = False  # 0号label是背景本身, 必须排除
    keep = valid[lab]
    if not keep.any():
        return img
    # 红色掩码：饱和红像素（BGR 下 R 明显大于 G、B）＝红笔作答/批注，
    # 笔画稀疏但绝对是正文，不能按密度容差当噪点裁掉
    b = img[..., 0].astype(np.int16)
    g = img[..., 1].astype(np.int16)
    r = img[..., 2].astype(np.int16)
    red = (r > g + 40) & (r > b + 40)
    keep_np = keep & ~red
    keep_rd = keep & red
    # 投影 + 容差：普通墨点 <= 页高/页宽的 2%（最少20个）的行/列仍算空白，
    # 零星漏网噪点不再挡住裁剪；红色像素只要 >5 就算该行/列有正文；
    # 从四边向内推进到第一条真内容行/列
    content_c = (keep_np.sum(axis=0) > max(20, h * .02)) \
        | (keep_rd.sum(axis=0) > 5)
    content_r = (keep_np.sum(axis=1) > max(20, w * .02)) \
        | (keep_rd.sum(axis=1) > 5)
    y0 = 0 if lock_top else int(content_r.argmax())
    y1 = h if lock_bottom else int(h - content_r[::-1].argmax())
    x0 = int(content_c.argmax())
    x1 = int(w - content_c[::-1].argmax())
    pad = max(5, int(w * pad_ratio))
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(h, y1 + pad)
    x1 = min(w, x1 + pad)
    return img[y0:y1, x0:x1].copy()


def cut_and_trim(img):
    """切页后处理组合入口：先按分割线裁（线以上/以下删除），再裁四周空白；
    分割线已确定的边界侧锁定，trim_blank 不再向内多裁，
    保证紧贴线下方的第一行小字（选项行等）完整保留"""
    h = img.shape[0]
    y0, y1 = rule_line_bounds(img)
    page = img[y0:y1]
    return trim_blank(page, lock_top=y0 > 0, lock_bottom=y1 < h)


def pad_to_width(img, w):
    """把页面右侧补白到目标宽度 w（原图靠左贴放，内容像素不动）；
    该页已不小于目标宽则原样返回"""
    h, iw = img.shape[:2]
    if iw >= w:
        return img
    canvas = np.full((h, w, img.shape[2]), 255, np.uint8)
    canvas[:, :iw] = img
    return canvas


def stitch_long(imgs):
    """把一组页图纵向拼成一整张长图：以最宽页为基准，其余页右侧补白
    对齐后首尾相连无缝堆叠（按列表给定顺序拼接）"""
    w = max(im.shape[1] for im in imgs)
    return np.vstack([pad_to_width(im, w) for im in imgs])
