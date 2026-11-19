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
sys.path.insert(0, str(BASE))             # 保证同目录的 split_2 可被 import

import cv2                                # OpenCV：形态学开运算
import numpy as np                        # 数值计算
from split_2 import ink_map               # 复用墨点二值图


def rule_line_bounds(img, ratio=.5, top=.33, bot=.67):
    """检测贯穿页面的长分割线，返回保留区上下边界 (y0, y1)
    先腐蚀出水平笔画像素，再按连通域判定：横向跨度 > 宽*ratio 的扁长组件即为分割线
    （按连通域而非单行连续像素判定，才能容忍线的轻微倾斜与断点）；
    线在页面上部 1/3 → 只保留线以下；在下部 1/3 → 只保留线以上；中部的线不动；
    无线或判定异常返回 (0, h) 即整页保留"""
    h, w = img.shape[:2]                  # 取高、宽
    # 墨点图转 0/255 的 uint8，供 OpenCV 形态学函数使用
    ink = (ink_map(img) * 255).astype(np.uint8)
    k = max(15, w // 50)                  # 水平核：只留横向连续笔画
    # 开运算（先腐蚀后膨胀）：短横笔画（汉字横画）被抹掉，只有长线存活
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, k), np.uint8))
    # 连通域分析：stats 每行 = [x, y, 宽, 高, 面积]，n 为域数（0 是背景）
    n, _, stats, _ = cv2.connectedComponentsWithStats(horiz)
    y0, y1 = 0, h                         # 保留区间 [y0, y1)，初始为整页
    for i in range(1, n):                 # 遍历每个前景连通域
        x, y, cw, ch = stats[i, :4]       # 该域外接框：左上角、宽、高
        if cw > w * ratio and ch < h * .05:    # 又长又扁 → 一条分割线
            yc = y + ch / 2               # 线的垂直中心
            if yc < h * top:              # 线在上部 1/3
                y0 = max(y0, y + ch)      # 保留线以下（裁掉线及以上）
            elif yc > h * bot:            # 线在下部 1/3
                y1 = min(y1, y)           # 保留线以上（裁掉线及以下）
            # 中部的线不动：可能是栏目分隔线，裁了会伤正文
    if y1 - y0 < h * .5:                  # 上下都裁导致剩余过少 → 视为误判
        return 0, h
    return y0, y1                         # 返回保留区上下边界


def cut_rule_line(img):
    """按 rule_line_bounds 的判定裁掉分割线外侧区域（兼容旧接口）"""
    y0, y1 = rule_line_bounds(img)        # 取保留区上下边界
    return img[y0:y1, :].copy()           # 返回裁线后的保留区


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
    h, w = img.shape[:2]                  # 取高、宽
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)      # 转灰度
    # 自适应二值化：比 51x51 邻域高斯均值暗 20 以上 → 墨点(255)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 51, 20)
    # 灰度下限推白：灰度>=190 的浅灰像素（纸面灰雾、装订灰影、淡噪点）
    # 一律抹掉不算墨；黑色印刷字（灰度远低于190）和红笔字不受影响。
    # 不能改用更大的 C（如30）：密集文字区局部均值被笔画拉低，
    # C 太大会把黑字本身推成白，导致过裁
    ink[gray >= 190] = 0                  # 保黑推灰
    # 3x3 开运算：抹掉孤立噪点，文字笔画存活
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 连通域：lab 像素域编号，stats 每行 = [x, y, 宽, 高, 面积]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    # 保留条件：面积达标 且 外接框不贴任何边缘（0 号背景强制排除）
    valid = ((stats[:, 4] >= min_area)
             & (stats[:, 0] > 0) & (stats[:, 1] > 0)              # 不贴上/左
             & (stats[:, 0] + stats[:, 2] < w)
             & (stats[:, 1] + stats[:, 3] < h))                   # 不贴下/右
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
    valid[0] = False
    keep = valid[lab]                     # 查表 → 布尔图：True=正文像素
    if not keep.any():                    # 没有可信内容 → 原样返回
        return img
    # 红色掩码：饱和红像素（BGR 下 R 明显大于 G、B）＝红笔作答/批注，
    # 笔画稀疏但绝对是正文，不能按密度容差当噪点裁掉
    b = img[..., 0].astype(np.int16)      # B 通道转 int16 防减法溢出
    g = img[..., 1].astype(np.int16)      # G 通道
    r = img[..., 2].astype(np.int16)      # R 通道
    red = (r > g + 40) & (r > b + 40)     # 明显偏红的像素
    keep_np = keep & ~red                 # 普通（黑/灰/蓝）正文像素
    keep_rd = keep & red                  # 红色正文像素
    # 投影 + 容差：普通墨点 <= 页高/页宽的 2%（最少20个）的行/列仍算空白，
    # 零星漏网噪点不再挡住裁剪；红色像素只要 >5 就算该行/列有正文；
    # 从四边向内推进到第一条真内容行/列
    content_c = (keep_np.sum(axis=0) > max(20, h * .02)) \
        | (keep_rd.sum(axis=0) > 5)       # 每列是否有正文
    content_r = (keep_np.sum(axis=1) > max(20, w * .02)) \
        | (keep_rd.sum(axis=1) > 5)       # 每行是否有正文
    # 顶/底边界：被分割线锁定的侧不再向内推进，直接取整
    y0 = 0 if lock_top else int(content_r.argmax())               # 内容最上行
    y1 = h if lock_bottom else int(h - content_r[::-1].argmax())  # 最下行（开区间）
    x0 = int(content_c.argmax())              # 内容最左列
    x1 = int(w - content_c[::-1].argmax())    # 内容最右列（开区间）
    pad = max(5, int(w * pad_ratio))      # 安全边距：约 0.5% 页宽，最少 5px
    # 外扩 pad，避免把贴着内容边缘的笔画削掉；并夹在图像范围内
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(h, y1 + pad)
    x1 = min(w, x1 + pad)
    return img[y0:y1, x0:x1].copy()       # 返回原图裁片（内存独立）


def cut_and_trim(img):
    """切页后处理组合入口：先按分割线裁（线以上/以下删除），再裁四周空白；
    分割线已确定的边界侧锁定，trim_blank 不再向内多裁，
    保证紧贴线下方的第一行小字（选项行等）完整保留"""
    h = img.shape[0]                      # 页高
    y0, y1 = rule_line_bounds(img)        # 分割线保留区上下边界
    page = img[y0:y1]                     # 先裁掉线外侧区域
    # 线切过顶（y0>0）→ 锁定顶边；线切过底（y1<h）→ 锁定底边
    return trim_blank(page, lock_top=y0 > 0, lock_bottom=y1 < h)


def pad_to_width(img, w):
    """把页面右侧补白到目标宽度 w（原图靠左贴放，内容像素不动）；
    该页已不小于目标宽则原样返回"""
    h, iw = img.shape[:2]                 # 取页高与页宽
    if iw >= w:                           # 已达基准宽，无需补白
        return img
    canvas = np.full((h, w, img.shape[2]), 255, np.uint8)  # 全白画布
    canvas[:, :iw] = img                  # 原图靠左贴放，右侧留白
    return canvas


def stitch_long(imgs):
    """把一组页图纵向拼成一整张长图：以最宽页为基准，其余页右侧补白
    对齐后首尾相连无缝堆叠（按列表给定顺序拼接）"""
    w = max(im.shape[1] for im in imgs)   # 基准宽 = 最宽页的宽
    return np.vstack([pad_to_width(im, w) for im in imgs])  # 逐页补白后纵向堆叠
