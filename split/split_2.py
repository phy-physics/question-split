# -*- coding: utf-8 -*-
"""双页切分独立脚本（思路同 split_cv_demo.py 的 split_pages：列投影找中缝）
自包含、不 import 本项目其他模块，拷走单文件即可用。
用法: py -3.11 split_2.py <图片路径或文件夹> [输出目录]
输出: <原名>_左.jpg / <原名>_右.jpg（输入默认均为双页/四页卷，恒切两块）
"""
import sys                                # 读命令行参数
from pathlib import Path                  # 跨平台路径对象

import cv2                                # OpenCV：图像读写、几何变换、形态学
import numpy as np                        # 数值计算：投影统计、数组切片


def imread_cn(path):
    """支持中文路径的图片读取"""
    # cv2.imread 不认中文路径，所以先把整个文件按字节读进内存
    data = np.fromfile(str(path), dtype=np.uint8)
    # 再从内存解码成 BGR 三通道图；失败返回 None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_cn(path, img):
    """支持中文路径的图片写出；返回是否真正写盘成功（不再静默失败）"""
    # 同理：先把图按文件扩展名编码成内存字节流
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:                            # 编码失败（如格式不支持）
        return False
    buf.tofile(str(path))                 # 字节流直接写到目标路径
    p = Path(path)
    # 写完后回查：文件存在且非空才算成功
    return p.exists() and p.stat().st_size > 0


def ink_map(img):
    """灰度固定阈值二值化，返回墨点=1 的 float 图"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # BGR 转灰度
    # 灰度低于 180 视为"有墨"（正文/线），True 转成 1.0，供投影求和用
    return (gray < 180).astype(np.float32)


def deskew(img, max_ang=8.0, step=0.5):
    """行投影方差扫描纠偏：先整幅纠偏，中缝才会竖直，切分才可靠
    原理：文字转正时每行的墨量分布最"起伏"，行投影方差最大"""
    h, w = img.shape[:2]                  # 取高、宽
    sc = 1000.0 / max(h, w)               # 缩到长边约 1000px 再扫描，提速
    # 图本来就小于 1000px 时不缩小，直接用原图
    small = cv2.resize(img, None, fx=sc, fy=sc) if sc < 1 else img
    sh, sw = small.shape[:2]              # 小图的高、宽
    m = int(sw * .05)                     # 掐掉左右 5% 边距，避免页边噪声
    ink_s = ink_map(small)[:, m:sw - m]   # 小图的墨点图（已去边距）
    best_ang, best_var = 0.0, -1.0        # 当前最优角度、对应方差得分
    ang = -max_ang                        # 从 -8° 开始扫
    while ang <= max_ang:                 # 扫到 +8°，步长 0.5°
        # 以小图中心为旋转心，构造当前角度的 2x3 仿射矩阵
        M = cv2.getRotationMatrix2D((sw / 2, sh / 2), ang, 1.0)
        # 只旋转墨点图（快），空出来的边界填 0（无墨）
        r = cv2.warpAffine(ink_s, M, (sw, sh), flags=cv2.INTER_NEAREST,
                           borderValue=0.0)
        v = np.var(r.sum(axis=1))         # 行投影方差 = 该角度的"对齐得分"
        if v > best_var:                  # 得分更高 → 记录当前角度
            best_var, best_ang = v, ang
        ang += step                       # 下一个候选角度
    if abs(best_ang) < 0.25:              # 最佳角几乎为 0 → 不用转，省一步
        return img
    # 用最佳角度对原尺寸图做旋转（三次插值保画质，空白填白）
    M = cv2.getRotationMatrix2D((w / 2, h / 2), best_ang, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderValue=(255, 255, 255))


def seam_line_cut(ink, lo, hi, min_run=.5):
    """在 [lo,hi) 列范围内找"连续黑色竖线"（装订缝压出的黑线）
    每列统计最长的竖直连续墨点段；任一列最长段 >= 页高*min_run 即认为
    该列被一条贯穿上下的黑线占据；多条达标列组成线带，取线带中线为切点。
    找不到返回 None"""
    h = ink.shape[0]                      # 图高
    # 截出中央列段并转 0/255 uint8，供形态学闭运算使用
    sub = (ink[:, lo:hi] > 0).astype(np.uint8) * 255
    # 9x3 闭运算（先膨胀后腐蚀）：桥接噪声造成的小断点，容忍线的轻微弯曲；
    # 核高 9 远小于字行间距，不会把正文行串成竖线
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((9, 3), np.uint8)) > 0
    run = np.zeros(sub.shape[1], np.int32)    # 当前竖直连续墨点数（每列）
    best = np.zeros(sub.shape[1], np.int32)   # 历史最长竖直连续（每列）
    for row in sub:                       # 自上而下逐行扫描
        run = np.where(row, run + 1, 0)   # 该行有墨则连续数+1，无墨清零
        best = np.maximum(best, run)      # 更新该列历史最长
    idx = np.nonzero(best >= h * min_run)[0]  # 达标列下标（黑线经过的列）
    if len(idx) == 0:                     # 中央区域没有贯穿竖线
        return None
    return lo + int((idx[0] + idx[-1]) // 2)  # 线带首尾中线 → 全图 x 切点


def split_pages(img):
    """列投影找中缝切双页（只做一层，切出的单页不再递归，防止双栏页被误切）
    输入默认就是双页/四页试卷，恒返回 [左, 右] 两块；切点优先级：
      1) 中央 38%~62% 内最空的连续空白带中线（原已验证逻辑）
      2) 该区域内"连续黑色竖线"所在列的线带中线（装订缝黑线）
      3) 兜底：该区域内平滑投影最低（空白最多）的一列"""
    h, w = img.shape[:2]                  # 取高、宽
    ink = ink_map(img)                    # 墨点二值图（只用于统计，不改原图）
    col = ink.sum(axis=0)                 # 每列的墨点像素数（列投影）
    lo, hi = int(w * .38), int(w * .62)   # 只考察中央 38%~62%，避开正文边缘误判
    seg = col[lo:hi]                      # 截出中央区间的投影
    # 用窄窗均值找最低列带（中缝可能只有几个像素宽，宽核会把它抹平）
    win = max(3, w // 400)                # 平滑窗宽：约 0.25% 页宽，最少 3
    sm = np.convolve(seg, np.ones(win) / win, mode='same')  # 滑动平均
    c = int(sm.argmin())                  # 最空的一列（平滑后投影最低点）
    ref = np.percentile(seg, 70)          # 参考墨量：中央区域典型列的墨量
    if not (sm[c] > ref * .15 or ref < 5):    # 存在明显空白缝带 → 走原逻辑
        # 以最低点为中心扩展出完整低带，取带中线为切点
        thr = max(sm[c] * 2, ref * .15)   # 低带判定阈值（空白带的上限墨量）
        a = b = c                         # 从最低点向两侧同时扩
        while a > 0 and sm[a - 1] < thr:  # 向左扩
            a -= 1
        while b < len(sm) - 1 and sm[b + 1] < thr:  # 向右扩
            b += 1
        mid = lo + (a + b) // 2           # 空白带中线 → 换算回全图 x 坐标
    else:
        # 无明显空白缝（中缝被装订黑线/阴影占据等）→ 找贯穿黑色竖线
        mid = seam_line_cut(ink, lo, hi)
        if mid is None:                   # 也没有黑线 → 兜底切空白最多列
            mid = lo + c
    # 按切点竖切成两半；.copy() 让两块内存独立（切片本是视图）
    return [img[:, :mid].copy(), img[:, mid:].copy()]


def main():
    """命令行入口：批量处理一张图或一个文件夹"""
    # 参数1：图片路径或文件夹；缺省则只打印用法
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    # 参数2：输出目录；缺省用脚本旁的 split_2_out
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / 'split_2_out'
    if src is None:
        print(__doc__)                    # 无参数 → 打印文件头部的用法说明
        return
    out.mkdir(parents=True, exist_ok=True)  # 输出目录不存在就创建
    # 传文件夹 → 收集其中全部 jpg/jpeg/png；传单文件 → 只处理它
    files = (sorted(src.glob('*.jpg')) + sorted(src.glob('*.jpeg'))
             + sorted(src.glob('*.png'))) if src.is_dir() else [src]
    for f in files:                       # 逐张处理
        img = imread_cn(f)                # 中文路径安全读图
        if img is None:                   # 解码失败
            print(f'读不到: {f.name}')
            continue
        img = deskew(img)                 # 整幅先纠偏，中缝才会竖直
        pages = split_pages(img)          # 列投影找中缝切页（恒两块）
        if len(pages) == 2:               # 找到中缝 → 双页
            imwrite_cn(out / f'{f.stem}_左.jpg', pages[0])
            imwrite_cn(out / f'{f.stem}_右.jpg', pages[1])
            print(f'{f.name}: 双页（中缝 x={img.shape[1] // 2} 附近）→ _左/_右')
        else:                             # 理论不再出现（兜底也切两块）
            imwrite_cn(out / f'{f.stem}_单页.jpg', pages[0])
            print(f'{f.name}: 未见中缝，判定单页')
    print(f'输出: {out}')


if __name__ == '__main__':                # 仅在直接运行本文件时执行 main
    main()
