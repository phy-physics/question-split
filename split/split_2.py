# -*- coding: utf-8 -*-
"""双页切分独立脚本（思路同 split_cv_demo.py 的 split_pages：列投影找中缝）
自包含、不 import 本项目其他模块，拷走单文件即可用。
用法: py -3.11 split_2.py <图片路径或文件夹> [输出目录]
输出: <原名>_左.jpg / <原名>_右.jpg（输入默认均为双页/四页卷，恒切两块）
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def imread_cn(path):
    """支持中文路径的图片读取"""
    # cv2.imread 不认中文路径: 先按字节读入内存再解码
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_cn(path, img):
    """支持中文路径的图片写出；返回是否真正写盘成功（不再静默失败）"""
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        return False
    buf.tofile(str(path))
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


def ink_map(img):
    """灰度固定阈值二值化，返回墨点=1 的 float 图"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return (gray < 180).astype(np.float32)


def deskew(img, max_ang=8.0, step=0.5):
    """行投影方差扫描纠偏：先整幅纠偏，中缝才会竖直，切分才可靠
    原理：文字转正时每行的墨量分布最"起伏"，行投影方差最大"""
    h, w = img.shape[:2]
    # 缩到长边约1000px再扫角度: 大图逐角度旋转太慢
    sc = 1000.0 / max(h, w)
    small = cv2.resize(img, None, fx=sc, fy=sc) if sc < 1 else img
    sh, sw = small.shape[:2]
    m = int(sw * .05)                     # 掐掉左右5%边距, 避页边噪声
    ink_s = ink_map(small)[:, m:sw - m]
    best_ang, best_var = 0.0, -1.0
    ang = -max_ang
    while ang <= max_ang:
        M = cv2.getRotationMatrix2D((sw / 2, sh / 2), ang, 1.0)
        # 只旋转二值墨点图(快); 转正时行投影方差最大 -> 得分最高
        r = cv2.warpAffine(ink_s, M, (sw, sh), flags=cv2.INTER_NEAREST,
                           borderValue=0.0)
        v = np.var(r.sum(axis=1))
        if v > best_var:
            best_var, best_ang = v, ang
        ang += step
    if abs(best_ang) < 0.25:              # 最佳角几乎为0, 免转
        return img
    M = cv2.getRotationMatrix2D((w / 2, h / 2), best_ang, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderValue=(255, 255, 255))


def seam_line_cut(ink, lo, hi, min_run=.5):
    """在 [lo,hi) 列范围内找"连续黑色竖线"（装订缝压出的黑线）
    每列统计最长的竖直连续墨点段；任一列最长段 >= 页高*min_run 即认为
    该列被一条贯穿上下的黑线占据；多条达标列组成线带，取线带中线为切点。
    找不到返回 None"""
    h = ink.shape[0]
    sub = (ink[:, lo:hi] > 0).astype(np.uint8) * 255
    # 9x3 闭运算（先膨胀后腐蚀）：桥接噪声造成的小断点，容忍线的轻微弯曲；
    # 核高 9 远小于字行间距，不会把正文行串成竖线
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((9, 3), np.uint8)) > 0
    run = np.zeros(sub.shape[1], np.int32)
    best = np.zeros(sub.shape[1], np.int32)
    for row in sub:
        run = np.where(row, run + 1, 0)
        best = np.maximum(best, run)
    idx = np.nonzero(best >= h * min_run)[0]
    if len(idx) == 0:
        return None
    return lo + int((idx[0] + idx[-1]) // 2)


def _seam_in(ink, lo, hi):
    """在 [lo,hi) 列范围内找一条切缝的 x 坐标（split_pages 原逻辑抽出复用）
    切点优先级：
      1) 该区间内最空的连续空白带中线（原已验证逻辑）
      2) 该区间内"连续黑色竖线"所在列的线带中线（装订缝黑线）
      3) 兜底：该区间内平滑投影最低（空白最多）的一列"""
    w = ink.shape[1]
    col = ink.sum(axis=0)                 # 列投影: 每列墨点像素数
    seg = col[lo:hi]
    # 窄窗平滑: 中缝可能只有几像素宽, 宽核会把它抹平
    win = max(3, w // 400)
    sm = np.convolve(seg, np.ones(win) / win, mode='same')
    c = int(sm.argmin())                  # 区间内最空的一列
    ref = np.percentile(seg, 70)          # 参考墨量: 区间典型列水平
    # 最低点明显低于典型列(<=15%)才算"存在空白缝带", 否则走黑线/兜底
    if not (sm[c] > ref * .15 or ref < 5):
        thr = max(sm[c] * 2, ref * .15)   # 低带判定阈值
        a = b = c                         # 从最低点向两侧扩出完整低带
        while a > 0 and sm[a - 1] < thr:
            a -= 1
        while b < len(sm) - 1 and sm[b + 1] < thr:
            b += 1
        return lo + (a + b) // 2          # 空白带中线 -> 全图x
    mid = seam_line_cut(ink, lo, hi)
    if mid is None:
        mid = lo + c
    return mid


def split_pages(img):
    """列投影找中缝切双页（只做一层，切出的单页不再递归，防止双栏页被误切）
    输入默认就是双页/四页试卷，恒返回 [左, 右] 两块；
    切缝在中央 38%~62% 内找，规则见 _seam_in。"""
    h, w = img.shape[:2]
    ink = ink_map(img)
    mid = _seam_in(ink, int(w * .38), int(w * .62))
    return [img[:, :mid].copy(), img[:, mid:].copy()]


def split_pages3(img):
    """三切分：把试卷竖切成 [左, 中, 右] 三块。
    两条切缝分别在约 1/3 列 (25%~40%) 与约 2/3 列 (60%~75%) 的
    考察区间内找，切缝规则与 split_pages 完全相同（见 _seam_in）；
    恒返回三块（区间找不到明显缝时兜底切区间最空列）。
    区间按实测三栏卷放宽: 缝位随排版在 33%~36% / 64%~67% 间浮动,
    区间太窄会把缝钉死在边缘导致切进正文。"""
    h, w = img.shape[:2]
    ink = ink_map(img)
    m1 = _seam_in(ink, int(w * .25), int(w * .40))
    lo2, hi2 = int(w * .60), int(w * .75)
    m2 = _seam_in(ink, lo2, hi2)
    m2 = max(m2, m1 + 1)                  # 防两缝重合/倒序切出空块
    return [img[:, :m1].copy(), img[:, m1:m2].copy(), img[:, m2:].copy()]


def main():
    """命令行入口：批量处理一张图或一个文件夹"""
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / 'split_2_out'
    if src is None:
        print(__doc__)
        return
    out.mkdir(parents=True, exist_ok=True)
    files = (sorted(src.glob('*.jpg')) + sorted(src.glob('*.jpeg'))
             + sorted(src.glob('*.png'))) if src.is_dir() else [src]
    for f in files:
        img = imread_cn(f)
        if img is None:
            print(f'读不到: {f.name}')
            continue
        img = deskew(img)
        pages = split_pages(img)
        if len(pages) == 2:
            imwrite_cn(out / f'{f.stem}_左.jpg', pages[0])
            imwrite_cn(out / f'{f.stem}_右.jpg', pages[1])
            print(f'{f.name}: 双页（中缝 x={img.shape[1] // 2} 附近）→ _左/_右')
        else:
            imwrite_cn(out / f'{f.stem}_单页.jpg', pages[0])
            print(f'{f.name}: 未见中缝，判定单页')
    print(f'输出: {out}')


if __name__ == '__main__':
    main()
