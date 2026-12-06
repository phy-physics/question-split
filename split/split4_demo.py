# -*- coding: utf-8 -*-
"""四页图专用模式（需人工指定该图是四页，不做自动判断）
两种排布：
  row  —— 竖版四页横排成一行（默认）：递归竖切两刀 → 左到右 P1..P4
  grid —— 2x2 四页：先横切再对上下两半各找左右中缝
之后每页走题号锚点画框流程（ocr_lines / find_anchors 已内置于本文件，不再依赖 ocr_boxes_demo）
用法: py -3.11 split4_demo.py <图片路径> [输出目录] [row|grid]
"""
import sys
import re
from pathlib import Path

BASE = Path(__file__).parent
# 警告: libs里是新版numpy/cv2(用了3.8+语法), Python3.7 import会直接崩;
# output_qt 加载本模块后会立刻把 libs 从 sys.path 剔除, 别删那段剔除逻辑
sys.path.insert(0, str(BASE / 'libs'))
sys.path.insert(0, str(BASE))  # 本目录入path, 供import同目录split_2

import cv2
import numpy as np
from split_2 import imread_cn, imwrite_cn, deskew
from split_2 import split_pages


def ink_no_red(img):
    """二值墨点图，并剔除饱和红色像素（红笔批改/红框标注不参与找缝）"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = gray < 180
    b = img[..., 0].astype(np.int16)
    g = img[..., 1].astype(np.int16)
    r = img[..., 2].astype(np.int16)
    red = (r > g + 40) & (r > b + 40)
    return (ink & ~red).astype(np.float32)


def seam_cut(proj, lo_ratio, hi_ratio):
    """在一维投影 proj 的 [lo,hi) 比例区间内找最宽空白带的中线位置
    找不到明显空白带返回 None（由调用方兜底取中线）
    与 split_2.split_pages 同思路，但通用化：可作用于列投影或行投影"""
    n = len(proj)
    lo, hi = int(n * lo_ratio), int(n * hi_ratio)
    seg = proj[lo:hi]
    win = max(3, n // 400)
    sm = np.convolve(seg, np.ones(win) / win, mode='same')
    c = int(sm.argmin())
    ref = np.percentile(seg, 70)
    if sm[c] > ref * .15 or ref < 5:
        return None
    thr = max(sm[c] * 2, ref * .15)
    a = b = c
    while a > 0 and sm[a - 1] < thr:
        a -= 1
    while b < len(sm) - 1 and sm[b + 1] < thr:
        b += 1
    if (b - a) < n * .004:
        return None
    return lo + (a + b) // 2


def col_seam(ink):
    """在墨点图上找左右中缝：列投影只取中部 15%~85% 行（避开上下黑边垫高投影）"""
    h = ink.shape[0]
    proj = ink[int(h * .15):int(h * .85)].sum(axis=0)
    return seam_cut(proj, .38, .62)


def row_seam(ink):
    """在墨点图上找上下纸缝：行投影只取中部 15%~85% 列（避开左右黑边）"""
    w = ink.shape[1]
    proj = ink[:, int(w * .15):int(w * .85)].sum(axis=1)
    return seam_cut(proj, .30, .70)


def split_row4(img):
    """竖版四页横排：先按 split_2 的对切算法二切，再对切出的每一半各二切
    某一半找不到中缝则保持原样，因此结果可能是 2~4 页（左→右）"""
    pages = []
    for half in split_pages(img):
        pages += split_pages(half)
    return pages


def split_grid4(img):
    """2x2 四页：先横切上下两半，再各找左右中缝
    返回按阅读顺序的 [左上, 右上, 左下, 右下]"""
    h = img.shape[0]
    ink = ink_no_red(img)
    ycut = row_seam(ink)
    if ycut is None:
        ycut = h // 2
    pages = []
    for half, hink in ((img[:ycut], ink[:ycut]), (img[ycut:], ink[ycut:])):
        xcut = col_seam(hink)
        if xcut is None:
            xcut = half.shape[1] // 2
        pages += [half[:, :xcut], half[:, xcut:]]
    return pages


ANCHOR_RE = re.compile(r'^\s*(\d{1,2})\s*[.、．,，]')
HEADER_RE = re.compile(r'(学校|中学|班级|姓名|学号|日期|组编|编：|校对|审核|命审|使用时间|得分|评卷)')  # 表头黑名单: "学校__姓名__"等填写行不能当题号锚点


def ocr_lines(engine, page):
    """跑 OCR，四点框 → 外接矩形行列表 {x0,y0,x1,y1,text}"""
    result, _ = engine(page)
    lines = []
    if result:
        for box, text, score in result:
            pts = np.array(box)
            lines.append(dict(x0=float(pts[:, 0].min()), y0=float(pts[:, 1].min()),
                              x1=float(pts[:, 0].max()), y1=float(pts[:, 1].max()),
                              text=text.strip()))
    return lines


def find_anchors(lines, page_w, page_h):
    """题号锚点：正则 + 左边距约束 + 序列校验。返回按 y 排序的锚点列表"""
    if not lines:
        return []
    body = [l for l in lines if page_h * .06 < l['y0'] < page_h * .94]
    xs = sorted(l['x0'] for l in body)
    # 取行左缘x0约3%分位数作左边距基准, 抗个别顶格/缩进异常行
    left_margin = xs[max(0, int(len(xs) * .03))] if xs else 0
    cands = []
    for l in body:
        m = ANCHOR_RE.match(l['text'])
        if m and l['x0'] < left_margin + page_w * .10:
            n = int(m.group(1))
            if 1 <= n <= 60 and not HEADER_RE.search(l['text']):
                cands.append((n, l))
    cands.sort(key=lambda c: c[1]['y0'])
    anchors, expected = [], None
    for n, l in cands:
        if expected is None:
            anchors.append(dict(num=n, y=l['y0'], x=l['x0'], flagged=False))
            expected = n + 1
        elif n == expected:
            anchors.append(dict(num=n, y=l['y0'], x=l['x0'], flagged=False))
            expected += 1
        elif n == expected + 1:
            # 题号跳1(上一题OCR漏检): 仍接受但标flagged, 画框时橙色带"?"提示
            anchors.append(dict(num=n, y=l['y0'], x=l['x0'], flagged=True))
            expected = n + 1
    return anchors


def main():
    """命令行入口：切页后每页跑 OCR 题号锚点画框（当前 UI 不用此流程）"""
    from rapidocr_onnxruntime import RapidOCR
    if len(sys.argv) < 2:
        print(__doc__)
        return
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else BASE / 'output_4page'
    layout = sys.argv[3] if len(sys.argv) > 3 else 'row'
    out.mkdir(parents=True, exist_ok=True)
    img = imread_cn(src)
    if img is None:
        print(f"读不到图片: {src}")
        return
    img = deskew(img)
    pages = split_row4(img) if layout == 'row' else split_grid4(img)
    engine = RapidOCR(det_limit_side_len=2000, det_use_cuda=True,
                      cls_use_cuda=True, rec_use_cuda=True)
    for i, page in enumerate(pages):
        page = deskew(page)
        h, w = page.shape[:2]
        lines = ocr_lines(engine, page)
        anchors = find_anchors(lines, w, h)
        dbg = page.copy()
        for j, a in enumerate(anchors):
            y0 = a['y']
            y1 = anchors[j + 1]['y'] if j + 1 < len(anchors) else h * .97
            color = (0, 165, 255) if a['flagged'] else (0, 200, 0)
            cv2.rectangle(dbg, (4, int(y0) - 3), (w - 5, int(y1)), color, 4)
            label = f"Q{a['num']}" + ('?' if a['flagged'] else '')
            cv2.putText(dbg, label, (12, int(y0) + 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        stem = f"{src.stem}_P{i + 1}"
        imwrite_cn(out / f"{stem}.jpg", page)
        imwrite_cn(out / f"{stem}_boxes.jpg", dbg)
        print(f"{stem}: {len(anchors)} 题框 (OCR行{len(lines)})")
    print(f"\n输出: {out}")


if __name__ == '__main__':
    main()
