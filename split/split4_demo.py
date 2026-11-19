# -*- coding: utf-8 -*-
"""四页图专用模式（需人工指定该图是四页，不做自动判断）
两种排布：
  row  —— 竖版四页横排成一行（默认）：递归竖切两刀 → 左到右 P1..P4
  grid —— 2x2 四页：先横切再对上下两半各找左右中缝
之后每页走题号锚点画框流程（ocr_lines / find_anchors 已内置于本文件，不再依赖 ocr_boxes_demo）
用法: py -3.11 split4_demo.py <图片路径> [输出目录] [row|grid]
"""
import sys                                # 读命令行参数
import re                                 # 题号正则、页眉词正则
from pathlib import Path                  # 跨平台路径对象

BASE = Path(__file__).parent              # 本脚本所在目录
sys.path.insert(0, str(BASE / 'libs'))    # 本地依赖目录（离线 OCR 等第三方包）
sys.path.insert(0, str(BASE))             # 让同目录脚本可被 import（复用函数）

import cv2                                # OpenCV：形态学、画框
import numpy as np                        # 数值计算：投影、卷积
from split_2 import imread_cn, imwrite_cn, deskew   # 中文路径读写 + 纠偏
from split_2 import split_pages           # 双页对切算法（row 模式复用它）


def ink_no_red(img):
    """二值墨点图，并剔除饱和红色像素（红笔批改/红框标注不参与找缝）"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)    # BGR 转灰度
    ink = gray < 180                    # 灰度低于 180 视为有墨
    b = img[..., 0].astype(np.int16)    # B 通道转 int16，防后面减法溢出
    g = img[..., 1].astype(np.int16)    # G 通道
    r = img[..., 2].astype(np.int16)    # R 通道
    red = (r > g + 40) & (r > b + 40)   # 饱和红：明显偏红的像素
    return (ink & ~red).astype(np.float32)   # 有墨且非红 → 1.0，供投影求和


def seam_cut(proj, lo_ratio, hi_ratio):
    """在一维投影 proj 的 [lo,hi) 比例区间内找最宽空白带的中线位置
    找不到明显空白带返回 None（由调用方兜底取中线）
    与 split_2.split_pages 同思路，但通用化：可作用于列投影或行投影"""
    n = len(proj)                       # 投影长度（宽或高）
    lo, hi = int(n * lo_ratio), int(n * hi_ratio)   # 搜索窗口的起止下标
    seg = proj[lo:hi]                   # 截出窗口内的投影段
    win = max(3, n // 400)              # 窄窗平滑，缝可能只有几像素宽
    sm = np.convolve(seg, np.ones(win) / win, mode='same')  # 滑动平均
    c = int(sm.argmin())                # 最空的一条线（平滑后最低点）
    ref = np.percentile(seg, 70)        # 参考墨量：该区域典型线的墨量
    if sm[c] > ref * .15 or ref < 5:    # 最低点不够空 或 整幅几乎没墨 → 无缝
        return None
    thr = max(sm[c] * 2, ref * .15)     # 向两侧扩展出完整低带的判定阈值
    a = b = c                           # 从最低点向两侧同时扩
    while a > 0 and sm[a - 1] < thr:    # 向左扩
        a -= 1
    while b < len(sm) - 1 and sm[b + 1] < thr:   # 向右扩
        b += 1
    if (b - a) < n * .004:              # 空白带太窄，不可信
        return None
    return lo + (a + b) // 2            # 空白带中线 → 换算回全图坐标


def col_seam(ink):
    """在墨点图上找左右中缝：列投影只取中部 15%~85% 行（避开上下黑边垫高投影）"""
    h = ink.shape[0]                    # 墨点图高度
    proj = ink[int(h * .15):int(h * .85)].sum(axis=0)  # 中部行段的列投影
    return seam_cut(proj, .38, .62)     # 在中央 38%~62% 找竖缝


def row_seam(ink):
    """在墨点图上找上下纸缝：行投影只取中部 15%~85% 列（避开左右黑边）"""
    w = ink.shape[1]                    # 墨点图宽度
    proj = ink[:, int(w * .15):int(w * .85)].sum(axis=1)  # 中部列段的行投影
    return seam_cut(proj, .30, .70)     # 在中央 30%~70% 找横缝


def split_row4(img):
    """竖版四页横排：先按 split_2 的对切算法二切，再对切出的每一半各二切
    某一半找不到中缝则保持原样，因此结果可能是 2~4 页（左→右）"""
    pages = []                          # 收集最终页块
    for half in split_pages(img):       # 第一层：整幅二切（找不到缝则只有 1 块）
        pages += split_pages(half)      # 第二层：对每一半再二切，结果拼进列表
    return pages


def split_grid4(img):
    """2x2 四页：先横切上下两半，再各找左右中缝
    返回按阅读顺序的 [左上, 右上, 左下, 右下]"""
    h = img.shape[0]                    # 整幅高度
    ink = ink_no_red(img)               # 去红墨点图（找缝专用，不切它）
    ycut = row_seam(ink)                # 找上下纸缝的 y 坐标
    if ycut is None:                    # 人工指定模式：找不到就硬切中线
        ycut = h // 2
    pages = []
    # 元组解包循环：一次同时拿到"图片半块 + 对应墨点半块"
    for half, hink in ((img[:ycut], ink[:ycut]), (img[ycut:], ink[ycut:])):
        xcut = col_seam(hink)           # 每半再找左右中缝
        if xcut is None:                # 无缝 → 兜底硬切该半的中线
            xcut = half.shape[1] // 2
        pages += [half[:, :xcut], half[:, xcut:]]   # 左块 + 右块入列表
    return pages


ANCHOR_RE = re.compile(r'^\s*(\d{1,2})\s*[.、．,，]')   # 题号：行首 "1." "2、" "3．"
HEADER_RE = re.compile(r'(学校|中学|班级|姓名|学号|日期|组编|编：|校对|审核|命审|使用时间|得分|评卷)')  # 页眉噪声词，排除


def ocr_lines(engine, page):
    """跑 OCR，四点框 → 外接矩形行列表 {x0,y0,x1,y1,text}"""
    result, _ = engine(page)              # 调 OCR 引擎，取识别结果（忽略耗时信息）
    lines = []                            # 收集文字行
    if result:                            # 有识别结果才遍历
        for box, text, score in result:   # box=四点框, text=文本, score=置信度
            pts = np.array(box)           # 四点框转数组便于取极值
            # 四点框 → 外接矩形（左/上/右/下边界）
            lines.append(dict(x0=float(pts[:, 0].min()), y0=float(pts[:, 1].min()),
                              x1=float(pts[:, 0].max()), y1=float(pts[:, 1].max()),
                              text=text.strip()))
    return lines


def find_anchors(lines, page_w, page_h):
    """题号锚点：正则 + 左边距约束 + 序列校验。返回按 y 排序的锚点列表"""
    if not lines:                         # 没识别出行 → 无锚点
        return []
    # 只取正文区（去掉页顶/页底 6% 的页眉页脚行）
    body = [l for l in lines if page_h * .06 < l['y0'] < page_h * .94]
    # 左边距 = 正文行 x0 的第 3 百分位（绝大多数行从这里起笔）
    xs = sorted(l['x0'] for l in body)
    left_margin = xs[max(0, int(len(xs) * .03))] if xs else 0
    cands = []                            # 候选锚点
    for l in body:
        m = ANCHOR_RE.match(l['text'])    # 行首是否 "数字+点/顿号"
        # 三重过滤：行首数字正则 + 贴左边距（正文里的"3.5"不会中）+ 非页眉词
        if m and l['x0'] < left_margin + page_w * .10:
            n = int(m.group(1))           # 取题号数字
            if 1 <= n <= 60 and not HEADER_RE.search(l['text']):
                cands.append((n, l))
    cands.sort(key=lambda c: c[1]['y0'])  # 按页面位置从上到下
    # 序列校验：题号应连续递增；跳一个号 = 中间漏识别一题 → 接受但标 flagged
    anchors, expected = [], None
    for n, l in cands:
        if expected is None:              # 第一个锚点，建立期望值
            anchors.append(dict(num=n, y=l['y0'], x=l['x0'], flagged=False))
            expected = n + 1
        elif n == expected:               # 正常续号
            anchors.append(dict(num=n, y=l['y0'], x=l['x0'], flagged=False))
            expected += 1
        elif n == expected + 1:           # 跳号：漏识别的题并入本框，橙框待复核
            anchors.append(dict(num=n, y=l['y0'], x=l['x0'], flagged=True))
            expected = n + 1
        # 其余（乱序/重复）视为误识别，丢弃
    return anchors


def main():
    """命令行入口：切页后每页跑 OCR 题号锚点画框（当前 UI 不用此流程）"""
    from rapidocr_onnxruntime import RapidOCR   # 离线 OCR，纯 CPU（延迟导入）
    if len(sys.argv) < 2:               # 没给图片参数 → 打印用法
        print(__doc__)
        return
    src = Path(sys.argv[1])             # 参数1：输入图片
    # 参数2：输出目录，缺省 output_4page
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else BASE / 'output_4page'
    # 参数3：排布模式，缺省 row
    layout = sys.argv[3] if len(sys.argv) > 3 else 'row'
    out.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在
    img = imread_cn(src)                # 中文路径安全读图
    if img is None:                     # 解码失败
        print(f"读不到图片: {src}")
        return
    img = deskew(img)                   # 整幅先纠偏，纸缝/中缝才会横平竖直
    # 按指定排布切页
    pages = split_row4(img) if layout == 'row' else split_grid4(img)
    engine = RapidOCR(det_limit_side_len=2000)  # 建 OCR 引擎（长边限 2000 提速）
    for i, page in enumerate(pages):    # 逐页做题号画框
        page = deskew(page)             # 每页再精修一次（各页倾角可能不同）
        h, w = page.shape[:2]           # 单页高、宽
        lines = ocr_lines(engine, page)     # OCR 出文字行（文本+框）
        anchors = find_anchors(lines, w, h) # 从行里挑出题号锚点
        dbg = page.copy()               # 在副本上画框，不污染裁页
        # 相邻锚点之间 = 一道题：绿框正常、橙框 flagged
        for j, a in enumerate(anchors):
            y0 = a['y']                 # 本题起始 y = 当前锚点行顶
            # 结束 y = 下一锚点行顶；最后一题到页底 97% 为止
            y1 = anchors[j + 1]['y'] if j + 1 < len(anchors) else h * .97
            color = (0, 165, 255) if a['flagged'] else (0, 200, 0)  # 橙/绿(BGR)
            cv2.rectangle(dbg, (4, int(y0) - 3), (w - 5, int(y1)), color, 4)
            label = f"Q{a['num']}" + ('?' if a['flagged'] else '')  # 题号标签
            cv2.putText(dbg, label, (12, int(y0) + 42),             # 画标签
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        stem = f"{src.stem}_P{i + 1}"   # 输出文件名前缀：原名_P页码
        imwrite_cn(out / f"{stem}.jpg", page)         # 裁出的单页
        imwrite_cn(out / f"{stem}_boxes.jpg", dbg)    # 画框预览
        print(f"{stem}: {len(anchors)} 题框 (OCR行{len(lines)})")
    print(f"\n输出: {out}")


if __name__ == '__main__':              # 仅在直接运行本文件时执行 main
    main()
