# -*- coding: utf-8 -*-
"""英语试卷大题(节/篇章)自动框选

规则(依据用户标注样例: 红框=想要的框, 蓝圈=判定词):
  1) 英语卷判定: OCR文本中 ASCII字母 占比高 -> 视为英语试卷
  2) 分段标记(节/篇章的起始行):
     a. 行首 "第[一..十]+[节/部]"     如 "第二节(共5小题; 每小题1分, 满分5分)"
     b. 行首 "第[一..十]+部分"        如 "第一部分 听力"
     c. 独立单字母行 A-G(可带点/顿号)  如阅读理解的 A篇/B篇 标记行
        —— 用户思路: "单个字母出现到下个单个字母出现前, 那一篇幅为一个框"
  3) 红框: 从每个标记行到下一个标记行之前; 最后一个标记框到图片底部;
     第一个标记之前的孤立内容(上一节被裁掉的尾部)不框
  4) 英语卷不区分 1. 2. 3. 小题, 只按节/篇章框大题

算法(清洗/OCR/定界/画框)复用 add_frame2.py, 本文件只含英语卷专属的分段逻辑。

用法: python Eng_frame.py <输入图> [输出图]
      python Eng_frame.py --dump <输入图>    # 只导出OCR行清单(调试用)
      python Eng_frame.py --all              # 处理 images 下全部 English paper*.jpg
"""
import os
import re
import sys

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from add_frame2 import (load_and_clean, ocr_lines, boundary_above,
                        draw_boxes, cn2num)

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, 'output')

# ---------------- 分段标记识别 ----------------

# "第X节" / "第X部分"(允许"第 二 节"中间有空格); 也兼容阿拉伯数字 "第2节"
# 第2个捕获组区分 节/部: "部分"是大题级标题, 其下节号从1重启
PAT_SEC = re.compile(r'^\s*第\s*([一二三四五六七八九十0-9]{1,3})\s*([节部])')
# 节标题的公式化措辞: "共X小题 / 每小题X分 / 满分X分 / 共两节"
# 实测OCR会把"第三节"误读成"第一节"(三→一丢笔画), 所以序号单调性不可靠,
# 以公式化措辞作为节标题的主判据, 单调性只作无措辞时的兜底
PAT_FORMULA = re.compile(r'共.{0,4}小?题|每小题|满分|共两节|共三节|共四节|共五节')
# 独立单字母行: 只有一个 A-G 大写字母(可带点/顿号), 后面没有其他文字
PAT_LETTER = re.compile(r'^\s*([A-G])\s*[\.．、]?\s*$')
# "A篇"/"B篇" 式篇章标记
PAT_PIAN = re.compile(r'^\s*([A-G])\s*篇')
# 页眉行(篇章标签常紧贴其下方, 上方空隙检查需豁免)
PAT_UNIT = re.compile(r'Unit\s*\d|作业')
# 题干行(数字序号开头) —— 排除其被"公式措辞"误判为节标题
PAT_STEM = re.compile(r'^\s*\d{1,2}\s*[\.．、]')


def is_english(seen, log=print):
    """步骤1: 判断是否英语试卷 —— ASCII字母 与 汉字 的数量对比。

    返回 True/False; 打印占比便于人工核对阈值。
    """
    letters = cjk = 0
    for _ys, _ye, _xs, txt in seen:
        letters += sum(ch.isascii() and ch.isalpha() for ch in txt)
        cjk += sum('\u4e00' <= ch <= '\u9fff' for ch in txt)
    total = letters + cjk
    ratio = letters / total if total else 0.0
    log(f'英语占比: 字母{letters} / (字母{letters}+汉字{cjk}) = {ratio:.2%}')
    return ratio > 0.5


def find_markers(seen, W, rowink, log=print):
    """步骤2: 找出所有"节/篇章"起始标记行。

    两类标记分别做序列校验, 防止正文/选项残留被误收:
      - 节标题 "第X节/部分": 行首(xs<=35%宽), 序号递增;
        "第一部分"与紧随的"第一节"间距<60px 视为同一标记(取先者);
        长图里新卷从"第一部分"重启(需与上一标记间距>1500px)
      - 独立单字母 A-G: 必须同时满足
        * 位于页面中部区域 (xs>=30%宽) —— 篇章标签居中, 选项字母贴左/分栏边
        * 上方有>=12px 的整行空隙 —— 篇章标签前必是空行, 选项残留紧贴题干
        * 字母序号严格递增 (每遇到节标题重置)
    返回 [(ys, ye, xs, 类型, 文本), ...] 按 y 排序。
    """
    markers = []
    nxt_sec = 1                     # 节标题期望的最小序号(仅无公式措辞时兜底)
    first_sec = True
    nxt_letter = 0                  # 字母标记: A=1, 必须严格递增
    for ys, ye, xs, txt in seen:
        m = PAT_SEC.match(txt)
        if m and xs <= W * 0.35:
            g = m.group(1)
            val = int(g) if g.isdigit() else cn2num(g)
            if val is None:
                continue
            if m.group(2) == '部':
                # 部级标题("第二部分 语言运用"): 新部分开始, 节号序列重置为1。
                # 实测paper(11): "第二节"后期望>=3, 无公式措辞的"第二部分"
                # 被单调性误拒, 导致其被并入上一框。部级标题本身即分段点。
                markers.append((ys, ye, xs, 'sec', txt[:24]))
                nxt_sec = 1
                nxt_letter = 0      # 新部分内字母篇章也从A重新计
                first_sec = False
                continue
            # 主判据: 公式化措辞(共X小题/每小题/满分) —— 不怕序号被OCR误读
            # 兜底: 无措辞时要求序号递增(防正文中"第一节"引用误收)
            if PAT_FORMULA.search(txt) or first_sec or val >= nxt_sec:
                markers.append((ys, ye, xs, 'sec', txt[:24]))
                nxt_sec = val + 1
                nxt_letter = 0      # 新节内篇章字母从A重新计
                first_sec = False
            continue
        # 无"第X节"前缀的节标题(实测 paper(8): "单元夯基：共10小题，每小题1分，满分10分")
        # 判据: 行首短行 + 公式化措辞(共X题/每小题/满分), 排除数字题干行
        if (xs <= W * 0.35 and len(txt) <= 40 and not PAT_STEM.match(txt)
                and PAT_FORMULA.search(txt)):
            markers.append((ys, ye, xs, 'sec', txt[:24]))
            nxt_letter = 0
            first_sec = False
            continue
        m = PAT_LETTER.match(txt) or PAT_PIAN.match(txt)
        if m and xs >= W * 0.30:
            if same_line_sibling(seen, ys, xs):
                continue            # 同行左侧另有文字: 分栏选项拆行, 非篇章标记
            if int(rowink[max(0, ys - 12):max(1, ys - 1) or 1].max()) > 8:
                # 豁免: 紧贴上方的行是"Unit X 作业Y"页眉(标签常挤在页眉正下方)
                above = [l for l in seen if l[0] < ys and 0 <= ys - l[1] < 30]
                if not any(PAT_UNIT.search(l[3]) for l in above):
                    continue        # 上方有明显墨迹: 选项/正文拆行残留, 非篇章标签
            val = ord(m.group(1)) - ord('A') + 1
            if val > nxt_letter:
                markers.append((ys, ye, xs, 'letter', txt[:24]))
                nxt_letter = val
    # 去重: 间距<60px 的只保留先出现的(两相位OCR重复/第一部分+第一节)
    kept = []
    for mk in markers:
        if kept and mk[0] - kept[-1][0] < 60:
            continue
        kept.append(mk)
    for mk in kept:
        log(f'  标记[{mk[3]}] y={mk[0]} xs={mk[2]} "{mk[4]}"')
    return kept


def same_line_sibling(seen, ys, xs):
    """该行左侧同一视觉行上是否另有实质文字?

    选项左右分栏时, OCR把右栏(如"B. Popular but humble." xs≈页面中央)
    拆成独立行, 其xs可达中部, 极易被误判为居中的篇章字母标记
    (实测English paper(2): 假标记"B."y=391 把Q7选项单独框成一段)。
    真篇章标记(A~G)独占一行, 同一行左侧不会有其他文字。
    """
    return any(abs(l[0] - ys) < 25 and l[2] < xs - 40 and len(l[3]) > 2
               for l in seen)


def rescue_letters(rgb, ocr, markers, W, log=print):
    """步骤2a: 居中字母标签救援OCR.

    篇章标签是居中孤立的单个字母, 条带OCR偶发漏检(实测 paper(2) 的C标签)。
    当字母序列出现缺口(首个字母> A、或 A 直接跳 C)时, 把缺口区间的
    中栏(x=35%~85%宽)切成 110px 小块放大重扫, 找回缺失序号的独立字母行。
    返回新增标记数。
    """
    def lval(mk):
        c = mk[4].strip()[0]
        return ord(c) - 64 if 'A' <= c <= 'G' else None

    # 按节分组收集缺口区间: (y0, y1, 缺失序号集合)
    gaps = []
    exp = 1                           # 本节期望的下一个字母序号
    last_y = 0                        # 本节内容起点
    for mk in markers:
        if mk[3] == 'sec':
            exp = 1
            last_y = mk[0]
        else:
            v = lval(mk)
            if v is None:
                continue
            if v > exp:               # exp..v-1 缺失
                gaps.append((last_y, mk[0], set(range(exp, v))))
            exp = v + 1
            last_y = mk[0]
    if not gaps:
        return 0
    x0, x1 = int(W * 0.35), int(W * 0.85)
    BH, BS = 110, 90
    found = []
    for gy0, gy1, missing in gaps:
        total = max(1, (gy1 - gy0 + BS - 1) // BS)
        log(f'字母救援: 区间 y{gy0}..{gy1} 找回 {sorted(missing)} 共{total}块')
        y = gy0
        while y < gy1 and missing:
            y1 = min(gy1, y + BH)
            res, _ = ocr(rgb[y:y1, x0:x1])
            for box, txt, conf in (res or []):
                m = PAT_LETTER.match(txt) or PAT_PIAN.match(txt)
                if float(conf) < 0.5 or not m:
                    continue
                v = ord(m.group(1)) - 64
                if v not in missing:
                    continue
                ys = int(min(p[1] for p in box)) + y
                ye = int(max(p[1] for p in box)) + y
                xs = int(min(p[0] for p in box)) + x0
                if xs < W * 0.30:
                    continue
                found.append((ys, ye, xs, 'letter', txt[:24]))
                missing.discard(v)
                log(f'  救援字母: y={ys} xs={xs} {txt!r}')
            if y1 >= gy1:
                break
            y += BS
    markers.extend(found)
    markers.sort()
    kept = []
    for mk in markers:
        if kept and mk[0] - kept[-1][0] < 60:
            continue
        kept.append(mk)
    markers[:] = kept
    return len(found)


def section_boundaries(markers):
    """步骤3: 标记 -> 框顶边界。

    合并规则(依据样例): 节标题后的第一个单字母标记不另开框
    (标题+第一篇合并, 如 paper(5) 的 第一部分..B 为一框);
    之后的字母各自开框。
    """
    bds_mk = []
    skip_next_letter = False
    for mk in markers:
        if mk[3] == 'sec':
            # "第二部分语言运用" 与其下紧跟(<150px)的 "第一节" 是同一节的两行:
            # 样例显示框顶在部级标题上, 保留先者(部级)、丢弃后者(节级),
            # 避免切出只有两行高的碎框
            if (bds_mk and bds_mk[-1][3] == 'sec'
                    and '部分' in bds_mk[-1][4] and mk[0] - bds_mk[-1][0] < 150):
                continue
            bds_mk.append(mk)
            skip_next_letter = True
        elif skip_next_letter and mk[0] - bds_mk[-1][0] < 400:
            skip_next_letter = False        # 紧贴标题的首篇字母(如A)并入标题框
        else:
            bds_mk.append(mk)
    return bds_mk


# ---------------- 总流程 ----------------

def process_eng(src, out, log=None, progress=None, ocr=None, dump=False, seen=None,
                result=None):
    """英语卷处理入口。ocr 可由调用方传入(批量时复用模型实例)。

    dump=True 时只把OCR行清单写入 <out>.txt 并返回, 不画框。
    seen 可由调用方传入(自动识别模式复用探测结果, 避免重复OCR)。
    返回 (标记列表, 输出路径)。
    """
    if log is None:
        log = print
    if progress is None:
        progress = lambda a, b: None
    log(f'读取图片: {src}')
    rgb, rowink, ocrgb, _dark = load_and_clean(src)   # ocrgb=红蓝笔迹涂白, 供OCR
    H, W = rgb.shape[:2]
    log(f'图片尺寸: {W} x {H}')
    if seen is not None:
        log(f'复用已OCR结果: {len(seen)} 行')
        if ocr is None:   # 字母救援仍需OCR实例
            ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    else:
        if ocr is None:
            log('加载 RapidOCR 模型...')
            ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        seen = ocr_lines(ocrgb, ocr, log, progress)
        log(f'OCR 完成: 去重后 {len(seen)} 行文本')

    if dump:
        tp = os.path.splitext(out)[0] + '_lines.txt'
        os.makedirs(os.path.dirname(tp) or '.', exist_ok=True)
        with open(tp, 'w', encoding='utf-8') as f:
            for ys, ye, xs, txt in seen:
                f.write(f'y={ys:5d} ye={ye:5d} xs={xs:5d} | {txt}\n')
        log(f'行清单已导出: {tp}')
        return seen, tp

    if not is_english(seen, log):
        raise RuntimeError('判定为非英语试卷(ASCII字母占比不足50%), 请用 add_frame2.py 处理')

    markers = find_markers(seen, W, rowink, log)
    log(f'检出分段标记: {len(markers)} 个')
    if not markers:
        raise RuntimeError('未检出任何"第X节/部分"标题或独立A-G篇章标记行, 无法分段')
    n_res = rescue_letters(ocrgb, ocr, markers, W, log)
    if n_res:
        log(f'字母救援新增 {n_res} 个标记, 现有 {len(markers)} 个')
    # 救援块可能把分栏选项右栏读成孤立字母(如"B. Popular…"→"B."): 同样过滤
    markers = [mk for mk in markers
               if mk[3] != 'letter' or not same_line_sibling(seen, mk[0], mk[2])]

    bds_mk = section_boundaries(markers)
    log(f'合并后框数: {len(bds_mk)} 个')
    bds = [max(1, boundary_above(rowink, mk[0])) for mk in bds_mk]   # 定界
    out_img = draw_boxes(rgb, bds, color=(255, 0, 0), lw=3)   # 红框
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    Image.fromarray(out_img).save(out, quality=92)
    log(f'已保存: {out}')
    for i, mk in enumerate(bds_mk):
        bot = bds[i + 1] if i + 1 < len(bds) else H
        log(f'框{i + 1}: y {bds[i]}..{bot}  [{mk[3]}] "{mk[4]}"')
    # 返回真实框顶y(与draw_boxes一致), 而不是标记元组:
    # 调用方(len计数/BDS回传GUI叠线)需要的都是框顶数字
    if result is not None:
        # 供GUI按框切割/导出题目CSV: 行文本与真实框顶
        result.update({'H': int(H), 'seen': seen, 'tops': bds})
    return bds, out


def main(argv):
    args = argv[1:]
    if not args:
        args = ['--all']
    if args[0] == '--all':
        img_dir = os.path.join(HERE, 'images')
        files = sorted(
            (f for f in os.listdir(img_dir)
             if f.lower().startswith('english paper')
             and os.path.splitext(f)[1].lower() in ('.jpg', '.jpeg', '.png')),
            key=lambda s: (len(s), s))
        ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        for i, f in enumerate(files):
            base = os.path.splitext(f)[0]
            print(f'\n########## {f}')
            try:
                process_eng(os.path.join(img_dir, f),
                            os.path.join(OUTPUT_DIR, base + '_eng_framed.jpg'),
                            ocr=ocr)
            except Exception as e:
                print(f'!! 失败: {e}')
        return
    dump = False
    if args[0] == '--dump':
        dump = True
        args = args[1:]
    if not args:
        raise SystemExit(__doc__)
    src = args[0]
    out = args[1] if len(args) > 1 else os.path.join(
        OUTPUT_DIR, os.path.splitext(os.path.basename(src))[0] + '_eng_framed.jpg')
    try:
        process_eng(src, out, dump=dump)
    except RuntimeError as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main(sys.argv)
