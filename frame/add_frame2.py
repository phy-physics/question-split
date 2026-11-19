# -*- coding: utf-8 -*-
# 纯本地传统管线(无大模型): 本地OCR行框 + 题号序列 + 行间隙中点定界 + 画框
# 说明: 本文件是算法的唯一出处(命令行直接使用);
#       QT 版 add_frame2_qt.py 只含界面与子进程防护, 运行时 import 这里的 process()
#       (支持编号分段重启、段内跳号、OCR误读容错)
# 用法: python add_frame2.py <输入图> [输出图]
#       省略输出图时, 自动存到本目录 output\<输入文件名>_framed.jpg
import os
import re
import sys
import numpy as np, cv2
from PIL import Image
from rapidocr_onnxruntime import RapidOCR


def load_and_clean(src):
    """步骤1: 读图并做颜色清洗, 只保留黑色印刷墨迹。

    返回 (rgb, rowink, ocrgb, dark):
      rgb    -- 原图RGB数组, 画框底稿
      rowink -- 每行黑色墨迹像素数(行投影), 是后续定界的核心依据;
                红/蓝答题笔迹被排除, 避免手写内容干扰空隙判断
      ocrgb  -- 送OCR的图: 红/蓝笔迹像素涂白。实测红笔圈住题号会让
                OCR丢掉"20."的点号甚至整个数字(103714/103142),
                涂白后题号完整恢复; 黑色印刷字不受影响
      dark   -- 黑色墨迹二值图(0/1), 供 left_blank 判断"题号左侧是否真空白"
    """
    rgb = np.array(Image.open(src).convert('RGB')).astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)              # 灰度图, 用于亮度阈值
    R, G, B = rgb[:, :, 0].astype(int), rgb[:, :, 1].astype(int), rgb[:, :, 2].astype(int)
    red = (R - np.maximum(G, B)) > 15                         # 红笔迹掩码(答题笔迹)
    blue = (B - np.maximum(R, G)) > 15                        # 蓝笔迹掩码
    dark = ((gray < 150) & ~red & ~blue).astype(np.uint8)     # 黑墨迹二值图
    ocrgb = rgb.copy()
    ocrgb[red | blue] = 255                                   # 笔迹涂白, 只留印刷内容
    return rgb, dark.sum(axis=1), ocrgb, dark


def ocr_lines(rgb, ocr, log=None, progress=None):
    """步骤2: 分条带OCR, 返回按 y 排序去重后的文字行列表。

    长图太高不能整张送OCR: 切成 STEP=1200px 高的条带逐段识别,
    条带间保留 OV=100px 重叠, 防止正好跨在切分线上的文字被截断漏识;
    重叠区会把同一行识别两次, 最后按(y, x, 文本)近似去重。

    ocr 为调用方创建的 RapidOCR 实例(限制单线程规避原生崩溃, 见 process)。

    log(msg) / progress(done, total) 为可选回调(QT界面用它打日志和进度条)。

    两相位错开条带(offset 0 与半步): OCR检测模型对裁剪窗口敏感,
    个别行(实测有题号行)在某窗口完全读不出、错开半格却能以0.9+置信度读出;
    两相位结果合并去重, 时间约x2但大幅降低漏行率。

    返回 [(ys, ye, xs, txt), ...]: 行顶边y / 行底边y / 行左边x / 识别文本
    (坐标均已换算回整图坐标系)
    """
    if log is None:
        log = lambda m: None
    if progress is None:
        progress = lambda a, b: None
    H = rgb.shape[0]
    lines = []
    STEP, OV = 1200, 100
    stride = STEP - OV
    windows = []
    for off in (0, stride // 2):                  # 两个相位
        y = off
        while y < H:
            y1 = min(H, y + STEP)
            windows.append((y, y1))
            if y1 == H:
                break
            y += stride
    windows = sorted(set(windows))                # 短图时相位窗口可能重合
    log(f'开始OCR: 共 {len(windows)} 个条带(两相位错开)')
    for i, (y, y1) in enumerate(windows):
        res, _ = ocr(rgb[y:y1])                   # 对当前条带做OCR
        if res:
            for box, txt, conf in res:
                if float(conf) < 0.5:             # 丢弃低置信度结果
                    continue
                ys = int(min(p[1] for p in box)) + y   # 文字框顶边y
                ye = int(max(p[1] for p in box)) + y   # 文字框底边y
                xs = int(min(p[0] for p in box))       # 左边x(用于判断是否行首)
                lines.append((ys, ye, xs, txt))
        progress(i + 1, len(windows))
        log(f'  条带 {i + 1}/{len(windows)} (y={y}..{y1}) 累计行 {len(lines)}')
    lines.sort()                                  # 按顶边y从上到下排序

    seen = []
    for ys, ye, xs, txt in lines:
        if any(abs(ys - py) < 15 and abs(xs - px) < 15 and pt == txt
               for py, _pe, px, pt in seen):      # 重叠区重复行去重
            continue
        seen.append((ys, ye, xs, txt))
    return seen


def left_blank(dark, ys, ye, xs):
    """判断文字行左侧(x<xs)是否"真空白"—— 切页空白把整行推右时仍能认出真行首题号。

    实测103142: 扫描切页留白把题号2/3/4/5推到xs≈400~440, 远超阈值被全部丢弃。
    判据: 行带内左侧出现墨迹的"列数"很少(<=8, 只可能是页边黑线/噪点)则视为空白;
    真被推到正文中间的题号, 左侧是完整文字行(上百个墨色列), 不会误收。
    另容忍占比<=15%的零星墨迹: 实测103142题号"2."左侧有黑笔手写答案字母"D"
    (约27列/430列宽=6%), 颜色清洗去不掉黑笔迹, 整行文字则占比50%+不会误放。
    垂直只取行带中间60%窗口: OCR行框常比实际文字高一截, 贴边会扫到
    上/下相邻行的首末字。
    """
    if xs <= 20:
        return True
    pad = int((ye - ys) * 0.2)
    band = dark[max(0, ys + pad):max(1, ye - pad), :xs - 10]
    if band.size == 0:
        return True
    cols = int((band.sum(axis=0) > 0).sum())
    return cols <= max(8, 0.15 * (xs - 10))


# 章节编号标题: 题号点后紧跟"数字.数字"(如OCR把"3.4.1二项分布"读成"7. 4.1…")
# 两个点号间也允许空格: OCR常把"7.4.1"读成"7. 4. 1"(实测103248标题行)
PAT_CHAPTER = re.compile(r'^\s*\d{1,2}\s*[\.．、]\s*\d+\s*[\.．]\s*\d')


def _if_fraction(seen, ys, xs, txt):
    """裸数字行是否其实是竖式分数的一部分(分子/分数线/分母)?

    讲义里 P(X=0)=1/4 这类竖式分数, OCR会把分子"3"、分母"4"各读成
    独立的短行(实测103214: 选项D的"3/4"分母"4"@y1188 xs838 被当成
    题号4, 框线从分数中间穿过, 把上一题切成两半)。判据:
      a. 该行被另一个OCR行框整个包住(分子分母连读成"1-4"式框)
      b. 正上方50px内同列(|Δxs|<=60)有<=3字符的短行(分子/分数线)
    真题号单独成行时上方是行间隙, 两判据都不成立。
    """
    for lys, lye, lxs, ltxt in seen:
        if lys == ys and abs(lxs - xs) < 12:
            continue                                # 自己
        if lys < ys < lye - 3:
            return True                             # 被别的行框包住
        if (len(ltxt.strip()) <= 3 and abs(lxs - xs) <= 60
                and ys - 50 <= lye <= ys - 2 and lys > ys - 95):
            return True                             # 头顶紧贴分子
    return False


def find_stems(seen, relaxed=False, dark=None):
    """步骤3: 题号序列校验

    支持多板块编号(编号分段重启、段内允许跳号), 带OCR误读容错:
      - 首段起点: 图内第一条"数字+点+（年份标签）"行即可开段
        (不必从1开始, 如半张卷子从14题开始)
      - 段内精确: num == nxt
      - 跳号容忍: 题号行被OCR整个漏掉时, 允许 nxt 到 nxt+3 的小跳号(需含标签)
      - 新段重启: num == 1 且含标签 → 视为下一板块从1重新编号
      - 多读前导1: 如 nxt=7 被识别为 "17." (num == nxt+10, nxt<=9)
      - 数字重叠: 如 nxt=9 被识别为 "99." (num == nxt*11, nxt<=9)
      - 题号丢失只剩点: 如 ".（2024天津）"
      - 题号后缺点号: 如 "7（2024年1月浙江）"
      - 题号单独成行: 如 "13" 与题干被拆成两行
    模糊/跳号匹配额外要求行内含"(", 且与上一题号间距>=100px, 防止误收;
    题号行必须位于行首, 天然过滤正文中的数字。

    relaxed=False(严格档, 默认): 题号行 xs<=120, 且首段起点行必须含年份标签。
    relaxed=True(宽松档, 供 process 在严格档一无所获时兜底):
      - xs<=300 —— 兼容左边距大的练习册/讲义版式
      - 首段起点不要求标签 —— 兼容无"（2025北京）"标注的校内卷子
      段内后续规则(精确递增/跳号/误读容错)两档完全相同。

    返回 [(ys, ye, 文本前12字), ...]
    """
    xs_lim = 300 if relaxed else 120              # 题号行左边x上限
    pat = re.compile(r'^\s*(?:例|练|仿|变\s*式)?\s*(\d{1,2})\s*[\.．、]')  # 行首"数字+点/顿号", 兼容全半角; 允许"例1./练2."式讲义前缀
    pat_nb = re.compile(r'^\s*(\d{1,2})\s*[（(]')  # 题号后无点直接跟括号
    pat_dot = re.compile(r'^\s*[\.．、]\s*[（(]')   # 题号丢失只剩点
    pat_bare = re.compile(r'^\s*(\d{1,2})\s*$')    # 题号单独成行
    # 红笔圈残留混入题号前: 如 "020."(圈残成0) / "I22. "(圈残成I) —— 容忍0~3字符前缀
    pat_loose = re.compile(r'^.{0,3}?(\d{1,2})\s*[\.．、](?!\d)')
    stems = []
    nxt = None                    # 当前段期望的下一题号; None=尚未开段
    for ys, ye, xs, txt in seen:
        if xs > xs_lim:                           # 只认行首位置的题号
            # 切页空白把整行推右(实测103142题号2-5在xs≈400): 左侧真空白仍算行首
            if dark is None or not left_blank(dark, ys, ye, xs):
                continue
        if stems and ys - stems[-1][0] < 100:     # 与上一题号间距过小, 视为误检
            continue
        # "例/练/仿/变式"前缀行: 讲义例题自成编号序列
        is_ex = bool(re.match(r'^\s*(?:例|练|仿|变\s*式)\s*\d', txt))
        # 年份标签(如"（2025北京）"); 例题前缀行等效标签
        has_tag = ('（' in txt or '(' in txt or is_ex)
        m = pat.match(txt) or pat_nb.match(txt) or pat_loose.match(txt)
        num = int(m.group(1)) if m else None
        if num is not None and (num < 1 or PAT_CHAPTER.match(txt)):
            num = None            # "0.003"小数/"7. 4. 1二项分布"式章节标题, 不是题号
        actual = None             # 判定通过时的"真实题号"
        if nxt is None:
            if num is not None and (has_tag or relaxed):
                actual = num                      # 首段起点(可非1)
        elif num == nxt:
            actual = num                          # 段内精确
        elif is_ex and num is not None:
            actual = num                          # 例题行自成一段: 不与前段编号强衔接
            # (实测103248: 普通序列走到"3、"后遇"例2."——期望4实得2,
            #  非1不满足重启条件被当正文丢; 例1.行OCR漏检时更接不上)
        elif num == 1 and (has_tag or relaxed):
            actual = num                          # 新板块从1重启
        elif (has_tag and nxt <= 9 and num is not None
              and (num == nxt + 10 or num == nxt * 11)):
            actual = nxt                          # OCR误读: 7→17, 9→99
        elif (has_tag or relaxed) and num is not None and nxt < num <= nxt + (5 if relaxed else 3):
            actual = num                          # 跳号: 中间题号行漏识别(宽松档上限更大)
        elif num is None and has_tag and pat_dot.match(txt):
            actual = nxt                          # 题号丢失只剩点
        else:
            mb = pat_bare.match(txt)
            if (mb and int(mb.group(1)) == nxt
                    and (xs <= 120 or (dark is not None and left_blank(dark, ys, ye, xs)))
                    and not _if_fraction(seen, ys, xs, txt)):
                actual = nxt                      # 题号单独成行(排除竖式分数的分子/分母)
        if actual is not None:
            stems.append((ys, ye, txt[:12]))
            nxt = actual + 1
    return stems


def rescue_gap_stems(rgb, ocr, seen, stems, log=None, dark=None):
    """步骤3a: 题号缺口救援OCR.

    条带OCR偶发整行漏检(实测: 题号行下方有手写波浪线/圈注时,
    检测模型对该行不产出任何框, 换窗口/换相位也救不回).
    对策: 在题号序列的缺口区间(如 5.→9. 之间缺 6/7/8)、卷首(首题>1)
    和卷尾(最后一题之后可能还有题), 把左栏(x<460)切成 110px 高的小块
    逐块OCR —— 小块会被OCR检测内部放大约6.7倍重采样, 同一行往往能
    重新检出(实测conf 0.9+).
    只回收"数字+点"开头的题号行, 合并进 seen 后由 find_stems 的
    序列校验(精确递增/跳号上限)天然过滤误检.
    第二遍: 缺号已知仍未找回的区间, 用宽块(x<900,高200)重扫 ——
    更宽的上下文让OCR把题号与题干连读(实测103714: 黑勾盖住"22",
    窄块读成"1x2.", 宽块读成"22.2010一2018年…"可正常开段).

    返回新增行数(调用方据此决定是否重跑 find_stems)。
    """
    if log is None:
        log = lambda m: None
    H = rgb.shape[0]
    # 数字+点, 且点后不能紧跟数字: 排除正文里的 "0.5" / "00.3%" 等小数、百分数
    # 同样容忍红圈残留前缀("020."/"I22.")
    pat = re.compile(r'^.{0,3}?(\d{1,2})\s*[\.．、](?!\d)')
    # 宽块专用: 允许点后紧跟数字("22.2010"), 由"缺号集合"约束防伪
    pat_w = re.compile(r'^.{0,3}?(\d{1,2})\s*[\.．、]')

    def num_of(txt):                                   # 从题号文本解析编号
        m = (re.match(r'^.{0,3}?(\d{1,2})\s*[\.．、](?!\d)', txt)
             or re.match(r'^\s*(\d{1,2})', txt))       # 与pat同序: 先认"数字+点"再退裸数字
        return int(m.group(1)) if m else None

    spans = []                                         # 救援区间: (y0, y1, 缺失编号集合|None)
    if stems:
        n0 = num_of(stems[0][2])
        if n0 and n0 > 1:                              # 卷首: 上面可能还有题
            spans.append((0, stems[0][0], set(range(1, n0))))
        for a, b in zip(stems, stems[1:]):             # 序列缺口
            na, nb = num_of(a[2]), num_of(b[2])
            if na is not None and nb is not None and nb > na + 1:
                spans.append((a[0], b[0], set(range(na + 1, nb))))
        spans.append((stems[-1][0], H, None))          # 卷尾: 后面可能还有题
    spans = [(max(0, s - 20), min(H, e + 20), ms) for s, e, ms in spans]

    added = 0

    def scan(s, e, bw, bh, bs, accept, tag='', store=None):
        nonlocal added
        y = s
        while y < e:
            y1 = min(e, y + bh)
            res, _ = ocr(rgb[y:y1, :bw])               # 只OCR左栏小块
            for box, txt, conf in (res or []):
                m = accept(txt)
                if m is None or float(conf) < 0.5:
                    continue
                ys = int(min(p[1] for p in box)) + y
                ye = int(max(p[1] for p in box)) + y
                xs = int(min(p[0] for p in box))
                if xs > 400 and (dark is None or not left_blank(dark, ys, ye, xs)):
                    continue
                if any(abs(ys - py) < 15 and abs(xs - px) < 15
                       for py, _pe, px, _pt in seen):  # 已有近似行则跳过
                    continue
                seen.append(store(ys, ye, xs, txt) if store else (ys, ye, xs, txt))
                added += 1
                log(f'  救援{tag}新增: y={ys} xs={xs} {txt[:14]!r}')
            if y1 >= e:
                break
            y += bs

    BW, BH, BS = 460, 110, 90                          # 救援块: 宽/高/步长
    total = sum((e - s + BS - 1) // BS for s, e, _ in spans)
    log(f'缺口救援: {len(spans)} 个区间, 共 {total} 块')
    for s, e, _ms in spans:
        scan(s, e, BW, BH, BS, pat.match)
    for s, e, ms in spans:                             # 第二遍: 已知缺号仍未找回
        if not ms or len(ms) > 5:
            continue
        have = {num_of(t) for ys, _ye, xs, t in seen if s <= ys <= e and xs <= 400}
        still = ms - have
        if not still:
            continue
        log(f'救援第二遍: y={s}..{e} 仍缺 {sorted(still)}')

        def accept_w(t, still=still):                  # 宽块: 题号必须落在缺号集合内
            m = pat_w.match(t)
            return m if m and int(m.group(1)) in still else None

        def store_w(ys, ye, xs, txt):                  # 只存"22."前缀: 整行会与条带OCR的
            i = 0                                      # 同起点题干行(2010一2018…)去重相撞,
            while i < len(txt) and not txt[i].isdigit():  # 否则该题号被序列校验丢弃
                i += 1
            while i < len(txt) and txt[i].isdigit():
                i += 1
            while i < len(txt) and txt[i] in ' \t．.、':
                i += 1
            return (ys, ye, xs, txt[:i].strip() or txt[:4])
        scan(s, e, 900, 200, 150, accept_w, tag='宽', store=store_w)
    seen.sort()
    return added


CN_DIGITS = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
             '六': 6, '七': 7, '八': 8, '九': 9}


def cn2num(s):
    """中文数字转整数(支持 一~九十九), 无法解析返回 None。

    例: '三'->3, '十'->10, '十一'->11, '二十三'->23
    """
    if '十' in s:                                  # 带"十"的复合数字
        a, _, b = s.partition('十')
        if a and a not in CN_DIGITS:
            return None
        if b and b not in CN_DIGITS:
            return None
        tens = CN_DIGITS.get(a, 1)                  # '十x'=10+x, 'x十'=x*10
        ones = CN_DIGITS.get(b, 0) if b else 0
        return tens * 10 + ones
    return CN_DIGITS.get(s)                         # 一~九


def find_sections(seen, stems=None, dark=None):
    """步骤3b: 大题标题识别, 找 "一、选择题" "二、填空题" "三、解答题" 等行。

    规则(与 find_stems 同一套行首约束):
      - 行首( xs<=120)出现"中文数字 + 、"即视为候选大题标题
      - 大题序号必须连续递增: 首个大题任意(图可能从"二、"开始被裁掉),
        之后只接受 上一序号+1, 防止正文中的"一、"列表项被误收
      - 新卷重启: 再次出现"一、" → 视为长图里下一份试卷的大题从一重新编号
      - 与上一标题间距 >=100px
      - 下方验证(需传入 stems): 标题下方 2000px 内必须紧跟带编号的题目,
        否则视为阅读材料小标题等误检(如"一、胡格诺难民的逆袭")
    返回 [(ys, ye, 文本前16字), ...]
    """
    pat_sec = re.compile(r'^\s*([一二三四五六七八九十]{1,3})\s*[、]')
    pat_brk = re.compile(r'^\s*【[^】]{2,10}】\s*$')
    sections = []
    nxt = None                          # 期望的下一个大题序号; None=尚未开段
    for ys, ye, xs, txt in seen:
        if xs > 120 and not (dark is not None and left_blank(dark, ys, ye, xs)):
            continue
        if sections and ys - sections[-1][0] < 100:
            continue
        m = pat_sec.match(txt)
        brk = (not m) and len(txt) <= 14 and pat_brk.match(txt)
        if not m and not brk:
            continue
        val = cn2num(m.group(1)) if m else None
        if m and val is None:
            continue
        if stems and not any(ys < s[0] <= ys + 2000 for s in stems):
            continue                    # 标题下没有紧跟题目 → 误检
        if brk or nxt is None or val == nxt or val == 1:   # 首段任意 / 严格+1 / 新卷从一重启
            sections.append((ys, ye, txt[:16]))
            if not brk:
                nxt = val + 1
    return sections


PAT_NUMFRAG = re.compile(r'^[\d\.\-–—/√()（）=,，\s]{1,6}$')


def _is_numfrag(txt):
    """是否"数字碎片行" —— 竖式分数/表格被OCR拆读的短行(如"3" "4" "3-4" "16")。

    这类行上下就是分子/分母/分数线, 它们之间的"干净行"是假空隙,
    框线落进去就是把一个分数(进而一道题)切成两半(实测103214:
    Q3/Q4/Q6/Q7 的框顶穿进选项分数与表格的分子分母之间)。"""
    t = txt.strip()
    if not t or len(t) > 6:
        return False
    if any('\u4e00' <= ch <= '\u9fff' for ch in t):
        return t in ('一', '二', '十')          # 分数线/加号被误读成汉字
    return bool(PAT_NUMFRAG.match(t)) and any(ch.isdigit() for ch in t)


def _all_fraction(rowink, lines, yy, ystem):
    """把候选框顶从数字碎片行(竖式分数/表格行)内部顶出去。

    优先下移到碎片行下方第一条干净行(分数整体留在上一题);
    下方越不过题号行时, 上移到整个分数堆(分子+线+分母)之上。"""
    if not lines:
        return yy
    frs = [l for l in lines if l[0] < ystem and _is_numfrag(l[3])]
    if not frs:
        return yy
    for _ in range(8):
        hit = [l for l in frs if l[0] < yy < l[1] - 3]
        if hit:
            bot = max(l[1] for l in hit)
            cand = bot + 2
            if cand < ystem and rowink[cand] <= 5 and rowink[cand + 1] <= 5:
                yy = cand
            else:
                yy = min(l[0] for l in hit) - 2
            continue
        below = [l for l in frs if yy < l[0] <= yy + 25]
        above = [l for l in frs if yy - 25 <= l[1] < yy]
        if below and above:                     # 卡在分子框与分母框的假空隙里
            yy = min(l[0] for l in above) - 2
            continue
        break
    return max(0, yy)


def _last_que_above(rowink, lines, yy, ystem):
    """分界线不得把上一题的印刷行(题干续行/选项/竖式分数)留在本题框内。

    序号行是分题核心: 题号行上方的印刷行全部属于上一题, 框顶必须落在
    它们底边之下(允许进入题号框顶留白)。
    手写答题墨把选项与题号间的行距填满时, 各分支常把线甩到选项行上方
    (实测104402: top=653压在④内容行上方、6850/7417/7822/8322全切在ABCD
    选项行上方, 用户圈出"abcd序号跑到下一题") —— 此处统一顶回选项底下方。
    只顶开"底边深入线下方>8px"的行: 行框底部留白级(<=8px)的轻微重叠不动,
    保住103214第9题手写"0.4"整体归题的穿块结果。"""
    if not lines:
        return yy
    bot = 0
    for lys, lye, lxs, ltxt in lines:
        if lys >= ystem - 3 or lye <= yy + 8:
            continue
        if lye > bot:
            bot = lye
    if not bot:
        return yy
    hi = min(len(rowink) - 3, bot + 12 if bot < ystem else ystem + 12)
    for c in range(max(yy, bot - 8), hi):
        if rowink[c] <= 5 and rowink[c + 1] <= 5 and rowink[c + 2] <= 5:
            return c
    best, cost = yy, 10 ** 9
    for c in range(max(0, bot - 6), hi):
        v = int(rowink[c]) + int(rowink[c + 1]) + int(rowink[c + 2])
        if v < cost:
            best, cost = c, v
    return best


def boundary_above(rowink, ystem, lo=None, lines=None):
    """步骤4: 为题号行找"上方最近的空隙"作为框顶y。

    lo(选项锚点: 上一题选项块下缘)给定时: 向上找干净行的窗口放宽到 lo-20
    —— OCR选项框底常比实际墨迹低十几px, 框底以上、文字以下的干净行可安全
    利用(实测103105 Q6: 硬夹在框底下反而压进下一段墨迹); 但绝不越过lo-20
    进入选项文字。无干净行时回退窗口取 [lo, ystem) 内最干净处。

    优先: 题号行上方25px内最靠近题号的近空行(墨迹<=5);
    次选: 题号上方无空隙时向下找 —— OCR行框顶边常比实际文字高十几px,
          题号框顶与上一行文字之间往往有干净空隙(实测103802 Q10:
          只向上找会回退压住上一题选项, 向下2px连续空白行墨迹<=5);
    回退: 仍找不到时, 在题号上方12px窗口内选
          "连续2px框线墨迹和最小"的行, 让框线尽量不压到文字。
    lines(OCR行列表)给定时: 各分支结果先经 _last_que_above 顶到上一题
          全部印刷行(题干续行/ABCD选项)之下, 再经 _all_fraction 顶出
          竖式分数/表格行框内部 —— 选项永远完整跟在题目下面(用户核心规则)。
    """
    floor = max(0, ystem - 26) if lo is None else max(0, lo - 20)

    def _fin(c):
        return _all_fraction(rowink, lines,
                                   _last_que_above(rowink, lines, c, ystem), ystem)

    if lo is not None:
        # 跟紧选项锚点: 从选项框底 lo 向下走, 穿过选项残留墨迹带,
        # 取选项下方第一条干净行 —— 即使 lo~ystem 之间的材料行被OCR
        # 整行漏检, 框顶也落在选项正下方而不是漏检材料与引子的行距里
        # (实测103802 Q5: 材料"1981年…"两行漏检, 向上找只到2336)。
        # 若 lo~ystem 全程无干净行(选项分数分母/手写密集粘连), 落空
        # 走后续分支 —— 分题核心是序号行, 框顶绝不越过题号行下方
        # (实测103142 Q2: 双栏粘连走到610>题号538, 序号行被切进上一框)。
        yy = max(0, lo)
        while yy < ystem:
            if rowink[yy] <= 5 and rowink[yy + 1] <= 5:
                return _fin(yy)
            yy += 1
    for yy in range(ystem - 1, floor - 1, -1):
        # 框线实际画在 yy+1..yy+2 (draw_boxes: top+1起, lw=2), 校验这两行
        # (实测103346: 只查yy单行, 返回2746而2747-2748墨迹514穿进表格底边)
        if rowink[yy + 1] <= 5 and rowink[yy + 2] <= 5:
            return _fin(yy)
    for yy in range(ystem, min(len(rowink) - 3, ystem + 20)):
        if rowink[yy] <= 5 and rowink[yy + 1] <= 5 and rowink[yy + 2] <= 5:
            return _fin(yy)  # 空隙在题号框顶下方(文字未开始)
    # 常规窗口无空隙: 题号上方压着连续墨迹块(手写答案写得偏高/竖式分数,
    # 如103214第9题行末手写"0.4"高出题号框顶; 103346 Q7题号上方表格墨块)。
    # 分题核心是序号行, 序号行上的内容整体归本题 —— 向上穿过这一整块墨迹
    # (最多90px), 到块上方的真空隙定界, 而不是在块内硬找最干净一行(那会
    # 把答案/表格切成两半)。
    for yy in range(floor - 1, max(0, ystem - 90) - 1, -1):
        if rowink[yy] <= 5 and rowink[yy + 1] <= 5 and rowink[yy + 2] <= 5:
            return _fin(yy)
    best, cost = ystem - 2, 10**9
    for r in range(max(1, lo if lo is not None else ystem - 12), ystem):
        c = int(rowink[r]) + int(rowink[r + 1])
        if c < cost:
            best, cost = r, c
    return _fin(best - 1)  # 框线画在 best..best+1


# 题干行(行首数字+点, 点后非数字): 排除地图图例里的小数行 "0.5862-0.7255"
PAT_STEM_LINE = re.compile(r'^\s*(?:例|练|仿|变\s*式)?\s*\d{1,2}\s*[\.．、](?!\d)')
PAT_OPT_LINE = re.compile(r'^\s*[A-Da-d]\s*[．.、。]')   # 选项行(行首A.-D., 容OCR把点读成句号、大小写C读成c)
# 材料引子行尾: "…据此完成下面2道小题。"/"…完成下面1-2题。" —— 其下方空隙是"材料+图"里的图
# (实测103802: 引子写成"3-4题。""8-10题。"不带"小题", 旧模式不认, 材料被归进上一题框)
PAT_MAT_END = re.compile(r'(?:小题|\d+\s*[-—~至]?\s*\d*\s*题)\s*[。．.]?\s*$')
# 汉字计数: 图内坐标/图例标签行(如"103°50'0"E")汉字极少, 用来和正文行区分
PAT_CJK = re.compile(r'[\u4e00-\u9fff]')


def tupian_dati(rowink, seen, ystem, yprev, is_title=False):
    """步骤4b: 题干"材料块"定界 —— 地理/政治卷常见 "材料(+图表)+题干" 结构,
    框顶若只贴在题干上方, 会把本属本题的材料归入上一题框。

    从题干向上沿连续文本行(行距<=35px)扫描, 遇大空隙/其他题干行/选项行即停,
    框顶移到所达行(材料块首行)上方; 扫入上一题区域(<yprev+300)则放弃回退。
    例外: 允许跨越一个"图空隙"(<=900px) —— 图内常有散落的标签行(年份/图例),
    故在空隙范围内继续向上找, 直到某行以"…小题。"结尾(材料引子), 则把框顶
    提到该行上方并继续连续扫描(实测103714: 材料+地图+题干三段式)。

    is_title=True: yprev 是大题标题行顶边(区域首题)。标题上方不是别题内容,
    标题与本题之间的一切(材料引子/说明/图)都归本题 —— 取消"贴近回退",
    框顶直接落在标题下方空隙处(实测需求: 【挑战自我】/一、选择题之后起框)。
    """
    cur = ystem
    lines = sorted(l for l in seen if yprev + 40 <= l[0] < cur - 5)
    crossed = False
    stopped_at_q = False        # 扫描停在别题标记行(题干/选项)下方: 边界可信, 不必回退
    anchor_lo = None            # 选项框底(软下限): 框线不进入选项文字带

    def absorb_below(opt_ye):
        # 选择题锚点: 上一题的ABCD选项行是它内容的终点, 选项行以下、
        # 本题题干以上只可能是本题材料/图 —— 不必逐行判断"像不像正文",
        # 直接把框顶提到选项下方第一行(大空白换行处)的顶边。
        # anchor_lo=选项框底作软下限: 框底常比实际墨迹低十几px, 允许
        # 向上利用框底以上的干净行, 但绝不越过框底进入选项文字带。
        nonlocal cur, anchor_lo
        # 只认"像正文"的材料行(含>=4汉字, 与主扫描同判据): 选项标签行下方
        # 常还粘着本选项的公式/分数(无汉字), 它们属于上一题, 不是本题材料
        # (实测103142 Q4: "C."标签@1068下方的二项式公式行被当材料, 框顶
        #  锚进选项分数堆里, 级联上移后穿破公式墨迹226)
        below = [l[0] for l in lines if l[0] > opt_ye
                 and len(PAT_CJK.findall(l[3])) >= 4]
        if below:
            cur = min(below)
            anchor_lo = opt_ye

    for _ys, _ye, _xs, txt in reversed(lines):
        # 选项行全列都拦(上一题的右栏D选项不能吞); 题干行只认左对齐
        # (图内手写标注"4.,1" xs=791 不算题干)
        is_opt = bool(PAT_OPT_LINE.match(txt))
        other_q = (is_opt or (_xs <= 300 and PAT_STEM_LINE.match(txt)))
        if cur - _ye > 35:                            # 大空隙
            if crossed or other_q:
                stopped_at_q = stopped_at_q or other_q
                if is_opt:
                    absorb_below(_ye)                 # 跟紧选项块: 贴其下方空隙起框
                break                                 # 只跨一次图 / 空隙上方是别题
            if PAT_MAT_END.search(txt):               # 找到材料引子: 跨图续扫
                crossed = True
                cur = _ys
                continue
            if cur - _ye <= 900:
                continue                              # 图内标签行: 不更新cur, 继续向上找
            break
        if other_q:
            stopped_at_q = True                       # 上一题的题干/选项就在头顶: 已到边界
            if is_opt:
                absorb_below(_ye)
            break                                     # 不吞题干行/选项行
        # 图内散落的标签行(坐标"103°50'0"E"、图例短线等)与题号行距也可能<=35,
        # 直接上移会把框顶拖进图里(实测103802 Q1横线穿过地图)。
        # 只有"像正文"的行(含>=4汉字)且与cur之间确实是行间隙(无成块墨迹)才上移。
        if len(PAT_CJK.findall(txt)) < 4:
            continue
        # 图内容判据: 从cur向上到该行文字起点, 墨迹连续带>60px(单行文字墨迹带
        # 高<=行框高, 图则跨数百px无中断)。实测103802 Q3: 材料与题干行紧贴,
        # 带内466px无一行干净但连续带仅14px(文字下缘), 必须放行; 地图内连续带
        # 数百px, 拦住。
        yy = cur
        while yy > _ys and rowink[yy - 1] <= 5:
            yy -= 1                                   # 先跳过行框与文字间的干净行
        run = 0
        for r in range(yy - 1, _ys - 1, -1):
            if rowink[r] > 5:
                run += 1
            else:
                break
        if run > 60:
            continue                                  # 连续墨迹带过高=图内容, 不穿
        cur = _ys
    if anchor_lo is None and not stopped_at_q and not is_title:
        # 兜底: 扫描因图空隙>900等提前中断, 从未碰到上一题选项行 ——
        # 直接在 cur 上方找最近选项行锚定(实测103802 Q5: 材料与Q4选项间
        # 空隙>900, 材料首行OCR漏检, 框顶停在2336没跟紧选项)。
        opts = [l for l in lines if l[1] < cur and PAT_OPT_LINE.match(l[3])]
        if opts:
            absorb_below(opts[-1][1])
    if is_title:
        # 区域首题: 上方若没有题干/选项标记行, 标题到本题之间的一切
        # (引子/说明/图)都归本题 —— 框顶直接起于标题墨迹带下方。
        # 长标题会折行(实测103650 "一、单选题:本题共25小题…"两行),
        # 固定+40会切进标题第二行, 改为从标题顶向下穿过墨迹带找干净缝。
        if not stopped_at_q:
            yy = max(0, yprev)
            while yy < ystem - 1 and rowink[yy] <= 5:
                yy += 1                             # 跳过标题框顶过冲空白
            while yy < ystem - 1:
                if rowink[yy] <= 5 and rowink[yy + 1] <= 5:
                    nk = next((k for k in range(yy + 2, min(ystem, yy + 60))
                               if rowink[k] > 5), None)
                    if nk is None:
                        break                       # 60px内不再起墨: 标题块结束
                    yy = nk                         # 标题折行: 继续向下穿
                yy += 1
            cur = min(cur, yy)
    elif crossed:                                     # 跨图确认过材料归属: 允许贴近上一题
        cur = max(cur, yprev + 120)
    elif not stopped_at_q and cur < yprev + 300:      # 没停在别题标记行又贴近上一题:
        cur = ystem                                   # 可能吞了上一题内容, 回退原逻辑
    if anchor_lo is not None and anchor_lo >= cur:    # 回退后锚点带失效
        anchor_lo = None
    return boundary_above(rowink, cur, anchor_lo, seen)


# 材料引子里的题号范围: "完成下面3-4题"/"完成1~2题"/"完成5、6题"
PAT_GROUP_RANGE = re.compile(r'(\d{1,2})\s*[-—~至、]\s*(\d{1,2})\s*题')


def find_group_drops(seen, stems):
    """步骤4c: 题组归并 —— 引子"完成下面3-4题。"下的组内小题并成一个框。

    引子行尾匹配 PAT_MAT_END 且含"N-M题"编号范围时, 该引子下方、编号落在
    [N,M] 且在题号序列中连续的小题, 只保留第一道的分界线, 其余小题不再单独
    成框(材料+图+组内各小题 = 一道题一个框)。
    "完成下列要求"式无编号范围的引子不需要并: 其下(1)(2)小问本就不是独立
    题号行, 已自然落在同一框内。
    返回需要去掉分界线的小题下标集合。
    """
    pat_num = re.compile(r'^.{0,3}?(\d{1,2})\s*[\.．、](?!\d)')
    pat_bare = re.compile(r'^\s*(\d{1,2})\s*$')

    def num_of(t):
        m = pat_num.match(t) or pat_bare.match(t)
        return int(m.group(1)) if m else None

    drops = set()
    for ys, _ye, _xs, txt in seen:
        if not PAT_MAT_END.search(txt):
            continue
        m = PAT_GROUP_RANGE.search(txt)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a >= b:
            continue
        idx = []
        for i, s in enumerate(stems):
            if s[0] < ys:
                continue                              # 只并引子下方的小题
            n = num_of(s[2])
            if n is not None and a <= n <= b:
                idx.append(i)
        if len(idx) >= 2 and idx == list(range(idx[0], idx[-1] + 1)):
            drops.update(idx[1:])                     # 组内只留第一道的分界线
    return drops


def draw_boxes(rgb, bds, color=(0, 0, 0), lw=2, base=None):
    """步骤5: 画框。框顶=本题分界线, 框底=下一题分界线(最后一题到图片底部)。

    color/lw: 框线RGB颜色与线宽(黑色小题框用默认值, 红色大题框传 (255,0,0,3));
    base: 在已有数组上继续画(画多层框时复用同一张图), None 则从原图复制。
    返回画好框的新数组, 不修改原图。
    """
    H, W = rgb.shape[:2]
    X0, X1 = 3, W - 4                             # 框的左右边距
    out = rgb.copy() if base is None else base
    for i, top in enumerate(bds):
        bot = bds[i + 1] if i + 1 < len(bds) else H - 3
        cv2.rectangle(out, (X0, top + 1), (X1, bot - 1), color, lw)
    return out


def _stem_num(txt):
    m = re.match(r'^.{0,3}?(\d{1,2})\s*[\.．、](?!\d)', txt) or re.match(r'^\s*(\d{1,2})', txt)
    return int(m.group(1)) if m else None


def find_jump_gaps(rowink, seen, stems, log=None):
    """跳号补框: 题号行被OCR整个漏读时, 按"选项行=内容硬终点"补分界线。

    两道题号之间跳了号(a→b, b>a+1), 说明缺 b-a-1 道题, 其内容夹在中间
    被并成一框。把区间内的选项行按行距<=80分组, 在前(缺失数)个选项组
    下方找干净行补框线, 恢复缺题的框(实测103214: 题号"5."被OCR读成
    "A"整行丢失, 4→6跳一号, 在第4题选项组下方1433处补线)。
    缺题若无选项组可锚则不补(保持合并, 不凭空切)。

    返回补出的框顶y列表。
    """
    if log is None:
        log = lambda m: None
    extras = []
    for a, b in zip(stems, stems[1:]):
        na, nb = _stem_num(a[2]), _stem_num(b[2])
        if na is None or nb is None or nb <= na + 1:
            continue
        miss = nb - na - 1
        # OCR误读容错(7读成17)不是真跳号: 真缺题需要每道约250px的内容空间
        if b[0] - a[0] < miss * 250:
            continue
        opts = sorted(l for l in seen
                      if a[0] + 60 < l[0] < b[0] - 60 and PAT_OPT_LINE.match(l[3]))
        groups = []
        for l in opts:
            if groups and l[0] - groups[-1][-1][0] <= 80:
                groups[-1].append(l)
            else:
                groups.append([l])
        for g in groups[:miss]:
            bot = max(l[1] for l in g)
            yy = bot
            found = False
            # 只在选项组底下方30px内找干净行: 再远的墨块是缺题自己的
            # 题干+内容(常整行漏OCR), 走进去会把缺题拦腰切开, 页码/页缝
            # 恰好落在缝里还会被当成缺题的"题面"(实测104402: 36→38跳号,
            # 走线穿过Q37题干墨块走到页缝4397, 框顶只剩页码"11")
            while yy < min(b[0] - 60, bot + 30):
                if rowink[yy] <= 5 and rowink[yy + 1] <= 5:
                    found = True
                    break
                yy += 1
            if not found:
                yy = bot
            if a[0] < yy < b[0] - 60:
                extras.append(yy)
                log(f'跳号补框: 缺{na + 1}..{nb - 1}, 选项组底{bot}下方干净行{yy}补分界线')
    return extras


def selfcheck(rowink, bds, tops, stems, log=print):
    """步骤6: 自检输出。打印每条框线位置的墨迹量(越小=线越干净, 没压到文字)
    和每道题的框顶/题号行位置, 便于人工核对定界质量。
    bds: 实际画出的分界线(题组归并后可少于题数); tops: 每道小题所属框顶。
    """
    log('box tops: %s' % bds)
    lineink = [int(rowink[b + 1]) + int(rowink[b + 2]) for b in bds]
    log('line ink per box top: %s' % lineink)
    log('max line ink: %d' % max(lineink))
    for i, s in enumerate(stems):
        log(f'Q{i+1}: top={tops[i]} stem={s[0]} "{s[2]}"')


def process(src, out, log=None, progress=None, ocr=None, seen=None, result=None):
    """算法总入口(命令行和QT界面子进程共用): 依次执行步骤1~6并保存结果。

    返回 (框顶y列表, 框数; 题组归并后框数可少于小题数)。log/progress 为可选回调, 见 ocr_lines;
    QT 版通过 `from add_frame2 import process` 引用本函数, 算法只维护这一份。
    ocr/seen 可由调用方传入(自动识别模式复用探测结果, 避免重复OCR)。
    """
    if log is None:
        log = print
    if progress is None:
        progress = lambda a, b: None
    log(f'读取图片: {src}')
    rgb, rowink, ocrgb, dark = load_and_clean(src)  # 1) 颜色清洗(ocrgb=笔迹涂白, 供OCR; dark=黑墨二值)
    H, W = rgb.shape[:2]
    log(f'图片尺寸: {W} x {H}')

    if seen is not None:
        log(f'复用已OCR结果: {len(seen)} 行')
        if ocr is None:   # 缺口救援仍需OCR实例
            ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    else:
        log('加载 RapidOCR 模型...')
        # 限制onnxruntime线程数=1: 规避多线程偶发原生崩溃(0xC0000005)
        if ocr is None:
            ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        seen = ocr_lines(ocrgb, ocr, log, progress)   # 2) 分条带OCR
        log(f'OCR 完成: 去重后 {len(seen)} 行文本')

    stems = find_stems(seen, dark=dark)           # 3) 题号序列(严格档)
    relaxed = False
    if not stems:                                 # 一无所获时用宽松档兜底
        stems = find_stems(seen, relaxed=True, dark=dark)   # (左边距大/无年份标签的练习册)
        relaxed = True
        if stems:
            log('严格档未检出, 已改用宽松档(xs<=300, 首段免标签)')
    if stems:                                     # 3a) 缺口救援(漏检行小块重扫)
        added = rescue_gap_stems(ocrgb, ocr, seen, stems, log, dark=dark)
        if added:
            cand = find_stems(seen, relaxed=relaxed, dark=dark)
            if len(cand) > len(stems):
                stems = cand
            log(f'救援后检出题目: {len(stems)} 道')
    if stems and not relaxed:                     # 3a') 宽松档对照: 卷首题号被红笔圈掉点号时
        cand = find_stems(seen, relaxed=True, dark=dark)   # 严格档开不了段, 宽松档能找回更多题才采纳
        if len(cand) > len(stems):
            stems, relaxed = cand, True
            log(f'宽松档对照提升: {len(stems)} 道')
    log(f'检出题目: {len(stems)} 道')
    secs = find_sections(seen, stems, dark=dark)  # 3b) 大题标题(一、二、三、)
    log(f'检出大题: {len(secs)} 个')
    for i, s in enumerate(secs):
        log(f'  大题{i + 1}: y={s[0]} "{s[2]}"')
    if not stems and not secs:
        raise RuntimeError('未检出任何题号(需为带"N."编号的试题)或大题标题(需为"一、"式), 请确认图片是试卷')

    # 3c) 包含关系: 大题红框先把页面切成区域, 小题只在各自区域内重新找。
    #     每个大题内题号独立成列(编号可在每个大题内从1重启), 某大题内漏检
    #     不再拖垮其他大题; 区域内组不出序列时回退全局题号落在该段的结果。
    rlo = None                                    # 每道小题所属区域顶y; None=未分区域
    if secs:
        regions = [(-10 ** 9, secs[0][0])]        # 首个大题之前的孤立内容(卷眉等)
        regions += [(s[0], secs[i + 1][0] if i + 1 < len(secs) else 10 ** 9)
                    for i, s in enumerate(secs)]
        stems2, rlo2 = [], []
        for lo, hi in regions:
            seg = [l for l in seen if lo <= l[0] < hi]
            rs = find_stems(seg, dark=dark)
            rc = find_stems(seg, relaxed=True, dark=dark)
            # 与全局同逻辑: 宽松档题数更多就采纳(严格档能开小段时不会自动试宽松档)
            if len(rc) > len(rs):
                rs = rc
            if not rs:
                rs = [g for g in stems if lo <= g[0] < hi]
            stems2 += rs
            rlo2 += [lo] * len(rs)
        if stems2:
            stems, rlo = stems2, rlo2
            log(f'大题分区域内检出: 共 {len(stems)} 道')

    # 4) 定界: 框顶沿"材料块"上移(材料+题干预属本题), 无材料时等同原逻辑。
    #    区域首题以大题标题为"伪上一题": 黑框不吞标题(标题只留在红框内)。
    bds = []
    for i, s in enumerate(stems):
        is_title = False
        if rlo is None or (i and rlo[i] == rlo[i - 1]):
            yprev = stems[i - 1][0] if i else -10 ** 9
        else:
            is_title = rlo[i] > -10 ** 9             # 区域顶=大题标题行(非卷眉)
            yprev = rlo[i] if is_title else -10 ** 9
        bds.append(max(1, tupian_dati(rowink, seen, s[0], yprev, is_title)))
    # 4b) 跳号补框: 题号行漏读导致合并时, 用缺题前一题的选项组补分界线
    extras = find_jump_gaps(rowink, seen, stems, log)
    # 4c) 题组归并: "完成下面N-M题"引子下的组内小题并成一个框(去掉组内分界线)
    drops = find_group_drops(seen, stems)
    tops, bds_draw = [], []
    for i, bd in enumerate(bds):
        tops.append(tops[-1] if i in drops else bd)  # 每题所属框顶(组内共享第一道)
        if i not in drops:
            bds_draw.append(bd)
    bds_draw = sorted(bds_draw + extras)
    if drops:
        log(f'题组归并: 去除 {len(drops)} 条组内分界线, {len(stems)} 小题 -> {len(bds_draw)} 个框')
    out_img = draw_boxes(rgb, bds_draw)          # 5) 小题黑框
    sds = []
    if secs:                                      # 5b) 大题红框: 每个大题从本标题到下一标题
        sds = [boundary_above(rowink, s[0], None, seen) for s in secs]
        draw_boxes(rgb, sds, color=(255, 0, 0), lw=3, base=out_img)
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)             # 输出目录不存在时自动创建
    Image.fromarray(out_img).save(out, quality=92)
    log(f'已保存: {out}')

    selfcheck(rowink, bds_draw, tops, stems, log)  # 6) 自检
    if result is not None:
        # 供GUI按框切割/导出题目CSV: 行文本、题号、大题区、真实框顶
        result.update({'H': int(rgb.shape[0]), 'seen': seen, 'stems': stems,
                       'secs': secs, 'sds': sds, 'tops': bds_draw})
    return bds_draw, len(bds_draw)


def main(argv):
    """命令行入口: 解析参数 -> 调用 process()。"""
    if len(argv) < 2:
        raise SystemExit('用法: python add_frame2.py <输入图> [输出图]')
    src = argv[1]
    out = argv[2] if len(argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'output',
        os.path.splitext(os.path.basename(src))[0] + '_framed.jpg')
    try:
        process(src, out)
    except RuntimeError as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main(sys.argv)
