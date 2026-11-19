# -*- coding: utf-8 -*-
"""
scan2: 把手机实拍照片"去现实化"成扫描件风格, 但保留彩色.

和 scan.py 的区别:
  - scan.py 输出灰度/黑白 (颜色信息丢了)
  - scan2 输出彩色: 灰底/光照不均被拉成白纸, 但笔迹原本的颜色被保留
    (红笔还是红, 蓝笔还是蓝, 黑字还是黑) -> 方便后续按颜色区分手写/印刷

原理: 对 BGR 三个通道分别做"背景估计 -> 除法归一化".
  背景像素各通道都接近 255, 相除后变白;
  有色笔画各通道比例不同, 相除后比例(=颜色)保留.

用法:
  python bin/scan2.py -i 输入图.jpg
  python bin/scan2.py -i 输入图.jpg -o 输出图.jpg
  python bin/scan2.py -i 输入图.jpg --kernel 41      # 字特别密时调大背景估计核
  python bin/scan2.py -i 输入图.jpg --no-warp        # 跳过透视摆正
"""
import os
import argparse
import numpy as np
import cv2


# ---------- 中文路径读写: cv2 原生 imread/imwrite 不支持中文路径, 需用 np.fromfile + imdecode 绕过 ----------
def imread_unicode(path):
    """兼容中文路径的 imread: 先把文件读成字节流, 再解码成图片(避免中文路径报错)"""
    data = np.fromfile(path, dtype=np.uint8)          # 按字节读出整个文件
    return cv2.imdecode(data, cv2.IMREAD_COLOR)        # 字节流 -> BGR 彩色图


def imwrite_unicode(path, img):
    """兼容中文路径的 imwrite: 先编码成内存字节, 再用 tofile 写出"""
    ext = os.path.splitext(path)[1] or '.jpg'          # 取后缀, 没有就默认 .jpg
    ok, buf = cv2.imencode(ext, img)                   # 图片 -> 内存里的字节流
    if ok:
        buf.tofile(path)                               # 字节流写到磁盘(支持中文路径)
    return ok


# ---------- 透视摆正: 找到试卷四个角, 把斜拍的纸拉正成矩形 ----------
def order_points(pts):
    """把4个角点按 左上/右上/右下/左下 排好序, 供透视变换使用"""
    rect = np.zeros((4, 2), dtype='float32')
    s = pts.sum(axis=1)                  # x+y 最小=左上, 最大=右下
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)          # y-x 最小=右上, 最大=左下
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    """透视变换: 用4个角点把倾斜的试卷拉成正矩形(去梯形畸变)"""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    # 算出拉正后矩形的宽高(取对边较大值, 避免被压扁)
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    # 目标: 一个标准矩形的4个角
    dst = np.array([[0, 0], [maxWidth - 1, 0],
                    [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype='float32')
    M = cv2.getPerspectiveTransform(rect, dst)   # 求 原图4点->目标4点 的变换矩阵
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))  # 应用变换


def resize(image, height=None):
    """等比缩放到指定高度(为了加速检测轮廓, 处理仍在原图分辨率上做)"""
    (h, w) = image.shape[:2]
    if height is None:
        return image
    r = height / float(h)
    return cv2.resize(image, (int(w * r), height), interpolation=cv2.INTER_AREA)


def find_paper_contour(image, min_area_ratio=0.15):
    """找试卷四边形外轮廓(鲁棒版).
    主算法: 亮度阈值法(白纸是画面最亮的大片区域) -> 闭运算填成一整块 -> 取最大轮廓.
    对木桌/地毯等纹理背景比 Canny 稳得多(纹理只会产生碎边, 阈值法不受干扰).
    找不到再退到 Canny 边缘法兜底.
    """
    h, w = image.shape[:2]
    min_area = h * w * min_area_ratio
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ---- 方法1(主): 亮度阈值 ----
    # 白纸最亮, 用 Otsu 自动阈值把亮区(=纸)抠出来
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 闭运算: 把字/笔迹造成的小洞填上, 让纸面连成一整块
    k = np.ones((15, 15), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)            # 最大的亮区 = 纸
        if cv2.contourArea(c) >= min_area:
            return _contour_to_quad(c)                # 转成4个角

    # ---- 方法2(兜底): Canny 边缘 ----
    med = float(np.median(gray))
    edged = cv2.Canny(blur, int(0.66 * med), int(1.33 * med))
    cnts, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:8]
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            break
        quad = _contour_to_quad(c)
        if quad is not None:
            return quad
    return None


def _contour_to_quad(c):
    """把一个轮廓转成 4 个角点: 先试多边形逼近(正好4角), 不行用最小外接矩形兜底"""
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4:
        return approx.reshape(4, 2).astype('float32')
    rect = cv2.minAreaRect(c)
    if rect[1][0] * rect[1][1] > 0:
        return cv2.boxPoints(rect).astype('float32')
    return None


# ---------- 核心: 彩色背景归一化(本脚本最重要的一步) ----------
def color_normalize(image, kernel=0):
    """彩色背景归一化: 逐通道估计背景 -> 除法拉白 -> 保留颜色.
    返回 BGR 彩色图, 背景接近纯白, 笔迹保留原色."""
    h, w = image.shape[:2]
    # 自动选背景估计核: 太小会把字当背景, 太大算得慢; 这里按图短边的3%取, 最小21
    if kernel <= 0:
        kernel = max(21, int(min(h, w) * 0.03))
    if kernel % 2 == 0:
        kernel += 1                              # 形态学核必须是奇数
    k = np.ones((kernel, kernel), np.uint8)
    out = np.zeros_like(image, dtype=np.float32)
    # 对 B,G,R 三个通道分别做: 背景估计(大核闭运算) + 除法归一化
    # 关键思想: 背景像素各通道都接近255, 除以背景后变白;
    #          有色笔画各通道比例不同, 除以背景后比例(=颜色)被保留
    for c in range(3):
        ch = image[:, :, c].astype(np.float32)
        bg = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, k)   # 大核闭运算: 填补笔画, 估计该通道"纸面背景"
        bg = np.maximum(bg, 1.0)                          # 防除零
        out[:, :, c] = ch / bg * 255.0                    # 归一化: 把背景拉到255(白)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------- 扫描王模式: 在归一化基础上再做"推白+增强对比+锐化", 更像扫描全能王 ----------
def camscanner_enhance(img, white_thr=210, lift_thr=150, sharpen=1.5,
                       text_dark=110, contrast=2.5):
    """扫描王模式: 推白背景 + 字压黑 + 增强对比 + 锐化, 全程保留颜色(不偏色).
    white_thr : 最亮通道 >= 此值的像素直接当背景, 同倍率放大到纯白 (调低=推得更狠)
    lift_thr  : 最亮通道在此值~white_thr 之间的"浅灰", 线性插值拉向纯白 (去灰底关键)
    sharpen   : 锐化强度, 越大边缘越利落
    text_dark : 色阶黑点(明度<=此值的字压向纯黑). 调低=字更黑更清楚, 但太低会吃掉淡铅笔
    contrast  : CLAHE 局部对比度, 越大字越黑底越白(建议 1.5~3.5)
    所有增强都只动 V(明度) 通道或同倍率缩放 BGR, 颜色比例不变 -> 红还是红蓝还是蓝.
    """
    img = img.astype(np.float32)
    h, w = img.shape[:2]
    mx = img.max(axis=2)                 # 每像素最亮通道(代表该像素有多亮)
    scale = np.ones((h, w), np.float32)

    # 1a) 硬推白: 最亮通道 >= white_thr -> 整个像素同倍率放大到纯白(灰底主力消除)
    hard = mx >= white_thr
    if hard.any():
        scale[hard] = 255.0 / np.maximum(mx[hard], 1.0)

    # 1b) 浅灰提亮: 最亮通道在 [lift_thr, white_thr) 的像素, 线性插值往白拉
    #     这一步专门清掉"没到纯白但发灰"的纸面, 是去灰底的关键
    soft = (mx >= lift_thr) & (mx < white_thr)
    if soft.any():
        # t=0 时保持原样, t=1(接近white_thr)时拉到纯白 -> 平滑过渡, 不产生硬边
        t = (mx[soft] - lift_thr) / max(white_thr - lift_thr, 1)
        target = mx[soft] + (255.0 - mx[soft]) * t       # 该像素提亮后的目标最亮值
        scale[soft] = target / np.maximum(mx[soft], 1.0)

    img = img * scale[:, :, None]
    img = np.clip(img, 0, 255).astype(np.uint8)

    # 2) 字压黑 + 对比度增强: 全部在 HSV 的 V(明度) 通道做 -> 不动色相, 颜色不偏
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    # 2a) 色阶拉伸: 自动取很亮的百分位当白点(=纯白), text_dark 当黑点(=纯黑)
    #     中间线性映射 -> 中灰的字被压黑, 灰白的底被推白, 字一下就清楚了
    white_pt = float(np.percentile(v, 99))
    black_pt = float(min(text_dark, max(white_pt - 1.0, 1.0)))
    vf = v.astype(np.float32)
    vf = np.clip((vf - black_pt) / max(white_pt - black_pt, 1.0) * 255.0, 0, 255)
    v = vf.astype(np.uint8)
    # 2b) CLAHE 局部对比: 字更黑、底更白、细节更分明
    clahe = cv2.createCLAHE(clipLimit=max(contrast, 0.0), tileGridSize=(8, 8))
    v = clahe.apply(v)
    hsv[:, :, 2] = v
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 3) 锐化: 非锐化掩膜(USM) -> 原图加重、减去模糊版, 边缘更利落
    if sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = cv2.addWeighted(img, 1.0 + sharpen, blur, -sharpen, 0)

    return np.clip(img, 0, 255).astype(np.uint8)


# ---------- 主流程: 串起上面所有步骤 ----------
def scan2(image, kernel=0, warp=True, camscanner=False,
          white_thr=210, lift_thr=150, text_dark=110, contrast=2.5):
    """完整流程: (可选)透视摆正 -> 彩色背景归一化 -> (可选)扫描王增强. 保留原色.
    white_thr/lift_thr/text_dark/contrast 只在 camscanner=True 时生效, 透传给 camscanner_enhance."""
    if warp:                                    # 透视摆正(把斜拍的纸拉正)
        DET_H = 800                             # 轮廓检测用的高度(比500保留更多边缘细节)
        ratio = image.shape[0] / float(DET_H)
        small = resize(image, height=DET_H)     # 缩小图上检测轮廓(快)
        cnt = find_paper_contour(small)
        if cnt is not None:
            image = four_point_transform(image, cnt * ratio)  # 在原图分辨率上做变换
        else:
            print('未找到试卷轮廓, 跳过透视变换')
    res = color_normalize(image, kernel=kernel)  # 核心: 背景拉白 + 保彩色
    if camscanner:
        res = camscanner_enhance(res, white_thr=white_thr, lift_thr=lift_thr,
                                  text_dark=text_dark, contrast=contrast)
    return res


# ---------- 命令行入口 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-i', '--image', required=True, help='输入图片路径')
    ap.add_argument('-o', '--output', default='', help='输出路径(默认 原名_scan2.jpg)')
    ap.add_argument('--kernel', type=int, default=0, help='背景估计核大小(0=自动, 字密时调大)')
    ap.add_argument('--no-warp', action='store_true', help='跳过透视摆正')
    ap.add_argument('--camscanner', action='store_true', help='扫描王模式: 背景更白+对比度增强+锐化')
    ap.add_argument('--white-thr', type=int, default=210,
                    help='[扫描王] >=此值直接推白, 调低去灰底更狠(170~210)')
    ap.add_argument('--lift-thr', type=int, default=150,
                    help='[扫描王] 浅灰提亮起点, 调低覆盖更暗的灰(120~180)')
    ap.add_argument('--text-dark', type=int, default=110,
                    help='[扫描王] 字压黑黑点, 调低字更黑更清楚(80~140)')
    ap.add_argument('--contrast', type=float, default=2.5,
                    help='[扫描王] CLAHE 局部对比度, 越大越黑白分明(1.5~3.5)')
    args = vars(ap.parse_args())

    image = imread_unicode(args['image'])
    if image is None:
        raise SystemExit('读取失败: ' + args['image'])

    # 调主流程
    res = scan2(image, kernel=args['kernel'], warp=not args['no_warp'],
                camscanner=args['camscanner'],
                white_thr=args['white_thr'], lift_thr=args['lift_thr'],
                text_dark=args['text_dark'], contrast=args['contrast'])

    # 确定输出路径: 没指定就存到 原名_scan2.jpg (扫描王模式则 _scan2cs.jpg)
    out = args['output']
    if not out:
        stem = os.path.splitext(os.path.basename(args['image']))[0]
        suffix = '_scan2cs.jpg' if args['camscanner'] else '_scan2.jpg'
        out = os.path.join(os.path.dirname(args['image']) or '.', stem + suffix)
    if imwrite_unicode(out, res):
        print('done ->', os.path.abspath(out))


if __name__ == '__main__':
    main()
