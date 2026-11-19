# -*- coding: utf-8 -*-
"""
scan3: 清除"模型擦除后残留的淡痕 / 鬼影".

定位: 用在模型输出之后(不是原图). 模型把大部分手写擦掉了, 但常留下
      接近白色的淡灰残影. scan3 专门把这些残影推白清掉, 同时保住黑色印刷字.

三步(都可单独开关/调参):
  1. 逐通道背景归一化: 把接近白的背景拉到纯白 (和 scan2 同原理, 但核更小更温和)
  2. gamma 提亮: 整体提亮, 把淡灰残影压向白色, 黑字仍保持较深
  3. 去小淡点: 只删除"面积小 且 颜色淡(灰)"的连通块 -> 清掉残留的碎点,
               但不动实心黑字 / 标点 (它们颜色深, 不会被误删)

用法:
  python bin/scan3.py -i 模型输出.jpg
  python bin/scan3.py -i 模型输出.jpg -o 输出.jpg
  python bin/scan3.py -i 模型输出.jpg --white-thr 210 --gamma 0.8
  python bin/scan3.py -i 模型输出.jpg --no-despeckle     # 关闭去小淡点
  python bin/scan3.py -i 模型输出.jpg --warp              # 顺带透视摆正(默认关)
"""
import os
import argparse
import numpy as np
import cv2


# ---------- 中文路径读写: cv2 原生 imread/imwrite 不支持中文路径, 用字节流绕过 ----------
def imread_unicode(path):
    """兼容中文路径读图: 文件读成字节流再解码"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    """兼容中文路径写图: 编码成字节流再落盘"""
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


# ---------- 透视摆正(可选, 默认关): 和 scan2 里同一套 ----------
def order_points(pts):
    """4个角点排序: 左上/右上/右下/左下"""
    rect = np.zeros((4, 2), dtype='float32')
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    """透视变换: 把斜拍的试卷拉成正矩形"""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([[0, 0], [maxWidth - 1, 0],
                    [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype='float32')
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))


def resize(image, height=None):
    """等比缩放到指定高度(只为加速轮廓检测)"""
    (h, w) = image.shape[:2]
    if height is None:
        return image
    r = height / float(h)
    return cv2.resize(image, (int(w * r), height), interpolation=cv2.INTER_AREA)


def find_paper_contour(image, min_area_ratio=0.2):
    """找试卷四边形轮廓(边缘检测+多边形逼近), 找不到返回 None"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(gray, 75, 200)
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    min_area = image.shape[0] * image.shape[1] * min_area_ratio
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            break
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    return None


def ghost_clean(img, white_thr=215, gamma=0.85,
                despeckle=True, min_area=10, faint_thr=170):
    """清除模型输出后的淡痕.
    white_thr : 亮度>=此值的像素直接拉到纯白 (推白残影), 调低=推得更狠
    gamma     : <1 提亮整体, 越小越亮; 用来把淡灰压向白
    despeckle : 是否删除"小且淡"的碎点
    min_area  : 面积小于此的连通块才可能被删 (保护正常文字)
    faint_thr : 灰度均值高于此(=颜色淡)才删, 实心黑字低于此不会被误删
    """
    img = img.astype(np.float32)
    h, w = img.shape[:2]

    # 1) 逐通道背景归一化: 温和拉白背景 (核比 scan2 小, 因为输入已是干净底图)
    kernel = max(15, int(min(h, w) * 0.02))
    if kernel % 2 == 0:
        kernel += 1
    k = np.ones((kernel, kernel), np.uint8)
    out = np.zeros_like(img, np.float32)
    for c in range(3):
        ch = img[:, :, c]
        bg = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, k)
        bg = np.maximum(bg, 1.0)
        out[:, :, c] = ch / bg * 255.0

    # 2) gamma 提亮: 淡灰 -> 更接近白; 黑字仍较深
    out = 255.0 * np.clip(out / 255.0, 0, 1) ** gamma

    # 3) 硬性推白: 高于 white_thr 的直接纯白
    out = np.where(out >= white_thr, 255.0, out)
    res = np.clip(out, 0, 255).astype(np.uint8)

    # 4) 去小淡点: 只删"面积小 且 颜色淡"的块, 保护深色实心文字/标点
    if despeckle:
        gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
        dark = (gray < 245).astype(np.uint8)  # 非纯白区域作为前景
        num, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        for i in range(1, num):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                continue
            ys, xs = np.where(labels == i)
            mean_v = float(gray[ys, xs].mean())
            if mean_v > faint_thr:          # 颜色淡 -> 是残影碎点, 涂白
                res[ys, xs] = 255

    return res


# ---------- 主流程: (可选)透视摆正 -> 清残影 ----------
def scan3(image, warp=False, **kw):
    """入口: 默认不摆正(输入已是模型输出的正图), 直接调 ghost_clean 清淡痕.
    **kw 会把 white_thr/gamma/despeckle 等参数透传给 ghost_clean."""
    if warp:
        ratio = image.shape[0] / 500.0
        small = resize(image, height=500)
        cnt = find_paper_contour(small)
        if cnt is not None:
            image = four_point_transform(image, cnt * ratio)
        else:
            print('未找到试卷轮廓, 跳过透视变换')
    return ghost_clean(image, **kw)


# ---------- 命令行入口 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-i', '--image', required=True, help='输入: 模型擦除后的图')
    ap.add_argument('-o', '--output', default='', help='输出路径(默认 原名_scan3.jpg)')
    ap.add_argument('--white-thr', type=int, default=215, help='>=此值拉纯白, 调低更狠(180~235)')
    ap.add_argument('--gamma', type=float, default=0.85, help='<1 提亮, 越小越亮(0.7~1.0)')
    ap.add_argument('--no-despeckle', action='store_true', help='关闭去小淡点')
    ap.add_argument('--min-area', type=int, default=10, help='去点最小面积阈值')
    ap.add_argument('--faint-thr', type=int, default=170, help='灰度均值高于此才算淡点')
    ap.add_argument('--warp', action='store_true', help='顺带透视摆正(默认关)')
    args = vars(ap.parse_args())

    # 读图(支持中文路径)
    image = imread_unicode(args['image'])
    if image is None:
        raise SystemExit('读取失败: ' + args['image'])

    # 调主流程, 把命令行参数传进去
    res = scan3(image, warp=args['warp'],
                white_thr=args['white_thr'], gamma=args['gamma'],
                despeckle=not args['no_despeckle'],
                min_area=args['min_area'], faint_thr=args['faint_thr'])

    # 输出路径: 没指定就存 原名_scan3.jpg
    out = args['output']
    if not out:
        stem = os.path.splitext(os.path.basename(args['image']))[0]
        out = os.path.join(os.path.dirname(args['image']) or '.', stem + '_scan3.jpg')
    if imwrite_unicode(out, res):
        print('done ->', os.path.abspath(out))


if __name__ == '__main__':
    main()
