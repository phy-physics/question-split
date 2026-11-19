# -*- coding: utf-8 -*-
"""
试卷扫描矫正: 找轮廓 -> 透视变换摆正 -> 背景归一化(输出灰度图)
把手机斜拍的试卷变成"干净扫描件"风格, 再接模型擦除效果最好.

默认输出灰度归一化图(背景拉白, 笔画不碎, 保留浓淡粗细 -> 方便区分手写/印刷).
加 --bin 可强制输出黑白二值图.

用法:
  python bin/scan.py -i 输入图.jpg
  python bin/scan.py -i 输入图.jpg -o 输出图.jpg
  python bin/scan.py -i 输入图.jpg --bin            # 强制黑白二值
  python bin/scan.py -i 输入图.jpg --kernel 41      # 调大背景估计核(字特别密时)
"""
import os
import argparse
import numpy as np
import cv2


def imread_unicode(path):
    """兼容中文路径的 imread"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    """兼容中文路径的 imwrite"""
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def order_points(pts):
    """4 个坐标点排序为: 左上, 右上, 右下, 左下"""
    rect = np.zeros((4, 2), dtype='float32')
    s = pts.sum(axis=1)              # 左上 sum 最小, 右下 sum 最大
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)      # 右上 diff 最小, 左下 diff 最大
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    """按 4 点做透视变换, 拉正成矩形"""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([[0, 0],
                    [maxWidth - 1, 0],
                    [maxWidth - 1, maxHeight - 1],
                    [0, maxHeight - 1]], dtype='float32')
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))


def resize(image, width=None, height=None, inter=cv2.INTER_AREA):
    """等比缩放"""
    (h, w) = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    return cv2.resize(image, dim, interpolation=inter)


def find_paper_contour(image, min_area_ratio=0.2):
    """Canny 边缘 + 找最大的 4 点轮廓(试卷边框). 找不到返回 None.
    面积必须占画面 min_area_ratio 以上, 否则会把表格线/字框误当成试卷."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(gray, 75, 200)
    # OpenCV 4.x: 返回 (contours, hierarchy); 3.x 才有 3 个值
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    min_area = image.shape[0] * image.shape[1] * min_area_ratio
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            break  # 已按面积排序, 后面只会更小
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    return None


def background_normalize(gray, kernel=0):
    """背景归一化(方法一): 估计灰底 -> 除法拉白 -> 保留灰度层次.
    比硬二值化好: 笔画连续不碎, 且保留手写/印刷的浓淡粗细差别.
    kernel=0 时按图尺寸自动取一个比笔画大的核."""
    h, w = gray.shape
    if kernel <= 0:
        # 核取短边的 2%~4%, 保证比单个笔画大, 才能把文字抹平只剩背景
        kernel = max(21, int(min(h, w) * 0.03))
    if kernel % 2 == 0:
        kernel += 1
    # 大核闭运算: 把文字孔洞填掉, 得到"只有不均匀灰底"的背景估计
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    bg = np.maximum(bg, 1)                                   # 防除零
    out = gray.astype(np.float32) / bg.astype(np.float32) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def scan(image, do_bin=False, kernel=0):
    """完整流程: 找轮廓->摆正->背景归一化(默认) / 二值化(do_bin=True).
    找不到轮廓则退回'只增强不摆正'."""
    orig = image.copy()
    ratio = image.shape[0] / 500.0
    small = resize(orig, height=500)

    screenCnt = find_paper_contour(small)
    if screenCnt is not None:
        warped = four_point_transform(orig, screenCnt * ratio)  # 原图上变换, 保分辨率
    else:
        print('未找到试卷轮廓(边框不明显/被裁切), 跳过透视变换, 只做增强')
        warped = orig

    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    if do_bin:
        # 自适应阈值: 对光照不均比固定阈值稳, 但会断笔画/丢粗细 (仅 --bin 时用)
        ref = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 25, 15)
    else:
        # 默认: 背景归一化, 输出灰度图 (背景白, 笔画连, 保留浓淡)
        ref = background_normalize(gray, kernel=kernel)
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-i', '--image', required=True, help='输入图片路径')
    ap.add_argument('-o', '--output', default='', help='输出路径(默认 原名_scan.jpg)')
    ap.add_argument('--bin', action='store_true', help='强制输出黑白二值图(默认是灰度归一化)')
    ap.add_argument('--kernel', type=int, default=0, help='背景估计核大小(0=自动, 字特别密时调大如41)')
    args = vars(ap.parse_args())

    image = imread_unicode(args['image'])
    if image is None:
        raise SystemExit('读取失败: ' + args['image'])

    ref = scan(image, do_bin=args['bin'], kernel=args['kernel'])

    out = args['output']
    if not out:
        stem = os.path.splitext(os.path.basename(args['image']))[0]
        out = os.path.join(os.path.dirname(args['image']) or '.', stem + '_scan.jpg')
    if imwrite_unicode(out, ref):
        print('done ->', os.path.abspath(out))


if __name__ == '__main__':
    main()
