# -*- coding: utf-8 -*-
"""
OCR 文字提取 GUI: 载入图片(或拖入) -> 一键识别
左边: 原图   右边: 同一张图, 把识别到的文字画在它原来的位置(红字+框)
本地 RapidOCR, 不联网、不调大模型.

用法: python ocr_gui.py
依赖: pip install rapidocr-onnxruntime PyQt5 opencv-python numpy Pillow
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
                             QMainWindow, QMessageBox, QPushButton, QVBoxLayout,
                             QWidget)

import split_questions_demo as sd   # 复用 imread_unicode

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def cv_to_qpix(img):
    """ndarray -> QPixmap. .copy() 防止数组被回收导致段错误闪退."""
    if img.ndim == 2:
        arr = np.ascontiguousarray(img)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
    else:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def draw_ocr_on_image(img, result):
    """把 OCR 结果画在图上: 绿框标出识别区域, 红字写在框的上方/旁边.
    cv2.putText 不支持中文, 用 PIL 画."""
    out = img.copy()
    # 先画框(cv2)
    for box, text, conf in result:
        pts = np.array(box, dtype=np.int32)
        cv2.polylines(out, [pts], True, (0, 200, 0), 2)
    # 再用 PIL 写中文
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font_paths = [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf',
                  r'C:\Windows\Fonts\simsun.ttc']
    font_cache = {}
    def get_font(size):
        size = max(12, int(size))
        if size not in font_cache:
            f = None
            for fp in font_paths:
                if os.path.exists(fp):
                    f = ImageFont.truetype(fp, size)
                    break
            font_cache[size] = f if f else ImageFont.load_default()
        return font_cache[size]
    for box, text, conf in result:
        pts = np.array(box, dtype=np.float32)
        x1, y1 = pts[:, 0].min(), pts[:, 1].min()
        x2, y2 = pts[:, 0].max(), pts[:, 1].max()
        bh = y2 - y1
        # 字写在框上方, 太靠顶就写框下方
        ty = y1 - bh - 4
        if ty < 0:
            ty = y2 + 4
        draw.text((x1, ty), text, font=get_font(bh * 0.9), fill=(220, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('试卷文字提取 (OCR) - 原位标注')
        self.resize(1600, 950)          # 窗口加大
        self.setAcceptDrops(True)

        self.img = None
        self.annotated = None

        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)

        # 顶部工具栏
        bar = QHBoxLayout()
        self.btn_open = QPushButton('1. 载入图片(或直接拖进来)')
        self.btn_open.clicked.connect(self.choose_file)
        self.btn_ocr = QPushButton('2. 开始提取文字')
        self.btn_ocr.clicked.connect(self.do_ocr)
        self.btn_ocr.setEnabled(False)
        self.btn_save = QPushButton('3. 保存标注图')
        self.btn_save.clicked.connect(self.save_annotated)
        self.btn_save.setEnabled(False)
        for w in (self.btn_open, self.btn_ocr, self.btn_save):
            bar.addWidget(w)
        self.lbl_status = QLabel('  等待图片...')
        bar.addWidget(self.lbl_status, 1)
        vbox.addLayout(bar)

        # 中间: 左原图, 右标注图
        row = QHBoxLayout()
        self.lbl_src = QLabel('原图')
        self.lbl_dst = QLabel('标注图 (红字=识别结果, 画在原位置)')
        for lb in (self.lbl_src, self.lbl_dst):
            lb.setAlignment(Qt.AlignCenter)
            lb.setStyleSheet('border:1px solid #999; background:#f2f2f2;')
            lb.setMinimumSize(500, 400)
            lb.setSizePolicy(lb.sizePolicy().Expanding,
                             lb.sizePolicy().Expanding)
        row.addWidget(self.lbl_src, 1)
        row.addWidget(self.lbl_dst, 1)
        vbox.addLayout(row, 1)

    # 拖拽
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            for u in e.mimeData().urls():
                if u.toLocalFile().lower().endswith(IMG_EXTS):
                    e.acceptProposedAction()
                    return

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(IMG_EXTS):
                self.load_image(p)
                return

    def choose_file(self):
        p, _ = QFileDialog.getOpenFileName(self, '选择图片', '',
                                           '图片 (*.jpg *.jpeg *.png *.bmp)')
        if p:
            self.load_image(p)

    def load_image(self, path):
        img = sd.imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, '错误', '读取失败: ' + path)
            return
        self.img = img
        self.annotated = None
        self.show_pix(self.lbl_src, img)
        self.lbl_dst.clear()
        self.lbl_dst.setText('标注图 (红字=识别结果, 画在原位置)')
        self.btn_ocr.setEnabled(True)
        self.btn_save.setEnabled(False)
        self.lbl_status.setText('  已载入, 点"开始提取文字"')

    def do_ocr(self):
        if self.img is None:
            return
        import json
        import subprocess
        import tempfile
        here = os.path.dirname(os.path.abspath(__file__))
        tmp_in = os.path.join(tempfile.gettempdir(), 'ocr_in.png')
        tmp_out = os.path.join(tempfile.gettempdir(), 'ocr_out.json')
        try:
            # 先把当前图存成临时文件
            ok, buf = cv2.imencode('.png', self.img)
            if not ok:
                raise RuntimeError('imencode failed')
            buf.tofile(tmp_in)
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
            self.lbl_status.setText('  识别中, 请稍候...')
            QApplication.processEvents()
            # 子进程跑 OCR, 崩溃也不会带崩本界面
            r = subprocess.run([sys.executable,
                                os.path.join(here, 'ocr_worker.py'),
                                tmp_in, tmp_out],
                               capture_output=True, timeout=300)
            if not os.path.exists(tmp_out):
                raise RuntimeError('OCR 子进程异常退出:\n' +
                                   r.stderr.decode('utf-8', 'ignore')[-500:])
            data = json.load(open(tmp_out, encoding='utf-8'))
            if not data.get('ok'):
                raise RuntimeError(data.get('err', 'unknown'))
            items = data['items']
            if not items:
                QMessageBox.information(self, '提示', '未识别到文字')
                self.lbl_status.setText('  未识别到文字')
                return
            result = [(it['box'], it['text'], it['conf']) for it in items]
            self.annotated = draw_ocr_on_image(self.img, result)
            self.show_pix(self.lbl_dst, self.annotated)
            self.btn_save.setEnabled(True)
            self.lbl_status.setText('  提取完成, 共 %d 处文字' % len(result))
        except Exception as e:
            import traceback
            QMessageBox.critical(self, '识别失败',
                                 str(e) + '\n\n' + traceback.format_exc())

    def save_annotated(self):
        if self.annotated is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, '保存标注图', 'ocr_annotated.jpg',
                                           'JPG (*.jpg);;PNG (*.png)')
        if p and sd.imwrite_unicode(p, self.annotated):
            self.lbl_status.setText('  已保存: ' + p)

    def show_pix(self, label, img):
        pix = cv_to_qpix(img)
        label.setPixmap(pix.scaled(label.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation))


if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
