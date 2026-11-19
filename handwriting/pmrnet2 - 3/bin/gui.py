# -*- coding: utf-8 -*-
"""
试卷扫描矫正 GUI: 拖入图片 -> 实时看效果 -> 保存
左: 原图   右: scan 处理结果(摆正 + 背景归一化灰度图; 勾选才用黑白二值)

用法: python bin/gui.py   (在 pmrnet 目录下运行)
"""
import os
import sys

# 保证直接运行本文件时能 import 同目录的 scan
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QCheckBox, QFileDialog, QHBoxLayout,
                             QLabel, QMainWindow, QMessageBox, QPushButton,
                             QVBoxLayout, QWidget)

from scan import imread_unicode, imwrite_unicode, scan

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def cv_to_qpix(img):
    """ndarray -> QPixmap. 必须保证数据连续且在 fromImage 前不被回收, 否则会段错误闪退."""
    if img.ndim == 2:
        arr = np.ascontiguousarray(img)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    else:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg)   # 这一步会把像素拷进 pixmap, 之后原缓冲才安全释放
    return pix


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('试卷扫描矫正')
        self.resize(1200, 720)
        self.setAcceptDrops(True)

        self.src = None      # 原图 BGR
        self.result = None   # 处理结果
        self.src_path = ''

        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)

        # ---- 顶部工具栏 ----
        bar = QHBoxLayout()
        self.btn_open = QPushButton('1. 选择图片(或直接拖进来)')
        self.btn_open.clicked.connect(self.choose_file)
        self.chk_bin = QCheckBox('强制黑白二值(默认背景归一化,笔画更清晰)')
        self.chk_bin.setChecked(False)
        self.btn_run = QPushButton('2. 重新处理')
        self.btn_run.clicked.connect(self.process)
        self.btn_save = QPushButton('3. 保存结果')
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)
        for w in (self.btn_open, self.chk_bin, self.btn_run, self.btn_save):
            bar.addWidget(w)
        self.lbl_status = QLabel('  等待图片...')
        bar.addWidget(self.lbl_status, 1)
        vbox.addLayout(bar)

        # 勾选变化自动重跑
        self.chk_bin.toggled.connect(lambda _: self.process())

        # ---- 中间双图区 ----
        row = QHBoxLayout()
        self.lbl_src = QLabel('原图')
        self.lbl_dst = QLabel('效果')
        for lb in (self.lbl_src, self.lbl_dst):
            lb.setAlignment(Qt.AlignCenter)
            lb.setStyleSheet('border:1px solid #999; background:#f2f2f2;')
            lb.setMinimumSize(100, 100)
            lb.setSizePolicy(lb.sizePolicy().Expanding, lb.sizePolicy().Expanding)
        row.addWidget(self.lbl_src, 1)
        row.addWidget(self.lbl_dst, 1)
        vbox.addLayout(row, 1)

    # ---------- 拖拽: 把图片文件拖进窗口即可加载 ----------
    def dragEnterEvent(self, e):
        """拖入时触发: 检查拖的是不是图片格式, 是就允许放下"""
        if e.mimeData().hasUrls():
            for u in e.mimeData().urls():
                if u.toLocalFile().lower().endswith(IMG_EXTS):
                    e.acceptProposedAction()
                    return

    def dropEvent(self, e):
        """松手放下时触发: 取第一个图片路径并加载"""
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(IMG_EXTS):
                self.load_image(p)
                return

    # ---------- 逻辑 ----------
    def choose_file(self):
        """点'选择图片'按钮: 弹文件对话框选图"""
        p, _ = QFileDialog.getOpenFileName(self, '选择试卷图片', '',
                                           '图片 (*.jpg *.jpeg *.png *.bmp)')
        if p:
            self.load_image(p)

    def load_image(self, path):
        """读图并显示原图, 然后自动跑一次处理"""
        try:
            img = imread_unicode(path)
        except Exception as e:
            QMessageBox.warning(self, '读取异常', path + '\n\n' + str(e))
            return
        if img is None:
            QMessageBox.warning(self, '错误', '读取失败(可能不是图片或路径含特殊字符):\n' + path)
            return
        self.src = img
        self.src_path = path
        try:
            self.show_pix(self.lbl_src, img)
        except Exception as e:
            QMessageBox.warning(self, '显示原图失败', str(e))
            return
        self.process()

    def process(self):
        """核心: 调 scan() 处理当前图, 结果显示在右侧. 勾选变化/点按钮都会调这里"""
        if self.src is None:
            return
        try:
            # do_bin 由'强制黑白二值'勾选框决定; 默认背景归一化灰度图
            self.result = scan(self.src, do_bin=self.chk_bin.isChecked())
            self.show_pix(self.lbl_dst, self.result)
        except Exception as e:
            # 关键: 捕获处理异常, 弹框显示而不是让整个进程崩溃
            import traceback
            QMessageBox.critical(self, '处理失败', str(e) + '\n\n' + traceback.format_exc())
            return
        self.btn_save.setEnabled(True)
        h, w = self.result.shape[:2]
        self.lbl_status.setText('  已处理: %dx%d' % (w, h))

    def show_pix(self, label, img):
        """把 ndarray 转成 QPixmap 并按标签大小等比缩放显示"""
        pix = cv_to_qpix(img)
        label.setPixmap(pix.scaled(label.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation))

    def save_result(self):
        """保存结果到 bin/bin-out/, 弹对话框让你选路径"""
        if self.result is None:
            return
        # 统一保存到 bin/bin-out 文件夹
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bin-out')
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.src_path))[0]
        default = os.path.join(out_dir, stem + '_scan.jpg')
        p, _ = QFileDialog.getSaveFileName(self, '保存结果', default,
                                           'JPG (*.jpg);;PNG (*.png)')
        if not p:
            return
        if imwrite_unicode(p, self.result):
            self.lbl_status.setText('  已保存: ' + p)
        else:
            QMessageBox.warning(self, '错误', '保存失败')


# ---------- 程序入口: 创建窗口并启动事件循环 ----------
if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
