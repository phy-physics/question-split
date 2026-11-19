# -*- coding: utf-8 -*-
"""
part_jion_gui: 整图分份擦除的可视化界面 (对应 part_jion).
  把图按高度平分成 N 份, 逐份用 pmrnet2 模型擦除, 羽化拼回一张.
不做 scan, 只用 pmrnet2 大模型.

界面大: 左原图 右结果, 拖入即处理, 滑块调份数, 可保存.
用法:  python part_jion_gui.py   (在 pmrnet2 目录, 用带 torch+PyQt5 的 Python)
"""
import os
import sys

# torch 最先 import, 避免 Windows DLL 冲突
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import cv2
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
                             QMainWindow, QMessageBox, QPushButton, QSpinBox,
                             QVBoxLayout, QWidget)

from part_jion import Eraser, process_parts, imread_unicode, imwrite_unicode

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def cv_to_qpix(img):
    if img.ndim == 2:
        arr = np.ascontiguousarray(img)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    else:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


class Worker(QThread):
    """后台跑分份擦除, 防卡界面."""
    done = pyqtSignal(object)
    fail = pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as e:
            import traceback
            self.fail.emit(str(e) + '\n\n' + traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('分份擦除 (pmrnet2, 高度平分 -> 擦除 -> 拼回)')
        self.resize(1400, 860)
        self.setAcceptDrops(True)

        self.eraser = None
        self.src = None
        self.result = None
        self.src_path = ''
        self.worker = None

        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)

        # ---- 工具栏 ----
        bar = QHBoxLayout()
        self.btn_open = QPushButton('1. 选择图片(或拖进来)')
        self.btn_open.clicked.connect(self.choose_file)

        self.lbl_n = QLabel('分成几份:')
        self.spin_n = QSpinBox()
        self.spin_n.setRange(1, 32)
        self.spin_n.setValue(8)
        self.spin_n.setToolTip('在高度上平分成几份')
        self.spin_n.valueChanged.connect(lambda _: self.process())

        self.lbl_ov = QLabel('重叠羽化:')
        self.spin_ov = QSpinBox()
        self.spin_ov.setRange(0, 256)
        self.spin_ov.setValue(128)
        self.spin_ov.setSingleStep(16)
        self.spin_ov.setToolTip('相邻份重叠像素, 用于消除接缝; 0=不重叠(硬拼接)')
        self.spin_ov.valueChanged.connect(lambda _: self.process())

        self.btn_run = QPushButton('2. 重新处理')
        self.btn_run.clicked.connect(self.process)
        self.btn_save = QPushButton('3. 保存结果')
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)
        for w in (self.btn_open, self.lbl_n, self.spin_n, self.lbl_ov,
                  self.spin_ov, self.btn_run, self.btn_save):
            bar.addWidget(w)
        self.lbl_status = QLabel('  正在加载模型...')
        bar.addWidget(self.lbl_status, 1)
        vbox.addLayout(bar)

        # ---- 双图区 ----
        row = QHBoxLayout()
        self.lbl_src = QLabel('原图')
        self.lbl_dst = QLabel('分份擦除结果')
        for lb in (self.lbl_src, self.lbl_dst):
            lb.setAlignment(Qt.AlignCenter)
            lb.setStyleSheet('border:1px solid #999; background:#f2f2f2;')
            lb.setMinimumSize(100, 100)
            lb.setSizePolicy(lb.sizePolicy().Expanding, lb.sizePolicy().Expanding)
        row.addWidget(self.lbl_src, 1)
        row.addWidget(self.lbl_dst, 1)
        vbox.addLayout(row, 1)

        # 后台加载模型
        self._load_model()

    def _load_model(self):
        try:
            self.eraser = Eraser()
            self.lbl_status.setText('  模型已就绪, 设备: %s  等待图片...' % self.eraser.device)
            print('pmrnet2 权重已加载, 设备:', self.eraser.device)
        except Exception as e:
            import traceback
            QMessageBox.critical(self, '模型加载失败', str(e) + '\n\n' + traceback.format_exc())

    # ---------- 拖拽 ----------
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
        p, _ = QFileDialog.getOpenFileName(self, '选择试卷图片', '',
                                           '图片 (*.jpg *.jpeg *.png *.bmp *.webp)')
        if p:
            self.load_image(p)

    def load_image(self, path):
        img = imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, '错误', '读取失败:\n' + path)
            return
        self.src = img
        self.src_path = path
        self.show_pix(self.lbl_src, img)
        self.process()

    def process(self):
        if self.src is None or self.eraser is None:
            return
        self.lbl_status.setText('  处理中(后台), 请稍候...')
        src = self.src.copy()
        n = self.spin_n.value()
        ov = self.spin_ov.value()
        er = self.eraser

        def task():
            return process_parts(src, er, n_parts=n, overlap=ov)

        self.worker = Worker(task)
        self.worker.done.connect(self._on_done)
        self.worker.fail.connect(self._on_fail)
        self.worker.start()

    def _on_done(self, res):
        self.result = res
        self.show_pix(self.lbl_dst, res)
        self.btn_save.setEnabled(True)
        h, w = res.shape[:2]
        self.lbl_status.setText('  完成: %dx%d  份数=%d' % (w, h, self.spin_n.value()))

    def _on_fail(self, msg):
        QMessageBox.critical(self, '处理失败', msg)
        self.lbl_status.setText('  处理失败')

    def show_pix(self, label, img):
        pix = cv_to_qpix(img)
        label.setPixmap(pix.scaled(label.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation))

    def save_result(self):
        if self.result is None:
            return
        stem = os.path.splitext(os.path.basename(self.src_path))[0]
        default = os.path.join(os.path.dirname(self.src_path) or '.', stem + '_parts.png')
        p, _ = QFileDialog.getSaveFileName(self, '保存结果', default,
                                           'PNG (*.png);;JPG (*.jpg)')
        if not p:
            return
        if imwrite_unicode(p, self.result):
            self.lbl_status.setText('  已保存: ' + p)
        else:
            QMessageBox.warning(self, '错误', '保存失败')


if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
