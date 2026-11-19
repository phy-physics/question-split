# -*- coding: utf-8 -*-
"""
残影清除 GUI (对应 scan3): 拖入模型输出图 -> 实时清掉残留淡痕 -> 保存
左: 原图(模型输出)   右: scan3 清残影结果

定位: 用在模型擦除之后. 模型把大部分手写擦掉了, 但常留下接近白的淡灰残影,
      这里专门把残影推白清掉, 同时保住黑色印刷字.

用法: python bin/gui3.py   (在 pmrnet 目录下运行, 用带 PyQt5 的 Python)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QCheckBox, QFileDialog, QHBoxLayout,
                             QLabel, QMainWindow, QMessageBox, QPushButton,
                             QSpinBox, QDoubleSpinBox, QVBoxLayout, QWidget)

from scan3 import imread_unicode, imwrite_unicode, scan3

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def cv_to_qpix(img):
    """ndarray -> QPixmap. 保证数据连续且 fromImage 前不被回收, 否则段错误闪退."""
    if img.ndim == 2:
        arr = np.ascontiguousarray(img)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    else:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    return pix


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('残影清除 (scan3)')
        self.resize(1200, 720)
        self.setAcceptDrops(True)

        self.src = None
        self.result = None
        self.src_path = ''

        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)

        # ---- 顶部工具栏 ----
        bar = QHBoxLayout()
        self.btn_open = QPushButton('1. 选择模型输出图(或拖进来)')
        self.btn_open.clicked.connect(self.choose_file)

        self.lbl_wt = QLabel('推白阈值:')
        self.spin_wt = QSpinBox()
        self.spin_wt.setRange(180, 235)
        self.spin_wt.setValue(215)
        self.spin_wt.setToolTip('>=此值拉纯白; 调低更狠, 调高更保守')

        self.lbl_gamma = QLabel('提亮gamma:')
        self.spin_gamma = QDoubleSpinBox()
        self.spin_gamma.setRange(0.6, 1.0)
        self.spin_gamma.setSingleStep(0.05)
        self.spin_gamma.setValue(0.85)
        self.spin_gamma.setToolTip('<1 提亮; 越小残影压得越白, 但也越亮')

        self.chk_despeck = QCheckBox('去小淡点')
        self.chk_despeck.setChecked(True)
        self.chk_despeck.setToolTip('删除小且淡的碎点, 不动实心黑字')

        self.btn_run = QPushButton('2. 重新处理')
        self.btn_run.clicked.connect(self.process)
        self.btn_save = QPushButton('3. 保存结果')
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)
        for w in (self.btn_open, self.lbl_wt, self.spin_wt, self.lbl_gamma,
                  self.spin_gamma, self.chk_despeck, self.btn_run, self.btn_save):
            bar.addWidget(w)
        self.lbl_status = QLabel('  等待图片...')
        bar.addWidget(self.lbl_status, 1)
        vbox.addLayout(bar)

        # 参数变化自动重跑
        self.spin_wt.valueChanged.connect(lambda _: self.process())
        self.spin_gamma.valueChanged.connect(lambda _: self.process())
        self.chk_despeck.toggled.connect(lambda _: self.process())

        # ---- 中间双图区 ----
        row = QHBoxLayout()
        self.lbl_src = QLabel('模型输出(原图)')
        self.lbl_dst = QLabel('清残影后')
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
        """拖入时触发: 检查是不是图片格式, 是就允许放下"""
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
        """点'选择模型输出图'按钮: 弹文件对话框选图"""
        p, _ = QFileDialog.getOpenFileName(self, '选择模型输出图', '',
                                           '图片 (*.jpg *.jpeg *.png *.bmp)')
        if p:
            self.load_image(p)

    def load_image(self, path):
        """读图并显示原图(模型输出), 然后自动跑一次清残影"""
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
        """核心: 调 scan3() 清残影. 三个控件(推白阈值/提亮gamma/去小淡点)任一变化都会自动重跑"""
        if self.src is None:
            return
        try:
            # warp=False: 输入已是模型输出(之前 scan2 已摆正过), 这里不再做透视摆正
            # white_thr/gamma/despeckle 分别对应界面上三个控件的当前值
            self.result = scan3(
                self.src, warp=False,
                white_thr=self.spin_wt.value(),
                gamma=self.spin_gamma.value(),
                despeckle=self.chk_despeck.isChecked())
            self.show_pix(self.lbl_dst, self.result)
        except Exception as e:
            import traceback
            QMessageBox.critical(self, '处理失败', str(e) + '\n\n' + traceback.format_exc())
            return
        self.btn_save.setEnabled(True)
        h, w = self.result.shape[:2]
        self.lbl_status.setText('  已清残影: %dx%d' % (w, h))

    def show_pix(self, label, img):
        """ndarray -> QPixmap, 按标签大小等比缩放显示"""
        pix = cv_to_qpix(img)
        label.setPixmap(pix.scaled(label.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation))

    def save_result(self):
        """保存到 bin/bin-out/, 默认文件名带 _scan3 后缀, 弹对话框让你确认路径"""
        if self.result is None:
            return
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bin-out')
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.src_path))[0]
        default = os.path.join(out_dir, stem + '_scan3.jpg')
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
