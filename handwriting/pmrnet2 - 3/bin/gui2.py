# -*- coding: utf-8 -*-
"""
试卷彩色扫描 GUI (对应 scan2): 拖入图片 -> 实时看效果 -> 保存
左: 原图   右: scan2 结果(白底 + 保留彩色笔迹: 红/蓝/黑原色保留)

和 gui.py 的区别: gui.py 输出灰度, gui2 输出彩色, 保留笔迹颜色.

用法: python bin/gui2.py   (在 pmrnet 目录下运行, 用带 PyQt5 的 Python)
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
                             QSpinBox, QVBoxLayout, QWidget)

from scan2 import imread_unicode, imwrite_unicode, scan2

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
        self.setWindowTitle('试卷彩色扫描 (scan2)')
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
        self.btn_open = QPushButton('1. 选择图片(或直接拖进来)')
        self.btn_open.clicked.connect(self.choose_file)
        self.chk_warp = QCheckBox('透视摆正')
        self.chk_warp.setChecked(True)             # 默认开, 和命令行一致
        self.chk_cs = QCheckBox('扫描王模式')
        self.chk_cs.setToolTip('背景更白 + 对比度增强 + 锐化')
        self.lbl_k = QLabel('核大小:')
        self.spin_k = QSpinBox()
        self.spin_k.setRange(0, 201)
        self.spin_k.setSingleStep(2)
        self.spin_k.setValue(0)                     # 0=自动
        self.spin_k.setToolTip('0=自动; 字特别密时调大, 把背景估得更准')
        # 扫描王去灰底参数(仅勾选扫描王时生效)
        self.lbl_wt = QLabel('推白阈值:')
        self.spin_wt = QSpinBox()
        self.spin_wt.setRange(170, 250)
        self.spin_wt.setValue(210)
        self.spin_wt.setToolTip('[扫描王] >=此值直接推白, 调低去灰底更狠')
        self.lbl_lift = QLabel('浅灰起点:')
        self.spin_lift = QSpinBox()
        self.spin_lift.setRange(120, 180)
        self.spin_lift.setValue(150)
        self.spin_lift.setToolTip('[扫描王] 浅灰提亮起点, 调低覆盖更暗的灰底')
        self.btn_run = QPushButton('2. 重新处理')
        self.btn_run.clicked.connect(self.process)
        self.btn_save = QPushButton('3. 保存结果')
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)
        for w in (self.btn_open, self.chk_warp, self.chk_cs, self.lbl_k, self.spin_k,
                  self.lbl_wt, self.spin_wt, self.lbl_lift, self.spin_lift,
                  self.btn_run, self.btn_save):
            bar.addWidget(w)
        self.lbl_status = QLabel('  等待图片...')
        bar.addWidget(self.lbl_status, 1)
        vbox.addLayout(bar)

        # 勾选/参数变化自动重跑
        self.chk_warp.toggled.connect(lambda _: self.process())
        self.chk_cs.toggled.connect(lambda _: self.process())
        self.spin_k.valueChanged.connect(lambda _: self.process())
        self.spin_wt.valueChanged.connect(lambda _: self.process())
        self.spin_lift.valueChanged.connect(lambda _: self.process())

        # ---- 中间双图区 ----
        row = QHBoxLayout()
        self.lbl_src = QLabel('原图')
        self.lbl_dst = QLabel('效果 (白底+保留彩色)')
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
        """核心: 调 scan2() 处理当前图. 三个控件(摆正/扫描王/核大小)任一变化都会自动重跑"""
        if self.src is None:
            return
        try:
            # kernel=核大小(0自动); warp=透视摆正勾选; camscanner=扫描王勾选
            # white_thr/lift_thr 控制扫描王去灰底的力度
            self.result = scan2(self.src, kernel=self.spin_k.value(),
                                warp=self.chk_warp.isChecked(),
                                camscanner=self.chk_cs.isChecked(),
                                white_thr=self.spin_wt.value(),
                                lift_thr=self.spin_lift.value())
            self.show_pix(self.lbl_dst, self.result)
        except Exception as e:
            import traceback
            QMessageBox.critical(self, '处理失败', str(e) + '\n\n' + traceback.format_exc())
            return
        self.btn_save.setEnabled(True)
        h, w = self.result.shape[:2]
        tag = '扫描王' if self.chk_cs.isChecked() else '彩色保留'
        self.lbl_status.setText('  已处理: %dx%d (%s)' % (w, h, tag))

    def show_pix(self, label, img):
        """ndarray -> QPixmap, 按标签大小等比缩放显示"""
        pix = cv_to_qpix(img)
        label.setPixmap(pix.scaled(label.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation))

    def save_result(self):
        """保存到 bin/bin-out/; 扫描王模式文件名带 _scan2cs, 普通带 _scan2"""
        if self.result is None:
            return
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bin-out')
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.src_path))[0]
        suffix = '_scan2cs.jpg' if self.chk_cs.isChecked() else '_scan2.jpg'
        default = os.path.join(out_dir, stem + suffix)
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
