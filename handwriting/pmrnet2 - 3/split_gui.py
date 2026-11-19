# -*- coding: utf-8 -*-
"""
题目切分 GUI: 载入试卷 -> 一键切分 -> 预览每题 -> 导出单题图
复用 split_questions_demo 的 OCR + 正则 + 切块逻辑.

用法: python split_gui.py   (需先 pip install rapidocr-onnxruntime PyQt5 opencv-python numpy)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QCheckBox, QFileDialog, QHBoxLayout,
                             QLabel, QMainWindow, QListWidget, QListWidgetItem,
                             QMessageBox, QPushButton, QSpinBox, QVBoxLayout,
                             QWidget)

import split_questions_demo as sd


def cv_to_qpix(img):
    if img.ndim == 2:
        arr = np.ascontiguousarray(img)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
    else:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('试卷题目切分')
        self.resize(1200, 760)
        self.setAcceptDrops(True)

        self.img = None
        self.preview = None
        self.crops = []          # [(level, head_text, crop_bgr)]

        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)

        # 顶部工具栏
        bar = QHBoxLayout()
        self.btn_open = QPushButton('1. 载入试卷图片')
        self.btn_open.clicked.connect(self.choose_file)
        self.chk_pre = QCheckBox('先过 scan2 预处理')
        self.chk_pre.setToolTip('摆正+白底增强, 模糊照片建议勾上')
        self.lbl_pad = QLabel('边距:')
        self.spin_pad = QSpinBox()
        self.spin_pad.setRange(0, 40)
        self.spin_pad.setValue(8)
        self.btn_split = QPushButton('2. 开始切分')
        self.btn_split.clicked.connect(self.do_split)
        self.btn_split.setEnabled(False)
        self.btn_export = QPushButton('3. 导出全部单题图')
        self.btn_export.clicked.connect(self.export_all)
        self.btn_export.setEnabled(False)
        for w in (self.btn_open, self.chk_pre, self.lbl_pad, self.spin_pad,
                  self.btn_split, self.btn_export):
            bar.addWidget(w)
        self.lbl_status = QLabel('  等待图片...')
        bar.addWidget(self.lbl_status, 1)
        vbox.addLayout(bar)

        # 中间: 左预览(带框), 右题目列表+选中题图
        row = QHBoxLayout()
        self.lbl_preview = QLabel('预览区')
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setStyleSheet('border:1px solid #999; background:#f2f2f2;')
        self.lbl_preview.setMinimumSize(500, 400)
        self.lbl_preview.setSizePolicy(self.lbl_preview.sizePolicy().Expanding,
                                       self.lbl_preview.sizePolicy().Expanding)
        row.addWidget(self.lbl_preview, 3)

        right = QVBoxLayout()
        right.addWidget(QLabel('切出的题目 (点击查看):'))
        self.listw = QListWidget()
        self.listw.currentRowChanged.connect(self.show_crop)
        right.addWidget(self.listw, 2)
        self.lbl_crop = QLabel('选中题目')
        self.lbl_crop.setAlignment(Qt.AlignCenter)
        self.lbl_crop.setStyleSheet('border:1px solid #999; background:#f2f2f2;')
        self.lbl_crop.setMinimumHeight(200)
        right.addWidget(self.lbl_crop, 3)
        row.addLayout(right, 2)
        vbox.addLayout(row, 1)

    # 拖拽
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            for u in e.mimeData().urls():
                if u.toLocalFile().lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    e.acceptProposedAction(); return

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                self.load_image(p); return

    def choose_file(self):
        p, _ = QFileDialog.getOpenFileName(self, '选择试卷图片', '',
                                           '图片 (*.jpg *.jpeg *.png *.bmp)')
        if p:
            self.load_image(p)

    def load_image(self, path):
        img = sd.imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, '错误', '读取失败: ' + path); return
        self.img = img
        self.show_pix(self.lbl_preview, img)
        self.btn_split.setEnabled(True)
        self.btn_export.setEnabled(False)
        self.listw.clear()
        self.crops = []
        self.lbl_crop.clear()
        self.lbl_status.setText('  已载入, 点"开始切分"')

    def do_split(self):
        if self.img is None:
            return
        try:
            img = self.img
            if self.chk_pre.isChecked():
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bin'))
                from scan2 import scan2
                img = scan2(img, warp=True, camscanner=True)
            from rapidocr_onnxruntime import RapidOCR
            ocr = RapidOCR()
            result, _ = ocr(img)
            if not result:
                QMessageBox.information(self, '提示', 'OCR 未识别到文字'); return
            lines = sd.cluster_lines(result)
            H, W = img.shape[:2]
            pad = self.spin_pad.value()
            markers = [(i, sd.qlevel(l['text'])) for i, l in enumerate(lines)
                       if sd.qlevel(l['text'])]
            if not markers:
                markers = [(0, 'big')]
            self.crops = []
            prev = img.copy()
            for i, (start, lv) in enumerate(markers):
                end = markers[i + 1][0] if i + 1 < len(markers) else len(lines)
                seg = lines[start:end]
                y1 = int(max(0, min(l['y1'] for l in seg) - pad))
                y2 = int(min(H, max(l['y2'] for l in seg) + pad))
                crop = img[y1:y2, :]
                head = seg[0]['text'][:20]
                self.crops.append((lv, head, crop))
                color = (0, 0, 255) if lv == 'big' else (255, 0, 0)  # 大题红/小题蓝
                cv2.rectangle(prev, (0, y1), (W, y2), color, 2)
                cv2.putText(prev, 'Q%d' % (i + 1), (10, y1 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            self.preview = prev
            self.show_pix(self.lbl_preview, prev)
            self.listw.clear()
            for i, (lv, head, _) in enumerate(self.crops):
                tag = '大题' if lv == 'big' else '小题'
                self.listw.addItem(QListWidgetItem('Q%d [%s] %s' % (i + 1, tag, head)))
            self.btn_export.setEnabled(True)
            self.lbl_status.setText('  共切出 %d 道题' % len(self.crops))
        except Exception as e:
            import traceback
            QMessageBox.critical(self, '处理失败', str(e) + '\n\n' + traceback.format_exc())

    def show_crop(self, row):
        if 0 <= row < len(self.crops):
            self.show_pix(self.lbl_crop, self.crops[row][2])

    def show_pix(self, label, img):
        pix = cv_to_qpix(img)
        label.setPixmap(pix.scaled(label.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation))

    def export_all(self):
        if not self.crops:
            return
        d = QFileDialog.getExistingDirectory(self, '选择导出目录')
        if not d:
            return
        for i, (lv, head, crop) in enumerate(self.crops):
            fn = os.path.join(d, 'Q%02d_%s.jpg' % (i + 1, lv))
            sd.imwrite_unicode(fn, crop)
        QMessageBox.information(self, '完成', '已导出 %d 张到:\n%s' % (len(self.crops), d))


if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
