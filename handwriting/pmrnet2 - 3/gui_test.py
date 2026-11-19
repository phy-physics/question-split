# -*- coding: utf-8 -*-
"""
PmrNet 手写擦除测试 GUI
拖入图片 -> 点"开始擦除" -> 左原图/右结果对比 -> 保存到 test-out/

用法: 在 pmrnet 目录下运行  python erase_gui.py
"""
import os
import sys
import time
import numpy as np
import cv2

# 保证工作目录 = 脚本所在目录(权重用相对路径加载, model 用同目录导入)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
                             QMainWindow, QMessageBox, QProgressBar, QPushButton,
                             QVBoxLayout, QWidget)

from model import PmrNet

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
WEIGHTS = 'checkpoints/best.pth'
TILE = 256
OUT_DIR = 'test-out'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def _feather(t):
    """线性羽化权重: 块中心权重高、边缘低, 重叠融合消除接缝"""
    ramp = np.linspace(0, 1, t // 2 + 1)
    w1d = np.concatenate([ramp[:t // 2 + 1], ramp[-2::-1]])[:t]
    return np.outer(w1d, w1d).astype(np.float32)


@torch.no_grad()
def erase_full(net, img_rgb):
    """全图滑窗推理: 50% 重叠 + 羽化加权融合(逻辑同 test.py)"""
    t = TILE
    stride = t // 2
    pad_h = (stride - img_rgb.shape[0] % stride) % stride + (t - stride)
    pad_w = (stride - img_rgb.shape[1] % stride) % stride + (t - stride)
    padded = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    h, w, _ = padded.shape
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w, 1), np.float32)
    feather = _feather(t)[:, :, None]
    for i in range(0, h - t + 1, stride):
        for j in range(0, w - t + 1, stride):
            block = padded[i:i + t, j:j + t]
            x = torch.from_numpy(block.transpose(2, 0, 1)[None].copy()).to(device)
            x = x.float() / 255.0
            y, _ = net(x)               # 模型输出 (图, 掩码); 推理只用图
            y = y.clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
            acc[i:i + t, j:j + t] += y * feather
            wsum[i:i + t, j:j + t] += feather
    out = (acc / np.maximum(wsum, 1e-6) * 255).astype(np.uint8)
    return out[:img_rgb.shape[0], :img_rgb.shape[1]]


class Worker(QThread):
    """后台推理线程: CPU 大图可能要几分钟, 防止界面卡死"""
    done = pyqtSignal(object, float)
    err = pyqtSignal(str)

    def __init__(self, net, bgr):
        super().__init__()
        self.net, self.bgr = net, bgr

    def run(self):
        try:
            t0 = time.time()
            rgb = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB)
            res = erase_full(self.net, rgb)
            self.done.emit(cv2.cvtColor(res, cv2.COLOR_RGB2BGR), time.time() - t0)
        except Exception as e:
            self.err.emit(str(e))


def cv_to_qpix(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('PmrNet 手写擦除测试')
        self.resize(1300, 760)
        self.setAcceptDrops(True)

        self.net = None
        self.src = None
        self.result = None
        self.src_path = ''
        self.worker = None
        self._build_ui()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)

        bar = QHBoxLayout()
        self.btn_open = QPushButton('1. 选择图片(也可直接拖进来)')
        self.btn_open.clicked.connect(self.choose_file)
        self.btn_run = QPushButton('2. 开始擦除')
        self.btn_run.clicked.connect(self.run_erase)
        self.btn_run.setEnabled(False)
        self.btn_save = QPushButton('3. 保存结果')
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)
        for b in (self.btn_open, self.btn_run, self.btn_save):
            b.setMinimumHeight(38)
            bar.addWidget(b)
        self.lbl_status = QLabel('  等待图片...  (设备: %s)' % device)
        bar.addWidget(self.lbl_status, 1)
        vbox.addLayout(bar)

        self.prog = QProgressBar()
        self.prog.setRange(0, 0)
        self.prog.setVisible(False)
        vbox.addWidget(self.prog)

        row = QHBoxLayout()
        self.lbl_src = QLabel('原图')
        self.lbl_dst = QLabel('结果')
        for lb in (self.lbl_src, self.lbl_dst):
            lb.setAlignment(Qt.AlignCenter)
            lb.setStyleSheet('border:1px solid #999; background:#2b2b2b;')
            lb.setMinimumSize(100, 100)
        row.addWidget(self.lbl_src, 1)
        row.addWidget(self.lbl_dst, 1)
        vbox.addLayout(row, 1)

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

    # ---------- 逻辑 ----------
    def choose_file(self):
        p, _ = QFileDialog.getOpenFileName(self, '选择图片', '',
                                           '图片 (*.jpg *.jpeg *.png *.bmp)')
        if p:
            self.load_image(p)

    def load_image(self, path):
        img = imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, '错误', '读取失败:\n' + path)
            return
        self.src = img
        self.src_path = path
        self.result = None
        self.btn_save.setEnabled(False)
        self.show_pix(self.lbl_src, img)
        self.lbl_dst.setText('结果 (尚未生成)')
        self.btn_run.setEnabled(True)
        self.lbl_status.setText('  就绪: ' + os.path.basename(path))

    def run_erase(self):
        if self.src is None:
            return
        self.btn_run.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.prog.setVisible(True)
        self.lbl_status.setText('  正在加载模型/擦除中, 大图CPU需几分钟, 请勿关闭...')
        QApplication.processEvents()
        try:
            if self.net is None:
                self.net = PmrNet().to(device)
                self.net.load_state_dict(torch.load(WEIGHTS, map_location=device))
                self.net.eval()
        except Exception as e:
            self.prog.setVisible(False)
            self.btn_run.setEnabled(True)
            self.btn_open.setEnabled(True)
            QMessageBox.critical(self, '模型加载失败',
                                 str(e) + '\n\n检查权重是否存在: ' + WEIGHTS)
            return
        self.worker = Worker(self.net, self.src)
        self.worker.done.connect(self.on_done)
        self.worker.err.connect(self.on_err)
        self.worker.start()

    def on_done(self, res, cost):
        self.prog.setVisible(False)
        self.btn_open.setEnabled(True)
        self.btn_run.setEnabled(True)
        self.result = res
        self.show_pix(self.lbl_dst, res)
        self.btn_save.setEnabled(True)
        h, w = res.shape[:2]
        self.lbl_status.setText('  完成 %dx%d, 耗时 %.1f 秒' % (w, h, cost))

    def on_err(self, msg):
        self.prog.setVisible(False)
        self.btn_open.setEnabled(True)
        self.btn_run.setEnabled(True)
        QMessageBox.critical(self, '推理失败', msg)

    def show_pix(self, label, img):
        pix = cv_to_qpix(img)
        label.setPixmap(pix.scaled(label.size(), Qt.KeepAspectRatio,
                                   Qt.SmoothTransformation))

    def save_result(self):
        if self.result is None:
            return
        os.makedirs(OUT_DIR, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.src_path))[0]
        default = os.path.join(OUT_DIR, stem + '_erase.png')
        p, _ = QFileDialog.getSaveFileName(self, '保存结果', default,
                                           'PNG (*.png);;JPG (*.jpg)')
        if p and imwrite_unicode(p, self.result):
            self.lbl_status.setText('  已保存: ' + p)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
