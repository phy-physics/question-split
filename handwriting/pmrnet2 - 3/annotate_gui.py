# -*- coding: utf-8 -*-
"""
人机交互手写擦除 GUI (annotate_gui)

完整链路(一个界面走完):
  载入图片 -> [scan2 扫描王预处理] -> 模型擦除(test.py 同款滑窗+羽化) -> [scan3 清残影]
  -> 手动标注(绿笔恢复保留 / 红笔重擦 / 橡皮) -> 保存结果

标注说明:
  绿笔(保留): 把标注区域从"擦除前"的图拷回, 零风险, 实时生效
  红笔(重擦): 释放鼠标后对标注区域做 局部强后处理(快) 或 局部重跑模型(准)
  橡皮      : 擦掉画错的标注(红笔已生效的部分用 Ctrl+Z 撤销)
  滚轮缩放 / 右键或中键拖动平移 / 按住 Shift 临时看擦除前的图

用法: python annotate_gui.py   (在 pmrnet 目录下, 用带 PyQt5/torch 的 Python)
"""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(ROOT, 'bin')
for p in (ROOT, BIN):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import cv2
import torch
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPointF
from PyQt5.QtGui import QImage, QPixmap, QPainter
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog,
                             QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                             QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget)

from model import PmrNet
from scan2 import scan2, imread_unicode, imwrite_unicode
from scan3 import scan3, ghost_clean
from scan import scan as do_scan          # scan.py: 轮廓摆正 + (可选)强制黑白二值
from part_jion import process_parts      # 分份擦除: 高度平分->逐份擦->羽化拼回

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
DEFAULT_WEIGHTS = os.path.join(ROOT, 'checkpoints', 'best.pth')


# ---------- 图像 <-> Qt ----------
def cv_to_qpix(img):
    """ndarray -> QPixmap, 保证数据连续防段错误"""
    if img.ndim == 2:
        arr = np.ascontiguousarray(img)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    else:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


# ---------- 模型推理(与 test.py 同款: 滑窗 + 羽化融合) ----------
def _feather(t):
    """生成 t×t 的二维羽化权重: 中心高、边缘低, 用于重叠滑窗融合消除接缝."""
    ramp = np.linspace(0, 1, t // 2 + 1)                     # 0->1 半段斜坡
    w1d = np.concatenate([ramp[:t // 2 + 1], ramp[-2::-1]])[:t]  # 拼成中间高两端0的一维
    return np.outer(w1d, w1d).astype(np.float32)             # 外积 -> 二维权重图


class Eraser:
    """封装 pmrnet2 模型加载与全图滑窗擦除."""

    def __init__(self, weights=DEFAULT_WEIGHTS, tile=256):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # GPU优先
        self.net = PmrNet().to(self.device)                    # 搭建网络并搬到设备
        self.net.load_state_dict(torch.load(weights, map_location=self.device))  # 载入权重
        self.net.eval()                                        # 推理模式(关dropout)
        self.tile = tile                                       # 滑窗边长

    @torch.no_grad()                                           # 推理不求梯度, 省显存
    def erase_full(self, img_rgb):
        """对一张 RGB 图做滑窗擦除: 50%重叠 + 羽化融合, 返回同尺寸 RGB."""
        t = self.tile
        stride = t // 2                                         # 步长=半边长 -> 50%重叠
        # 补边使尺寸能被 stride 整除并覆盖到边缘
        pad_h = (stride - img_rgb.shape[0] % stride) % stride + (t - stride)
        pad_w = (stride - img_rgb.shape[1] % stride) % stride + (t - stride)
        padded = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')  # 反射补边
        h, w, _ = padded.shape
        acc = np.zeros((h, w, 3), np.float32)                  # 加权结果累加
        wsum = np.zeros((h, w, 1), np.float32)                 # 权重累加
        feather = _feather(t)[:, :, None]                      # 羽化权重, 扩成(t,t,1)广播
        for i in range(0, h - t + 1, stride):                  # 行方向滑窗
            for j in range(0, w - t + 1, stride):              # 列方向滑窗
                block = padded[i:i + t, j:j + t]               # 当前 tile
                # numpy(HWC) -> torch(NCHW) -> 归一化0~1
                x = torch.from_numpy(block.transpose(2, 0, 1)[None].copy()).to(self.device)
                x = x.float() / 255.0
                y, _ = self.net(x)                             # 模型输出(图,掩码); 只用图
                y = y.clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)  # 夹回0~1转numpy
                acc[i:i + t, j:j + t] += y * feather           # 加权累加
                wsum[i:i + t, j:j + t] += feather              # 权重累加
        # 加权平均 -> 0~255, 裁掉补边还原原尺寸
        out = (acc / np.maximum(wsum, 1e-6) * 255).astype(np.uint8)
        return out[:img_rgb.shape[0], :img_rgb.shape[1]]


class Worker(QThread):
    """后台线程跑耗时任务, 防止界面卡死"""
    finished = pyqtSignal(object)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.finished.emit(('ok', self.fn()))
        except Exception as e:
            self.finished.emit(('error', str(e) + '\n' + traceback.format_exc()))


# ---------- 标注画布: 缩放/平移/笔刷 ----------
class Canvas(QLabel):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet('border:1px solid #999; background:#2b2b2b;')
        self.setMinimumSize(200, 200)
        self.setSizePolicy(self.sizePolicy().Expanding, self.sizePolicy().Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.pix = None          # 当前显示图(结果+半透明标注)
        self.pix_pre = None      # 按住 Shift 时显示的擦除前图
        self.zoom = 1.0          # 缩放倍率
        self.off = QPointF(0, 0) # 图像在控件里的平移偏移
        self.panning = False     # 是否正在拖动平移
        self.pan_last = None     # 平移时上一帧鼠标位置
        self.drawing = False     # 是否正在画笔刷
        self.last_pt = None      # 上一笔的落点(图像坐标)

    # ---- 坐标换算 ----
    def to_img(self, pos):
        p = (QPointF(pos) - self.off) / self.zoom
        return int(round(p.x())), int(round(p.y()))

    def fit(self):
        """适应窗口大小"""
        if self.pix is None:
            return
        iw, ih = self.pix.width(), self.pix.height()
        if iw <= 0 or ih <= 0:
            return
        self.zoom = min(self.width() / iw, self.height() / ih) * 0.98
        self.off = QPointF((self.width() - iw * self.zoom) / 2,
                           (self.height() - ih * self.zoom) / 2)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        pix = self.pix_pre if (self.main.show_pre and self.pix_pre) else self.pix
        if pix is None:
            p.end()
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.translate(self.off)
        p.scale(self.zoom, self.zoom)
        p.drawPixmap(0, 0, pix)
        p.end()

    # ---- 鼠标 ----
    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self.panning = True
            self.pan_last = QPointF(e.pos())
            return
        if e.button() == Qt.LeftButton and self.pix is not None:
            self.drawing = True
            self.main.push_undo()          # 每笔开始前存快照, 供撤销
            self.last_pt = self.to_img(e.pos())
            self.stroke_to(self.last_pt)

    def mouseMoveEvent(self, e):
        if self.panning:
            self.off += QPointF(e.pos()) - self.pan_last
            self.pan_last = QPointF(e.pos())
            self.update()
            return
        if self.drawing:
            pt = self.to_img(e.pos())
            self.stroke_to(pt)
        self.main.update_status(self.to_img(e.pos()))

    def mouseReleaseEvent(self, e):
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self.panning = False
        if e.button() == Qt.LeftButton and self.drawing:
            self.drawing = False
            self.main.on_stroke_end()

    def wheelEvent(self, e):
        if self.pix is None:
            return
        factor = 1.25 if e.angleDelta().y() > 0 else 0.8
        pos = QPointF(e.pos())
        self.off = pos - (pos - self.off) * factor
        self.zoom *= factor
        self.update()
        self.main.update_status()

    def stroke_to(self, pt):
        self.main.stroke(self.last_pt, pt)
        self.last_pt = pt

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Shift:
            self.main.show_pre = True
            self.update()
        elif e.key() == Qt.Key_Z and e.modifiers() & Qt.ControlModifier:
            self.main.pop_undo()
        elif e.key() == Qt.Key_G:
            self.main.set_tool('keep')
        elif e.key() == Qt.Key_R:
            self.main.set_tool('erase')
        elif e.key() == Qt.Key_E:
            self.main.set_tool('rubber')
        elif e.key() == Qt.Key_BracketLeft:
            self.main.brush_delta(-2)
        elif e.key() == Qt.Key_BracketRight:
            self.main.brush_delta(2)
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Shift:
            self.main.show_pre = False
            self.update()
        else:
            super().keyReleaseEvent(e)


# ---------- 主窗口 ----------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('人机交互手写擦除 (模型 + 手动标注)')
        self.resize(1600, 900)
        self.setAcceptDrops(True)   # 允许拖拽图片进窗口

        # 数据
        self.raw = None        # 原始照片 BGR(未处理)
        self.pre = None        # 擦除前(过完 scan2) BGR, 绿笔从这里恢复
        self.final = None      # 模型+scan3 输出, 标注的底板
        self.result = None     # 当前标注结果(在 final 基础上叠加绿/红修改)
        self.mask_keep = None  # 绿笔掩码(标记要恢复成原图的区域)
        self.mask_erase = None # 红笔掩码(标记要推白擦掉的区域)
        self.undo_stack = []   # 撤销栈(最多20步)
        self.files = []        # 当前文件夹下的图片列表
        self.fidx = -1         # 当前图片在 files 里的索引
        self.src_path = ''     # 当前图片路径
        self.eraser = None     # 已加载的模型(首次跑流水线才加载)
        self.worker = None     # 后台流水线线程
        self.show_pre = False  # 是否临时显示擦除前的图(按住Shift)
        self.tool = 'keep'     # 当前工具: keep绿笔 / erase红笔 / rubber橡皮
        self.brush = 20        # 笔刷半径
        self.stroke_bbox = None

        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)

        # ---- 工具栏 1: 载入 + 流水线 ----
        bar1 = QHBoxLayout()
        self.btn_open = QPushButton('载入图片')
        self.btn_open.clicked.connect(self.choose_file)
        self.chk_scan2 = QCheckBox('scan2扫描王预处理')
        self.chk_scan2.setChecked(True)
        self.lbl_wt = QLabel('推白阈值:')
        self.spin_wt = QSpinBox()
        self.spin_wt.setRange(170, 255)
        self.spin_wt.setValue(195)
        self.spin_wt.setFixedWidth(60)
        self.spin_wt.setToolTip('[扫描王] >=此值直接推白, 调低去灰底更狠; 只在勾选 scan2 时生效')
        self.spin_wt.valueChanged.connect(self.run_pipeline)
        self.chk_warp = QCheckBox('透视摆正')
        self.chk_warp.setChecked(True)
        self.chk_scan3 = QCheckBox('scan3清残影')
        self.chk_scan3.setChecked(True)
        self.lbl_parts = QLabel('分份擦除(1-32):')
        self.spin_parts = QSpinBox()
        self.spin_parts.setRange(1, 32)
        self.spin_parts.setValue(8)
        self.spin_parts.setFixedWidth(60)
        self.spin_parts.setToolTip('把图按高度平分成几份, 逐份擦除再羽化拼回; 1=不分(整图直接擦). 改完自动重跑')
        self.spin_parts.valueChanged.connect(self.run_pipeline)
        self.btn_pipe = QPushButton('重跑流水线')
        self.btn_pipe.clicked.connect(self.run_pipeline)
        self.chk_bw = QCheckBox('强制黑白化(二值)')
        self.chk_bw.setChecked(False)
        self.chk_bw.setToolTip('用 scan.py 把图强制转成黑白二值; 默认不开, 与 scan2 并列可选')
        self.chk_bw.stateChanged.connect(self.run_pipeline)
        for w in (self.btn_open,
                  self.chk_scan2, self.lbl_wt, self.spin_wt,
                  self.chk_bw, self.chk_warp, self.chk_scan3,
                  self.lbl_parts, self.spin_parts, self.btn_pipe):
            bar1.addWidget(w)
        bar1.addStretch(1)
        vbox.addLayout(bar1)


        # ---- 工具栏 2: 笔刷 ----
        bar2 = QHBoxLayout()
        self.btn_keep = QPushButton('绿笔=保留(G)')
        self.btn_keep.clicked.connect(lambda: self.set_tool('keep'))
        self.btn_red = QPushButton('红笔=擦除(R)')
        self.btn_red.clicked.connect(lambda: self.set_tool('erase'))
        self.btn_rub = QPushButton('橡皮(E)')
        self.btn_rub.clicked.connect(lambda: self.set_tool('rubber'))
        self.sld_brush = QSlider(Qt.Horizontal)
        self.sld_brush.setRange(2, 100)
        self.sld_brush.setValue(self.brush)
        self.sld_brush.setFixedWidth(160)
        self.sld_brush.valueChanged.connect(lambda v: setattr(self, 'brush', v))
        self.btn_apply = QPushButton('执行效果')
        self.btn_apply.setStyleSheet('background:#f99; font-weight:bold;')
        self.btn_apply.setToolTip('绿笔区域恢复成原图, 红笔区域推白擦掉')
        self.btn_apply.clicked.connect(self.apply_all)
        self.btn_undo = QPushButton('撤销(Ctrl+Z)')
        self.btn_undo.clicked.connect(self.pop_undo)
        self.btn_clear = QPushButton('清空标注')
        self.btn_clear.clicked.connect(self.clear_marks)
        self.btn_cmp = QPushButton('按住看擦除前（Shift）')
        self.btn_cmp.pressed.connect(lambda: self.set_show_pre(True))
        self.btn_cmp.released.connect(lambda: self.set_show_pre(False))
        for w in (self.btn_keep, self.btn_red, self.btn_rub, QLabel('笔刷:'),
                  self.sld_brush, self.btn_apply,
                  self.btn_undo, self.btn_clear, self.btn_cmp):
            bar2.addWidget(w)
        bar2.addStretch(1)
        vbox.addLayout(bar2)

        # ---- 工具栏 3: 保存 ----
        bar3 = QHBoxLayout()
        self.btn_save = QPushButton('保存结果')
        self.btn_save.setStyleSheet('background:#64b5f6; font-weight:bold;')  # 蓝色
        self.btn_save.clicked.connect(self.save_result)
        bar3.addWidget(self.btn_save)
        bar3.addStretch(1)
        vbox.addLayout(bar3)

        # ---- 中间: 左原图 右画布 ----
        row = QHBoxLayout()
        self.lbl_src = QLabel('原图参考')
        self.lbl_src.setAlignment(Qt.AlignCenter)
        self.lbl_src.setStyleSheet('border:1px solid #999; background:#f2f2f2;')
        self.lbl_src.setMinimumSize(100, 100)
        self.canvas = Canvas(self)
        row.addWidget(self.lbl_src, 1)
        row.addWidget(self.canvas, 2)
        vbox.addLayout(row, 1)

        # ---- 状态栏 ----
        self.lbl_status = QLabel('  等待图片... (滚轮缩放 / 右键平移 / Shift看擦除前 / G,R,E 切笔)')
        vbox.addWidget(self.lbl_status)

        self.set_tool('keep')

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
                self.files = [p]
                self.fidx = 0
                self.load_file(p)
                return

    # ---------- 载入 ----------
    def choose_file(self):
        p, _ = QFileDialog.getOpenFileName(self, '选择图片', '',
                                           '图片 (*.jpg *.jpeg *.png *.bmp)')
        if p:
            self.files = [p]
            self.fidx = 0
            self.load_file(p)

    def load_file(self, path):
        img = imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, '错误', '读取失败: ' + path)
            return
        self.raw = img
        self.src_path = path
        self.lbl_src.setPixmap(cv_to_qpix(img).scaled(
            self.lbl_src.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.run_pipeline()

    # ---------- 流水线(后台) ----------
    def run_pipeline(self):
        if self.raw is None:
            return
        raw = self.raw.copy()
        use_s2 = self.chk_scan2.isChecked()
        use_warp = self.chk_warp.isChecked()
        use_s3 = self.chk_scan3.isChecked()
        use_bw = self.chk_bw.isChecked()

        def job():
            if self.eraser is None:
                self.eraser = Eraser()      # 首次才加载模型
            img = raw
            if use_s2:
                img = scan2(img, warp=use_warp, camscanner=True,
                            white_thr=self.spin_wt.value())
            if use_bw:
                # 强制黑白二值(scan.py): 与 scan2 并列, 勾上才生效
                img = do_scan(img, do_bin=True)
                if img.ndim == 2:                 # scan 返回灰度图, 转回 3 通道
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            pre = img
            # scan2 之后用 part_jion 分份擦除(代替直接整图 erase_full):
            # 按高度平分成 n 份 -> 逐份擦 -> 羽化拼回, 份数=1 时等价于整图直接擦
            erased = process_parts(img, self.eraser,
                                   n_parts=self.spin_parts.value(), overlap=128)
            final = scan3(erased, warp=False) if use_s3 else erased
            return pre, final

        self.lbl_status.setText('  流水线运行中(模型推理需要几秒)...')
        self.worker = Worker(job)
        self.worker.finished.connect(self.on_pipeline_done)
        self.worker.start()

    def on_pipeline_done(self, res):
        tag, val = res
        if tag == 'error':
            QMessageBox.critical(self, '流水线失败', val)
            self.lbl_status.setText('  流水线失败')
            return
        self.pre, self.final = val
        self.result = self.final.copy()
        h, w = self.final.shape[:2]
        self.mask_keep = np.zeros((h, w), np.uint8)
        self.mask_erase = np.zeros((h, w), np.uint8)
        self.undo_stack = []
        self.canvas.pix_pre = cv_to_qpix(self.pre)
        self.rebuild_display()
        self.canvas.fit()
        self.lbl_status.setText('  流水线完成: %dx%d, 可以开始标注' % (w, h))

    # ---------- 标注 ----------
    def set_tool(self, t):
        self.tool = t
        for b, k in ((self.btn_keep, 'keep'), (self.btn_red, 'erase'), (self.btn_rub, 'rubber')):
            b.setStyleSheet('background:#9f9;' if k == t else '')
        self.update_status()

    def brush_delta(self, d):
        self.sld_brush.setValue(self.sld_brush.value() + d)

    def set_show_pre(self, v):
        self.show_pre = v
        self.canvas.update()

    def push_undo(self):
        self.undo_stack.append((self.result.copy(), self.mask_keep.copy(),
                                self.mask_erase.copy()))
        if len(self.undo_stack) > 20:
            self.undo_stack.pop(0)

    def pop_undo(self):
        if not self.undo_stack:
            return
        self.result, self.mask_keep, self.mask_erase = self.undo_stack.pop()
        self.rebuild_display()

    def clear_marks(self):
        if self.result is None:
            return
        self.push_undo()
        self.result = self.final.copy()
        self.mask_keep[:] = 0
        self.mask_erase[:] = 0
        self.rebuild_display()

    def stroke(self, p0, p1):
        """只在掩码上画一笔, 不立即改图; 点'执行效果'统一应用"""
        if self.result is None:
            return
        r = self.brush
        if self.tool == 'keep':
            cv2.line(self.mask_keep, p0, p1, 1, thickness=r * 2)
            self.rebuild_display()
        elif self.tool == 'erase':
            cv2.line(self.mask_erase, p0, p1, 1, thickness=r * 2)
            self.rebuild_display()
        else:  # 橡皮: 擦掉画错的标注
            cv2.line(self.mask_keep, p0, p1, 0, thickness=r * 2)
            cv2.line(self.mask_erase, p0, p1, 0, thickness=r * 2)
            self.rebuild_display()

    def on_stroke_end(self):
        self.stroke_bbox = None

    def apply_all(self):
        """执行效果: 绿笔区域恢复成擦除前的原图, 红笔区域推白擦掉, 然后清掉标注"""
        try:
            if self.result is None:
                self.lbl_status.setText('  还没有结果图')
                return
            nk = int(self.mask_keep.sum())
            nr = int(self.mask_erase.sum())
            if nk == 0 and nr == 0:
                self.lbl_status.setText('  没有标注, 无需执行')
                return
            self.push_undo()

            # 1) 绿笔: 从擦除前的图(pre)拷回 -> 保留原图
            if nk > 0:
                mk = self.mask_keep > 0
                self.result[mk] = self.pre[mk]

            # 2) 红笔: 对标注区域强制推成纯白
            if nr > 0:
                ys, xs = np.where(self.mask_erase > 0)
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                m = self.mask_erase[y0:y1, x0:x1].copy()
                region = self.result[y0:y1, x0:x1]
                # 先把整块(含红区周围)轻轻提亮, 避免白块边缘出现深色晕边
                region[:] = ghost_clean(region, white_thr=200, gamma=0.8)
                # 强制: 红笔标注的像素直接变纯白
                region[m > 0] = 255

            # 3) 清掉所有标注, 显示最终效果
            self.mask_keep[:] = 0
            self.mask_erase[:] = 0
            self.rebuild_display()
            self.lbl_status.setText('  已执行: 绿保留 %d 处, 红推白 %d 处' % (nk, nr))
        except Exception as e:
            import traceback
            QMessageBox.critical(self, '执行效果失败', str(e) + '\n\n' + traceback.format_exc())

    def rebuild_display(self):
        """结果图 + 半透明绿/红标注层 -> 画布"""
        if self.result is None:
            return
        disp = self.result.copy()
        overlay = np.zeros_like(disp)
        overlay[self.mask_keep > 0] = (0, 255, 0)
        overlay[self.mask_erase > 0] = (0, 0, 255)
        mask_any = ((self.mask_keep > 0) | (self.mask_erase > 0))
        disp = np.where(mask_any[:, :, None],
                        (disp.astype(np.float32) * 0.6 + overlay * 0.4).astype(np.uint8),
                        disp)
        self.canvas.pix = cv_to_qpix(disp)
        self.canvas.update()

    # ---------- 保存 ----------
    def save_result(self):
        if self.result is None:
            return
        out_dir = os.path.join(ROOT, 'bin', 'bin-out')
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.src_path))[0]
        default = os.path.join(out_dir, stem + '_fixed.jpg')
        p, _ = QFileDialog.getSaveFileName(self, '保存结果', default,
                                           'JPG (*.jpg);;PNG (*.png)')
        if not p:
            return
        if not imwrite_unicode(p, self.result):
            QMessageBox.warning(self, '错误', '保存失败')
            return
        self.lbl_status.setText('  已保存: ' + p)

    # ---------- 状态 ----------
    def update_status(self, pt=None):
        if self.result is None:
            return
        h, w = self.result.shape[:2]
        s = '  缩放 %.0f%%  笔刷 %d  工具 %s' % (
            self.canvas.zoom * 100, self.brush,
            {'keep': '绿笔保留', 'erase': '红笔重擦', 'rubber': '橡皮'}[self.tool])
        if pt:
            x, y = pt
            if 0 <= x < w and 0 <= y < h:
                s += '  坐标 (%d,%d)' % (x, y)
        self.lbl_status.setText(s)


def _merge_bbox(old, new, w, h):
    x0, y0, x1, y1 = new
    # 先归一化坐标顺序(防止从右下往左上拖时 x1<x0 导致空框)
    lo_x, hi_x = min(x0, x1), max(x0, x1)
    lo_y, hi_y = min(y0, y1), max(y0, y1)
    lo_x, lo_y = max(0, lo_x), max(0, lo_y)
    hi_x, hi_y = min(w, hi_x), min(h, hi_y)
    if old is None:
        return (lo_x, lo_y, hi_x, hi_y)
    return (min(old[0], lo_x), min(old[1], lo_y), max(old[2], hi_x), max(old[3], hi_y))


if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    w.raise_()            # 弹到最前, 避免被别的窗口挡住看不到
    w.activateWindow()    # 激活并获得焦点
    sys.exit(app.exec_())
