# -*- coding: utf-8 -*-
"""试卷切页桌面界面（PyQt5 版，风格对齐手写擦除工具）
启动: py -3.11 split_qt.py   （或 python split_qt.py，两环境均有 PyQt5）
模式1: 切两页（split_2 的 split_pages，列投影找中缝，恒切两块）
模式2: 切四页（split4_demo，row/grid，需人工指定排布）
只做切页，不做题目识别分块；处理只预览，点"另存为一张长图"或"保存多张图片"选目录后才落盘。
"""
import sys
import threading
import traceback
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE / 'libs'))
sys.path.insert(0, str(BASE))

import cv2
from PyQt5.QtCore import Qt, QObject, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
    QPushButton, QComboBox, QListWidget, QSplitter, QScrollArea,
    QFileDialog, QStatusBar, QMessageBox, QFrame, QCheckBox)

from split_2 import imread_cn, imwrite_cn, deskew, split_pages
from cut_bumf import cut_and_trim, pad_to_width, stitch_long   # 裁切+拼接逻辑全在 cut_bumf
from split4_demo import split_row4, split_grid4
from scan import scan2   # 扫描预处理: 透视摆正 + 彩色背景归一化(灰底拉白, 保留笔迹颜色)

OUT = BASE / 'output_ui_qt'


def bgr2pixmap(img, max_w=1400):
    """BGR ndarray → QPixmap（缩放到显示宽度）"""
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    q = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
               3 * rgb.shape[1], QImage.Format_RGB888)
    return QPixmap.fromImage(q.copy())


class Signals(QObject):
    """跨线程信号：worker 线程只负责发，GUI 线程负责收"""
    status = pyqtSignal(str)
    result = pyqtSignal(str, object)        # caption, ndarray or None
    done = pyqtSignal(bool, str, object)    # ok, message, save_items[(relpath, img)]


class Worker(QObject):
    def __init__(self, files, mode, layout, sig, scan=False):
        super().__init__()
        self.files, self.mode, self.layout = files, mode, layout
        self.scan = scan
        self.sig = sig

    def run(self):
        """只算不存：结果攒在 save_items，由 GUI 点"保存结果"统一落盘"""
        try:
            save_items = []
            for fi, fp in enumerate(self.files):
                stem = Path(fp).stem
                self.sig.status.emit(f'[{fi + 1}/{len(self.files)}] {stem}')
                img = imread_cn(fp)
                if img is None:
                    self.sig.result.emit(f'!! 读不到: {stem}', None)
                    continue
                if self.scan:             # 扫描预处理: 实拍照片 -> 扫描件风格
                    self.sig.status.emit(f'[{fi + 1}/{len(self.files)}] {stem} 扫描预处理中...')
                    img = scan2(img, camscanner=True)  # 透视摆正+灰底拉白+扫描王增强(推白/压黑/对比/锐化)
                img = deskew(img)          # 整幅先纠偏（中缝/纸缝才会横平竖直）
                if self.mode == 'cv':
                    pages = [cut_and_trim(p) for p in split_pages(img)]
                    tags = ['左', '右'] if len(pages) == 2 else ['单页']
                    for tag, page in zip(tags, pages):
                        save_items.append((f'{stem}/{tag}.jpg', page))
                        self.sig.result.emit(f'{stem}  {tag}（切两页）', page)
                else:
                    pages = split_row4(img) if self.layout == 'row' else split_grid4(img)
                    pages = [cut_and_trim(p) for p in pages]
                    for i, page in enumerate(pages):
                        save_items.append((f'{stem}/P{i + 1}.jpg', page))
                        self.sig.result.emit(f'{stem}  P{i + 1}（四页切分）', page)
            self.sig.done.emit(True, f'处理完成，共 {len(save_items)} 个文件待保存', save_items)
        except Exception:
            self.sig.done.emit(False, '处理出错:\n' + traceback.format_exc(), [])


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('试卷切页 Demo（模型 + 规则，本地离线）')
        self.resize(1600, 1000)   # 未最大化时的默认尺寸
        self.setAcceptDrops(True)     # 支持把图片文件直接拖入窗口载入
        self.files = []
        self.busy = False
        self.save_items = []        # [(relpath, ndarray)] 待保存结果
        self._items = []            # 预览区各页缩放图（未补白），供基准变宽时重刷
        self._views = []            # 预览区各页 QLabel，与 _items 一一对应
        self._max_w = 0             # 当前最宽页基准（补白对齐目标宽度）

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 0)

        # ===== 顶部工具栏（两行，对齐参考风格） =====
        bar1 = QHBoxLayout()
        self.btn_open = QPushButton('载入图片')
        self.btn_open.clicked.connect(self.add_files)
        self.btn_dir = QPushButton('载入文件夹')
        self.btn_dir.clicked.connect(self.add_folder)
        bar1.addWidget(self.btn_open)
        bar1.addWidget(self.btn_dir)
        bar1.addSpacing(12)
        bar1.addWidget(QLabel('模式:'))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(['切两页', '切四页'])
        self.cmb_mode.currentIndexChanged.connect(self._on_mode)
        bar1.addWidget(self.cmb_mode)
        bar1.addWidget(QLabel('四页排布:'))
        self.cmb_layout = QComboBox()
        self.cmb_layout.addItems(['row（竖四页横排）', 'grid（2x2）'])
        bar1.addWidget(self.cmb_layout)
        bar1.addSpacing(12)
        self.chk_scan = QCheckBox('先扫描预处理')
        self.chk_scan.setChecked(True)
        self.chk_scan.setToolTip('切页前先跑 scan2: 透视摆正 + 灰底拉白(保留笔迹颜色),\n'
                                 '把手机实拍照片处理成扫描件风格, OCR 和框题更稳')
        bar1.addWidget(self.chk_scan)
        bar1.addStretch(1)
        self.btn_run = QPushButton('开 始 处 理')
        self.btn_run.setStyleSheet(
            'background:#f66;color:#fff;font-weight:bold;padding:4px 16px;')
        self.btn_run.clicked.connect(self.start)
        bar1.addWidget(self.btn_run)
        self.btn_long = QPushButton('另存为一张长图')   # 保存选项1：各页首尾相连拼成长图
        self.btn_long.setEnabled(False)                # 处理完成前先禁用
        self.btn_long.setStyleSheet(
            'background:#68a;color:#fff;font-weight:bold;padding:4px 16px;')
        self.btn_long.clicked.connect(self.save_long_image)
        bar1.addWidget(self.btn_long)
        self.btn_save = QPushButton('保存多张图片')     # 保存选项2：逐页分开落盘（原逻辑）
        self.btn_save.setEnabled(False)                # 处理完成前先禁用
        self.btn_save.setStyleSheet(
            'background:#6a6;color:#fff;font-weight:bold;padding:4px 16px;')
        self.btn_save.clicked.connect(self.save_results)
        bar1.addWidget(self.btn_save)
        root.addLayout(bar1)

        # ===== 中部：左图片列表 | 右结果画布 =====
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QLabel('图片列表:'))
        self.lst = QListWidget()
        self.lst.setMinimumWidth(260)
        lv.addWidget(self.lst)
        btn_rm = QPushButton('移除选中')
        btn_rm.clicked.connect(self.remove_selected)
        btn_clr = QPushButton('清空列表')
        btn_clr.clicked.connect(self.clear_files)
        lv.addWidget(btn_rm)
        lv.addWidget(btn_clr)
        split.addWidget(left)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.canvas = QWidget()
        self.canvas.setStyleSheet('background:#262626;')
        self.cv_lay = QVBoxLayout(self.canvas)
        self.cv_lay.setAlignment(Qt.AlignTop)   # 结果从顶部开始排列
        self.cv_lay.setSpacing(0)               # 图片之间零间隙，直接粘贴在一起
        self.cv_lay.setContentsMargins(0, 0, 0, 0)  # 去掉四周默认边距
        self.hint = QLabel('等待载入图片...（滚轮缩放结果 / 拖动滚动条）')
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setStyleSheet('color:#999;background:transparent;')
        self.cv_lay.addWidget(self.hint)
        self.scroll.setWidget(self.canvas)
        split.addWidget(self.scroll)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 860])   # 左右约 3:7，对齐手写擦除工具的布局比例
        root.addWidget(split, 1)

        # ===== 底部状态栏 =====
        self.sb = QStatusBar()
        self.setStatusBar(self.sb)
        self.sb.showMessage('就绪  |  可拖图片入窗  左=图片列表  右=切页结果  处理完可选"另存为一张长图"或"保存多张图片"')

        self.sig = Signals()
        self.sig.status.connect(lambda s: self.sb.showMessage(s))
        self.sig.result.connect(self.show_result)
        self.sig.done.connect(self.on_done)
        self._on_mode(0)

    # ---------- 控件回调 ----------
    def _on_mode(self, _=None):
        s4 = self.cmb_mode.currentIndex() == 1
        self.cmb_layout.setEnabled(s4)

    # ---------- 拖拽载入 ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        n = 0
        for url in e.mimeData().urls():
            p = url.toLocalFile()
            if Path(p).suffix.lower() in ('.jpg', '.jpeg', '.png'):
                self._add_one(p)
                n += 1
        if n:
            self.sb.showMessage(f'拖入 {n} 张图片（重复的自动跳过）')

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, '选择试卷图片', str(BASE.parent / 'test paper'),
            '图片 (*.jpg *.jpeg *.png)')
        for p in paths:
            self._add_one(p)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, '选择试卷文件夹',
                                             str(BASE.parent / 'test paper'))
        if d:
            for p in sorted(Path(d).glob('*.jpg')) + sorted(Path(d).glob('*.png')):
                self._add_one(str(p))

    def _add_one(self, p):
        if p not in self.files:
            self.files.append(p)
            self.lst.addItem(Path(p).name)

    def remove_selected(self):
        for it in self.lst.selectedItems():
            self.files.pop(self.lst.row(it))
            self.lst.takeItem(self.lst.row(it))

    def clear_files(self):
        self.files.clear()
        self.lst.clear()

    def start(self):
        if self.busy:
            return
        if not self.files:
            QMessageBox.information(self, '提示', '请先载入图片')
            return
        self.busy = True
        self.btn_run.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_long.setEnabled(False)
        self.save_items = []
        # 清结果区：页图 QLabel 实际挂在 canvas 下（addWidget 会重设父级），
        # 必须遍历 canvas.children() 才能全部找到，否则旧图残留成底图
        for child in self.canvas.children():          # 遍历画布下所有子对象
            if isinstance(child, QWidget) and child is not self.hint:
                child.setParent(None)                 # 立即脱离父级并隐藏，杜绝残影
                child.deleteLater()                   # 交回事件循环安全释放
        while self.cv_lay.count():                    # 清掉布局中剩余的项引用
            item = self.cv_lay.takeAt(0)              # 取出一个布局项
            if item.widget():                         # 项里若还挂有控件
                item.widget().setParent(None)         # 同样立即摘除隐藏
        self._items.clear()         # 清预览页缓存
        self._views.clear()         # 清预览标签引用
        self._max_w = 0             # 重置补白基准宽度
        self.cv_lay.addWidget(self.hint)
        self.hint.setText('处理中...')
        self.hint.show()
        w = Worker(list(self.files),
                   's4' if self.cmb_mode.currentIndex() == 1 else 'cv',
                   'row' if self.cmb_layout.currentIndex() == 0 else 'grid',
                   self.sig, scan=self.chk_scan.isChecked())
        self._thread = threading.Thread(target=w.run, daemon=True)
        self._thread.start()

    # ---------- 信号处理（GUI线程） ----------
    def show_result(self, caption, img):
        """结果展示：无标题文字；每页按最宽页为基准右侧补白，
        使所有页等宽、上下无缝拼接，整体看起来就是一整张长图"""
        self.hint.hide()                      # 隐藏"等待/处理中"提示
        if img is None:                       # 只有出错（读不到图）时才显示红字提示
            lab = QLabel(caption)
            lab.setStyleSheet('color:#e06060;font-weight:bold;background:transparent;'
                              'font-family:Consolas;')
            self.cv_lay.addWidget(lab)
            return
        h, w = img.shape[:2]                  # 原图高宽
        if w > 1400:                          # 预览统一降采样到宽1400以内
            img = cv2.resize(img, (1400, int(h * 1400 / w)))
        grew = img.shape[1] > self._max_w     # 本页是否刷新出更宽的基准
        self._max_w = max(self._max_w, img.shape[1])  # 更新最宽页基准
        self._items.append(img)               # 存本页缩放图（未补白），供基准变化时重刷
        view = QLabel()                       # 每页一个纯图片标签，无任何文字
        view.setScaledContents(False)         # 按原始缩放尺寸显示，不拉伸变形
        self.cv_lay.addWidget(view, 0, Qt.AlignHCenter)  # 水平居中，上下零间隙拼接
        self._views.append(view)              # 记录标签，便于基准变宽后回头刷新
        if grew:                              # 基准变宽：之前所有页都要重新补白对齐
            for im, vw in zip(self._items, self._views):
                vw.setPixmap(bgr2pixmap(pad_to_width(im, self._max_w)))
        else:                                 # 常规情况：本页补白后直接显示
            view.setPixmap(bgr2pixmap(pad_to_width(img, self._max_w)))

    def on_done(self, ok, msg, items):
        self.busy = False
        self.btn_run.setEnabled(True)
        self.save_items = items or []
        self.btn_save.setEnabled(bool(self.save_items))
        self.btn_long.setEnabled(bool(self.save_items))   # 长图按钮同步启用
        self.sb.showMessage(msg)
        if not ok:
            QMessageBox.critical(self, '错误', msg)

    def save_results(self):
        """弹原生目录选择框，把全部结果（按图片分子文件夹）写入所选目录，
        逐个校验真实落盘后才报成功，弹窗里显示完整路径"""
        if not self.save_items:
            return
        d = QFileDialog.getExistingDirectory(self, '选择保存目录', str(BASE.parent))
        if not d:
            return
        root = Path(d)
        ok_n, fails = 0, []
        for rel, img in self.save_items:
            p = root / rel
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                if imwrite_cn(str(p), img):
                    ok_n += 1
                else:
                    fails.append(f'{rel}（编码/写盘失败）')
            except Exception as e:
                fails.append(f'{rel}（{e}）')
        if fails:
            QMessageBox.warning(self, '部分未保存',
                                f'{ok_n} 个成功，{len(fails)} 个失败：\n'
                                + '\n'.join(fails[:10]))
        else:
            QMessageBox.information(
                self, '保存完成',
                f'{ok_n} 个文件已写入：\n{root}\n\n'
                f'（每张图的结果放在以图片名命名的子文件夹里）')
        self.sb.showMessage(f'已保存 {ok_n}/{len(self.save_items)} 个文件到 {root}')

    def save_long_image(self):
        """保存选项1：把每份试卷切出的各页按顺序首尾相连拼成一张长图，
        宽度不足统一补白对齐，弹目录选择框后落盘（多份试卷则各出一张长图）"""
        if not self.save_items:                # 还没处理出结果就直接忽略
            return
        d = QFileDialog.getExistingDirectory(self, '选择长图保存目录', str(BASE.parent))
        if not d:                              # 用户取消目录选择则不保存
            return
        root = Path(d)                         # 目标目录
        groups, order = {}, []                 # groups: {试卷名: [页图...]}；order: 保持试卷先后顺序
        for rel, img in self.save_items:       # rel 形如 '试卷名/左.jpg'，取第一段作分组键
            stem = rel.split('/')[0]           # 同一份试卷的所有页归到同一组
            if stem not in groups:             # 首次出现该试卷：建组并记录顺序
                groups[stem] = []
                order.append(stem)
            groups[stem].append(img)           # 按处理顺序追加页图，保证首尾相连次序正确
        ok_n, fails = 0, []                    # 成功计数与失败明细
        for stem in order:                     # 逐份试卷拼一张长图
            long_img = stitch_long(groups[stem])  # 拼接逻辑在 cut_bumf：最宽页为基准补白首尾相连
            p = root / f'{stem}_长图.jpg'      # 输出文件名：试卷名_长图.jpg
            try:
                if imwrite_cn(str(p), long_img):  # 中文路径安全写盘
                    ok_n += 1                  # 写成功计数
                else:
                    fails.append(f'{stem}（编码/写盘失败）')
            except Exception as e:             # 目录不可写等异常
                fails.append(f'{stem}（{e}）')
        if fails:                              # 有失败则弹窗列明细
            QMessageBox.warning(self, '部分未保存',
                                f'{ok_n} 张成功，{len(fails)} 张失败：\n'
                                + '\n'.join(fails[:10]))
        else:                                  # 全部成功提示保存位置
            QMessageBox.information(
                self, '保存完成',
                f'{ok_n} 张长图已写入：\n{root}\n\n'
                f'（每份试卷的各页已首尾相连拼成一张长图）')
        self.sb.showMessage(f'已保存 {ok_n}/{len(order)} 张长图到 {root}')


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont('Microsoft YaHei', 9))
    win = MainWindow()
    win.showMaximized()     # 启动即最大化窗口
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
