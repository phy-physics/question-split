# -*- coding: utf-8 -*-
"""试卷框选工具·可编辑版 (Qt界面, 纯本地传统管线, 无大模型)

在 add_frame2_qt 全部功能(选图/题型/进度/日志/预览/打开输出)之外,
处理完成后框线以"数据"形式叠加在原图上显示, 支持手动微调:
  拖动框线   : 鼠标靠近分界线变↕光标, 按住上下拖即可移动(相邻两框共享该边)
  加框按钮   : 按下进入加框模式(十字光标), 在图上点击处补一条分界线, 再按退出
  保存修改   : 把当前框线按原图分辨率画回图片, 存到输出路径
题型(下拉切换, 决定跑哪套算法):
  自动识别   -> 按字母占比判定后走下面两套之一
  选择题   -> add_frame2.process   : 颜色清洗->RapidOCR分条带->题号序列校验
                                      ->墨迹谷底定界->画黑框
  英语大题 -> Eng_frame.process_eng: 判定英语卷->找"第X节/部分"与A-G篇章标记
                                      ->按节/篇章分段->画红框
两套算法都只在 --pipeline 子进程内 import 运行(主进程不碰OCR, 规避DLL冲突);
子进程完成后额外回传 "BDS y1,y2,..." 框顶列表供界面编辑。
依赖: PyQt5  numpy  opencv-python  pillow>=9.1  rapidocr-onnxruntime
运行: python output_qt.py
"""
import sys
import os
import traceback


def _build_meta(res, kind):
    """子进程->GUI 的框元数据(按框切割出图+题目CSV用).

    boxes: 每个算法框 {top, num(识别到的题号, 无则None), text(框内OCR文本)}
    big:   每个大题区 {y0(红框顶), text(标题+指导语, 到本区第一个小题框为止)}
    仅在 --pipeline 子进程内调用, 不拖慢GUI主进程。"""
    import re as _re
    seen = res.get('seen') or []
    tops = res.get('tops') or []
    stems = res.get('stems') or []
    H = res.get('H') or 0

    def text_of(y0, y1):
        ls = sorted([l for l in seen if y0 <= l[0] < y1],
                    key=lambda x: (x[0], x[2]))
        return ' '.join(l[3].strip() for l in ls).strip()

    boxes = []
    for k, t0 in enumerate(tops):
        t1 = tops[k + 1] if k + 1 < len(tops) else H
        # 框内第一道"题号行": 框顶线常落在题号行留白内部(顶边比题号行还低),
        # 只按框顶取文本会漏掉题号行本身 -> 题号/内容都改以题号行为起点
        # (实测104340: 5个框因此丢了题号只能命名成"框N"; 大题标题行混入
        #  第一个小题框也有同样效果, 以题号行起可一并剔除)
        st = [s for s in stems if t0 - 40 <= s[0] < t1]
        if st:
            m = _re.match(r'^.{0,3}?(\d{1,3})\s*[\.．、]', st[0][2])
            num = int(m.group(1)) if m else None
            txt = text_of(st[0][0], t1)
        else:
            num, txt = None, text_of(t0, t1)
        boxes.append({'top': int(t0), 'num': num, 'text': txt})
    big = []
    if kind == 'mcq':
        sds = res.get('sds') or []
        for i, y0 in enumerate(sds):
            y1 = sds[i + 1] if i + 1 < len(sds) else H
            # 大题列只写标题行(区内第一条OCR行, 如"一、复习巩固"),
            # 不带指导语/题目内容; 去掉OCR残留的尾点顿号;
            # 若首行已是"1."式题号行(标题漏检), 宁可留空也不写题干
            ls = sorted([l for l in seen if y0 <= l[0] < y1],
                        key=lambda x: (x[0], x[2]))
            title = ''
            if ls and not _re.match(r'^\s*\d{1,3}\s*[\.．、]', ls[0][3]):
                title = ls[0][3].strip().rstrip('·．.、,， 　')
            big.append({'y0': int(y0), 'text': title})
    return {'kind': kind, 'H': int(H), 'boxes': boxes, 'big': big}


def _fatal(msg):
    """依赖缺失或崩溃时: 打印+写日志+暂停, 避免双击运行闪退看不到原因."""
    logp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'output_qt_error.log')
    try:
        with open(logp, 'w', encoding='utf-8') as f:
            f.write(msg)
    except OSError:
        logp = '(日志写入失败)'
    print(msg)
    print(f'\n错误已记录到: {logp}')
    print(f'当前解释器: {sys.executable}')
    print('请用安装了依赖的 Python 运行, 或双击"启动框选工具.bat"')
    try:
        input('按回车键退出...')
    except EOFError:
        pass
    sys.exit(1)


try:
    from PyQt5.QtCore import (Qt, QProcess, QProcessEnvironment, QRect,
                              QTimer, pyqtSignal)
    from PyQt5.QtGui import QFont, QPixmap, QColor, QPen, QPainter
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
        QLabel, QLineEdit, QPushButton, QFileDialog, QProgressBar,
        QPlainTextEdit, QScrollArea, QFormLayout, QMessageBox, QComboBox,
    )
except ImportError:
    _fatal(traceback.format_exc())


# ---------------- 算法 ----------------
# 核心算法(清洗/OCR/题号/定界/画框)全部在 add_frame2.py, 本文件不内嵌;
# 子进程 --pipeline 模式运行时 from add_frame2 import process 调用。


# ---------------- 后台线程 ----------------

SCRIPT_PATH = os.path.abspath(__file__)
# 本工具目录布局(本脚本在 question-split\ 根下):
#   frame\  算法(add_frame2/Eng_frame)与历史输出  |  split\  预处理切分模块
#   handwriting\pmrnet2 - 3\  字迹消除
TOOL_DIR = os.path.join(os.path.dirname(SCRIPT_PATH), 'frame')
# 默认输出目录: frame\output (原 default\output 随文件夹一起改名, 老结果不搬家)
OUTPUT_DIR = os.path.join(TOOL_DIR, 'output')
# 手写字迹消除(PmrNet): handwriting\pmrnet2 - 3\erase_batch.py
# = annotate_gui 同款流水线(分份滑窗擦除 -> scan3清残影), 省去 scan2 与人工标注
HAND_DIR = os.path.join(os.path.dirname(SCRIPT_PATH),
                        'handwriting', 'pmrnet2 - 3')
HAND_BATCH = os.path.join(HAND_DIR, 'erase_batch.py')

# 候选解释器: 优先当前GUI自身, 再尝试本机已知的 Anaconda
_PY_CANDIDATES = [sys.executable,
                  r'D:\Software\pytorch\Anaconda3\python.exe']
_picked_python = None
_probed = set()


def _child_env(exe, utf8_io=False):
    """为子进程构造干净环境: 清除venv污染, 让目标解释器优先解析自身DLL."""
    env = QProcessEnvironment.systemEnvironment()
    for k in ('VIRTUAL_ENV', 'PYTHONHOME', 'PYTHONPATH'):
        env.remove(k)
    d = os.path.dirname(exe)
    parts = [d, os.path.join(d, 'Library', 'bin'),
             os.path.join(d, 'DLLs'), os.path.join(d, 'Scripts')]
    old = env.value('PATH')
    if old:
        parts.append(old)
    env.insert('PATH', os.pathsep.join(parts))
    if utf8_io:
        env.insert('PYTHONIOENCODING', 'utf-8')
    return env


def _pick_python(log=print):
    """逐个探测哪个Python能正常 import rapidocr_onnxruntime(不段错误)."""
    global _picked_python
    if _picked_python:
        return _picked_python
    for exe in _PY_CANDIDATES:
        if not exe or not os.path.isfile(exe):
            continue
        key = os.path.normcase(os.path.abspath(exe))
        if key in _probed:
            continue
        _probed.add(key)
        p = QProcess()
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.setProcessEnvironment(_child_env(exe))
        # selftest: 以与子进程完全相同的导入环境(PyQt5已加载)再导OCR
        p.start(exe, ['-u', SCRIPT_PATH, '--selftest'])
        ok = False
        if p.waitForStarted(8000):
            ok = (p.waitForFinished(90000)
                  and p.exitStatus() == QProcess.NormalExit
                  and p.exitCode() == 0)
            if not p.state() == QProcess.NotRunning:
                p.kill()
        log(f'探测解释器 {"OK" if ok else "不可用"}: {exe}')
        if ok:
            _picked_python = exe
            return exe
    return None


# 候选带 torch 的解释器(handwriting 环境): 本机实测 3.11 装了 CPU torch
_TORCH_CANDIDATES = [
    r'C:\Users\PHY\AppData\Local\Programs\Python\Python311\python.exe',
    r'D:\Software\python\python.exe',
    sys.executable]
_picked_torch_py = None


def _pick_torch_python(log=print):
    """探测哪个 Python 能 import torch (字迹消除子进程用, 与OCR环境分开)."""
    global _picked_torch_py
    if _picked_torch_py:
        return _picked_torch_py
    for exe in _TORCH_CANDIDATES:
        if not exe or not os.path.isfile(exe):
            continue
        p = QProcess()
        p.setProcessChannelMode(QProcess.MergedChannels)
        p.setProcessEnvironment(_child_env(exe))
        p.start(exe, ['-c', 'import torch'])
        ok = (p.waitForStarted(8000) and p.waitForFinished(60000)
              and p.exitStatus() == QProcess.NormalExit
              and p.exitCode() == 0)
        if not p.state() == QProcess.NotRunning:
            p.kill()
        log(f'探测torch解释器 {"OK" if ok else "不可用"}: {exe}')
        if ok:
            _picked_torch_py = exe
            return exe
    return None


class EraseWorker(QProcess):
    """手写字迹消除子进程: 调 handwriting\\pmrnet2 - 3\\erase_batch.py 对
    切图文件夹里每张 jpg 做 PmrNet 分份擦除 + scan3 清残影,
    输出同名 png 后删掉原 jpg.
    与算法 Worker 一样跑在独立子进程, torch 崩溃不拖垮主窗口."""
    log_sig = pyqtSignal(str)
    done_sig = pyqtSignal(int, str)      # 擦除成功张数, 文件夹
    fail_sig = pyqtSignal(str)

    def __init__(self, folder, parent=None):
        super().__init__(parent)
        self.folder = folder
        self._buf = b''
        self._ok = False
        self.setProcessChannelMode(QProcess.MergedChannels)
        self.setWorkingDirectory(HAND_DIR)
        self.readyReadStandardOutput.connect(self._on_ready)
        self.finished.connect(self._on_finished)

    def start_job(self):
        if not os.path.isfile(HAND_BATCH):
            self.fail_sig.emit('找不到字迹消除脚本: ' + HAND_BATCH)
            return
        exe = _pick_torch_python(self.log_sig.emit)
        if not exe:
            self.fail_sig.emit(
                '本机没有装了 torch 的 Python 环境, 无法消除字迹。\n'
                '请先运行 handwriting\\install_env_all.bat 安装。')
            return
        self.setProcessEnvironment(_child_env(exe, utf8_io=True))
        self.log_sig.emit(f'字迹消除: {self.folder} (分份擦除+scan3清残影, 请稍候)')
        self.start(exe, ['-u', HAND_BATCH, '--input', self.folder])

    def _on_ready(self):
        self._buf += bytes(self.readAllStandardOutput())
        while b'\n' in self._buf:
            raw, self._buf = self._buf.split(b'\n', 1)
            self.log_sig.emit(raw.decode('utf-8', 'replace').rstrip('\r'))

    def _on_finished(self, code, status):
        if self._buf:
            self.log_sig.emit(self._buf.decode('utf-8', 'replace'))
            self._buf = b''
        if status == QProcess.CrashExit or code != 0:
            self.fail_sig.emit(f'字迹消除进程异常退出 (exit={code})')
            return
        # 擦除成功(png与jpg同名) -> 删jpg, 只留干净png
        n = 0
        try:
            import glob as _g
            for jpg in _g.glob(os.path.join(self.folder, '*.jpg')):
                png = os.path.splitext(jpg)[0] + '.png'
                if os.path.isfile(png):
                    try:
                        os.remove(jpg)
                        n += 1
                    except OSError:
                        pass
        except OSError as e:
            self.fail_sig.emit(str(e))
            return
        self.done_sig.emit(n, self.folder)


class Worker(QProcess):
    """算法跑在独立子进程: 即使OCR原生崩溃, 主窗口也不会闪退."""
    log_sig = pyqtSignal(str)
    progress_sig = pyqtSignal(int, int)
    # out, 题数, 框顶y列表, 实际题型, 预处理长图路径(空=未预处理), 框元数据
    done_sig = pyqtSignal(str, int, list, str, str, object)
    fail_sig = pyqtSignal(str)

    def __init__(self, src, out, mode, parent=None, split='none'):
        super().__init__(parent)
        self.src, self.out, self.mode = src, out, mode
        self.split = split        # none/two/row4/grid4 预处理切分方式
        self._buf = b''
        self._n = -1
        self._tries = 0
        self._bds = []            # 子进程回传的框顶y(供界面拖动/补线)
        self._meta = None         # 子进程回传的框元数据(按框切割/CSV用)
        self._prep = ''           # 子进程回传的预处理长图路径
        self.kind = mode          # auto 档由"自动识别判定"行改写成 eng/mcq
        self.setProcessChannelMode(QProcess.MergedChannels)
        # 子进程cwd锁在算法目录: 即使有漏网的相对路径也落在 frame\ 下
        self.setWorkingDirectory(TOOL_DIR)
        self.readyReadStandardOutput.connect(self._on_ready)
        self.finished.connect(self._on_finished)
        # 看门狗: 子进程OCR偶发挂死(不崩溃但CPU零增长), 超时未收到任何
        # stdout输出则强杀, 走与崩溃相同的自动重试路径
        self._wd = QTimer(self)
        self._wd.setSingleShot(True)
        self._wd.timeout.connect(self._on_timeout)

    WD_MS = 180_000        # 无任何输出的容忍时限(模型加载+1个条带约90s)

    def _on_timeout(self):
        if self.state() == QProcess.Running:
            self.log_sig.emit('!! 子进程长时间无输出(疑似OCR挂死), 强制结束...')
            self.kill()

    def start_job(self):
        exe = _pick_python(self.log_sig.emit)
        if not exe:
            self.fail_sig.emit(
                '本机没有任何 Python 环境能正常加载 OCR 库。\n'
                '请在能用的环境里执行: pip install rapidocr-onnxruntime')
            return
        self.log_sig.emit(f'使用解释器: {exe}')
        self.setProcessEnvironment(_child_env(exe, utf8_io=True))
        # 参数: --pipeline --mode X --split Y 图1[;图2...] 输出  (srcs在末参out之前)
        self.start(exe,
                   ['-u', SCRIPT_PATH, '--pipeline', '--mode', self.mode,
                    '--split', self.split]
                   + self.src.split(';') + [self.out])
        self._wd.start(self.WD_MS)

    def _on_ready(self):
        self._wd.start(self.WD_MS)         # 收到任何输出即续命
        self._buf += bytes(self.readAllStandardOutput())
        while b'\n' in self._buf:
            raw, self._buf = self._buf.split(b'\n', 1)
            line = raw.decode('utf-8', 'replace').rstrip('\r')
            if line.startswith('PROG '):        # 进度: PROG done/total
                try:
                    a, b = line[5:].split('/')
                    self.progress_sig.emit(int(a), int(b))
                except ValueError:
                    self.log_sig.emit(line)
            elif line.startswith('DONE '):      # 完成: DONE 题数
                try:
                    self._n = int(line[5:])
                except ValueError:
                    pass
            elif line.startswith('BDS '):       # 框顶: BDS y1,y2,...
                try:
                    self._bds = [int(v) for v in line[4:].split(',') if v.strip()]
                except ValueError:
                    pass
            elif line.startswith('PREP '):      # 预处理长图: PREP 路径
                self._prep = line[5:].strip()
            elif line.startswith('META '):      # 框元数据: META <json>
                try:
                    import json
                    self._meta = json.loads(line[5:])
                except ValueError:
                    pass
            elif '自动识别判定' in line:
                self.kind = 'eng' if '英语' in line else 'mcq'
                self.log_sig.emit(line)
            else:
                self.log_sig.emit(line)

    def _on_finished(self, code, status):
        self._wd.stop()
        if self._buf:
            self.log_sig.emit(self._buf.decode('utf-8', 'replace'))
            self._buf = b''
        crashed = (status == QProcess.CrashExit
                   or (code != 0 and self._n < 0))
        # onnxruntime偶发原生崩溃(0xC0000005): 自动重试, 最多2次
        if crashed and self._tries < 2:
            self._tries += 1
            self._n = -1
            self.log_sig.emit(
                f'!! 处理进程崩溃 (exit={code}), 自动重试 '
                f'{self._tries}/2 ...')
            self.progress_sig.emit(0, 1)
            QTimer.singleShot(1500, self.start_job)
            return
        if code == 0 and status == QProcess.NormalExit and self._n >= 0:
            self.done_sig.emit(self.out, self._n, self._bds, self.kind,
                               self._prep, self._meta)
        else:
            self.fail_sig.emit(
                f'处理进程异常退出 (exit={code}, crashed='
                f'{status == QProcess.CrashExit})\n'
                f'已重试 {self._tries} 次仍失败。主窗口未受影响;\n'
                f'可再点一次"开始处理", 或查看崩溃日志。')


# ---------------- 可编辑预览画布 ----------------

class Canvas(QWidget):
    """原图 + 叠加框线的可编辑画布:
      - 鼠标按住某条分界线上下拖动 -> 移动该框线(框线是相邻两框的共享边)
      - "加框"按钮按下后, 在图上点击 -> 在点击处补一条分界线
      - export_pixmap(): 把当前框线画回原图尺寸, 供"保存修改"落盘
      - Ctrl+滚轮: 缩放预览(0.2~8倍, 1倍=适应宽度; 可缩得更小, 缩小后
        图片居中显示; 普通滚轮仍照常滚动页面), 框线拖动/加框坐标换算跟随
    框线绘制与 add_frame2.draw_boxes 对齐: 小题黑线 lw=2, 大题红线 lw=3。"""

    MARGIN = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pm = None
        self._bds = []
        self._color = QColor(0, 0, 0)
        self._lw = 2
        self._drag = -1
        self._add = False
        self._zoom = 1.0          # 滚轮缩放倍数(1=适应宽度)
        self._undo = []           # 操作前边列表快照栈 (Ctrl+Z 逐级回退)
        self.setFocusPolicy(Qt.StrongFocus)   # 接收Ctrl+Z按键
        self.setMinimumHeight(400)

    def set_image(self, pm, bds, kind):
        self._pm = pm
        # 边列表 = 各框顶边 + 最后一框的底边(默认贴图底H-3), 全部可拖动
        self._bds = sorted(int(v) for v in bds) + [pm.height() - 3]
        self._color = QColor(255, 0, 0) if kind == 'eng' else QColor(0, 0, 0)
        self._lw = 3 if kind == 'eng' else 2
        self._drag = -1
        self._undo = []
        self._zoom = 1.0
        self._sync_size()
        self.update()

    def _push_undo(self):
        self._undo.append(list(self._bds))
        if len(self._undo) > 100:
            self._undo.pop(0)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Z and e.modifiers() & Qt.ControlModifier:
            if self._undo:
                self._bds = self._undo.pop()
                self._drag = -1
                self.update()
            e.accept()
            return
        super().keyPressEvent(e)

    def set_add_mode(self, on):
        self._add = bool(on)
        self.setCursor(Qt.CrossCursor if self._add else Qt.ArrowCursor)

    def has_image(self):
        return self._pm is not None

    def bds(self):
        return list(self._bds)

    # ---- 坐标换算 ----

    def _scale(self):
        if self._pm is None:
            return 1.0
        return max(1e-6, self._view_w() / float(self._pm.width()) * self._zoom)

    def _img_y(self, view_y):
        return int((view_y - self.MARGIN) / self._scale())

    def _view_w(self):
        """滚动区视口宽度(widgetResizable下画布未放大时正好填满它)."""
        pa = self.parent()
        w = pa.width() if pa is not None else 0
        if w < 50:
            w = self.width()
        return max(50, w - 2 * self.MARGIN)

    def _sync_size(self):
        """按 适应宽度x缩放倍数 设定画布最小尺寸: 放大后出横向滚动条."""
        if self._pm is None:
            return
        fit = self._view_w() / float(self._pm.width())   # 1倍=铺满视口宽
        s = fit * self._zoom
        self.setMinimumWidth(int(self._pm.width() * s) + 2 * self.MARGIN)
        self.setMinimumHeight(int(self._pm.height() * s) + 2 * self.MARGIN + 10)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._sync_size()

    # ---- Ctrl+滚轮缩放 ----

    def wheelEvent(self, e):
        if self._pm is None or not (e.modifiers() & Qt.ControlModifier):
            return                      # 未按Ctrl: 交给滚动区正常上下滚动
        d = e.angleDelta().y()
        if d == 0:
            return
        z = self._zoom * (1.25 if d > 0 else 0.8)
        z = max(0.2, min(8.0, z))
        if abs(z - self._zoom) < 1e-3:
            return
        self._zoom = z
        self._sync_size()
        self.update()
        e.accept()

    # ---- 命中检测 ----

    def hit(self, iy):
        tol = max(8, int(6 / self._scale()))
        best, dist = -1, tol + 1
        for k, y in enumerate(self._bds):
            d = abs(iy - y)
            if d < dist:
                best, dist = k, d
        return best

    # ---- 绘制 ----

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(240, 240, 240))
        if self._pm is None:
            p.setPen(QColor(120, 120, 120))
            p.drawText(self.rect(), Qt.AlignCenter, '处理后在此预览\n(可拖动框线调位, "加框"补线)')
            return
        s = self._scale()
        w = int(self._pm.width() * s)
        h = int(self._pm.height() * s)
        x0 = (self.width() - w) // 2
        p.drawPixmap(x0, self.MARGIN, w, h, self._pm)
        pen = QPen(self._color, self._lw)
        p.setPen(pen)
        for i in range(len(self._bds) - 1):
            top, bot = self._bds[i], self._bds[i + 1]
            p.drawRect(int(x0 + 3 * s), int(self.MARGIN + (top + 1) * s),
                       int(w - 7 * s), int((bot - top - 2) * s))

    def export_pixmap(self):
        """按原图分辨率把当前框线画回图片(与 draw_boxes 同样的矩形描边)"""
        pm = QPixmap(self._pm)
        p = QPainter(pm)
        p.setPen(QPen(self._color, self._lw))
        W = self._pm.width()
        for i in range(len(self._bds) - 1):
            top, bot = self._bds[i], self._bds[i + 1]
            p.drawRect(3, top + 1, W - 7, bot - top - 2)
        p.end()
        return pm

    # ---- 鼠标交互 ----

    def mousePressEvent(self, e):
        if self._pm is None or not (e.buttons() & Qt.LeftButton):
            return
        iy = self._img_y(int(e.pos().y()))
        if self._add:
            self._push_undo()
            self._bds.append(max(1, min(self._pm.height() - 4, iy)))
            self._bds.sort()
            self._drag = self.hit(iy)
            self.update()
            return
        self._drag = self.hit(iy)
        if self._drag >= 0:
            self._push_undo()     # 拖动开始前存一次, Ctrl+Z 回到拖动前位置

    def mouseMoveEvent(self, e):
        if self._pm is None:
            return
        iy = self._img_y(int(e.pos().y()))
        if self._drag >= 0 and (e.buttons() & Qt.LeftButton) and not self._add:
            H = self._pm.height()
            n = len(self._bds)
            lo = self._bds[self._drag - 1] + 2 if self._drag > 0 else 1
            hi = (self._bds[self._drag + 1] - 2 if self._drag < n - 1
                  else H - 4)
            self._bds[self._drag] = max(lo, min(hi, iy))
            self.update()
        elif not self._add:
            self.setCursor(Qt.SizeVerCursor if self.hit(iy) >= 0
                           else Qt.ArrowCursor)

    def mouseReleaseEvent(self, _e):
        self._drag = -1


# ---------------- 主窗口 ----------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('试卷框选工具·可编辑版 (本地算法, 无大模型)')
        self.resize(1280, 860)
        self._worker = None
        self._eraser = None           # 字迹消除子进程(PmrNet)
        self._last_src = None
        self._meta = None             # 子进程回传的框元数据(题号/文本/大题区)
        self.setAcceptDrops(True)      # 支持把图片文件直接拖进窗口
        self._build_ui()

    # ---- 拖拽图片: 拖入即填入原图路径(与"浏览"选图等效) ----

    IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')

    def dragEnterEvent(self, e):
        md = e.mimeData()
        # 旧版PyQt5(5.9)没有urlCount()/url(i), 用全版本可用的urls()列表
        if md.hasUrls() and any(
                u.toLocalFile().lower().endswith(self.IMG_EXT)
                for u in md.urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        got = [u.toLocalFile() for u in e.mimeData().urls()
               if u.toLocalFile().lower().endswith(self.IMG_EXT)
               and os.path.isfile(u.toLocalFile())]
        if got:
            self._set_srcs(got)
            self.lbl_status.setText(f'已载入拖入的 {len(got)} 张图片')
        e.acceptProposedAction()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # 左侧控制面板
        left = QVBoxLayout()
        root.addLayout(left, stretch=0)

        form = QFormLayout()
        self.ed_src = QLineEdit()
        self.ed_out = QLineEdit()
        btn_src = QPushButton('浏览...')
        btn_src.clicked.connect(self.pick_src)
        btn_out = QPushButton('另存...')
        btn_out.clicked.connect(self.pick_out)

        row_src = QHBoxLayout()
        row_src.addWidget(self.ed_src)
        row_src.addWidget(btn_src)
        row_out = QHBoxLayout()
        row_out.addWidget(self.ed_out)
        row_out.addWidget(btn_out)
        form.addRow('原图:', row_src)
        form.addRow('输出:', row_out)
        
        # 题型选择: 自动识别(默认) / 选择题 / 英语大题
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem('自动识别（按字母占比判断）', 'auto')
        self.cmb_mode.addItem('选择题（1. 2. 3. 小题）', 'mcq')
        self.cmb_mode.addItem('英语大题（节/篇章 A-G）', 'eng')
        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)
        form.addRow('题型:', self.cmb_mode)

        # 预处理切分(复用 split_join 算法): scan2扫描增强->纠偏->切2/4页->裁边->首尾拼长图
        self.cmb_split = QComboBox()
        self.cmb_split.addItem('二切分 (左右两页)', 'two')
        self.cmb_split.addItem('四切分 (横排四页)', 'row4')
        self.cmb_split.addItem('不切分 (直接处理原图)', 'none')
        
        self.cmb_split.setToolTip(
            '多张照片的试卷预处理:\n'
            'scan2(透视摆正+扫描王增强) -> 整幅纠偏 -> 按版面切2/4页 -> 裁边\n'
            '-> 所有页按顺序首尾相连拼成一张长图 -> 再走画框算法\n'
            '选了二/四切分或拖入多张图时自动启用; 单图+不切分则直接处理原图')
        form.addRow('预处理:', self.cmb_split)

        left.addLayout(form)

        self.btn_run = QPushButton('开始处理')
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.run)
        left.addWidget(self.btn_run)

        row_edit = QHBoxLayout()
        self.btn_add = QPushButton('加框')
        self.btn_add.setCheckable(True)
        self.btn_add.setToolTip('按下后在图上点击即补一条分界线, 再按退出\nCtrl+Z 可撤销加框/拖动操作')
        self.btn_add.toggled.connect(self._on_add_mode)
        self.btn_save = QPushButton('保存修改')
        self.btn_save.setToolTip('把当前(拖动/补线后的)框线画回原图并保存到输出路径')
        self.btn_save.clicked.connect(lambda: self.save_edits())
        self.btn_erase = QPushButton('保存并消除字迹')
        self.btn_erase.setToolTip(
            '先按"保存修改"流程把每题切图+CSV存到 <输入图名>_remove 文件夹,\n'
            '再对文件夹里每张切图跑 PmrNet 分份擦除+scan3清残影(成功则同名png替换jpg)\n'
            '注意: 擦除用CPU推理, 张数多时较慢, 进度见日志')
        self.btn_erase.clicked.connect(
            lambda: self.save_edits(suffix='_remove', erase=True))
        row_edit.addWidget(self.btn_add)
        row_edit.addWidget(self.btn_save)
        row_edit.addWidget(self.btn_erase)
        left.addLayout(row_edit)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        left.addWidget(self.bar)

        self.lbl_status = QLabel('就绪')
        left.addWidget(self.lbl_status)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont('Consolas', 9))
        self.log.setPlaceholderText('处理日志...')
        left.addWidget(self.log, stretch=1)

        row_open = QHBoxLayout()
        btn_open = QPushButton('打开输出图')
        btn_open.clicked.connect(self.open_out)
        btn_folder = QPushButton('打开所在文件夹')
        btn_folder.clicked.connect(self.open_folder)
        row_open.addWidget(btn_open)
        row_open.addWidget(btn_folder)
        left.addLayout(row_open)

        # 右侧预览(可编辑画布: 拖动框线/加框补线)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self._canvas = Canvas()
        self.scroll.setWidget(self._canvas)
        root.addWidget(self.scroll, stretch=1)

        for w in (self.ed_src, self.ed_out):
            w.setMinimumWidth(320)

    # ---- 交互 ----

    def _mode(self):
        """当前题型: 'auto'=自动识别 / 'mcq'=选择题(add_frame2) / 'eng'=英语大题(Eng_frame)"""
        return self.cmb_mode.currentData()

    def _suffix(self):
        """输出文件名后缀: 英语 _eng_framed / 其他 _framed"""
        return '_eng_framed.jpg' if self._mode() == 'eng' else '_framed.jpg'

    def _on_mode_changed(self, _=None):
        """切题型时, 若输出路径仍是自动生成的默认名, 同步换后缀
        (用户手动改过的输出路径不动)"""
        src = self._src_list()[0] if self._src_list() else ''
        out = self.ed_out.text().strip().strip('"')
        if not src or not os.path.isfile(src):
            return
        base = os.path.splitext(os.path.basename(src))[0]
        auto = os.path.join(OUTPUT_DIR, base + '_framed.jpg')
        auto_eng = os.path.join(OUTPUT_DIR, base + '_eng_framed.jpg')
        if out in (auto, auto_eng, ''):
            self.ed_out.setText(os.path.join(OUTPUT_DIR, base + self._suffix()))

    def _src_list(self):
        """原图输入框按 ';' 分隔, 支持一次选/拖多张试卷照片"""
        return [p.strip().strip('"') for p in self.ed_src.text().split(';')
                if p.strip()]

    def _set_srcs(self, paths):
        self.ed_src.setText('; '.join(paths))
        # 默认输出: output文件夹下, 第一张图名+题型后缀
        base = os.path.splitext(os.path.basename(paths[0]))[0]
        self.ed_out.setText(os.path.join(OUTPUT_DIR, base + self._suffix()))

    def pick_src(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, '选择试卷图片(可多选)', '',
            '图片 (*.jpg *.jpeg *.png *.bmp)')
        if paths:
            self._set_srcs(paths)

    def pick_out(self):
        path, _ = QFileDialog.getSaveFileName(
            self, '保存结果', self.ed_out.text() or os.path.join(
                OUTPUT_DIR, 'result' + self._suffix()),
            'JPEG (*.jpg)')
        if path:
            self.ed_out.setText(path)

    def run(self):
        srcs = self._src_list()
        out = self.ed_out.text().strip().strip('"')
        # 相对路径统一按工具目录(frame\)解析成绝对路径: 双击启动时
        # 进程cwd不确定, 相对路径会把prep/输出写到别处的output文件夹
        _td = TOOL_DIR

        def _abs(p):
            return p if os.path.isabs(p) else os.path.normpath(
                os.path.join(_td, p))
        srcs = [_abs(s) for s in srcs]
        if out:
            out = _abs(out)
        bad = [s for s in srcs if not os.path.isfile(s)]
        if not srcs or bad:
            QMessageBox.warning(self, '提示', '请先选择有效的原图'
                                + (f'\n找不到的文件: {bad[0]}' if bad else ''))
            return
        self.ed_src.setText('; '.join(srcs))
        self.ed_out.setText(out)      # 回写绝对路径, 界面所见即子进程所用
        if not out:
            # 未填输出路径时, 兜底存到 output 文件夹
            base = os.path.splitext(os.path.basename(srcs[0]))[0]
            out = os.path.join(OUTPUT_DIR, base + self._suffix())
            self.ed_out.setText(out)
        # QProcess.isRunning() 是 Qt5.15 才有的API, 旧版PyQt5(如5.9)没有:
        # 第二次点"开始处理"时它会抛AttributeError, PyQt未捕获异常直接abort闪退。
        # 用 state() 判断(全版本可用), 属性不存在时再退回 state()。
        if self._worker is not None:
            try:
                busy = self._worker.isRunning()
            except AttributeError:
                busy = False
            if not busy:
                busy = self._worker.state() == QProcess.Running
            if busy:
                return
        self.btn_run.setEnabled(False)
        self.bar.setRange(0, 0)
        self._last_src = srcs[0]
        split = self.cmb_split.currentData()
        mode_name = self.cmb_mode.currentText()
        prep_name = self.cmb_split.currentText()
        tip = f'处理中 [{mode_name}]' if (split == 'none' and len(srcs) == 1) \
            else f'处理中 [{mode_name}·{prep_name}]'
        self.lbl_status.setText(f'{tip} (OCR较慢, 请耐心等待)...')
        self.log.clear()
        self._worker = Worker(';'.join(srcs), out, self._mode(), self, split)
        self._worker.log_sig.connect(self.append_log)
        self._worker.progress_sig.connect(self.on_progress)
        self._worker.done_sig.connect(self.on_done)
        self._worker.fail_sig.connect(self.on_fail)
        self._worker.start_job()

    def append_log(self, msg):
        self.log.appendPlainText(msg)
        # 同步落盘, 便于事后诊断
        try:
            with open(os.path.join(os.path.dirname(SCRIPT_PATH),
                                   'output_qt_process.log'),
                      'a', encoding='utf-8') as f:
                f.write(msg + '\n')
        except OSError:
            pass

    def on_progress(self, done, total):
        self.bar.setRange(0, total)
        self.bar.setValue(done)

    def on_done(self, out, n, bds, kind, prep, meta):
        self._meta = meta
        self.btn_run.setEnabled(True)
        self.bar.setRange(0, 100)
        self.bar.setValue(100)
        unit = '个大题框' if kind == 'eng' else '道题'
        self.lbl_status.setText(
            f'完成: 检出 {n} {unit}  (可拖动框线调位; "加框"补线; "保存修改"落盘)')
        # 画布显示"底图 + 叠加框线"(而不是已画好线的输出图), 才能拖动/补线
        # 预处理过则底图是拼好的长图(框线坐标对应长图), 否则是原图
        pm = QPixmap(prep or self._last_src or '')
        if pm.isNull():
            pm = QPixmap(out)      # 底图不可用时退回显示输出图(不可编辑)
            bds = []
        self._canvas.set_image(pm, bds, kind)

    def on_fail(self, err):
        self.btn_run.setEnabled(True)
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.lbl_status.setText('失败')
        self.log.appendPlainText(err)
        QMessageBox.critical(self, '处理失败', err.splitlines()[-1])

    def _on_add_mode(self, on):
        self._canvas.set_add_mode(on)
        if on:
            self.lbl_status.setText('加框模式: 在图上点击要补分界线的位置 (再按"加框"退出)')
        else:
            self.lbl_status.setText('已退出加框模式 (拖动框线仍可微调位置)')

    def save_edits(self, suffix='', erase=False):
        """把当前框线(含手动拖动/补线)画回原图并保存到输出路径

        suffix: 按框切割文件夹的命名后缀(''=输入图名 / '_remove'=输入图名_remove)
        erase:  True 时切完后对手册内每张切图再跑一遍手写字迹消除"""
        if not self._canvas.has_image() or len(self._canvas.bds()) < 2:
            QMessageBox.information(self, '提示', '还没有可保存的框线 (先"开始处理"或用"加框"补线)')
            return
        out = self.ed_out.text().strip().strip('"')
        if not out:
            base = os.path.splitext(os.path.basename(self._last_src or 'result'))[0]
            out = os.path.join(OUTPUT_DIR, base + self._suffix())
            self.ed_out.setText(out)
        try:
            os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
            ok = self._canvas.export_pixmap().save(out, 'JPG', 92)
        except OSError as e:
            ok = False
            self.log.appendPlainText(f'保存失败: {e}')
        if ok:
            msg = f'已保存(含手动调整): {out}'
            folder = ''
            try:
                n_img, folder = self._export_boxes(out, suffix)
                if n_img:
                    msg += f' | 按框切割 {n_img} 题 -> {folder}'
            except OSError as e:
                self.log.appendPlainText(f'按框切割失败: {e}')
            self.lbl_status.setText(msg)
            if erase:
                if n_img and folder:
                    self._start_erase(folder)
                else:
                    QMessageBox.information(self, '提示', '没有切出任何题目图, 未启动字迹消除')
        else:
            QMessageBox.warning(self, '保存失败', out)

    # ---- 字迹消除: 子进程跑 PmrNet, 完成后 jpg -> png ----

    def _start_erase(self, folder):
        if self._eraser is not None and self._eraser.state() == QProcess.Running:
            QMessageBox.information(self, '提示', '上一次字迹消除还在进行中')
            return
        self.btn_erase.setEnabled(False)
        self.bar.setRange(0, 0)          # 忙碌动画(CPU推理耗时不定)
        self._eraser = EraseWorker(folder, self)
        self._eraser.log_sig.connect(self.log.appendPlainText)
        self._eraser.done_sig.connect(self._on_erase_done)
        self._eraser.fail_sig.connect(self._on_erase_fail)
        self._eraser.start_job()

    def _on_erase_done(self, n, folder):
        self.btn_erase.setEnabled(True)
        self.bar.setRange(0, 100)
        self.bar.setValue(100)
        self.lbl_status.setText(f'字迹消除完成: {n} 张 png -> {folder}')

    def _on_erase_fail(self, err):
        self.btn_erase.setEnabled(True)
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.lbl_status.setText('字迹消除失败')
        self.log.appendPlainText('字迹消除失败: ' + err)

    def _export_boxes(self, out, suffix=''):
        """按当前框线把每题切成单图(按识别到的题号命名), 并生成题目CSV.

        文件夹以第一张输入图命名(+suffix, 消除字迹时用'_remove');
        列: 题目序号/题目类型/大题题目内容。
        没识别到大题(无红框)时大题列留空; 英语大题模式下每个红框一行。
        返回 (切出题数, 文件夹路径)。"""
        meta = self._meta
        if not meta or not meta.get('boxes'):
            return 0, ''
        import csv
        edges = self._canvas.bds()          # 当前框线(含拖动/加框结果)
        pm = self._canvas._pm
        if pm is None or pm.isNull() or len(edges) < 2:
            return 0, ''
        srcs = self._src_list()
        stem = os.path.splitext(os.path.basename(
            (srcs[0] if srcs else self._last_src) or '题目'))[0]
        folder = os.path.join(os.path.dirname(out) or '.', stem + suffix)
        os.makedirs(folder, exist_ok=True)
        for old in os.listdir(folder):      # 重跑同一张图: 清掉上次的切图/CSV
            if old.lower().endswith(('.jpg', '.png')) or old == '题目.csv':
                try:
                    os.remove(os.path.join(folder, old))
                except OSError:
                    pass
        kind = meta.get('kind') or 'mcq'
        boxes, big = meta.get('boxes') or [], meta.get('big') or []
        rows, cnt = [], 0
        for k in range(len(edges) - 1):
            y0, y1 = int(edges[k]), int(edges[k + 1])
            if y1 - y0 < 8:
                continue
            # 原算法框顶落在本段内的框 -> 题号取第一个, 文本按序拼接
            sel = [b for b in boxes if y0 <= int(b['top']) < y1]
            num = sel[0].get('num') if sel else None
            text = ' '.join(b['text'] for b in sel if b.get('text')).strip()
            name = str(num) if num is not None else f'框{k + 1}'
            fp = os.path.join(folder, name + '.jpg')
            j = 2
            while os.path.exists(fp):       # 题号重名(OCR误读)时加后缀
                fp = os.path.join(folder, f'{name}_{j}.jpg')
                j += 1
            pm.copy(QRect(0, y0, pm.width(), y1 - y0)).save(fp, 'JPG', 92)
            if kind == 'eng':               # 红框即大题: 内容进大题列
                rows.append([k + 1, '英语题', text])
            else:
                bt = ''
                if big:                     # 大题内容 = 覆盖本框的大题区文本
                    cand = [g for g in big if g['y0'] <= y0]
                    if cand:
                        bt = max(cand, key=lambda g: g['y0'])['text']
                rows.append([num if num is not None else k + 1,
                             '选择题', bt])
            cnt += 1
        with open(os.path.join(folder, '题目.csv'), 'w',
                  newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['题目序号', '题目类型', '大题题目内容'])
            w.writerows(rows)
        return cnt, folder

    def open_out(self):
        out = self.ed_out.text().strip()
        if out and os.path.isfile(out):
            os.startfile(out)
        else:
            QMessageBox.information(self, '提示', '还没有输出文件')

    def open_folder(self):
        out = self.ed_out.text().strip()
        folder = os.path.dirname(out) or '.'
        if os.path.isdir(folder):
            os.startfile(folder)


def main():
    # 自检模式: 验证本解释器能否在PyQt5已加载的情况下正常导入OCR依赖链
    # (两个算法模块都连带加载 numpy/cv2/rapidocr, 与子进程环境一致)
    if '--selftest' in sys.argv:
        sys.path.insert(0, TOOL_DIR)
        import add_frame2  # noqa: F401
        import Eng_frame   # noqa: F401
        sys.exit(0)

    # 子进程管线模式: 只跑算法, 日志走stdout, 不创建Qt窗口
    if '--pipeline' in sys.argv:
        i = sys.argv.index('--pipeline')
        rest = sys.argv[i + 1:]
        # --mode mcq|eng 决定跑哪套算法, 缺省 mcq(选择题)
        mode = 'mcq'
        if '--mode' in rest:
            mi = rest.index('--mode')
            mode = rest[mi + 1]
            rest = rest[:mi] + rest[mi + 2:]
        # --split none|two|row4|grid4: 预处理切分方式(复用 split_join 算法)
        split = 'none'
        if '--split' in rest:
            si = rest.index('--split')
            split = rest[si + 1]
            rest = rest[:si] + rest[si + 2:]
        out = rest[-1]
        srcs = rest[:-1]          # 末参是输出, 前面可跟多张输入图
        # 算法只在子进程模式导入, GUI主进程不碰OCR库, 保持启动轻量并规避DLL冲突
        sys.path.insert(0, TOOL_DIR)
        import faulthandler
        faulthandler.enable()
        log = lambda m: print(m, flush=True)
        prog = lambda a, b: print(f'PROG {a}/{b}', flush=True)
        if split != 'none' or len(srcs) > 1:
            # 预处理(复用 split_join_qt 的算法思路):
            #   每张图 scan2(摆正+扫描王增强) -> 整幅纠偏 -> 切2/4页 -> 裁边
            #   -> 所有页按顺序首尾拼接成一张长图 -> 长图再走画框算法
            # 切分算法模块(split_2/cut_bumf/scan/split4_demo)已集中放在
            # question-split\split\ 目录
            demo_dir = os.path.join(os.path.dirname(SCRIPT_PATH), 'split')
            # 只加 demo_dir, 绝不能加 question-split\libs: 那里打包的是新版
            # numpy/cv2(用了3.8+语法), 在本机Python3.7里import直接SyntaxError;
            # 子进程用的Anaconda解释器自带可用的 cv2/numpy
            if demo_dir not in sys.path:
                sys.path.insert(0, demo_dir)
            from split_2 import imread_cn, imwrite_cn, deskew, split_pages
            from cut_bumf import cut_and_trim, stitch_long
            from scan import scan2
            pages = []
            for f in srcs:
                img = imread_cn(f)
                if img is None:
                    raise FileNotFoundError(f)
                log(f'预处理: {os.path.basename(f)} scan2+纠偏+切分[{split}]')
                img = scan2(img, camscanner=True)
                img = deskew(img)
                if split == 'two':
                    ps = [cut_and_trim(p) for p in split_pages(img)]
                elif split in ('row4', 'grid4'):
                    from split4_demo import split_row4, split_grid4
                    # split4_demo 模块顶部会自己把 <其所在目录>\libs 插进
                    # sys.path[0]; 历史上 libs 在 question-split\ 根下,
                    # 必须立刻从 sys.path 移除: 否则后续 import PIL/
                    # rapidocr 会命中 libs 里的新版(3.7不兼容)而崩
                    _lb = os.path.normpath(os.path.join(
                        os.path.dirname(demo_dir), 'libs'))
                    sys.path[:] = [p for p in sys.path
                                   if os.path.normpath(p) != _lb]
                    fn = split_row4 if split == 'row4' else split_grid4
                    ps = [cut_and_trim(p) for p in fn(img)]
                else:                       # 不切分但多图: 只scan2+纠偏后直接拼
                    ps = [img]
                pages.extend(ps)
                log(f'  得到 {len(ps)} 页, 累计 {len(pages)} 页')
            long_img = stitch_long(pages)
            src = os.path.splitext(out)[0] + '_prep.jpg'
            if not imwrite_cn(src, long_img):
                raise IOError('预处理长图写出失败: ' + src)
            log(f'首尾拼接完成: {long_img.shape[1]}x{long_img.shape[0]} -> {src}')
            print('PREP ' + src, flush=True)
        else:
            src = srcs[0]
        res = {}
        if mode == 'auto':
            # 自动识别: 先OCR一次, 按字母占比决定走哪套算法(结果复用, 不重复OCR)
            from add_frame2 import load_and_clean, ocr_lines, process
            from Eng_frame import is_english, process_eng
            from rapidocr_onnxruntime import RapidOCR
            _rgb, _rowink, ocrgb, _dark = load_and_clean(src)
            ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
            seen = ocr_lines(ocrgb, ocr, log, prog)
            eng = is_english(seen, log)
            log(f'>>> 自动识别判定: {"英语大题" if eng else "选择题"}')
            if eng:
                bds, _ = process_eng(src, out, log=log, progress=prog,
                                     ocr=ocr, seen=seen, result=res)
                n = len(bds)
            else:
                bds, n = process(src, out, log=log, progress=prog,
                                 ocr=ocr, seen=seen, result=res)
            kind = 'eng' if eng else 'mcq'
        elif mode == 'eng':
            # 英语大题: Eng_frame.process_eng 返回 (框顶y列表, 输出路径)
            from Eng_frame import process_eng
            bds, _ = process_eng(src, out, log=log, progress=prog, result=res)
            n = len(bds)
            kind = 'eng'
        else:
            # 选择题: add_frame2.process 返回 (框顶y列表, 题数)
            from add_frame2 import process
            bds, n = process(src, out, log=log, progress=prog, result=res)
            kind = 'mcq'
        # 框顶列表回传GUI: 界面叠加可拖动的框线(移动/加框/保存修改)
        print('BDS ' + ','.join(str(int(v)) for v in bds), flush=True)
        # 框元数据(题号/框内文本/大题区): 供"保存"按框切割出图+题目CSV
        try:
            import json
            print('META ' + json.dumps(_build_meta(res, kind),
                                       ensure_ascii=True), flush=True)
        except Exception:
            traceback.print_exc()
        print(f'DONE {n}', flush=True)
        sys.exit(0)

    # 原生级崩溃(段错误)时把C栈写入日志, 便于定位
    import faulthandler
    crash_log = open(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'output_qt_crash.log'), 'w', encoding='utf-8')
    faulthandler.enable(file=crash_log)

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    try:
        main()
    except Exception:
        _fatal(traceback.format_exc())
