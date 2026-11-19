# -*- coding: utf-8 -*-
"""试卷自动框选工具 (Qt界面, 纯本地传统管线, 无大模型)

题型(下拉切换, 决定跑哪套算法):
  选择题   -> add_frame2.process   : 颜色清洗->RapidOCR分条带->题号序列校验
                                      ->墨迹谷底定界->画黑框
  英语大题 -> Eng_frame.process_eng: 判定英语卷->找"第X节/部分"与A-G篇章标记
                                      ->按节/篇章分段->画红框
两套算法都只在 --pipeline 子进程内 import 运行(主进程不碰OCR, 规避DLL冲突);
本文件只含界面与子进程防护。
依赖: PyQt5  numpy  opencv-python  pillow>=9.1  rapidocr-onnxruntime
运行: python add_frame2_qt.py
"""
import sys
import os
import traceback


def _fatal(msg):
    """依赖缺失或崩溃时: 打印+写日志+暂停, 避免双击运行闪退看不到原因."""
    logp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'add_frame2_qt_error.log')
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
    from PyQt5.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, pyqtSignal
    from PyQt5.QtGui import QFont, QPixmap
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
# 默认输出目录: 脚本同级的 output 文件夹
OUTPUT_DIR = os.path.join(os.path.dirname(SCRIPT_PATH), 'output')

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


class Worker(QProcess):
    """算法跑在独立子进程: 即使OCR原生崩溃, 主窗口也不会闪退."""
    log_sig = pyqtSignal(str)
    progress_sig = pyqtSignal(int, int)
    done_sig = pyqtSignal(str, int)
    fail_sig = pyqtSignal(str)

    def __init__(self, src, out, mode, parent=None):
        super().__init__(parent)
        self.src, self.out, self.mode = src, out, mode
        self._buf = b''
        self._n = -1
        self._tries = 0
        self.setProcessChannelMode(QProcess.MergedChannels)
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
        self.start(exe,
                   ['-u', SCRIPT_PATH, '--pipeline', '--mode', self.mode,
                    self.src, self.out])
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
            self.done_sig.emit(self.out, self._n)
        else:
            self.fail_sig.emit(
                f'处理进程异常退出 (exit={code}, crashed='
                f'{status == QProcess.CrashExit})\n'
                f'已重试 {self._tries} 次仍失败。主窗口未受影响;\n'
                f'可再点一次"开始处理", 或查看崩溃日志。')


# ---------------- 主窗口 ----------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('试卷自动框选工具 (本地算法, 无大模型)')
        self.resize(1280, 860)
        self._pm = None
        self._worker = None
        self._build_ui()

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
        
        left.addLayout(form)

        self.btn_run = QPushButton('开始处理')
        self.btn_run.setMinimumHeight(40)
        self.btn_run.clicked.connect(self.run)
        left.addWidget(self.btn_run)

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

        # 右侧预览
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.preview = QLabel('处理后在此预览')
        self.preview.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        self.scroll.setWidget(self.preview)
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
        src = self.ed_src.text().strip().strip('"')
        out = self.ed_out.text().strip().strip('"')
        if not src or not os.path.isfile(src):
            return
        base = os.path.splitext(os.path.basename(src))[0]
        auto = os.path.join(OUTPUT_DIR, base + '_framed.jpg')
        auto_eng = os.path.join(OUTPUT_DIR, base + '_eng_framed.jpg')
        if out in (auto, auto_eng, ''):
            self.ed_out.setText(os.path.join(OUTPUT_DIR, base + self._suffix()))

    def pick_src(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '选择试卷长图', '', '图片 (*.jpg *.jpeg *.png *.bmp)')
        if path:
            self.ed_src.setText(path)
            # 默认输出: output文件夹下, 原图名+题型后缀
            base = os.path.splitext(os.path.basename(path))[0]
            self.ed_out.setText(os.path.join(OUTPUT_DIR, base + self._suffix()))

    def pick_out(self):
        path, _ = QFileDialog.getSaveFileName(
            self, '保存结果', self.ed_out.text() or os.path.join(
                OUTPUT_DIR, 'result' + self._suffix()),
            'JPEG (*.jpg)')
        if path:
            self.ed_out.setText(path)

    def run(self):
        src = self.ed_src.text().strip().strip('"')
        out = self.ed_out.text().strip().strip('"')
        if not src or not os.path.isfile(src):
            QMessageBox.warning(self, '提示', '请先选择有效的原图')
            return
        if not out:
            # 未填输出路径时, 兜底存到 output 文件夹
            base = os.path.splitext(os.path.basename(src))[0]
            out = os.path.join(OUTPUT_DIR, base + self._suffix())
            self.ed_out.setText(out)
        # QProcess.isRunning() 是 Qt5.15 才有的API, 旧版PyQt5(如5.9)没有:
        # 第二次点"开始处理"时它会抛AttributeError, PyQt未捕获异常直接abort闪退。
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
        mode_name = self.cmb_mode.currentText()
        self.lbl_status.setText(f'处理中 [{mode_name}] (OCR较慢, 请耐心等待)...')
        self.log.clear()
        self._worker = Worker(src, out, self._mode(), self)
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
                                   'add_frame2_qt_process.log'),
                      'a', encoding='utf-8') as f:
                f.write(msg + '\n')
        except OSError:
            pass

    def on_progress(self, done, total):
        self.bar.setRange(0, total)
        self.bar.setValue(done)

    def on_done(self, out, n):
        self.btn_run.setEnabled(True)
        self.bar.setRange(0, 100)
        self.bar.setValue(100)
        unit = '个大题框' if self._mode() == 'eng' else '道题'
        self.lbl_status.setText(f'完成: 检出 {n} {unit}')
        self.show_preview(out)

    def on_fail(self, err):
        self.btn_run.setEnabled(True)
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.lbl_status.setText('失败')
        self.log.appendPlainText(err)
        QMessageBox.critical(self, '处理失败', err.splitlines()[-1])

    def show_preview(self, path):
        pm = QPixmap(path)
        if pm.isNull():
            return
        self._pm = pm
        self._rescale()

    def _rescale(self):
        if self._pm is None:
            return
        w = max(200, self.scroll.viewport().width() - 16)
        self.preview.setPixmap(self._pm.scaledToWidth(
            w, Qt.SmoothTransformation))
        self.preview.setMinimumHeight(
            self.preview.pixmap().height() + 10)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()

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
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
        src, out = rest[0], rest[1]
        # 算法只在子进程模式导入, GUI主进程不碰OCR库, 保持启动轻量并规避DLL冲突
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import faulthandler
        faulthandler.enable()
        log = lambda m: print(m, flush=True)
        prog = lambda a, b: print(f'PROG {a}/{b}', flush=True)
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
                                     ocr=ocr, seen=seen)
                n = len(bds)
            else:
                _bds, n = process(src, out, log=log, progress=prog,
                                  ocr=ocr, seen=seen)
        elif mode == 'eng':
            # 英语大题: Eng_frame.process_eng 返回 (标记列表, 输出路径)
            from Eng_frame import process_eng
            bds, _ = process_eng(src, out, log=log, progress=prog)
            n = len(bds)
        else:
            # 选择题: add_frame2.process 返回 (框顶y列表, 题数)
            from add_frame2 import process
            _bds, n = process(src, out, log=log, progress=prog)
        print(f'DONE {n}', flush=True)
        sys.exit(0)

    # 原生级崩溃(段错误)时把C栈写入日志, 便于定位
    import faulthandler
    crash_log = open(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'add_frame2_qt_crash.log'), 'w', encoding='utf-8')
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
