# -*- coding: utf-8 -*-
"""批量驱动: 用与 GUI 完全相同的子进程管线跑 images 下全部图片
用法: python _batch_run.py <tag>   # 输出到 output/<tag>/, 日志到 output/<tag>_logs/
"""
import os
import sys
import time
import queue
import threading
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, 'images')
SCRIPT = os.path.join(HERE, 'add_frame2_qt.py')
PY = sys.executable

tag = sys.argv[1] if len(sys.argv) > 1 else 'iter1'
OUT = os.path.join(HERE, 'output', tag)
LOGD = os.path.join(HERE, 'output', tag + '_logs')
os.makedirs(OUT, exist_ok=True)
os.makedirs(LOGD, exist_ok=True)

files = sorted(f for f in os.listdir(IMG_DIR)
               if f.lower().endswith(('.jpg', '.jpeg', '.png')))
q = queue.Queue()
for f in files:
    q.put(f)

N_WORKERS = 3
lock = threading.Lock()
done_n = [0]


def run_one():
    while True:
        try:
            f = q.get_nowait()
        except queue.Empty:
            return
        base = os.path.splitext(f)[0]
        dst = os.path.join(OUT, base + '_framed.jpg')
        logp = os.path.join(LOGD, base + '.log')
        t0 = time.time()
        env = dict(os.environ)
        for k in ('VIRTUAL_ENV', 'PYTHONHOME', 'PYTHONPATH'):
            env.pop(k, None)
        env['PYTHONIOENCODING'] = 'utf-8'
        rc = -9
        try:
            with open(logp, 'w', encoding='utf-8') as lf:
                p = subprocess.run(
                    [PY, '-u', SCRIPT, '--pipeline', '--mode', 'auto',
                     os.path.join(IMG_DIR, f), dst],
                    stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=1500)
                rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = -9
        key = ('DONE', '检出题目', '分区域内检出', '检出大题', '检出分段标记',
               '合并后框数', '未检出', '失败', 'Traceback', 'RuntimeError',
               '自动识别判定')
        tail = []
        try:
            with open(logp, encoding='utf-8', errors='replace') as lf:
                for line in lf.read().splitlines():
                    if any(k in line for k in key):
                        tail.append(line.strip())
        except OSError:
            pass
        with lock:
            done_n[0] += 1
            print('[%d/%d] rc=%s %ds %s :: %s' % (
                done_n[0], len(files), rc, time.time() - t0, f,
                ' | '.join(tail[-4:])), flush=True)


ths = [threading.Thread(target=run_one) for _ in range(N_WORKERS)]
for t in ths:
    t.start()
for t in ths:
    t.join()
print('ALL DONE', flush=True)
