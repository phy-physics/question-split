# -*- coding: utf-8 -*-
from openpyxl import load_workbook
from copy import copy

p = r'C:\Users\PHY\桌面\xparse-sample-projects-main\算法改动清单_20261106.xlsx'
wb = load_workbook(p)
ws = wb['改动清单']
last = ws.max_row
new_rows = [
    (last - 1, 'add_frame2.py', 'process() 步骤3c', '新增',
     '包含关系: 大题红框先把页面切成区域, 每个区域内重新跑 find_stems 找小题'
     '(大题内题号独立成列, 编号可在每个大题内重启); 区域内组不出序列时'
     '回退全局题号落在该段的结果; 定界时区域首题以大题标题为"伪上一题"',
     '用户要求: 大题/小题原本是并列关系(各找各的、框互相穿插), 改为'
     '先红框定大题区域、再在大题里面找小题',
     '小题黑框不再吞大题标题(标题只留在红框内); 某大题内漏检不拖垮其他大题'),
    (last, 'add_frame2.py', 'left_blank()', '修改',
     '①垂直只取行带中间60%窗口(防OCR行框偏高扫到邻行); ②空白判据由'
     '"墨迹列数<=8"放宽为 "<=max(8, 15%列占比)"',
     '实测103142: 题号"2."左侧有黑笔手写答案字母"D"(约27列/430列=6%), '
     '颜色清洗去不掉黑笔迹, 原判据把 Q2/Q3 误拒',
     '调试脚本验证 Q2/Q3/Q4/Q5 全部通过; 整行文字占比50%+仍会被正确拒绝'),
]
for i, r in enumerate(new_rows):
    ws.append((last + i,) + r[1:])
    for c in range(1, 8):
        src_cell = ws.cell(last, c)
        dst_cell = ws.cell(ws.max_row, c)
        dst_cell.font = copy(src_cell.font)
        dst_cell.fill = copy(src_cell.fill)
        dst_cell.border = copy(src_cell.border)
        dst_cell.alignment = copy(src_cell.alignment)
wb.save(p)
print('appended, now', ws.max_row, 'rows')
