# -*- coding: utf-8 -*-
# 临时调试: 复现 process() 的题号检出与定界, 并导出指定区间的行清单与行墨迹
import sys
from rapidocr_onnxruntime import RapidOCR
from add_frame2 import (load_and_clean, ocr_lines, find_stems, rescue_gap_stems,
                        find_sections, find_jump_gaps, tupian_dati, boundary_above)

src = sys.argv[1]
ranges = [tuple(int(v) for v in a.split('-')) for a in sys.argv[2:]]

rgb, rowink, ocrgb, dark = load_and_clean(src)
ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
seen = ocr_lines(ocrgb, ocr)
stems = find_stems(seen, dark=dark)
relaxed = False
if not stems:
    stems = find_stems(seen, relaxed=True, dark=dark)
    relaxed = True
added = rescue_gap_stems(ocrgb, ocr, seen, stems, dark=dark)
if added:
    cand = find_stems(seen, relaxed=relaxed, dark=dark)
    if len(cand) > len(stems):
        stems = cand
if stems and not relaxed:
    cand = find_stems(seen, relaxed=True, dark=dark)
    if len(cand) > len(stems):
        stems, relaxed = cand, True
secs = find_sections(seen, stems, dark=dark)

rlo = None
if secs:
    regions = [(-10 ** 9, secs[0][0])]
    regions += [(s[0], secs[i + 1][0] if i + 1 < len(secs) else 10 ** 9)
                for i, s in enumerate(secs)]
    stems2, rlo2 = [], []
    for lo, hi in regions:
        seg = [l for l in seen if lo <= l[0] < hi]
        rs = find_stems(seg, dark=dark)
        rc = find_stems(seg, relaxed=True, dark=dark)
        if len(rc) > len(rs):
            rs = rc
        if not rs:
            rs = [g for g in stems if lo <= g[0] < hi]
        stems2 += rs
        rlo2 += [lo] * len(rs)
    if stems2:
        stems, rlo = stems2, rlo2

print('SECS: %s' % [(s[0], s[2]) for s in secs])
print('STEMS:')
for s in stems:
    print('  y=%5d ye=%5d "%s"' % (s[0], s[1], s[2]))
print('BOX TOPS (tupian_dati):')
for i, s in enumerate(stems):
    is_title = False
    if rlo is None or (i and rlo[i] == rlo[i - 1]):
        yprev = stems[i - 1][0] if i else -10 ** 9
    else:
        is_title = rlo[i] > -10 ** 9
        yprev = rlo[i] if is_title else -10 ** 9
    bd = max(1, tupian_dati(rowink, seen, s[0], yprev, is_title))
    print('  Q%d: top=%d stem=%d ink(top+1,top+2)=%d "%s"'
          % (i + 1, bd, s[0], int(rowink[bd + 1]) + int(rowink[bd + 2]), s[2]))
extras = find_jump_gaps(rowink, seen, stems)
print('JUMP EXTRAS: %s' % extras)
for a, b in ranges:
    print('LINES %d..%d:' % (a, b))
    for ys, ye, xs, txt in seen:
        if a <= ys <= b or (ys < a < ye):
            print('  y=%5d ye=%5d xs=%5d | %s' % (ys, ye, xs, txt))
    print('ROWINK %d..%d:' % (a, b))
    print('  ' + ' '.join('%d:%d' % (y, int(rowink[y])) for y in range(a, b + 1)))
