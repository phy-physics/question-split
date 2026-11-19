# -*- coding: utf-8 -*-
# 用法: python _dbg_view.py <图片路径> [段数]  -> output/_v_<名>_<i>.jpg
import sys, os, re
from PIL import Image

src = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
base = re.sub(r'[^0-9A-Za-z\u4e00-\u9fff]+', '_', os.path.splitext(os.path.basename(src))[0])[:24]
im = Image.open(src)
W, H = im.size
print('size', W, H)
for i in range(n):
    y0, y1 = H * i // n, H * (i + 1) // n
    crop = im.crop((0, y0, W, y1))
    tw = 1400
    crop = crop.resize((tw, int(crop.height * tw / crop.width)))
    p = f'output/_v_{base}_{i}.jpg'
    crop.convert('RGB').save(p, quality=80)
    print(p, f'y={y0}..{y1}')
