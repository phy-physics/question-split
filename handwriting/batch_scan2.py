import os
import sys
import glob

sys.path.insert(0, r'd:\handwriting\pmrnet2 - 3\bin')
import scan2

SRC = r'C:\Users\PHY\桌面\xparse-sample-projects-main\试卷'
DST = r'C:\Users\PHY\桌面\xparse-sample-projects-main\test paper'
os.makedirs(DST, exist_ok=True)

exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
files = []
for e in exts:
    files.extend(glob.glob(os.path.join(SRC, e)))
files = sorted(set(files))

print('Found %d images, start processing...' % len(files))
ok, fail = 0, 0
for i, f in enumerate(files, 1):
    name = os.path.basename(f)
    out = os.path.join(DST, os.path.splitext(name)[0] + '_scan2.jpg')
    try:
        img = scan2.imread_unicode(f)
        if img is None:
            print('[%d/%d] FAIL (read): %s' % (i, len(files), name)); fail += 1; continue
        res = scan2.scan2(img, kernel=0, warp=True, camscanner=True)
        scan2.imwrite_unicode(out, res)
        print('[%d/%d] OK: %s' % (i, len(files), name)); ok += 1
    except Exception as e:
        print('[%d/%d] FAIL: %s -> %s' % (i, len(files), name, e)); fail += 1

print('\nDone: ok=%d, fail=%d, out=%s' % (ok, fail, DST))
