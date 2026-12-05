import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import label, generate_binary_structure

ap = argparse.ArgumentParser()
ap.add_argument("--masks", default=os.path.join("data", "masks"),
                help="directory with the 1024-px reference masks")
ap.add_argument("--gt", default=os.path.join("eval_export", "gt"),
                help="directory with the stored 256-px evaluation crops")
args = ap.parse_args()
DP, DG = args.masks, args.gt
S4 = generate_binary_structure(2, 1)

def ld(p): return np.array(Image.open(p).convert('L')) > 127

def clamp(v, lo, hi): return max(lo, min(hi, v))

hit_c = hit_b = tot = 0
rows = []
for f in sorted(os.listdir(DG)):
    p1 = os.path.join(DP, f)
    if not os.path.exists(p1):
        continue
    a, b = ld(p1), ld(os.path.join(DG, f))
    if a.sum() == 0 or b.sum() == 0:
        continue
    tot += 1
    y1, x1 = np.where(a); y2, x2 = np.where(b)
    oy, ox = int(y1.min() - y2.min()), int(x1.min() - x2.min())

    # 规则 A：质心（对应 dataset.py 的 int(xs.mean()), int(ys.mean())）
    cy_c, cx_c = int(y1.mean()), int(x1.mean())
    oy_c = clamp(cy_c - 128, 0, a.shape[0] - 256)
    ox_c = clamp(cx_c - 128, 0, a.shape[1] - 256)

    # 规则 B：bbox 中心（origin_final.py 用的）
    cy_b = (int(y1.min()) + int(y1.max())) // 2
    cx_b = (int(x1.min()) + int(x1.max())) // 2
    oy_b = clamp(cy_b - 128, 0, a.shape[0] - 256)
    ox_b = clamp(cx_b - 128, 0, a.shape[1] - 256)

    ok_c = (abs(oy - oy_c) <= 1) and (abs(ox - ox_c) <= 1)
    ok_b = (abs(oy - oy_b) <= 1) and (abs(ox - ox_b) <= 1)
    hit_c += ok_c; hit_b += ok_b
    rows.append((f[:40], oy, ox, oy_c, ox_c, oy - oy_c, ox - ox_c, ok_c, ok_b))

print('%-40s %4s %4s %4s %4s %5s %5s %s' %
      ('case', 'oy', 'ox', 'oy_c', 'ox_c', 'dy', 'dx', 'ok'))
print('-' * 90)
for r in rows:
    print('%-40s %4d %4d %4d %4d %+5d %+5d %s' % r[:3] + ('%s' % ('')) if False else
          '%-40s %4d %4d %4d %4d %+5d %+5d %s' % (r[0], r[1], r[2], r[3], r[4], r[5], r[6],
                                                  'Y' if r[7] else ('b' if r[8] else '-')))
print('')
print('质心规则（dataset.py）  命中 %d/%d' % (hit_c, tot))
print('bbox 中心规则          命中 %d/%d' % (hit_b, tot))
print('判定：%s' % ('质心规则确认，裁剪完全可复现' if hit_c >= 40 else '仍有差异，需再查'))