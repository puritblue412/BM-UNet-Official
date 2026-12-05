#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate.py — 独立重算分割指标（不读取任何旧 CSV 的中间量）

按 worklist 第七节 spec 实现：
  1. tp / fp / fn / pred_pixels / gt_pixels 全部从掩膜独立重算
  2. 同时输出 zero_overlap=(tp==0) 与 dice_zero=(dice==0) 两个布尔列
  3. 连通域：n_comp_gt / n_comp_pred(>=20px) / largest_frac
  4. 从文件名解析 lesion_key（去掉 _LCC|_LMLO|_RCC|_RMLO）与 view
  5. 启动时自检 4 个 golden test

用法:
  python -I evaluate.py --gt /path/to/gt --pred /path/to/pred_root --out recomputed.csv
只读输入；输出写到 --out。
"""
import argparse
import csv
import math
import os
import re
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

VIEW_RE = re.compile(r"_(LCC|RCC|LMLO|RMLO)_")
MIN_COMP = 20


# ---------------------------------------------------------------- golden tests
def _dice(a, b):
    inter = np.logical_and(a, b).sum()
    tot = a.sum() + b.sum()
    return 0.0 if tot == 0 else 2.0 * inter / tot


def _hd95_mm(a, b, sy, sx):
    """95 分位 Hausdorff，按各向异性 spacing 换算到 mm。"""
    if a.sum() == 0 or b.sum() == 0:
        return float("nan")
    # 只取边界点：掩膜减去自身腐蚀
    ea = np.logical_xor(a, ndimage.binary_erosion(a))
    eb = np.logical_xor(b, ndimage.binary_erosion(b))
    pa = np.argwhere(ea).astype(np.float64)
    pb = np.argwhere(eb).astype(np.float64)
    if len(pa) == 0 or len(pb) == 0:
        return float("nan")
    pa[:, 0] *= sy
    pa[:, 1] *= sx
    pb[:, 0] *= sy
    pb[:, 1] *= sx
    da, _ = cKDTree(pb).query(pa)
    db, _ = cKDTree(pa).query(pb)
    return float(np.percentile(np.concatenate([da, db]), 95))


def run_golden_tests():
    g = np.zeros((16, 16), bool)
    g[4:10, 4:10] = True
    zero = np.zeros_like(g)
    ones = np.ones((16, 16), bool)
    one_px = np.zeros((16, 16), bool)
    one_px[0, 0] = True
    n = ones.size

    checks = [
        ("Dice(g,g)==1", _dice(g, g), 1.0),
        ("Dice(g,zeros)==0", _dice(g, zero), 0.0),
        ("symmetry", _dice(g, one_px), _dice(one_px, g)),
        ("Dice(ones,ones)==1", _dice(ones, ones), 1.0),
        ("Dice(ones,1px)==2/(N+1)", _dice(ones, one_px), 2.0 / (n + 1)),
    ]
    ok = True
    for name, got, want in checks:
        good = abs(got - want) < 1e-12
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name}: got={got!r} want={want!r}")
    if not ok:
        sys.exit("golden test failed — 评估器本身不可信，停止。")
    print("golden tests: 全部通过\n")


# ------------------------------------------------------------------ per-image
def load_pair(gpath, ppath):
    g = np.asarray(Image.open(gpath).convert("L")) > 127
    p = np.asarray(Image.open(ppath).convert("L")) > 127
    if g.shape != p.shape:
        raise ValueError(f"shape mismatch {g.shape} vs {p.shape}: {gpath}")
    return g, p


def comp_stats(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return 0, 0, 0.0
    sizes = np.bincount(lab.ravel())[1:]
    big = int((sizes >= MIN_COMP).sum())
    largest_frac = float(sizes.max() / sizes.sum()) if sizes.sum() else 0.0
    return int(n), big, largest_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="GT 目录")
    ap.add_argument("--pred", required=True, help="预测根目录（子目录=模型名）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", default=None,
                    help="manifest_all.csv，提供 spacing_y_mm/spacing_x_mm")
    args = ap.parse_args()

    print("running golden tests …")
    run_golden_tests()

    spacing = {}
    if args.spacing and os.path.exists(args.spacing):
        with open(args.spacing, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                key = os.path.basename(r["gt"]).rsplit(".", 1)[0]
                spacing[key] = (float(r["spacing_y_mm"]), float(r["spacing_x_mm"]))

    gt_files = {f.rsplit(".", 1)[0]: f for f in os.listdir(args.gt)}
    models = [d for d in sorted(os.listdir(args.pred))
              if os.path.isdir(os.path.join(args.pred, d))]
    print(f"GT: {len(gt_files)}   models: {models}\n")

    rows = []
    for model in models:
        mdir = os.path.join(args.pred, model)
        files = {f.rsplit(".", 1)[0]: f for f in os.listdir(mdir)}
        for stem, gfile in sorted(gt_files.items()):
            if stem not in files:
                continue
            g, p = load_pair(os.path.join(args.gt, gfile),
                             os.path.join(mdir, files[stem]))
            tp = int(np.logical_and(g, p).sum())
            fp = int(np.logical_and(p, ~g).sum())
            fn = int(np.logical_and(g, ~p).sum())
            gpx, ppx = int(g.sum()), int(p.sum())
            d = 0.0 if (gpx + ppx) == 0 else 2.0 * tp / (gpx + ppx)
            sy, sx = spacing.get(stem, (1.0, 1.0))
            n_gt, big_gt, lf_gt = comp_stats(g)
            n_pr, big_pr, lf_pr = comp_stats(p)

            rows.append({
                "case_id": f"{model}__{stem}",
                "model": model,
                "lesion_key": VIEW_RE.split(stem)[0],
                "view": (VIEW_RE.split(stem)[1] if len(VIEW_RE.split(stem)) > 1 else ""),
                "dice": d,
                "dice_percent": 100.0 * d,
                "hd95": _hd95_mm(g, p, sy, sx),
                "distance_unit": "mm",
                "status": "ok",
                "tp": tp, "fp": fp, "fn": fn,
                "pred_pixels": ppx, "gt_pixels": gpx,
                "height": g.shape[0], "width": g.shape[1],
                "spacing_y": sy, "spacing_x": sx,
                "zero_overlap": tp == 0,
                "dice_zero": d == 0.0,
                "n_comp_gt": n_gt, "n_comp_pred": n_pr,
                "comp_ge20_gt": big_gt, "comp_ge20_pred": big_pr,
                "largest_frac_gt": round(lf_gt, 4),
                "largest_frac_pred": round(lf_pr, 4),
                "pred_path": os.path.join(mdir, files[stem]),
                "gt_path": os.path.join(args.gt, gfile),
            })

    with open(args.out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} rows -> {args.out}\n")
    print(f"{'model':<11}{'n':>4}{'mean':>8}{'median':>8}"
          f"{'tp==0':>7}{'dice==0':>9}{'@<0.25':>8}")
    print("-" * 55)
    for m in models:
        v = [r["dice"] for r in rows if r["model"] == m]
        if not v:
            continue
        zo = sum(r["zero_overlap"] for r in rows if r["model"] == m)
        dz = sum(r["dice_zero"] for r in rows if r["model"] == m)
        print(f"{m:<11}{len(v):>4}{np.mean(v):>8.3f}{np.median(v):>8.3f}"
              f"{zo:>7}{dz:>9}{sum(x < 0.25 for x in v):>8}")


if __name__ == "__main__":
    main()
