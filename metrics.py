"""Segmentation metrics: Dice, IoU, HD95 (spacing-aware), plus boundary statistics."""

import numpy as np
from scipy import ndimage as ndi


def dice(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    s = pred.sum() + gt.sum()
    if s == 0:
        return 1.0
    return 2.0 * (pred & gt).sum() / s


def iou(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    u = (pred | gt).sum()
    if u == 0:
        return 1.0
    return (pred & gt).sum() / u


def _surface_distances(a, b, spacing):
    """Directed surface distances from the boundary of a to the boundary of b."""
    a_b = a ^ ndi.binary_erosion(a)
    b_b = b ^ ndi.binary_erosion(b)
    if not a_b.any() or not b_b.any():
        return None
    dt_b = ndi.distance_transform_edt(~b_b, sampling=spacing)
    return dt_b[a_b]


def hd95(pred, gt, spacing=(1.0, 1.0)):
    """95th percentile symmetric Hausdorff distance, in the unit of `spacing`."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() or not gt.any():
        return float("nan")
    d1 = _surface_distances(pred, gt, spacing)
    d2 = _surface_distances(gt, pred, spacing)
    if d1 is None or d2 is None:
        return float("nan")
    d = np.hstack([d1, d2])
    return float(np.percentile(d, 95))


def boundary_f1(pred, gt, tol=2):
    """Boundary F1 within a tolerance (pixels)."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    pb = pred ^ ndi.binary_erosion(pred)
    gb = gt ^ ndi.binary_erosion(gt)
    if not pb.any() or not gb.any():
        return float("nan")
    dt_g = ndi.distance_transform_edt(~gb)
    dt_p = ndi.distance_transform_edt(~pb)
    precision = (dt_g[pb] <= tol).mean()
    recall = (dt_p[gb] <= tol).mean()
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def all_metrics(pred, gt, spacing=(1.0, 1.0)):
    return {
        "dice": dice(pred, gt),
        "iou": iou(pred, gt),
        "hd95": hd95(pred, gt, spacing),
        "bf1": boundary_f1(pred, gt),
    }


def bootstrap_ci(values, n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean of per-image values."""
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if v.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [rng.choice(v, size=v.size, replace=True).mean() for _ in range(n_boot)]
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))
