"""Unified training / evaluation entry point for all segmentation models.

Every model sees the same split, the same preprocessing and the same schedule, so
the comparison in the paper is a controlled one.

Usage:
    python train.py --model bmunet --dataset private --epochs 100
    python train.py --model unet  --dataset private --epochs 100 --sanity 10
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import MammoDataset, collate  # noqa: E402
from metrics import all_metrics, bootstrap_ci  # noqa: E402

# --------------------------------------------------------------- determinism
def _seed_everything(seed):
    import random as _r
    import numpy as _np
    seed = int(seed)
    _r.seed(seed)
    _np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return seed


def _worker_init(worker_id):
    import random as _r
    import numpy as _np
    s = (torch.initial_seed() + int(worker_id)) % (2 ** 31)
    _r.seed(s)
    _np.random.seed(s % (2 ** 32))


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------- models
def build_model(name, size=256):
    if name in ("bmunet", "bmunet_no_mcam", "bmunet_no_edam"):
        from models.bmunet import BMUNet
        return BMUNet(input_channels=3, num_classes=1,
                      depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1],
                      use_checkpoint=True,
                      use_mcam=(name != "bmunet_no_mcam"),
                      use_edam=(name != "bmunet_no_edam"))
    if name == "unet":
        from baselines import UNet
        return UNet(in_ch=1)
    if name == "attunet":
        from baselines import AttentionUNet
        return AttentionUNet(in_ch=1)
    if name == "swinunet":
        from more_baselines import SwinUNetAdapter
        return SwinUNetAdapter(size)
    if name == "transunet":
        from more_baselines import TransUNetAdapter
        return TransUNetAdapter(size)
    if name == "vmunet":
        from more_baselines import VMUNetAdapter
        return VMUNetAdapter(size)
    raise ValueError(f"unknown model: {name}")


NEEDS_RGB = {"bmunet", "bmunet_no_mcam", "bmunet_no_edam"}


# ----------------------------------------------------------------------------- loss
def dice_loss(pred, target, eps=1e-6):
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


def criterion(pred, target, pos_weight=None):
    bce = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), target, reduction="none")
    if pos_weight:
        w = torch.where(target > 0.5, float(pos_weight), 1.0)
        bce = bce * w
    bce = bce.mean()
    return 0.5 * bce + 0.5 * dice_loss(pred, target)


# ----------------------------------------------------------------------------- data
def load_manifest(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def make_loader(args, split, train):
    ds = MammoDataset(args.data, load_manifest(args.manifest), args.splits, split,
                      size=args.size, train=train, patch=bool(args.patch), crop=args.crop)
    g = torch.Generator()
    g.manual_seed(int(getattr(args, "seed", 0)) + (1 if train else 0))
    return DataLoader(ds, batch_size=args.batch, shuffle=train, num_workers=args.workers,
                      collate_fn=collate, pin_memory=True, drop_last=train,
                      worker_init_fn=_worker_init, generator=g)


# ----------------------------------------------------------------------------- loops
def run_epoch(model, loader, opt, scaler, device, train, args, limit=0):
    model.train() if train else model.eval()
    total, n = 0.0, 0
    skipped_nonfinite = 0
    for i, batch in enumerate(loader):
        if limit and i >= limit:
            break
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        if args.model in NEEDS_RGB:
            x = x.repeat(1, 3, 1, 1)

        with torch.set_grad_enabled(train):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                out = model(x)
            with torch.autocast("cuda", enabled=False):
                out = torch.nan_to_num(out.float(), nan=0.5, posinf=1.0, neginf=0.0)
                loss = criterion(out, y, args.pos_weight)

            if train:
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    skipped_nonfinite += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()
    rows = []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"]
        if args.model in NEEDS_RGB:
            x = x.repeat(1, 3, 1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
            out = model(x)
        pred = (out.float() > 0.5).cpu().numpy()[:, 0]
        gt = (y.numpy()[:, 0] > 0.5)
        for j in range(pred.shape[0]):
            sp = batch["spacing"][j]
            oh = float(batch["orig_h"][j]) or float(args.orig_h)
            ow = float(batch["orig_w"][j]) or float(args.orig_w)
            # evaluation grid is 1:1 with the 1024 storage grid only when
            # the patch side equals the network input side
            if args.patch:
                k = float(args.crop) / float(args.size)
            else:
                k = 1024.0 / float(args.size)
            dy = sp * oh / 1024.0 * k
            dx = sp * ow / 1024.0 * k
            m = all_metrics(pred[j], gt[j], spacing=(dy, dx))
            rows.append({"key": batch["key"][j], "category": batch["category"][j],
                         "patient": batch["patient"][j], **m})
    return rows


def summarise(rows):
    out = {}
    for k in ("dice", "iou", "hd95", "bf1"):
        vals = [r[k] for r in rows if not np.isnan(r[k])]
        if not vals:
            continue
        out[k] = float(np.mean(vals))
        out[k + "_ci"] = bootstrap_ci(vals)
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bmunet")
    ap.add_argument("--dataset", default="private")
    ap.add_argument("--data", default=r"data")
    ap.add_argument("--manifest", default=r"data\manifest.csv")
    ap.add_argument("--splits", default=r"data\splits.json")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--orig-h", type=int, default=3584)
    ap.add_argument("--orig-w", type=int, default=2816)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--out", default="")
    ap.add_argument("--sanity", type=int, default=0, help="limit train batches per epoch")
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--patch", type=int, default=0)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--no-cudnn", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="", help="suffix appended to the run directory")
    args = ap.parse_args()
    _seed_everything(args.seed)

    if args.no_cudnn:
        torch.backends.cudnn.enabled = False

    args.out = args.out or os.path.join(
        "runs", f"{args.model}_{args.dataset}" + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    # RNG is seeded by _seed_everything(args.seed)

    train_loader = make_loader(args, "train", True)
    val_loader = make_loader(args, "val", False)
    test_loader = make_loader(args, "test", False)
    print(f"train {len(train_loader.dataset)} | val {len(val_loader.dataset)} | test {len(test_loader.dataset)}")

    model = build_model(args.model, args.size).to(device)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model {args.model}: {n_par:.1f} M parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, min(5, args.epochs // 10))

    def lr_lambda(ep):
        if ep < warm:
            return (ep + 1) / warm
        p = (ep - warm) / max(1, args.epochs - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = None  # bf16 autocast does not need gradient scaling

    best, bad, history = -1.0, 0, []
    start_ep = 1
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, bad, history = ck["best"], ck["bad"], ck["history"]
        start_ep = ck["epoch"] + 1
        print(f"resuming from epoch {start_ep - 1} (best val dice {best:.4f})")

    for ep in range(start_ep, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, opt, scaler, device, True, args, limit=args.sanity)
        va_rows = evaluate(model, val_loader, device, args)
        va = float(np.mean([r["dice"] for r in va_rows]))
        sched.step()
        torch.cuda.empty_cache()
        mem = torch.cuda.memory_reserved() / 1024 ** 3
        history.append({"epoch": ep, "train_loss": tr, "val_dice": va, "sec": time.time() - t0})
        print(f"epoch {ep:3d} | loss {tr:.4f} | val dice {va:.4f} | "
              f"{time.time()-t0:.0f}s | gpu {mem:.1f} GB")
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best,
                    "bad": bad, "history": history},
                   os.path.join(args.out, "ckpt.pt"))

        if va > best:
            best, bad = va, 0
            torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {ep}")
                break

        if args.sanity:
            print("sanity mode: stopping after one epoch")
            break

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pth"), map_location=device))
    test_rows = evaluate(model, test_loader, device, args)
    with open(os.path.join(args.out, "per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(test_rows[0].keys()))
        w.writeheader()
        w.writerows(test_rows)
    summary = summarise(test_rows)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"model": args.model, "dataset": args.dataset, "params_M": n_par,
                   "test": summary}, f, indent=2)
    print("test:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

