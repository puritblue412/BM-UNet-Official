"""test.py - load a trained checkpoint and evaluate the held-out test split.

Reuses the same loader, metric and model-construction code as train.py, so the
numbers reported here come from exactly the protocol used during training.

Usage:
    python test.py --model bmunet --checkpoint runs/bmunet_private/best.pth
    python test.py --model unet  --checkpoint runs/unet_private/best.pth

Outputs (in <checkpoint>_eval/):
    per_image.csv   one row per lesion: dice / iou / hd95 / bf1 + counts
    summary.json    mean metrics with bootstrap 95% CIs
"""

import argparse
import csv
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import (_seed_everything, build_model, evaluate,  # noqa: E402
                   make_loader, summarise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bmunet")
    ap.add_argument("--checkpoint", required=True,
                    help="path to best.pth (bare state_dict) or ckpt.pt")
    ap.add_argument("--data", default=r"data")
    ap.add_argument("--manifest", default=r"data\manifest.csv")
    ap.add_argument("--splits", default=r"data\splits.json")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    _seed_everything(args.seed)

    args.out = args.out or os.path.splitext(args.checkpoint)[0] + "_eval"
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    model = build_model(args.model, args.size).to(device)
    ck = torch.load(args.checkpoint, map_location=device)
    state = ck.get("model", ck)  # best.pth is a bare state_dict; ckpt.pt wraps it
    model.load_state_dict(state)
    print("loaded", args.checkpoint)

    loader = make_loader(args, "test", False)
    print("test images:", len(loader.dataset))
    rows = evaluate(model, loader, device, args)

    with open(os.path.join(args.out, "per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"model": args.model, "test": summary}, f, indent=2)
    print("test:", json.dumps(summary, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
