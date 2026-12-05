"""Unified dataset for the mammography segmentation experiments.

Reads the preprocessing manifest and a patient-level split file, so every model
sees exactly the same images in exactly the same subsets.
"""

import json
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


class MammoDataset(Dataset):
    def __init__(self, root, manifest, split_json, split, size=512, train=False,
                 patch=False, crop=512):
        with open(split_json, encoding="utf-8") as f:
            split_data = json.load(f)
        self.size = size
        self.train = train
        self.patch = patch
        self.crop = crop

        self.items = []
        for r in manifest:
            if split != "all" and split_data["images"].get(r["key"]) != split:
                continue
            self.items.append({
                "key": r["key"],
                "image": f"{root}/images/{r['key']}.png",
                "mask": f"{root}/masks/{r['key']}.png",
                "category": r.get("category", ""),
                "patient": r.get("patient", ""),
                "spacing": float(r["spacing_mm"]) if r["spacing_mm"] not in ("", "None") else 0.085,
                "orig_h": int(float(r.get("orig_h") or 0) or 0),
                "orig_w": int(float(r.get("orig_w") or 0) or 0),
            })
        if not self.items:
            raise RuntimeError(f"no items for split '{split}'")

    def __len__(self):
        return len(self.items)

    def _crop_patch(self, img, msk):
        """Crop a square window around the lesion; training uses a random positive pixel."""
        w, h = img.size
        c = min(self.crop, w, h)
        arr = np.asarray(msk) > 127
        ys, xs = np.nonzero(arr)
        if len(ys) == 0:
            cx, cy = w // 2, h // 2
        elif self.train and random.random() < 0.7:
            i = random.randrange(len(ys))
            cx, cy = int(xs[i]), int(ys[i])
            jitter = c // 4
            cx += random.randint(-jitter, jitter)
            cy += random.randint(-jitter, jitter)
        else:
            cx, cy = int(xs.mean()), int(ys.mean())
        cx = max(c // 2, min(w - c // 2, cx))
        cy = max(c // 2, min(h - c // 2, cy))
        box = (cx - c // 2, cy - c // 2, cx + c // 2, cy + c // 2)
        return img.crop(box), msk.crop(box)

    def _augment(self, img, msk):
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            msk = msk.transpose(Image.FLIP_LEFT_RIGHT)

        angle = random.uniform(-10, 10)
        img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=0)
        msk = msk.rotate(angle, resample=Image.NEAREST, fillcolor=0)

        if random.random() < 0.5:
            scale = random.uniform(0.9, 1.1)
            w, h = img.size
            nw, nh = int(w * scale), int(h * scale)
            img = img.resize((nw, nh), Image.BICUBIC)
            msk = msk.resize((nw, nh), Image.NEAREST)
            left = max(0, (nw - w) // 2)
            top = max(0, (nh - h) // 2)
            img = img.crop((left, top, left + w, top + h))
            msk = msk.crop((left, top, left + w, top + h))

        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))
        if random.random() < 0.5:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.1))
        return img, msk

    def __getitem__(self, idx):
        it = self.items[idx]
        img = Image.open(it["image"]).convert("L")
        msk = Image.open(it["mask"]).convert("L")

        if self.patch:
            img, msk = self._crop_patch(img, msk)

        if self.train:
            img, msk = self._augment(img, msk)
        else:
            img = img.resize((self.size, self.size), Image.BILINEAR)
            msk = msk.resize((self.size, self.size), Image.NEAREST)

        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BILINEAR)
            msk = msk.resize((self.size, self.size), Image.NEAREST)

        x = np.asarray(img, dtype=np.float32) / 255.0
        y = (np.asarray(msk, dtype=np.float32) > 127).astype(np.float32)

        # per-image standardisation, matching the manuscript's description
        x = (x - x.mean()) / (x.std() + 1e-6)

        return {
            "image": torch.from_numpy(x).unsqueeze(0),
            "mask": torch.from_numpy(y).unsqueeze(0),
            "key": it["key"],
            "category": it["category"],
            "patient": it["patient"],
            "spacing": it["spacing"],
            "orig_h": it["orig_h"],
            "orig_w": it["orig_w"],
        }


def collate(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "key": [b["key"] for b in batch],
        "category": [b["category"] for b in batch],
        "patient": [b["patient"] for b in batch],
        "spacing": [b["spacing"] for b in batch],
        "orig_h": [b["orig_h"] for b in batch],
        "orig_w": [b["orig_w"] for b in batch],
    }
