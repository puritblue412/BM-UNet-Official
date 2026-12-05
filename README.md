# BM-UNet — official code release

Reference implementation for the paper:

> **Reported pooled Dice: protocol choices match or exceed architecture choice in mammographic lesion segmentation**
> (under review, 2026)

This repository ships the segmentation models used in the paper, the unified
training/evaluation pipeline, and a self-checking evaluation package that
recomputes the reported metrics. The mammographic images and reference masks
themselves are **not** distributed: the private cohort is under institutional
ethics approval (2022K-K007) and is available from the corresponding author on
reasonable request.

An anonymous copy of this repository is browsable at
<https://anonymous.4open.science/r/BM-UNet-Official-771B/>.

## Project structure

```text
BM-UNet-Official/
├── models/
│   ├── bmunet.py            # BM-UNet (multi-scale + edge-enhanced Mamba network)
│   ├── mcam.py              # multi-scale content-aware aggregation module
│   ├── edam.py              # edge detection augment module (incl. EAAM)
│   ├── vmamba.py            # Mamba SS2D backbone
│   ├── vmunet.py            # VM-UNet baseline backbone
│   ├── vmamba_vmunet.py
│   └── selective_scan_torch.py  # pure-PyTorch scan fallback (no CUDA build needed)
├── baselines.py             # U-Net and Attention U-Net baselines
├── more_baselines.py        # Swin-UNet / TransUNet / VM-UNet adapters
│                            # (require the corresponding third-party code)
├── dataset.py               # MammoDataset: loading, cropping, augmentations
├── metrics.py               # Dice / IoU / HD95 / BF1 + bootstrap CIs
├── train.py                 # unified training+validation+test entry point
├── test.py                  # load a checkpoint, evaluate the held-out test split
├── evaluate.py              # independent metric recomputation with golden tests
├── verify_crop_rule.py      # regenerates the 256x256 crops, 41/41 pixel-exact check
├── splits/                  # patient-level splits (single split + five folds)
├── requirements.txt
└── LICENSE
```

## Environment

Python 3.10+, PyTorch 2.0+ with CUDA (a CPU-only box works for the metric
recomputation steps).

```bash
conda create -n bmunet python=3.10 -y
conda activate bmunet
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

`mamba_ssm` is optional: if the CUDA extension cannot be installed, the code
falls back to the pure-PyTorch scan in `models/selective_scan_torch.py`
(slower, numerically equivalent interface). The `ml_collections` package is
only needed by the TransUNet baseline adapter.

## Data

The pipeline expects three things under the path given by `--data`
(default `data/`; change it to your location):

- `images/` and `masks/` — the mammogram crops and binary reference masks
- `manifest.csv` — one row per image: `gt` filename, `patient`, `category`,
  spacing columns and original dimensions
- `splits.json` — patient-level split with keys `train` / `val` / `test`
  (the six files in `splits/` are the exact splits used in the paper)

The data themselves are not included (see above). Everything else runs
unchanged once the archive is placed at the configured path.

## Usage

Training (one architecture, one protocol; the run writes `runs/<model>_<dataset>/`):

```bash
python train.py --model bmunet --epochs 100 --batch 4
python train.py --model unet   --epochs 100
```

Testing (loads a trained checkpoint, evaluates the held-out test split):

```bash
python test.py --model bmunet --checkpoint runs/bmunet_private/best.pth
```

Independent metric recomputation (no model code, no stored intermediates —
Dice/IoU/HD95 rebuilt from the masks alone; four golden tests run first and
the script stops if any fails):

```bash
python evaluate.py --gt <dir with reference masks> --pred <dir with per-model preds> --out recomputed.csv
```

Crop-rule verification (regenerates every 256x256 evaluation crop and asserts
41 of 41 pixel-exact against the archived references):

```bash
python verify_crop_rule.py
```

## Expected runtimes (measured)

| Step | Hardware | Time |
|---|---|---|
| Golden tests + metric recomputation (6 models, 41 test images) | any CPU | < 1 min |
| Crop regeneration + 41/41 verification | any CPU | ~5 min |
| One training run of one architecture (60-epoch cap) | one RTX 5080 Laptop GPU (16 GB) | 0.2-3.2 GPU-hours |
| All six architectures x five folds (full regeneration) | one GPU | ~36 GPU-hours |

## Results and protocols

All numbers, protocol definitions and statistical analyses are reported in the
paper. The evaluation package above recomputes them from the archived masks:
mean/median/IQR and complete-failure counts for the six architectures, and the
five-fold pooled quantities (Tables 8-10 of the paper) by applying the same
step to each `{model}_fold{1..5}` prediction set.

## Third-party baselines

The Swin-UNet and TransUNet adapters wrap the official implementations
([Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet),
[TransUNet](https://github.com/Beckschen/TransUNet)); VM-UNet wraps
[VM-UNet](https://github.com/JCruan519/VM-UNet). Their weights are the
publicly released ones. Please cite those works as well if you use them.

## License

MIT — see [LICENSE](LICENSE).
