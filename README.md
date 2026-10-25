

# BM-UNet: A Multi-scale and Edge-Enhanced Mamba Network for Breast Lesion Segmentation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📖 Introduction

This repository is the **official PyTorch implementation** of the paper: 
> **"BM-UNet: A Multi-scale and Edge-Enhanced Mamba Network for Breast Lesion Segmentation"**

**BM-UNet** is a novel framework designed for accurate breast lesion segmentation in mammography. To address the challenges of extreme scale variations and blurred boundaries in dense breast tissue, we propose:
*   **MCAM (Multi-scale Content-Aware Aggregation Module)**: Compensates for Mamba's over-smoothing of high-frequency details by fusing global linear attention with local multi-scale dilated convolutions.
*   **EDAM (Edge Detection Augment Module)**: Enhances multi-directional edge responses and resolves low-contrast boundary ambiguity via parallel directional convolutions and an Edge-Aware Attention Module (EAAM).

The model achieves state-of-the-art performance on both the public **INbreast dataset** (Dice: 92.5%, HD95: 5.68 mm) and a challenging **private clinical dataset** (Dice: 89.6%, HD95: 7.09 mm), while maintaining a highly favorable accuracy-efficiency trade-off (9.36 GFLOPs).


## 📁 Project Structure

```text
BM-UNet-Official/
├── models/                  # 核心网络结构代码
│   ├── __init__.py
│   ├── bmunet.py            # BM-UNet 整体架构
│   ├── mcam.py              # 多尺度内容感知聚合模块
│   ├── edam.py              # 边缘检测增强模块 (含 EAAM)
│   ├── vmamba.py            # Mamba SS2D 主干网络
│   ├── baseline_vmunet.py   # 对比基线：VM-UNet
│   └── baseline_vmamba.py   # 对比基线的 Mamba 主干
├── utils/                   # 数据处理与指标计算工具
│   ├── __init__.py
│   ├── dataset.py           # 数据加载器 (待补充)
│   └── metrics.py           # Dice, IoU, HD95 计算 (待补充)
├── train.py                 # 模型训练脚本
├── test.py                  # 模型测试/推理脚本
├── requirements.txt         # 环境依赖
└── README.md                # 说明文档
```



## ⚙️ Installation & Requirements

We highly recommend using an Anaconda environment. 

1. Clone this repository:
```bash
git clone https://github.com/your-username/BM-UNet-Official.git
cd BM-UNet-Official
```

2. Create a new conda environment and install dependencies:
```bash
conda create -n bmunet python=3.10 -y
conda activate bmunet

# Install PyTorch (Please adjust CUDA version according to your GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```
*(Note: If you encounter issues installing `mamba_ssm`, please refer to the official [Mamba repository](https://github.com/state-spaces/mamba) for detailed installation instructions, which usually require `causal-conv1d` and a compatible CUDA toolkit.)*



## 📊 Datasets

The code is evaluated on the following datasets:
1.  **INbreast**: A public full-field digital mammography dataset. ([Link](https://www.kaggle.com/datasets/ramanathansp20/inbreast-dataset))
2.  **Private Dataset**: A challenging in-house dataset containing 217 histopathologically confirmed lesions (masses, calcifications, architectural distortions, asymmetries).

*For data privacy and ethical restrictions, the private dataset cannot be made publicly available. Researchers can organize their own data following the format in `utils/dataset.py`.*



## 🚀 Usage

### 1. Training
To train the BM-UNet model from scratch on the INbreast dataset:

```bash
python train.py --dataset INbreast --data_path /path/to/your/data --epochs 100 --batch_size 16 --lr 4e-3
```

### 2. Testing / Inference
To evaluate the pre-trained model and generate segmentation masks:

```bash
python test.py --dataset INbreast --checkpoint /path/to/best_model.pth --save_results
```

### 3. Training Baselines
To train the baseline (e.g., VM-UNet) for comparison:

```bash
python train.py --model vmunet --dataset INbreast ...
```



## 📈 Main Results

| Method | INbreast Dice (%) | INbreast IoU (%) | INbreast HD95 (mm) | Private Dice (%) | Private HD95 (mm) | Params (M) | FLOPs (G) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net | 84.2 | 79.2 | 9.25 | 81.2 | 10.88 | 32.21 | 14.52 |
| Attention U-Net | 86.0 | 80.1 | 7.89 | 83.3 | 9.56 | 36.42 | 17.81 |
| TransUNet | 88.1 | 81.3 | 7.73 | 84.8 | 9.23 | 102.4 | 30.26 |
| Swin-UNet | 88.9 | 84.5 | 7.31 | 85.6 | 8.95 | 41.27 | 12.48 |
| VM-UNet | 89.4 | 85.4 | 8.12 | 88.9 | 8.22 | 24.64 | 9.27 |
| HTU-Net | 91.3 | 87.2 | 6.28 | 88.6 | 8.35 | 42.38 | 48.65 |
| **BM-UNet (Ours)** | **92.5** | **89.8** | **5.68** | **89.6** | **7.09** | **31.02** | **9.36** |

*For more details (e.g., ablation studies, cross-dataset generalization, and failure case analysis), please refer to our paper.*



## 🖼️ Visualization & Failure Cases
![Failure Case Analysis](assets/failure_case.png)
*Figure: Failure case analysis on dense breast tissue. The error map indicates over-segmentation (red) and missed detection (green) caused by low contrast.*



## 📝 Citation

If you find this code or our paper useful in your research, please consider citing:

```bibtex
@article{yourname2024bmunet,
  title={BM-UNet: A Multi-scale and Edge-Enhanced Mamba Network for Breast Lesion Segmentation},
  author={Your Name, Co-author 1, Co-author 2},
  journal={Biomedical Signal Processing and Control},
  year={2024},
  publisher={Elsevier}
}
```

## 📧 Contact & Acknowledgements
*   If you have any questions, feel free to open an issue or contact the corresponding author at `your-email@institution.edu.cn`.
*   We sincerely thank the authors of [VM-UNet](https://github.com/JCruan519/VM-UNet) and [Mamba](https://github.com/state-spaces/mamba) for their excellent open-source code.

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
