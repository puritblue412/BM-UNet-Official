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
├── assets/                  # README 展示图片
├── train.py                 # 模型训练脚本
├── test.py                  # 模型测试/推理脚本
├── requirements.txt         # 环境依赖
└── README.md                # 说明文档
