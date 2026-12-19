# 扩散模型的训练—采样解耦：从 DDPM 到 DDIM 与无分类器引导

机器学习课程阅读报告仓库。围绕“训练目标与采样过程可以解耦”这一主线，精读并对比三篇扩散模型论文：

- **DDPM** — Denoising Diffusion Probabilistic Models (Ho, Jain & Abbeel, NeurIPS 2020)
- **DDIM** — Denoising Diffusion Implicit Models (Song, Meng & Ermon, ICLR 2021)
- **CFG** — Classifier-Free Diffusion Guidance (Ho & Salimans, 2022)

报告除梳理公式、实验表格、评估协议与原文表述中的不一致之处外，还包含一个**二维 8 高斯混合机制实验**，用于检查 DDIM 少步数优势、固定初始噪声的一致性，以及 CFG 的多样性—匹配权衡。该实验不是 CIFAR-10 / ImageNet 结果的复现，报告与代码中均已明确标注。

## 仓库结构

```text
.
├── report/
│   ├── reading_report.pdf      # 最终阅读报告（17 页）
│   └── build_report.py         # 用 ReportLab 生成 PDF
├── repro/
│   ├── toy_diffusion.py        # 二维机制实验：训练、采样、指标、图表
│   └── results/
│       ├── metrics.json        # 全部实验数值
│       ├── *.pt                # 训练好的小模型与固定噪声采样
│       ├── run.log             # 最近一次运行日志
│       └── figures/            # 报告中的 5 张图
├── requirements.txt
└── .gitignore
```

## 快速开始

```bash
pip install -r requirements.txt

# 1) 复现二维实验（CPU 即可；约数分钟）
python repro/toy_diffusion.py --steps 2000

# 2) 生成阅读报告 PDF
python report/build_report.py
```

脚本使用相对脚本自身的路径定位 `repro/results`，因此也可以从仓库根目录直接运行。若已有 `results/uncond.pt` 和 `results/cond.pt`，可加 `--reuse` 跳过训练、只重新评估与绘图：

```bash
python repro/toy_diffusion.py --steps 2000 --reuse
```

报告生成脚本在 Windows 下注册 `msyh.ttc` / `msyhbd.ttc` / `consola.ttf` / `times.ttf` / `cambria.ttc` 等字体；在非 Windows 环境运行时，请将 `build_report.py` 顶部的 `FONT_DIR` 与字体文件名替换为本机可用的中文字体与数学符号字体。

## 二维实验结果摘要

实验设置：8 个高斯类、每类 2500 个训练样本、T=400、无条件与条件 MLP 各训练 2000 步；评估使用 1500 个样本、2 个随机种子，指标为 RBF-MMD²。

**DDPM vs DDIM（同一无条件网络）**

| S | DDPM (η=1) MMD² | DDIM (η=0) MMD² |
|---:|---:|---:|
| 10 | 0.01103 | 0.00341 |
| 20 | 0.00695 | 0.00121 |
| 50 | 0.00365 | 0.00068 |
| 100 | 0.00245 | 0.00048 |
| 200 | 0.00183 | 0.00045 |
| 400 | 0.00208 | 0.00044 |

**CFG（条件模型，S=100、η=0）**

| w | MMD² | 类内标准差 | 最近中心准确率 |
|---:|---:|---:|---:|
| 0.0 | 0.00019 | 0.2493 | 92.7% |
| 0.5 | 0.00200 | 0.1329 | 100% |
| 1.0 | 0.00494 | 0.0715 | 100% |
| 2.0 | 0.00656 | 0.0209 | 100% |
| 3.0 | 0.00611 | 0.0061 | 100% |

固定 `x_T` 时，DDIM 在 10/20/50 步下相对 400 步的“最近高斯中心”标签一致率分别为 98.0%、98.0%、99.5%，支持“高层模式一致”，但不等于逐点相同。

## 报告中的主要核对结论

- DDPM 的 FID **3.17 相对训练集**；相对测试集为 **5.24**。NLL 测试集不高于 **3.75 bits/dim（3.72）**。
- DDIM 加速口径在摘要（10×–50×）与引言（10×–100×）不一致；S=1000 时原文的 σ̂ 随机采样 FID（3.17）仍好于确定性 DDIM（4.04）。
- CFG 原文对 64×64 结果称 FID 随引导强度“monotonically decreasing”，但表 1/表 2 显示 FID 在最佳小 w 后上升；报告以表格为准并指出该表述问题。

## 数据与论文

本仓库不包含论文 PDF；报告引用 arXiv 编号：

- DDPM: <https://arxiv.org/abs/2006.11239>
- DDIM: <https://arxiv.org/abs/2010.02502>
- CFG: <https://arxiv.org/abs/2207.12598>

二维实验的数据由代码即时生成，不需要外部数据集。

## 复现边界

本仓库验证的是三个机制的**方向与定性关系**，不是论文的大规模结果。二维实验的网络规模、训练步数、采样步数均远小于论文；MMD² 的绝对值不能与 CIFAR-10/ImageNet 的 FID 直接比较。不同硬件或 PyTorch 版本可能导致末位小数差异。
