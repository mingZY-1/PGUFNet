# PGUFNet v3.0 — 基于物理引导展开的低光照图像增强

## 项目简介

PGUFNet（Physics-Guided Unfolding Framework Network）是一个面向低光照图像增强的深度学习框架。
核心思路是将 Retinex 分解理论与 ADMM 优化算法展开为 K 步可训练网络，每一步对应一个物理意义明确的子问题求解，同时嵌入深度神经网络模块学习数据驱动的先验。

支持数据集：LOLv1 / LOLv2-real / LOLv2-synthetic 混合训练。

---

## 四大创新点

**★ 创新 1：Retinex-guided Mamba SSM**
在 J-Block 和 L-Block 中引入 Mamba 状态空间模型（SSM），并以 Retinex 分解的照明图作为全局上下文引导，使 SSM 的选择性扫描感知光照分布，改善长程依赖建模。

**★ 创新 2：物理约束嵌入层（PCL）**
J-Block 末端加入 Physical Constraint Layer，将 Retinex 约束 `I = J × L` 直接嵌入网络结构，确保每步输出在物理上自洽，而非仅靠损失函数隐式约束。

**★ 创新 3：边缘引导照明平滑正则**
在能量函数中引入边缘掩码 `M_edge` 对照明梯度加权，平滑区域强制光滑、边缘区域放宽约束，避免传统 TV 正则在边缘处的过度平滑。对应 ADMM 的 e 子问题通过软阈值求解。

**★ 创新 4：迭代自适应引导权重 T⁽ᵏ⁾**
在各展开步之间，用分数阶梯度算子动态计算引导权重矩阵 T⁽ᵏ⁾，使得暗区和纹理区的更新步长自适应调整，逐步收敛至高质量增强结果。

---

## 项目结构

```
F:\low_light\code\
├── train.py                     # 训练入口
├── evaluate.py                  # 评估入口
├── configs\
│   ├── config.yaml              # 完整训练配置
│   └── config_smoke.yaml        # 快速烟雾测试配置
├── networks\
│   ├── pguf_net.py              # PGUFNet 主网络（K=3 Deep Unfolding）
│   ├── j_block.py               # JBlock + PCL（创新 2）
│   ├── l_block.py               # LBlock
│   └── retinex_mamba.py         # RetinexGuidedMambaBlock（创新 1）
├── modules\
│   ├── fractional_grad.py       # 分数阶梯度算子
│   ├── shrink.py                # 软阈值收缩
│   ├── adaptive_T.py            # 迭代自适应权重（创新 4）
│   ├── lsmamba_block.py         # LS-Mamba 基础块
│   └── radial_lsconv.py         # 径向卷积模块
├── losses\
│   └── total_loss.py            # TotalLoss（6 项加权损失）
├── stage1_retinex\
│   └── retinex.py               # RetinexDecomposerV3（粗分解 + 掩码提取）
├── data\
│   └── dataset.py               # LOLDatasetV3
├── checkpoints\                 # 模型权重（训练后生成）
└── results\                     # 日志、评估图片（训练后生成）
```

---

## 环境依赖

```
Python  >= 3.10
PyTorch >= 2.0.0
CUDA    >= 11.8（GPU 训练必须；CPU 可调试但极慢）
```

安装依赖：

```bash
pip install -r requirements.txt
```

> **mamba-ssm 说明**：仅在 Linux + CUDA 环境下可安装。Windows 本机调试时，
> 网络会自动 fallback 到等效的纯 PyTorch 实现（性能略低，用于验证 pipeline）。

---

## 数据集准备

将 LOL 系列数据集按以下结构放置（`data.root` 对应 config 中的路径）：

```
F:\low_light\data\
├── LOLv1\
│   ├── Train\
│   │   ├── input\      # 低光图（485 张）
│   │   └── target\     # 正常光（485 张）
│   └── Test\
│       ├── input\      # 低光图（15 张）
│       └── target\
├── LOLv2\
│   ├── Real_captured\
│   │   ├── Train\
│   │   │   ├── Low\
│   │   │   └── Normal\
│   │   └── Test\
│   │       ├── Low\
│   │       └── Normal\
│   └── Synthetic\
│       ├── Train\
│       │   ├── Low\
│       │   └── Normal\
│       └── Test\
│           ├── Low\
│           └── Normal\
```

文件名需严格对应（低光 / 正常光同名，扩展名相同）。

---

## 训练

**烟雾测试**（2 epochs，CPU 可跑，约 2 分钟）：
```bash
python train.py --config configs/config_smoke.yaml
```

**完整训练**（100 epochs，需 GPU）：
```bash
python train.py --config configs/config.yaml
```

**从检查点恢复**：
```bash
python train.py --config configs/config.yaml --resume checkpoints/latest.pth
```

训练产物：
- `checkpoints/best.pth`    — 验证集 PSNR 最高的权重
- `checkpoints/latest.pth`  — 最新一轮权重
- `checkpoints/epoch_XXXX.pth` — 每 20 epoch 定期备份

---

## 评估

**在三个测试集上评估（默认 256×256 中心裁剪）**：
```bash
python evaluate.py --checkpoint checkpoints/best.pth
```

**整图评估（保留原始分辨率）**：
```bash
python evaluate.py --checkpoint checkpoints/best.pth --full_res
```

**指定数据集 + 保存增强图片**：
```bash
python evaluate.py --checkpoint checkpoints/best.pth \
                   --datasets lolv1 lolv2_real \
                   --save_images results/eval_images
```

输出格式示例：
```
──────────────────────────────────────────────────────────────
数据集                 样本数  PSNR (dB)     SSIM     ms/张
──────────────────────────────────────────────────────────────
lolv1                    15    23.6500   0.8712      18ms
lolv2_real              100    22.1300   0.8490      21ms
lolv2_synthetic         200    24.3100   0.9010      19ms
──────────────────────────────────────────────────────────────
全部平均                315    23.4800   0.8820
──────────────────────────────────────────────────────────────
```

---

## 跨平台部署（Windows → Ubuntu）

只需修改 `configs/config.yaml` 中的一行：

```yaml
data:
  # root: 'F:\low_light\data'   # Windows（注释掉）
  root: '/mnt/data/lol'         # Ubuntu 服务器（取消注释）
```

同时建议在 Ubuntu 上开启混合精度以加速训练：

```yaml
train:
  mixed_precision: true
```

其余配置无需改动。

---

## 引用 / License

本项目用于学术研究，代码仅供学习参考。

如引用本工作，请注明：
> PGUFNet v3.0: Physics-Guided Unfolding Framework for Low-Light Image Enhancement, 2025.

License: MIT
