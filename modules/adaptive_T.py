import torch
import torch.nn as nn
from modules.fractional_grad import FractionalGradient2D


class AdaptiveT(nn.Module):
    """自适应引导权重 T^(k)，创新点 4 核心模块（公式 20）。

    T = |nabla^alpha ell|^2 / (|nabla^alpha ell|^2 + 1)

    物理意义：
        梯度大处（边缘/纹理）T → 1，照明约束强，紧贴粗估计；
        梯度小处（平坦区域）T → 0，约束弱，允许偏离粗估计。

    参数:
        alpha: 分数阶，默认 0.5
        K:     邻域大小，默认 15
        eps:   数值稳定项，默认 1e-6
    """

    def __init__(self, alpha: float = 0.5, K: int = 15, eps: float = 1e-6):
        super().__init__()
        self.frac_grad = FractionalGradient2D(alpha=alpha, K=K)
        self.eps = eps

    def forward(self, ell: torch.Tensor) -> torch.Tensor:
        """
        参数:
            ell: [B, 1, H, W] 照明层（对数域或线性域均可）
        返回:
            T:   [B, 1, H, W]，值域 [0, 1)
        """
        grad = self.frac_grad(ell)
        # 梯度幅值平方：避免 sqrt 以节省计算，与公式等价
        grad_sq = grad['grad_x'] ** 2 + grad['grad_y'] ** 2   # [B, 1, H, W]
        # 数值稳定形式：等价于 1 / (1 + 1/(grad_sq + eps))
        T = grad_sq / (grad_sq + 1.0 + self.eps)
        return T
