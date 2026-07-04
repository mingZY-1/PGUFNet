import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


def _binomial_coeffs(alpha: float, K: int) -> list:
    """递推计算广义二项系数 C(alpha, k), k=0..K-1."""
    c = [1.0]
    for k in range(1, K):
        c.append(c[-1] * (alpha - k + 1) / k)
    return c


def _build_kernel(alpha: float, K: int, h: float) -> torch.Tensor:
    """构造因果型分数阶差分核 [K]，公式顺序（k=0 在 index 0）。

    数学形式: nabla^alpha u(x) = (1/h^alpha) * sum_{k=0}^{K-1} (-1)^k C(alpha,k) u(x-k)
    返回值: kernel[k] = (-1)^k * C(alpha,k) / h^alpha，绝对值单调递减。
    存入 buffer 前需 flip(0) 以适配 PyTorch cross-correlation。
    """
    c = _binomial_coeffs(alpha, K)
    kernel = torch.tensor(
        [(-1) ** k * ck for k, ck in enumerate(c)], dtype=torch.float32
    ) / (h ** alpha)
    return kernel  # 公式顺序，未翻转，|kernel[0]| >= |kernel[1]| >= ...


class FractionalGradient2D(nn.Module):
    """二维分数阶梯度算子 (Riemann-Liouville 离散化)。

    参数:
        alpha: 分数阶，0 < alpha < 2，通常取 0.5
        K:     邻域大小，默认 15
        h:     步长（像素间距），默认 1.0

    输入:  x      [B, C, H, W]
    输出:  dict
        'grad_x'   [B, C, H, W]  x 方向分数阶梯度
        'grad_y'   [B, C, H, W]  y 方向分数阶梯度
        'grad_mag' [B, C, H, W]  梯度幅值 sqrt(gx^2 + gy^2)
    """

    def __init__(self, alpha: float = 0.5, K: int = 15, h: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.K = K
        self.h = h

        # flip(0): 最右侧对应 k=0（当前位置），适配 PyTorch cross-correlation + 左侧 padding
        kernel_1d = _build_kernel(alpha, K, h).flip(0)          # [K]
        self.register_buffer('kernel_x', kernel_1d.view(1, 1, 1, K))
        self.register_buffer('kernel_y', kernel_1d.view(1, 1, K, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x: [B, C, H, W]
        """
        B, C, H, W = x.shape
        K = self.K

        # x 方向: 左侧 padding K-1，因果差分沿 W 维展开
        x_pad_x = F.pad(x, (K - 1, 0, 0, 0), mode='replicate')
        kx = self.kernel_x.expand(C, 1, 1, K)          # type: ignore[union-attr]
        grad_x = F.conv2d(x_pad_x, kx, groups=C)       # [B, C, H, W]

        # y 方向: 上侧 padding K-1，因果差分沿 H 维展开
        x_pad_y = F.pad(x, (0, 0, K - 1, 0), mode='replicate')
        ky = self.kernel_y.expand(C, 1, K, 1)          # type: ignore[union-attr]
        grad_y = F.conv2d(x_pad_y, ky, groups=C)       # [B, C, H, W]

        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)

        return {'grad_x': grad_x, 'grad_y': grad_y, 'grad_mag': grad_mag}
