import torch
import torch.nn as nn
from modules.fractional_grad import FractionalGradient2D


class AdaptiveT(nn.Module):
    """自适应引导权重 T^(k)。

    ★ A5 消融：固定 T^(0)，不随 stage 迭代更新。
      原始（A1）：每个 stage 用当前 ell^(k) 重新计算 T^(k)
      A5：        只在第一次调用时计算 T^(0)，后续所有 stage 复用

    使用方法（在 PGUFNet.forward() 的 K 步迭代前调用）：
        self.adaptive_T.reset()   # ← 每次 forward 开始时清除缓存
        for k in range(self.K):
            T = self.adaptive_T(ell)  # A5 中永远返回 T^(0)
            ...

    参数:
        alpha: 分数阶，默认 0.5
        K:     邻域大小，默认 15
        eps:   数值稳定项，默认 1e-6
    """

    def __init__(self, alpha: float = 0.5, K: int = 15, eps: float = 1e-6):
        super().__init__()
        self.frac_grad = FractionalGradient2D(alpha=alpha, K=K)
        self.eps = eps
        self._T0_cache = None   # A5: 缓存 T^(0)

    def reset(self):
        """每次 PGUFNet.forward() 开始时调用，清除 T^(0) 缓存。"""
        self._T0_cache = None

    def _compute(self, ell: torch.Tensor) -> torch.Tensor:
        grad    = self.frac_grad(ell)
        grad_sq = grad['grad_x'] ** 2 + grad['grad_y'] ** 2
        return grad_sq / (grad_sq + 1.0 + self.eps)

    def forward(self, ell: torch.Tensor) -> torch.Tensor:
        """
        A5：仅第一次调用时计算并缓存 T^(0)，后续调用直接返回缓存。
        参数:
            ell: [B, 1, H, W]
        返回:
            T:   [B, 1, H, W]，值域 [0, 1)，固定为 T^(0)
        """
        if self._T0_cache is None:
            # 第一次调用（stage k=0）：计算并缓存 T^(0)
            self._T0_cache = self._compute(ell)
        # 后续 stage 直接返回 T^(0)
        return self._T0_cache
