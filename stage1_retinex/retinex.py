import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from skimage.filters import threshold_otsu
from typing import Dict


def _gaussian_kernel_1d(sigma, device, dtype):
    ksize = int(6 * sigma + 1)
    if ksize % 2 == 0:
        ksize += 1
    half = ksize // 2
    x = torch.arange(-half, half + 1, device=device, dtype=dtype)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    k = k / k.sum()
    return k, ksize


def _gaussian_blur(x, sigma):
    """Separable Gaussian blur with replicate padding. x: [B,1,H,W]."""
    k1d, ksize = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    half = ksize // 2
    kx = k1d.view(1, 1, 1, ksize)
    ky = k1d.view(1, 1, ksize, 1)
    x = F.pad(x, (half, half, 0, 0), mode='replicate')
    x = F.conv2d(x, kx)
    x = F.pad(x, (0, 0, half, half), mode='replicate')
    x = F.conv2d(x, ky)
    return x


class RetinexDecomposer(nn.Module):
    """Pure-math Retinex decomposition + prompt-point generator for low-light images.

    No learnable parameters. Operates on a batched tensor and returns illumination,
    reflectance, dark-region mask, illumination gradient field, and SAM prompt points.
    """

    SIGMAS = (15, 80, 250)
    WEIGHTS = (0.2, 0.4, 0.4)

    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, I_low):
        assert I_low.dim() == 4 and I_low.size(1) == 3, "I_low must be [B,3,H,W]"
        B, _, H, W = I_low.shape
        device, dtype = I_low.device, I_low.dtype

        # Luminance Y = 0.299 R + 0.587 G + 0.114 B   [B,1,H,W]
        Y = (0.299 * I_low[:, 0:1]
             + 0.587 * I_low[:, 1:2]
             + 0.114 * I_low[:, 2:3])

        # Multi-scale Gaussian illumination
        L = torch.zeros_like(Y)
        for sigma, w in zip(self.SIGMAS, self.WEIGHTS):
            L = L + w * _gaussian_blur(Y, sigma)

        # Reflectance
        R = Y / (L + 1e-3)

        # Dark-region mask via per-image Otsu, fallback to fixed 0.3
        M_dark = torch.empty_like(Y)
        Y_np = Y.detach().cpu().numpy()
        min_dark = 0.05 * H * W
        for b in range(B):
            y_img = Y_np[b, 0]
            try:
                tau = float(threshold_otsu(y_img))
            except Exception:
                tau = 0.3
            mask = y_img < tau
            if mask.sum() < min_dark:
                mask = y_img < 0.3
            M_dark[b, 0] = torch.from_numpy(mask.astype(np.float32)).to(device=device, dtype=dtype)

        # Sobel illumination gradient field
        sobel_x = torch.tensor(
            [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
            device=device, dtype=dtype,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
            device=device, dtype=dtype,
        ).view(1, 1, 3, 3)
        L_pad = F.pad(L, (1, 1, 1, 1), mode='replicate')
        gx = F.conv2d(L_pad, sobel_x)
        gy = F.conv2d(L_pad, sobel_y)
        grad_L = torch.cat([gx, gy], dim=1)

        # SAM prompt points (integer pixel coords, format (x, y))
        center = torch.tensor([[W // 2, H // 2]], device=device, dtype=torch.long)
        pos_points = []
        neg_points = []
        for b in range(B):
            dark = M_dark[b, 0]
            ys, xs = torch.where(dark > 0.5)
            if xs.numel() > 0:
                cx = xs.float().mean().round().clamp(0, W - 1).long()
                cy = ys.float().mean().round().clamp(0, H - 1).long()
                pos_points.append(torch.stack([cx, cy]).view(1, 2))
            else:
                pos_points.append(center.clone())

            bright = Y[b, 0] > 0.7
            bys, bxs = torch.where(bright)
            n_bright = bxs.numel()
            if n_bright >= 3:
                idx = torch.randperm(n_bright, device=device)[:3]
                pts = torch.stack([bxs[idx], bys[idx]], dim=1).long()
                neg_points.append(pts)
            else:
                neg_points.append(center.repeat(3, 1))

        return {
            'L': L,
            'R': R,
            'M_dark': M_dark,
            'grad_L': grad_L,
            'pos_points': pos_points,
            'neg_points': neg_points,
        }


class RetinexDecomposerV3(nn.Module):
    """v3.0 Retinex 分解模块。

    无可学习参数，所有算子均为 buffer 或即时计算。
    forward 被 @torch.no_grad() 装饰，可安全用于预处理流水线。
    """

    _SIGMAS = (15, 80, 250)
    _WEIGHTS = (0.2, 0.4, 0.4)

    def __init__(self, eps: float = 1e-3, edge_k: float = 10.0, edge_tau: float = 0.1):
        super().__init__()
        self.eps = eps
        self.edge_k = edge_k
        self.edge_tau = edge_tau

        # Sobel 算子
        sobel_x = torch.tensor(
            [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]
        ).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

        # 预计算三组高斯分离核
        for sigma in self._SIGMAS:
            ksize = int(6 * sigma + 1)
            if ksize % 2 == 0:
                ksize += 1
            x = torch.arange(-(ksize // 2), ksize // 2 + 1, dtype=torch.float32)
            kernel = torch.exp(-x ** 2 / (2.0 * sigma ** 2))
            kernel = kernel / kernel.sum()
            self.register_buffer(f'gauss_h_{sigma}', kernel.view(1, 1, 1, -1))
            self.register_buffer(f'gauss_v_{sigma}', kernel.view(1, 1, -1, 1))

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _gaussian_blur(self, Y: torch.Tensor, sigma: int) -> torch.Tensor:
        """对 Y [B,1,H,W] 做 replicate padding 分离高斯模糊。"""
        kh: torch.Tensor = getattr(self, f'gauss_h_{sigma}')  # [1,1,1,K]
        kv: torch.Tensor = getattr(self, f'gauss_v_{sigma}')  # [1,1,K,1]
        pad_h = kh.shape[-1] // 2
        pad_v = kv.shape[-2] // 2
        out = F.pad(Y, (pad_h, pad_h, 0, 0), mode='replicate')
        out = F.conv2d(out, kh)
        out = F.pad(out, (0, 0, pad_v, pad_v), mode='replicate')
        out = F.conv2d(out, kv)
        return out

    def _compute_M_dark(self, Y: torch.Tensor) -> torch.Tensor:
        """逐样本 Otsu 阈值二值化暗区，异常时回退 tau=0.3。"""
        B = Y.shape[0]
        M_dark = torch.empty_like(Y)
        Y_np = Y.detach().cpu().numpy()
        for b in range(B):
            y_img = Y_np[b, 0]
            try:
                tau = float(threshold_otsu(y_img))
            except Exception:
                tau = 0.3
            mask = (y_img < tau).astype(np.float32)
            M_dark[b, 0] = torch.from_numpy(mask).to(device=Y.device, dtype=Y.dtype)
        return M_dark

    def compute_M_edge(self, R_tilde: torch.Tensor) -> torch.Tensor:
        """反射层边缘软掩码，Sigmoid 激活。

        R_tilde: [B, 3, H, W]
        返回:    [B, 1, H, W]  值域 (0, 1)
        """
        # group conv：三通道各自求 Sobel 梯度
        sx = self.sobel_x.expand(3, 1, 3, 3)  # type: ignore[union-attr]
        sy = self.sobel_y.expand(3, 1, 3, 3)  # type: ignore[union-attr]
        grad_x = F.conv2d(R_tilde, sx, padding=1, groups=3)  # [B,3,H,W]
        grad_y = F.conv2d(R_tilde, sy, padding=1, groups=3)  # [B,3,H,W]
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)   # [B,3,H,W]
        grad_mag = grad_mag.mean(dim=1, keepdim=True)              # [B,1,H,W]
        M_edge = torch.sigmoid(self.edge_k * (grad_mag - self.edge_tau))
        return M_edge

    def compute_T_init(self, ell_tilde: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """基于照明梯度平方的初始引导权重（分数阶梯度近似）。

        ell_tilde: [B, 1, H, W]
        返回:      [B, 1, H, W]  值域 (0, 1)
        """
        grad_x = F.conv2d(ell_tilde, self.sobel_x, padding=1)  # type: ignore[arg-type]
        grad_y = F.conv2d(ell_tilde, self.sobel_y, padding=1)  # type: ignore[arg-type]
        grad_sq = grad_x ** 2 + grad_y ** 2                    # [B,1,H,W]
        # 梯度越大 → T_init 越接近 1；平坦区域 → 接近 0
        T_init = 1.0 / (1.0 + 1.0 / (grad_sq + eps))
        return T_init

    # ------------------------------------------------------------------
    # 前向传播
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(self, I_low: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            I_low: [B, 3, H, W] float32，值域 [0, 1]
        Returns:
            dict，键见类文档
        """
        assert I_low.dim() == 4 and I_low.size(1) == 3, \
            f"I_low 应为 [B,3,H,W]，实际为 {tuple(I_low.shape)}"

        # 1. 对数域观测图
        i = torch.log(I_low + self.eps)                              # [B,3,H,W]

        # 2. 亮度通道
        Y = (0.299 * I_low[:, 0:1]
             + 0.587 * I_low[:, 1:2]
             + 0.114 * I_low[:, 2:3])                                # [B,1,H,W]

        # 3. 多尺度高斯照明估计
        L_blur = torch.zeros_like(Y)
        for sigma, w in zip(self._SIGMAS, self._WEIGHTS):
            L_blur = L_blur + w * self._gaussian_blur(Y, sigma)
        ell_tilde = torch.log(L_blur + self.eps)                     # [B,1,H,W]

        # 4. 对数域粗反射层
        R_tilde = i - ell_tilde.expand(-1, 3, -1, -1)               # [B,3,H,W]

        # 5. 暗区二值掩码
        M_dark = self._compute_M_dark(Y)                             # [B,1,H,W]

        # 6. 反射边缘软掩码 ★
        M_edge = self.compute_M_edge(R_tilde)                        # [B,1,H,W]

        # 7. 照明梯度场
        grad_Lx = F.conv2d(ell_tilde, self.sobel_x, padding=1)      # type: ignore
        grad_Ly = F.conv2d(ell_tilde, self.sobel_y, padding=1)      # type: ignore
        grad_L = torch.cat([grad_Lx, grad_Ly], dim=1)               # [B,2,H,W]

        # 8. 初始引导权重 ★
        T_init = self.compute_T_init(ell_tilde)                      # [B,1,H,W]

        return {
            'i':         i,
            'ell_tilde': ell_tilde,
            'R_tilde':   R_tilde,
            'M_dark':    M_dark,
            'M_edge':    M_edge,
            'grad_L':    grad_L,
            'T_init':    T_init,
        }
