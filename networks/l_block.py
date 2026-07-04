import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.retinex_mamba import RetinexGuidedMambaBlock


class LBlock(nn.Module):
    """
    L-Block: ADMM ℓ-子问题的网络实例化, 残差学习设计.

    参数:
        base_channels: 主干通道数 (默认 32, 比 J-Block 小)
        d_state, d_conv, expand: Mamba 参数 (与 RetinexGuidedMambaBlock 一致)

    输入:
        i: [B, 3, H, W]
        j: [B, 3, H, W]
        ell_prev: [B, 1, H, W]  上一步照明
        m: [B, 1, H, W]
        mu1: [B, 1, H, W]
        e: [B, 1, H, W]
        mu3: [B, 1, H, W]

    输出:
        ell: [B, 1, H, W]  新照明 (= ell_prev + scale * delta_ell)
        delta_ell: [B, 1, H, W]  网络学习的残差 (可用于可视化)
    """

    def __init__(
        self,
        base_channels: int = 32,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        C = base_channels

        # Stem (11 通道输入: i(3)+j(3)+ell_prev(1)+m(1)+mu1(1)+e(1)+mu3(1))
        self.stem = nn.Sequential(
            nn.Conv2d(11, C, 3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.GELU(),
        )

        # Encoder (3 层)
        self.enc1  = RetinexGuidedMambaBlock(C,   d_state, d_conv, expand)
        self.down1 = nn.Conv2d(C,   C*2, 2, stride=2)
        self.enc2  = RetinexGuidedMambaBlock(C*2, d_state, d_conv, expand)
        self.down2 = nn.Conv2d(C*2, C*4, 2, stride=2)
        self.enc3  = RetinexGuidedMambaBlock(C*4, d_state, d_conv, expand)

        # Bottleneck
        self.bottleneck = RetinexGuidedMambaBlock(C*4, d_state, d_conv, expand)

        # Decoder (3 层)
        self.up2   = nn.ConvTranspose2d(C*4, C*2, 2, stride=2)
        self.fuse2 = nn.Conv2d(C*4, C*2, 1)   # skip cat: 2C+2C → 2C
        self.dec2  = RetinexGuidedMambaBlock(C*2, d_state, d_conv, expand)

        self.up1   = nn.ConvTranspose2d(C*2, C, 2, stride=2)
        self.fuse1 = nn.Conv2d(C*2, C, 1)     # skip cat: C+C → C
        self.dec1  = RetinexGuidedMambaBlock(C, d_state, d_conv, expand)

        # Head: 输出残差 Δℓ ∈ [-1, 1]
        self.head = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(C, 1, 1),
            nn.Tanh(),
        )

        # 残差更新步长 (可学习, 初始 0.1)
        self.update_scale = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _resize_ell(ell: torch.Tensor, size: tuple) -> torch.Tensor:
        return F.interpolate(ell, size=size, mode='bilinear', align_corners=False)

    def forward(
        self,
        i:        torch.Tensor,   # [B, 3, H, W]
        j:        torch.Tensor,   # [B, 3, H, W]
        ell_prev: torch.Tensor,   # [B, 1, H, W]
        m:        torch.Tensor,   # [B, 1, H, W]
        mu1:      torch.Tensor,   # [B, 1, H, W]
        e:        torch.Tensor,   # [B, 1, H, W]
        mu3:      torch.Tensor,   # [B, 1, H, W]
    ):
        """
        返回 (ell, delta_ell):
          ell:       [B, 1, H, W]  新照明
          delta_ell: [B, 1, H, W]  网络残差
        """
        _, _, H, W = i.shape

        # 拼接 11 通道输入
        x_in = torch.cat([i, j, ell_prev, m, mu1, e, mu3], dim=1)  # [B,11,H,W]

        # Stem
        s = self.stem(x_in)  # [B, C, H, W]

        # 各层 ell 引导 (用 ell_prev)
        ell_1 = ell_prev
        ell_2 = self._resize_ell(ell_prev, (H//2, W//2))
        ell_3 = self._resize_ell(ell_prev, (H//4, W//4))

        # Encoder
        e1 = self.enc1(s,              ell_1)   # [B, C,   H,   W  ]
        e2 = self.enc2(self.down1(e1), ell_2)   # [B, 2C,  H/2, W/2]
        e3 = self.enc3(self.down2(e2), ell_3)   # [B, 4C,  H/4, W/4]

        # Bottleneck
        b = self.bottleneck(e3, ell_3)           # [B, 4C,  H/4, W/4]

        # Decoder
        d2 = self.up2(b)
        d2 = self.fuse2(torch.cat([d2, e2], dim=1))
        d2 = self.dec2(d2, ell_2)

        d1 = self.up1(d2)
        d1 = self.fuse1(torch.cat([d1, e1], dim=1))
        d1 = self.dec1(d1, ell_1)

        # Head: Δℓ ∈ [-1, 1]
        delta_ell = self.head(d1)                # [B, 1, H, W]

        # ★ 残差更新: 网络失效时 ell 保持不变
        ell = ell_prev + self.update_scale * delta_ell

        return ell, delta_ell
