import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.retinex_mamba import RetinexGuidedMambaBlock


class JBlock(nn.Module):
    """J-Block：ADMM j-子问题的网络实例化。

    ★ A3 消融：去掉 PCL（Physical Constraint Layer），纯网络输出。
      原始：j = (i - ell.expand(-1, 3, -1, -1)) + delta_j
      A3：  j = delta_j

    注意：原始 head 末尾有 Tanh，输出域 [-1,1]。
    去掉PCL后 j 直接作为 log 域输出（pguf_net 会对其做 exp），
    需要去掉 Tanh 让网络自由输出 log 域值，否则 exp(Tanh) 范围
    偏离正常值域导致训练 NaN。
    """

    def __init__(
        self,
        base_channels: int = 48,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        C = base_channels

        self.stem = nn.Sequential(
            nn.Conv2d(10, C, 3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.GELU(),
        )

        self.enc1 = RetinexGuidedMambaBlock(C,    d_state, d_conv, expand)
        self.down1 = nn.Conv2d(C,    C*2, 2, stride=2)
        self.enc2 = RetinexGuidedMambaBlock(C*2,  d_state, d_conv, expand)
        self.down2 = nn.Conv2d(C*2,  C*4, 2, stride=2)
        self.enc3 = RetinexGuidedMambaBlock(C*4,  d_state, d_conv, expand)
        self.down3 = nn.Conv2d(C*4,  C*8, 2, stride=2)
        self.enc4 = RetinexGuidedMambaBlock(C*8,  d_state, d_conv, expand)

        self.bottleneck = RetinexGuidedMambaBlock(C*8, d_state, d_conv, expand)

        self.up3   = nn.ConvTranspose2d(C*8, C*4, 2, stride=2)
        self.fuse3 = nn.Conv2d(C*8, C*4, 1)
        self.dec3  = RetinexGuidedMambaBlock(C*4, d_state, d_conv, expand)

        self.up2   = nn.ConvTranspose2d(C*4, C*2, 2, stride=2)
        self.fuse2 = nn.Conv2d(C*4, C*2, 1)
        self.dec2  = RetinexGuidedMambaBlock(C*2, d_state, d_conv, expand)

        self.up1   = nn.ConvTranspose2d(C*2, C, 2, stride=2)
        self.fuse1 = nn.Conv2d(C*2, C, 1)
        self.dec1  = RetinexGuidedMambaBlock(C, d_state, d_conv, expand)

        # ★ A3 修复：去掉 Tanh，让网络自由输出 log 域的值
        # 原始有 Tanh 是因为 PCL 会把 log 域偏移量加到 (i-ell) 上
        # 去掉 PCL 后 j 直接是 log 域输出，不能用 Tanh 限幅
        self.head = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(C, 3, 1),
            # 无激活函数：网络自由输出 log 域值
            # 用 clamp 防止极端值：log 域 [-5, 0] 对应线性域 [0.007, 1]
        )

    @staticmethod
    def _down_ell(ell: torch.Tensor, size: tuple) -> torch.Tensor:
        return F.interpolate(ell, size=size, mode='bilinear', align_corners=False)

    def forward(
        self,
        i:      torch.Tensor,
        ell:    torch.Tensor,
        n:      torch.Tensor,
        mu2:    torch.Tensor,
        M_dark: torch.Tensor,
        M_edge: torch.Tensor,
    ):
        B, _, H, W = i.shape

        x_in = torch.cat([i, ell, n, mu2, M_dark, M_edge], dim=1)
        s    = self.stem(x_in)

        ell_1 = ell
        ell_2 = self._down_ell(ell, (H//2,  W//2))
        ell_3 = self._down_ell(ell, (H//4,  W//4))
        ell_4 = self._down_ell(ell, (H//8,  W//8))

        e1 = self.enc1(s,              ell_1)
        e2 = self.enc2(self.down1(e1), ell_2)
        e3 = self.enc3(self.down2(e2), ell_3)
        e4 = self.enc4(self.down3(e3), ell_4)

        b  = self.bottleneck(e4, ell_4)

        d3 = self.up3(b)
        d3 = self.fuse3(torch.cat([d3, e3], dim=1))
        d3 = self.dec3(d3, ell_3)

        d2 = self.up2(d3)
        d2 = self.fuse2(torch.cat([d2, e2], dim=1))
        d2 = self.dec2(d2, ell_2)

        d1 = self.up1(d2)
        d1 = self.fuse1(torch.cat([d1, e1], dim=1))
        d1 = self.dec1(d1, ell_1)

        # ★ A3 修复：clamp 防止 exp() 溢出，log 域合理范围 [-6, 2]
        delta_j = self.head(d1).clamp(-6.0, 2.0)

        # ★ A3: 去掉 PCL，纯网络输出（无 Retinex 物理基线）
        j = delta_j

        return j, delta_j
