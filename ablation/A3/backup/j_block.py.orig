import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.retinex_mamba import RetinexGuidedMambaBlock


class JBlock(nn.Module):
    """J-Block：ADMM j-子问题的网络实例化，含 PCL 物理约束嵌入（创新点 2）。

    架构：LSMamba-UNet 主干 + Retinex-guided Mamba（每层） + PCL Head。

    输入 10 通道：i(3) + ell(1) + n(2) + mu2(2) + M_dark(1) + M_edge(1)
    输出：
        j       [B, 3, H, W]  对数域增强图，满足 PCL：j = (i-ell) + delta_j
        delta_j [B, 3, H, W]  网络残差（可用于可视化/分析）

    PCL 性质：
        性质 1（基线鲁棒性）：delta_j=0 时 j=i-ell，即 Retinex 物理解
        性质 2（可解释性）：j 可分解为"物理基础 + 网络修正"

    参数:
        base_channels:  主干基础通道数，默认 48
        d_state:        Mamba SSM 状态维度
        d_conv:         Mamba 卷积宽度
        expand:         Mamba 扩展因子
        use_checkpoint: 是否启用梯度检查点节省显存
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

        # ── Stem：10 → C ──────────────────────────────────────────────
        self.stem = nn.Sequential(
            nn.Conv2d(10, C, 3, padding=1, bias=False),
            nn.BatchNorm2d(C),
            nn.GELU(),
        )

        # ── Encoder ───────────────────────────────────────────────────
        self.enc1 = RetinexGuidedMambaBlock(C,    d_state, d_conv, expand)
        self.down1 = nn.Conv2d(C,    C*2, 2, stride=2)
        self.enc2 = RetinexGuidedMambaBlock(C*2,  d_state, d_conv, expand)
        self.down2 = nn.Conv2d(C*2,  C*4, 2, stride=2)
        self.enc3 = RetinexGuidedMambaBlock(C*4,  d_state, d_conv, expand)
        self.down3 = nn.Conv2d(C*4,  C*8, 2, stride=2)
        self.enc4 = RetinexGuidedMambaBlock(C*8,  d_state, d_conv, expand)

        # ── Bottleneck（与 enc4 同尺寸 H/8）──────────────────────────
        self.bottleneck = RetinexGuidedMambaBlock(C*8, d_state, d_conv, expand)

        # ── Decoder ───────────────────────────────────────────────────
        self.up3   = nn.ConvTranspose2d(C*8, C*4, 2, stride=2)
        self.fuse3 = nn.Conv2d(C*8, C*4, 1)          # skip cat: 4C+4C → 4C
        self.dec3  = RetinexGuidedMambaBlock(C*4, d_state, d_conv, expand)

        self.up2   = nn.ConvTranspose2d(C*4, C*2, 2, stride=2)
        self.fuse2 = nn.Conv2d(C*4, C*2, 1)           # skip cat: 2C+2C → 2C
        self.dec2  = RetinexGuidedMambaBlock(C*2, d_state, d_conv, expand)

        self.up1   = nn.ConvTranspose2d(C*2, C, 2, stride=2)
        self.fuse1 = nn.Conv2d(C*2, C, 1)             # skip cat: C+C → C
        self.dec1  = RetinexGuidedMambaBlock(C, d_state, d_conv, expand)

        # ── Head：输出残差 Δj ∈ [-1, 1] ─────────────────────────────
        self.head = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(C, 3, 1),
            nn.Tanh(),
        )

    @staticmethod
    def _down_ell(ell: torch.Tensor, size: tuple) -> torch.Tensor:
        """将 ell 双线性插值到指定 (H, W)。"""
        return F.interpolate(ell, size=size, mode='bilinear', align_corners=False)

    def forward(
        self,
        i:      torch.Tensor,   # [B, 3, H, W]
        ell:    torch.Tensor,   # [B, 1, H, W]
        n:      torch.Tensor,   # [B, 2, H, W]
        mu2:    torch.Tensor,   # [B, 2, H, W]
        M_dark: torch.Tensor,   # [B, 1, H, W]
        M_edge: torch.Tensor,   # [B, 1, H, W]
    ):
        """
        返回:
            j       [B, 3, H, W]  PCL 约束输出
            delta_j [B, 3, H, W]  网络残差
        """
        B, _, H, W = i.shape

        # ── 拼接 10 通道输入 ────────────────────────────────────────
        x_in = torch.cat([i, ell, n, mu2, M_dark, M_edge], dim=1)  # [B,10,H,W]

        # ── Stem ────────────────────────────────────────────────────
        s = self.stem(x_in)                                          # [B,C,H,W]

        # ── 各层 ell（同步下采样）────────────────────────────────────
        ell_1 = ell
        ell_2 = self._down_ell(ell, (H//2,  W//2))
        ell_3 = self._down_ell(ell, (H//4,  W//4))
        ell_4 = self._down_ell(ell, (H//8,  W//8))

        # ── Encoder ─────────────────────────────────────────────────
        e1 = self.enc1(s,              ell_1)    # [B, C,   H,   W  ]
        e2 = self.enc2(self.down1(e1), ell_2)    # [B, 2C,  H/2, W/2]
        e3 = self.enc3(self.down2(e2), ell_3)    # [B, 4C,  H/4, W/4]
        e4 = self.enc4(self.down3(e3), ell_4)    # [B, 8C,  H/8, W/8]

        # ── Bottleneck ───────────────────────────────────────────────
        b = self.bottleneck(e4, ell_4)            # [B, 8C,  H/8, W/8]

        # ── Decoder（上采样 + skip + Mamba）────────────────────────
        d3 = self.up3(b)                                              # [B,4C,H/4,W/4]
        d3 = self.fuse3(torch.cat([d3, e3], dim=1))
        d3 = self.dec3(d3, ell_3)

        d2 = self.up2(d3)                                             # [B,2C,H/2,W/2]
        d2 = self.fuse2(torch.cat([d2, e2], dim=1))
        d2 = self.dec2(d2, ell_2)

        d1 = self.up1(d2)                                             # [B,C, H,  W  ]
        d1 = self.fuse1(torch.cat([d1, e1], dim=1))
        d1 = self.dec1(d1, ell_1)

        # ── Head：Δj ∈ [-1, 1] ──────────────────────────────────────
        delta_j = self.head(d1)                   # [B, 3, H, W]

        # ── ★ PCL 物理约束嵌入 ──────────────────────────────────────
        # 性质 1：delta_j=0 时 j = i - ell（Retinex 物理基础）
        j = (i - ell.expand(-1, 3, -1, -1)) + delta_j

        return j, delta_j
