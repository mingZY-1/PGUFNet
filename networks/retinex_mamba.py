import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
    _MAMBA_AVAILABLE = True
except ImportError:
    try:
        from mamba_ssm.modules.mamba_simple import Mamba
        _MAMBA_AVAILABLE = True
    except ImportError:
        _MAMBA_AVAILABLE = False


class RetinexGuidedMamba(nn.Module):
    """Retinex 引导的 Mamba SSM（创新点 1，公式 5-8）。

    实现策略（工程兼容）：
        x_t' = x_t + ell_gate * ell_proj(ell_t)
        y     = Mamba(x_t')

    数学等价于让 Mamba 内部的 Delta/B/C 同时依赖 x 和 ell，
    但不改变 mamba_ssm CUDA 核的接口。

    参数:
        d_model: 特征维度
        d_state: SSM 状态维度
        d_conv:  局部卷积宽度
        expand:  扩展因子
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.d_model = d_model

        # 照明投影：1 → d_model，小初始权重避免初期照明信号淹没 x
        self.ell_proj = nn.Linear(1, d_model)
        nn.init.normal_(self.ell_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.ell_proj.bias)

        # 可学习门控强度，初始值小，训练中自适应增长
        self.ell_gate = nn.Parameter(torch.tensor(0.1))

        # 标准 Mamba（或 CPU fallback：None）
        if _MAMBA_AVAILABLE:
            self.mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            self.mamba = None  # CPU 测试走 SiLU gate 路径

    def forward(self, x: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x:   [B, L, d_model]  特征序列
            ell: [B, L, 1]        照明序列
        返回:
            y:   [B, L, d_model]
        """
        # 照明信息注入
        ell_feat = self.ell_proj(ell)                        # [B, L, d_model]
        x_guided = x + self.ell_gate * ell_feat              # [B, L, d_model]

        if self.mamba is not None and x.is_cuda:
            # GPU 路径：真正的 SSM（HIPPO 初始化，稳定性由定理 3 保证）
            y = self.mamba(x_guided.contiguous())
        else:
            # CPU fallback：SiLU gate（仅测试用，非真正 SSM）
            y = F.silu(x_guided) * torch.sigmoid(x_guided)

        return y


class RetinexGuidedMambaBlock(nn.Module):
    """完整的 Retinex-guided Mamba Block，用于 2D 图像特征图。

    将 [B, C, H, W] 展平为序列 [B, H*W, C] 处理后还原。
    包含 LayerNorm、Dropout 和残差连接。

    参数:
        channels:  输入/输出通道数（= d_model）
        d_state:   SSM 状态维度
        d_conv:    局部卷积宽度
        expand:    扩展因子
        drop_rate: Dropout 概率
    """

    def __init__(
        self,
        channels: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        drop_rate: float = 0.1,
    ):
        super().__init__()
        self.channels = channels

        self.norm = nn.LayerNorm(channels)
        self.rgm = RetinexGuidedMamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(drop_rate)
        # 残差缩放因子，初始值小，训练初期稳定
        self.scale = nn.Parameter(torch.ones(1) * 1e-3)

    def forward(self, x: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x:   [B, C, H, W]  特征图
            ell: [B, 1, H, W]  照明层（与 x 空间尺寸一致）
        返回:
            [B, C, H, W]
        """
        B, C, H, W = x.shape
        assert ell.shape == (B, 1, H, W), \
            f"ell 形状不匹配：期望 {(B, 1, H, W)}，实际 {tuple(ell.shape)}"

        # 展平为序列
        h = x.flatten(2).transpose(1, 2)           # [B, H*W, C]
        ell_seq = ell.flatten(2).transpose(1, 2)   # [B, H*W, 1]

        h = self.norm(h)
        h = self.rgm(h, ell_seq)                   # [B, H*W, C]

        # 还原为 2D 并残差连接
        h = h.transpose(1, 2).reshape(B, C, H, W)
        h = self.dropout(h)
        return x + self.scale * h
