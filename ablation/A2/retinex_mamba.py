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

    ★ A2 消融：ell_gate 强制为 0，照明信息不注入 Mamba 输入。
      原始：x_guided = x + self.ell_gate * ell_feat
      A2：  x_guided = x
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

        self.ell_proj = nn.Linear(1, d_model)
        nn.init.normal_(self.ell_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.ell_proj.bias)

        self.ell_gate = nn.Parameter(torch.tensor(0.1))

        if _MAMBA_AVAILABLE:
            self.mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            self.mamba = None

    def forward(self, x: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        # ★ A2: 不注入照明信息，x_guided = x（ell_gate 强制为 0）
        x_guided = x

        if self.mamba is not None and x.is_cuda:
            y = self.mamba(x_guided.contiguous())
        else:
            y = F.silu(x_guided) * torch.sigmoid(x_guided)

        return y


class RetinexGuidedMambaBlock(nn.Module):
    """完整的 Retinex-guided Mamba Block，用于 2D 图像特征图。"""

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

        self.norm    = nn.LayerNorm(channels)
        self.rgm     = RetinexGuidedMamba(channels, d_state, d_conv, expand)
        self.dropout = nn.Dropout(drop_rate)
        self.scale   = nn.Parameter(torch.ones(1) * 1e-3)

    def forward(self, x: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert ell.shape == (B, 1, H, W)

        h       = x.flatten(2).transpose(1, 2)
        ell_seq = ell.flatten(2).transpose(1, 2)

        h = self.norm(h)
        h = self.rgm(h, ell_seq)

        h = h.transpose(1, 2).reshape(B, C, H, W)
        h = self.dropout(h)
        return x + self.scale * h
