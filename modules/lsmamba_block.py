import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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

from src.stage3_lsmamba.radial_lsconv import RadialAwareLSConv


class LSMambaBlock(nn.Module):
    """
    输入/输出: [B, C, H, W]
    RadialAwareLSConv → Flatten → LayerNorm → Mamba (GPU) → Reshape → Dropout → 残差
    CPU fallback: SiLU gate (no extra params, for unit tests only).
    """

    def __init__(self, channels: int):
        super().__init__()
        C = channels
        self.lsconv  = RadialAwareLSConv(C)
        self.norm    = nn.LayerNorm(C)
        self.mamba   = Mamba(d_model=C, d_state=16, d_conv=4, expand=2) if _MAMBA_AVAILABLE else None
        self.dropout = nn.Dropout(0.1)
        self.scale   = nn.Parameter(torch.ones(1) * 1e-3)

    def _seq(self, h: torch.Tensor) -> torch.Tensor:
        if self.mamba is not None and h.is_cuda:
            return self.mamba(h.contiguous())
        # Parameter-free CPU fallback: SiLU self-gate (testing only)
        return F.silu(h) * torch.sigmoid(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.lsconv(x)
        h = h.flatten(2).transpose(1, 2)        # [B, HW, C]
        h = self.norm(h)
        h = self._seq(h)
        h = h.transpose(1, 2).reshape(B, C, H, W)
        h = self.dropout(h)
        return x + self.scale * h

    def forward_with_checkpoint(self, x: torch.Tensor) -> torch.Tensor:
        from torch.utils.checkpoint import checkpoint
        return checkpoint(self.forward, x, use_reentrant=False)
