import torch
import torch.nn as nn


class RadialAwareLSConv(nn.Module):
    """多分支大核卷积，捕捉炫光放射状纹理。输入/输出: [B, C, H, W]"""

    def __init__(self, channels: int):
        super().__init__()
        C = channels
        self.h_conv  = nn.Conv2d(C, C, (1, 15), padding=(0, 7),  groups=C, bias=False)
        self.v_conv  = nn.Conv2d(C, C, (15, 1), padding=(7, 0),  groups=C, bias=False)
        self.d_conv  = nn.Conv2d(C, C, 3, padding=4, dilation=4, groups=C, bias=False)
        self.s_conv  = nn.Conv2d(C, C, 5, padding=2,             groups=C, bias=False)
        self.fuse    = nn.Conv2d(C, C, 1, bias=False)
        self.gap     = nn.AdaptiveAvgPool2d(1)
        self.fc1     = nn.Linear(C, max(C // 4, 1))
        self.fc2     = nn.Linear(max(C // 4, 1), C)
        self.relu    = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.h_conv(x) + self.v_conv(x) + self.d_conv(x) + self.s_conv(x)
        feat = self.fuse(feat)
        w = self.gap(feat).flatten(1)
        w = self.sigmoid(self.fc2(self.relu(self.fc1(w)))).unsqueeze(-1).unsqueeze(-1)
        return feat * w
