import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List

from stage1_retinex.retinex import RetinexDecomposerV3
from modules.fractional_grad import FractionalGradient2D
from modules.shrink import soft_shrink_per_pixel
from modules.adaptive_T import AdaptiveT
from networks.j_block import JBlock
from networks.l_block import LBlock


class PGUFStage(nn.Module):
    """单个 Deep Unfolding Stage，包含 J-Block、L-Block 和 ADMM 更新。"""

    def __init__(
        self,
        j_channels: int = 48,
        l_channels: int = 32,
        alpha: float = 0.5,
        beta: float = 0.5,
    ):
        super().__init__()
        self.j_block = JBlock(base_channels=j_channels)
        self.l_block = LBlock(base_channels=l_channels)

        self.lambda_raw = nn.Parameter(torch.tensor(0.0))
        self.gamma_raw  = nn.Parameter(torch.tensor(-2.0))
        self.zeta_raw   = nn.Parameter(torch.tensor(-2.0))
        self.eta_raw    = nn.Parameter(torch.tensor(-1.0))
        self.rho_raw    = nn.Parameter(torch.tensor(-3.0))

        self.frac_grad_beta = FractionalGradient2D(alpha=beta, K=15)
        self.frac_grad_1    = FractionalGradient2D(alpha=1.0,  K=2)

    @property
    def lambda_(self): return F.softplus(self.lambda_raw)

    @property
    def gamma(self): return F.softplus(self.gamma_raw)

    @property
    def zeta(self): return F.softplus(self.zeta_raw)

    @property
    def eta(self): return F.softplus(self.eta_raw)

    @property
    def rho(self): return F.softplus(self.rho_raw) + 1e-3

    def forward(
        self,
        i:        torch.Tensor,
        ell_prev: torch.Tensor,
        j_prev:   torch.Tensor,
        m_prev:   torch.Tensor,
        n_prev:   torch.Tensor,
        e_prev:   torch.Tensor,
        mu1_prev: torch.Tensor,
        mu2_prev: torch.Tensor,
        mu3_prev: torch.Tensor,
        M_dark:   torch.Tensor,
        M_edge:   torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        j, delta_j = self.j_block(i, ell_prev, n_prev, mu2_prev, M_dark, M_edge)
        ell, _     = self.l_block(i, j, ell_prev, m_prev, mu1_prev, e_prev, mu3_prev)

        grad_beta_ell_x = self.frac_grad_beta(ell)['grad_x']

        gj = self.frac_grad_1(j)
        grad_j_xy = torch.cat([
            gj['grad_x'].mean(dim=1, keepdim=True),
            gj['grad_y'].mean(dim=1, keepdim=True),
        ], dim=1)

        ge = self.frac_grad_1(ell)
        grad_ell_mag = torch.sqrt(ge['grad_x'] ** 2 + ge['grad_y'] ** 2 + 1e-8)

        tau_gamma = (self.gamma / self.rho).view(1, 1, 1, 1)
        tau_zeta  = (self.zeta  / self.rho).view(1, 1, 1, 1)
        tau_eta   = (self.eta   / self.rho).view(1, 1, 1, 1)

        m = soft_shrink_per_pixel(grad_beta_ell_x - mu1_prev / self.rho, tau_gamma)
        n = soft_shrink_per_pixel(grad_j_xy       - mu2_prev / self.rho, tau_zeta)
        e = soft_shrink_per_pixel(M_edge * grad_ell_mag - mu3_prev / self.rho, tau_eta)

        mu1 = mu1_prev + self.lambda_ * (m - grad_beta_ell_x)
        mu2 = mu2_prev + self.lambda_ * (n - grad_j_xy)
        mu3 = mu3_prev + self.lambda_ * (e - M_edge * grad_ell_mag)

        return {
            'j': j, 'ell': ell,
            'm': m, 'n': n, 'e': e,
            'mu1': mu1, 'mu2': mu2, 'mu3': mu3,
            'delta_j': delta_j,
        }


class PGUFNet(nn.Module):
    """
    PGUFNet v3.0  —  A5 消融版本：Iterative Adaptive T 固定为 T^(0)

    ★ A5 改动（仅在 forward() 的 K 步循环内）：
      A1 (full): T_k = self.adaptive_T(ell)          # 每步用当前 ell 重算
      A5:        T_fixed = self.adaptive_T(ell_tilde) # 只用初始 ell 算一次
      两者共同:  ell = ell_new * T_k + ell_prev * (1 - T_k)

    其余结构与 A1 完全相同。
    """

    def __init__(
        self,
        K: int = 3,
        j_channels: int = 48,
        l_channels: int = 32,
        alpha: float = 0.5,
        beta: float = 0.5,
        eps: float = 1e-3,
    ):
        super().__init__()
        self.K   = K
        self.eps = eps

        self.retinex = RetinexDecomposerV3(eps=eps)
        self.stages  = nn.ModuleList([
            PGUFStage(j_channels, l_channels, alpha, beta)
            for _ in range(K)
        ])
        self.adaptive_T = AdaptiveT(alpha=alpha, K=15)

    def forward(self, I_low: torch.Tensor) -> Dict:
        B, _, H, W = I_low.shape
        device = I_low.device

        ret       = self.retinex(I_low)
        ell_tilde = ret['ell_tilde']
        M_dark    = ret['M_dark']
        M_edge    = ret['M_edge']

        i = torch.log(I_low + self.eps)

        j   = i.clone()
        ell = ell_tilde.clone()
        m   = torch.zeros(B, 1, H, W, device=device)
        n   = torch.zeros(B, 2, H, W, device=device)
        e   = torch.zeros(B, 1, H, W, device=device)
        mu1 = torch.zeros(B, 1, H, W, device=device)
        mu2 = torch.zeros(B, 2, H, W, device=device)
        mu3 = torch.zeros(B, 1, H, W, device=device)

        j_list:       List[torch.Tensor] = []
        ell_list:     List[torch.Tensor] = []
        delta_j_list: List[torch.Tensor] = []

        # ★ A5: 用初始 ell_tilde 计算一次 T，固定不变
        T_fixed = self.adaptive_T(ell_tilde)   # [B, 1, H, W]

        for k in range(self.K):
            ell_prev_k = ell   # 保存本 stage 输入的 ell，用于加权融合

            out = self.stages[k](
                i=i, ell_prev=ell, j_prev=j,
                m_prev=m, n_prev=n, e_prev=e,
                mu1_prev=mu1, mu2_prev=mu2, mu3_prev=mu3,
                M_dark=M_dark, M_edge=M_edge,
            )
            j     = out['j']
            ell_new = out['ell']
            m, n, e = out['m'], out['n'], out['e']
            mu1, mu2, mu3 = out['mu1'], out['mu2'], out['mu3']

            # ★ A5: 用固定 T^(0) 融合（A1 full model 此处用 T_k = adaptive_T(ell_new)）
            ell = ell_new * T_fixed + ell_prev_k * (1 - T_fixed)

            j_list.append(j)
            ell_list.append(ell)
            delta_j_list.append(out['delta_j'])

        J_final = torch.clamp(torch.exp(j)   - self.eps, 0.0, 1.0)
        L_soft  = torch.clamp(torch.exp(ell) - self.eps, 0.0, 1.0)

        return {
            'J_final':      J_final,
            'L_soft':       L_soft,
            'j_list':       j_list,
            'ell_list':     ell_list,
            'delta_j_list': delta_j_list,
            'aux': {
                'm': m, 'n': n, 'e': e,
                'mu1': mu1, 'mu2': mu2, 'mu3': mu3,
                'M_edge': M_edge, 'M_dark': M_dark,
                'ell_tilde': ell_tilde, 'i': i,
            },
        }
