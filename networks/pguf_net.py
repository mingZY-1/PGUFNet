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

        # 可学习超参 (softplus 保正)
        # softplus(0)=0.693, softplus(-2)=0.127, softplus(-1)=0.313, softplus(-3)=0.048
        self.lambda_raw = nn.Parameter(torch.tensor(0.0))
        self.gamma_raw  = nn.Parameter(torch.tensor(-2.0))
        self.zeta_raw   = nn.Parameter(torch.tensor(-2.0))
        self.eta_raw    = nn.Parameter(torch.tensor(-1.0))
        self.rho_raw    = nn.Parameter(torch.tensor(-3.0))

        # 分数阶梯度算子
        self.frac_grad_beta = FractionalGradient2D(alpha=beta, K=15)  # m 子问题
        self.frac_grad_1    = FractionalGradient2D(alpha=1.0,  K=2)   # n, e 子问题

    @property
    def lambda_(self): return F.softplus(self.lambda_raw)

    @property
    def gamma(self): return F.softplus(self.gamma_raw)

    @property
    def zeta(self): return F.softplus(self.zeta_raw)

    @property
    def eta(self): return F.softplus(self.eta_raw)

    @property
    def rho(self): return F.softplus(self.rho_raw) + 1e-3  # 防除零

    def forward(
        self,
        i:        torch.Tensor,   # [B, 3, H, W]
        ell_prev: torch.Tensor,   # [B, 1, H, W]
        j_prev:   torch.Tensor,   # [B, 3, H, W]  (保留接口, 当前未用)
        m_prev:   torch.Tensor,   # [B, 1, H, W]
        n_prev:   torch.Tensor,   # [B, 2, H, W]
        e_prev:   torch.Tensor,   # [B, 1, H, W]
        mu1_prev: torch.Tensor,   # [B, 1, H, W]
        mu2_prev: torch.Tensor,   # [B, 2, H, W]
        mu3_prev: torch.Tensor,   # [B, 1, H, W]
        M_dark:   torch.Tensor,   # [B, 1, H, W]
        M_edge:   torch.Tensor,   # [B, 1, H, W]
    ) -> Dict[str, torch.Tensor]:

        # --- Step 1: J-Block 更新 j ---
        j, delta_j = self.j_block(i, ell_prev, n_prev, mu2_prev, M_dark, M_edge)

        # --- Step 2: L-Block 更新 ell ---
        ell, _ = self.l_block(i, j, ell_prev, m_prev, mu1_prev, e_prev, mu3_prev)

        # --- Step 3: ADMM 辅助变量更新 ---
        # nabla^beta ell (grad_x 分量, 对应 m 子问题)
        grad_beta_ell_x = self.frac_grad_beta(ell)['grad_x']    # [B, 1, H, W]

        # nabla j (一阶, 3 通道均值, x/y 两方向)
        gj = self.frac_grad_1(j)
        grad_j_xy = torch.cat([
            gj['grad_x'].mean(dim=1, keepdim=True),
            gj['grad_y'].mean(dim=1, keepdim=True),
        ], dim=1)                                                 # [B, 2, H, W]

        # |nabla ell| (一阶幅值, 用于 e 子问题)
        ge = self.frac_grad_1(ell)
        grad_ell_mag = torch.sqrt(
            ge['grad_x'] ** 2 + ge['grad_y'] ** 2 + 1e-8
        )  # [B, 1, H, W]

        # 软阈值 tau 保留梯度 (view 而非 .item())
        tau_gamma = (self.gamma / self.rho).view(1, 1, 1, 1)
        tau_zeta  = (self.zeta  / self.rho).view(1, 1, 1, 1)
        tau_eta   = (self.eta   / self.rho).view(1, 1, 1, 1)

        m = soft_shrink_per_pixel(grad_beta_ell_x - mu1_prev / self.rho, tau_gamma)
        n = soft_shrink_per_pixel(grad_j_xy       - mu2_prev / self.rho, tau_zeta)
        e = soft_shrink_per_pixel(
            M_edge * grad_ell_mag - mu3_prev / self.rho, tau_eta
        )

        # 乘子更新 (lambda_ 作为对偶步长)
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
    Physics-Guided Unfolding Framework Network

    K=3 步 Deep Unfolding, 集成 4 大创新:
        创新 1: Retinex-guided Mamba SSM (在 J-Block / L-Block 内)
        创新 2: PCL 物理约束嵌入层 (J-Block 末端)
        创新 3: 边缘引导照明平滑正则 (能量函数 + ADMM e-子问题)
        创新 4: 迭代自适应权重 T^(k) (Stage 之间)

    参数:
        K:          展开步数, 默认 3
        j_channels: J-Block base channels, 默认 48
        l_channels: L-Block base channels, 默认 32
        alpha:      分数阶 alpha, 默认 0.5
        beta:       分数阶 beta, 默认 0.5
        eps:        防 log(0) 小量, 默认 1e-3

    输入:
        I_low: [B, 3, H, W] float32, 值域 [0, 1]

    输出 dict:
        'J_final':      [B, 3, H, W]  最终增强图 (值域 [0, 1])
        'L_soft':       [B, 1, H, W]  最终照明 (值域 (0, 1])
        'j_list':       List[Tensor]  K 步的 j (对数域, 用于中间监督)
        'ell_list':     List[Tensor]  K 步的 ell (对数域)
        'delta_j_list': List[Tensor]  K 步的网络残差 (可视化用)
        'aux':          dict          辅助变量 (m, n, e, mu1-3 等)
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

        # Stage 0: Retinex 粗分解 (无参数)
        self.retinex = RetinexDecomposerV3(eps=eps)

        # K 个 Deep Unfolding Stage (参数独立)
        self.stages = nn.ModuleList([
            PGUFStage(j_channels, l_channels, alpha, beta)
            for _ in range(K)
        ])

        # 自适应 T (辅助, 作为 aux 返回供外部使用)
        self.adaptive_T = AdaptiveT(alpha=alpha, K=15)

    def forward(self, I_low: torch.Tensor) -> Dict:
        """
        I_low: [B, 3, H, W] float32, 值域 [0, 1]
        """
        B, _, H, W = I_low.shape
        device = I_low.device

        # --- Stage 0: Retinex 粗分解 (no_grad 预处理) ---
        ret       = self.retinex(I_low)
        ell_tilde = ret['ell_tilde']   # [B, 1, H, W], detached
        M_dark    = ret['M_dark']      # [B, 1, H, W], detached
        M_edge    = ret['M_edge']      # [B, 1, H, W], detached

        # i 单独计算, 保留对 I_low 的梯度 (retinex 内部 @no_grad 截断了梯度)
        i = torch.log(I_low + self.eps)   # [B, 3, H, W]

        # --- 初始化 ---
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

        # --- K 步迭代 ---
        for k in range(self.K):
            out = self.stages[k](
                i=i, ell_prev=ell, j_prev=j,
                m_prev=m, n_prev=n, e_prev=e,
                mu1_prev=mu1, mu2_prev=mu2, mu3_prev=mu3,
                M_dark=M_dark, M_edge=M_edge,
            )
            j, ell = out['j'], out['ell']
            m, n, e = out['m'], out['n'], out['e']
            mu1, mu2, mu3 = out['mu1'], out['mu2'], out['mu3']

            j_list.append(j)
            ell_list.append(ell)
            delta_j_list.append(out['delta_j'])

        # --- 最终输出 ---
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
