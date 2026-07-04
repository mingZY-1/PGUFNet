import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

from modules.fractional_grad import FractionalGradient2D


# ─────────────────────────────────────────────────────────────────────────────
# 1. L1 重建损失
# ─────────────────────────────────────────────────────────────────────────────

class L1ReconstructionLoss(nn.Module):
    """L_rec = ||J_final - J_gt||_1"""

    def forward(self, J_final: torch.Tensor, J_gt: torch.Tensor) -> torch.Tensor:
        """
        J_final: [B, 3, H, W] 值域 [0, 1]
        J_gt:    [B, 3, H, W] 值域 [0, 1]
        """
        return F.l1_loss(J_final, J_gt)


# ─────────────────────────────────────────────────────────────────────────────
# 2. VGG 感知损失
# ─────────────────────────────────────────────────────────────────────────────

class PerceptualLoss(nn.Module):
    """L_perc = ||VGG_relu3_3(J) - VGG_relu3_3(J_gt)||_F^2

    使用 VGG-16 前 16 层 (到 relu3_3)，冻结参数，ImageNet 归一化。
    """

    def __init__(self):
        super().__init__()
        from torchvision import models
        try:
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        except AttributeError:
            vgg = models.vgg16(pretrained=True)

        self.features = nn.Sequential(*list(vgg.features.children())[:16])
        for p in self.features.parameters():
            p.requires_grad = False

        self.register_buffer(
            'mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred, target: [B, 3, H, W] 值域 [0, 1]
        """
        self.features.eval()
        with torch.set_grad_enabled(self.training):
            f_pred   = self.features(self._normalize(pred))
            f_target = self.features(self._normalize(target))
            return F.mse_loss(f_pred, f_target.detach())


# ─────────────────────────────────────────────────────────────────────────────
# 3. SSIM 损失
# ─────────────────────────────────────────────────────────────────────────────

class SSIMLoss(nn.Module):
    """L_ssim = 1 - SSIM，滑动高斯窗口实现，无第三方依赖。"""

    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size

        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window_2d = g.outer(g)  # [W, W]

        self.register_buffer(
            'window',
            window_2d.unsqueeze(0).unsqueeze(0)
                      .expand(3, 1, window_size, window_size).contiguous()
        )

    def _ssim(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        C1: float = 0.01 ** 2,
        C2: float = 0.03 ** 2,
    ) -> torch.Tensor:
        pad = self.window_size // 2
        mu_x = F.conv2d(x, self.window, padding=pad, groups=3)
        mu_y = F.conv2d(y, self.window, padding=pad, groups=3)

        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy   = mu_x * mu_y

        sig_x_sq = F.conv2d(x * x, self.window, padding=pad, groups=3) - mu_x_sq
        sig_y_sq = F.conv2d(y * y, self.window, padding=pad, groups=3) - mu_y_sq
        sig_xy   = F.conv2d(x * y, self.window, padding=pad, groups=3) - mu_xy

        ssim_num = (2 * mu_xy + C1) * (2 * sig_xy + C2)
        ssim_den = (mu_x_sq + mu_y_sq + C1) * (sig_x_sq + sig_y_sq + C2)
        return (ssim_num / (ssim_den + 1e-8)).mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """pred, target: [B, 3, H, W] 值域 [0, 1]"""
        return 1.0 - self._ssim(pred, target)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Retinex 物理一致性损失
# ─────────────────────────────────────────────────────────────────────────────

class RetinexConsistencyLoss(nn.Module):
    """L_retinex = ||I_low - J_final * L_soft||_1

    约束 J 和 L 满足 Retinex 模型 I = J * L。
    """

    def forward(
        self,
        I_low:   torch.Tensor,
        J_final: torch.Tensor,
        L_soft:  torch.Tensor,
    ) -> torch.Tensor:
        """
        I_low:   [B, 3, H, W]
        J_final: [B, 3, H, W]
        L_soft:  [B, 1, H, W]  自动 broadcast 到 3 通道
        """
        return F.l1_loss(J_final * L_soft, I_low)


# ─────────────────────────────────────────────────────────────────────────────
# 5. 中间监督损失
# ─────────────────────────────────────────────────────────────────────────────

class IntermediateSupervisionLoss(nn.Module):
    """L_inter = (1/K) * Σ_{k=1}^K (k/K) * ||J^k - J_gt||_1

    越靠后的迭代步权重越高，鼓励网络逐步收敛。
    除以 K 避免随 K 增大而损失整体增大。
    """

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        j_list: List[torch.Tensor],
        J_gt:   torch.Tensor,
    ) -> torch.Tensor:
        """
        j_list: K 个 [B, 3, H, W] (对数域)
        J_gt:   [B, 3, H, W]
        """
        K = len(j_list)
        total = torch.tensor(0.0, device=J_gt.device)
        for k, j in enumerate(j_list):
            J_k    = torch.clamp(torch.exp(j) - self.eps, 0.0, 1.0)
            weight = (k + 1) / K
            total  = total + weight * F.l1_loss(J_k, J_gt)
        return total / K


# ─────────────────────────────────────────────────────────────────────────────
# 6. ADMM 一致性损失
# ─────────────────────────────────────────────────────────────────────────────

class ADMMConsistencyLoss(nn.Module):
    """L_admm = ||m - nabla^β ell||² + ||n - nabla j||² + ||e - M_edge⊙|nabla ell|||²

    强制辅助变量满足 ADMM 分裂定义，使用 MSE（平方约束）。
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5):
        super().__init__()
        self.frac_grad_beta = FractionalGradient2D(alpha=beta, K=15)
        self.frac_grad_1    = FractionalGradient2D(alpha=1.0,  K=2)

    def forward(
        self,
        m:      torch.Tensor,              # [B, 1, H, W]
        n:      torch.Tensor,              # [B, 2, H, W]
        e:      torch.Tensor,              # [B, 1, H, W]
        j:      torch.Tensor,              # [B, 3, H, W]
        ell:    torch.Tensor,              # [B, 1, H, W]
        M_edge: torch.Tensor,              # [B, 1, H, W]
        mu1:    torch.Tensor = None,       # [B, 1, H, W]  可选
        mu2:    torch.Tensor = None,       # [B, 2, H, W]  可选
        mu3:    torch.Tensor = None,       # [B, 1, H, W]  可选
    ) -> torch.Tensor:

        # nabla^β ell (grad_x 分量, 与 PGUFStage 保持一致)
        grad_beta_ell_x = self.frac_grad_beta(ell)['grad_x']       # [B, 1, H, W]

        # nabla j (一阶, 3 通道均值, x/y 方向)
        gj = self.frac_grad_1(j)
        grad_j_xy = torch.cat([
            gj['grad_x'].mean(dim=1, keepdim=True),
            gj['grad_y'].mean(dim=1, keepdim=True),
        ], dim=1)                                                   # [B, 2, H, W]

        # M_edge ⊙ |nabla ell| (一阶幅值)
        ge = self.frac_grad_1(ell)
        grad_ell_mag = torch.sqrt(
            ge['grad_x'] ** 2 + ge['grad_y'] ** 2 + 1e-8
        )                                                           # [B, 1, H, W]
        m_edge_grad_ell = M_edge * grad_ell_mag

        # 原始可行性 (primal feasibility)
        loss_m = F.mse_loss(m, grad_beta_ell_x)
        loss_n = F.mse_loss(n, grad_j_xy)
        loss_e = F.mse_loss(e, m_edge_grad_ell)
        loss   = loss_m + loss_n + loss_e

        # 乘子有界性惩罚 (dual regularization): 标准 ADMM 辅助项
        # 同时确保最后一个 Stage 的 lambda_raw 有梯度路径
        if mu1 is not None and mu2 is not None and mu3 is not None:
            loss_dual = (
                mu1.pow(2).mean()
                + mu2.pow(2).mean()
                + mu3.pow(2).mean()
            ) * 1e-4
            loss = loss + loss_dual

        return loss


# ─────────────────────────────────────────────────────────────────────────────
# 7. 总损失
# ─────────────────────────────────────────────────────────────────────────────

class TotalLoss(nn.Module):
    """L_total = L_rec + 0.05·L_perc + 0.10·L_ssim
               + 0.50·L_retinex + 0.30·L_inter + 0.01·L_admm
    """

    def __init__(
        self,
        weight_rec:     float = 1.0,
        weight_perc:    float = 0.05,
        weight_ssim:    float = 0.10,
        weight_retinex: float = 0.50,
        weight_inter:   float = 0.30,
        weight_admm:    float = 0.01,
        alpha:          float = 0.5,
        beta:           float = 0.5,
        eps:            float = 1e-3,
        use_perceptual: bool  = True,
    ):
        super().__init__()
        self.w_rec     = weight_rec
        self.w_perc    = weight_perc
        self.w_ssim    = weight_ssim
        self.w_retinex = weight_retinex
        self.w_inter   = weight_inter
        self.w_admm    = weight_admm
        self.use_perceptual = use_perceptual

        self.loss_rec     = L1ReconstructionLoss()
        self.loss_perc    = PerceptualLoss() if use_perceptual else None
        self.loss_ssim    = SSIMLoss()
        self.loss_retinex = RetinexConsistencyLoss()
        self.loss_inter   = IntermediateSupervisionLoss(eps=eps)
        self.loss_admm    = ADMMConsistencyLoss(alpha=alpha, beta=beta)

    def forward(
        self,
        net_out: Dict,
        I_low:   torch.Tensor,
        J_gt:    torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        net_out: PGUFNet 的输出字典
        I_low:   [B, 3, H, W]
        J_gt:    [B, 3, H, W]

        返回 (total_loss, loss_dict)
        """
        J_final = net_out['J_final']
        L_soft  = net_out['L_soft']
        j_list  = net_out['j_list']
        aux     = net_out['aux']

        l_rec     = self.loss_rec(J_final, J_gt)

        if self.use_perceptual and self.loss_perc is not None:
            l_perc = self.loss_perc(J_final, J_gt)
        else:
            l_perc = torch.zeros(1, device=J_final.device)

        l_ssim    = self.loss_ssim(J_final, J_gt)
        l_retinex = self.loss_retinex(I_low, J_final, L_soft)
        l_inter   = self.loss_inter(j_list, J_gt)

        ell_last = net_out['ell_list'][-1]
        j_last   = j_list[-1]
        l_admm   = self.loss_admm(
            m=aux['m'], n=aux['n'], e=aux['e'],
            j=j_last, ell=ell_last, M_edge=aux['M_edge'],
            mu1=aux['mu1'], mu2=aux['mu2'], mu3=aux['mu3'],
        )

        total = (
            self.w_rec     * l_rec
            + self.w_perc    * l_perc
            + self.w_ssim    * l_ssim
            + self.w_retinex * l_retinex
            + self.w_inter   * l_inter
            + self.w_admm    * l_admm
        )

        loss_dict = {
            'total':   total.item(),
            'rec':     l_rec.item(),
            'perc':    l_perc.item(),
            'ssim':    l_ssim.item(),
            'retinex': l_retinex.item(),
            'inter':   l_inter.item(),
            'admm':    l_admm.item(),
        }

        return total, loss_dict
