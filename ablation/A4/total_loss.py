import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

from modules.fractional_grad import FractionalGradient2D


class L1ReconstructionLoss(nn.Module):
    def forward(self, J_final: torch.Tensor, J_gt: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(J_final, J_gt)


class PerceptualLoss(nn.Module):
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
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, x):
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.features.eval()
        with torch.set_grad_enabled(self.training):
            return F.mse_loss(
                self.features(self._normalize(pred)),
                self.features(self._normalize(target)).detach(),
            )


class SSIMLoss(nn.Module):
    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window_2d = g.outer(g)
        self.register_buffer(
            'window',
            window_2d.unsqueeze(0).unsqueeze(0)
                      .expand(3, 1, window_size, window_size).contiguous()
        )

    def _ssim(self, x, y, C1=0.01**2, C2=0.03**2):
        pad   = self.window_size // 2
        mu_x  = F.conv2d(x, self.window, padding=pad, groups=3)
        mu_y  = F.conv2d(y, self.window, padding=pad, groups=3)
        mu_x2 = mu_x * mu_x; mu_y2 = mu_y * mu_y; mu_xy = mu_x * mu_y
        sig_x  = F.conv2d(x*x, self.window, padding=pad, groups=3) - mu_x2
        sig_y  = F.conv2d(y*y, self.window, padding=pad, groups=3) - mu_y2
        sig_xy = F.conv2d(x*y, self.window, padding=pad, groups=3) - mu_xy
        num = (2*mu_xy+C1)*(2*sig_xy+C2)
        den = (mu_x2+mu_y2+C1)*(sig_x+sig_y+C2)
        return (num/(den+1e-8)).mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self._ssim(pred, target)


class RetinexConsistencyLoss(nn.Module):
    def forward(self, I_low, J_final, L_soft):
        return F.l1_loss(J_final * L_soft, I_low)


class IntermediateSupervisionLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, j_list: List[torch.Tensor], J_gt: torch.Tensor) -> torch.Tensor:
        K = len(j_list)
        total = torch.tensor(0.0, device=J_gt.device)
        for k, j in enumerate(j_list):
            J_k    = torch.clamp(torch.exp(j) - self.eps, 0.0, 1.0)
            weight = (k + 1) / K
            total  = total + weight * F.l1_loss(J_k, J_gt)
        return total / K


class ADMMConsistencyLoss(nn.Module):
    """★ A4 消融：去掉 Edge-Guided Regularization（loss_e 权重置 0）。
    保持接口不变：loss_e = 0.0 * loss_e，梯度图完整，只贡献零值。
    原始：loss = loss_m + loss_n + loss_e
    A4：  loss = loss_m + loss_n + 0 * loss_e
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5):
        super().__init__()
        self.frac_grad_beta = FractionalGradient2D(alpha=beta, K=15)
        self.frac_grad_1    = FractionalGradient2D(alpha=1.0,  K=2)

    def forward(
        self,
        m:      torch.Tensor,
        n:      torch.Tensor,
        e:      torch.Tensor,
        j:      torch.Tensor,
        ell:    torch.Tensor,
        M_edge: torch.Tensor,
        mu1:    torch.Tensor = None,
        mu2:    torch.Tensor = None,
        mu3:    torch.Tensor = None,
    ) -> torch.Tensor:

        grad_beta_ell_x = self.frac_grad_beta(ell)['grad_x']

        gj = self.frac_grad_1(j)
        grad_j_xy = torch.cat([
            gj['grad_x'].mean(dim=1, keepdim=True),
            gj['grad_y'].mean(dim=1, keepdim=True),
        ], dim=1)

        ge = self.frac_grad_1(ell)
        grad_ell_mag = torch.sqrt(ge['grad_x']**2 + ge['grad_y']**2 + 1e-8)
        m_edge_grad_ell = M_edge * grad_ell_mag

        loss_m = F.mse_loss(m, grad_beta_ell_x)
        loss_n = F.mse_loss(n, grad_j_xy)
        # ★ A4: Edge-guided regularization 关闭（系数为 0，接口不变）
        loss_e = 0.0 * F.mse_loss(e, m_edge_grad_ell)
        loss   = loss_m + loss_n + loss_e

        if mu1 is not None and mu2 is not None and mu3 is not None:
            loss_dual = (mu1.pow(2).mean() + mu2.pow(2).mean() + mu3.pow(2).mean()) * 1e-4
            loss = loss + loss_dual

        return loss


class TotalLoss(nn.Module):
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
        self.w_rec = weight_rec; self.w_perc = weight_perc
        self.w_ssim = weight_ssim; self.w_retinex = weight_retinex
        self.w_inter = weight_inter; self.w_admm = weight_admm
        self.use_perceptual = use_perceptual

        self.loss_rec     = L1ReconstructionLoss()
        self.loss_perc    = PerceptualLoss() if use_perceptual else None
        self.loss_ssim    = SSIMLoss()
        self.loss_retinex = RetinexConsistencyLoss()
        self.loss_inter   = IntermediateSupervisionLoss(eps=eps)
        self.loss_admm    = ADMMConsistencyLoss(alpha=alpha, beta=beta)

    def forward(self, net_out: Dict, I_low: torch.Tensor, J_gt: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        J_final = net_out['J_final']; L_soft = net_out['L_soft']
        j_list  = net_out['j_list'];  aux    = net_out['aux']

        l_rec  = self.loss_rec(J_final, J_gt)
        l_perc = self.loss_perc(J_final, J_gt) if self.use_perceptual and self.loss_perc else \
                 torch.zeros(1, device=J_final.device)
        l_ssim    = self.loss_ssim(J_final, J_gt)
        l_retinex = self.loss_retinex(I_low, J_final, L_soft)
        l_inter   = self.loss_inter(j_list, J_gt)
        l_admm    = self.loss_admm(
            m=aux['m'], n=aux['n'], e=aux['e'],
            j=j_list[-1], ell=net_out['ell_list'][-1], M_edge=aux['M_edge'],
            mu1=aux['mu1'], mu2=aux['mu2'], mu3=aux['mu3'],
        )

        total = (self.w_rec*l_rec + self.w_perc*l_perc + self.w_ssim*l_ssim
                 + self.w_retinex*l_retinex + self.w_inter*l_inter + self.w_admm*l_admm)

        return total, {
            'total': total.item(), 'rec': l_rec.item(), 'perc': l_perc.item(),
            'ssim': l_ssim.item(), 'retinex': l_retinex.item(),
            'inter': l_inter.item(), 'admm': l_admm.item(),
        }
