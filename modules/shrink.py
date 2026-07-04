import torch


def soft_shrink(u: torch.Tensor, tau: float) -> torch.Tensor:
    """软阈值算子，用于 L1 正则化子问题的闭式解。

    shrink(u, tau) = sign(u) * max(|u| - tau, 0)

    参数:
        u:   任意形状的张量
        tau: 阈值标量 (tau > 0)
    返回:
        与 u 同形状，绝对值小于 tau 的元素归零，其余向 0 收缩 tau。
    """
    return torch.sign(u) * torch.clamp(torch.abs(u) - tau, min=0.0)


def soft_shrink_per_pixel(u: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """逐像素软阈值算子，tau 与 u 可广播（用于 M_edge 引导的 e 子问题）。

    参数:
        u:   任意形状的张量
        tau: 与 u 可广播的非负张量，各位置阈值独立
    返回:
        与 u 同形状的张量
    """
    return torch.sign(u) * torch.clamp(torch.abs(u) - tau, min=0.0)
