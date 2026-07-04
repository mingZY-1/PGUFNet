"""
evaluate.py  —  PGUFNet v3.0 评估脚本 (含 LPIPS)

用法:
  # 在所有默认测试集上评估
  python evaluate.py --checkpoint checkpoints/best.pth

  # 指定数据集 + 保存增强图片
  python evaluate.py --checkpoint checkpoints/best.pth \
                     --datasets lolv1 lolv2_real \
                     --save_images results/eval_images

  # 使用自定义配置 (改数据根目录等)
  python evaluate.py --checkpoint checkpoints/best.pth \
                     --config configs/config.yaml

  # 整图评估 (不裁剪, 保留原始分辨率)
  python evaluate.py --checkpoint checkpoints/best.pth --full_res

  # 禁用 LPIPS (如果环境没装 lpips 包)
  python evaluate.py --checkpoint checkpoints/best.pth --no_lpips

评估指标:
  PSNR  (越高越好)  - 像素级
  SSIM  (越高越好)  - 结构级
  LPIPS (越低越好)  - 感知级 (基于 AlexNet 深度特征)
                      参考: Zhang et al., CVPR 2018
                      NTIRE 2024 LLIE Challenge 官方指标
"""

import os
import sys
import time
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from networks.pguf_net import PGUFNet
from losses.total_loss import SSIMLoss
from data.dataset import LOLDatasetV3


# ─────────────────────────────────────────────────────────────────────────────
# 指标计算
# ─────────────────────────────────────────────────────────────────────────────

def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """[B,C,H,W] 值域 [0,1], 返回平均 PSNR (dB)."""
    mse = ((pred - target) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor,
                 ssim_fn: SSIMLoss) -> float:
    """返回平均 SSIM (越高越好)."""
    return (1.0 - ssim_fn(pred, target)).item()


def compute_lpips(pred: torch.Tensor, target: torch.Tensor,
                  lpips_fn) -> float:
    """
    LPIPS 感知相似度 (越低越好).
    输入: [B,C,H,W] 值域 [0,1]
    LPIPS 内部需要 [-1,1] 范围, 函数内已做归一化.
    """
    pred_norm   = pred   * 2.0 - 1.0   # [0,1] -> [-1,1]
    target_norm = target * 2.0 - 1.0
    return lpips_fn(pred_norm, target_norm).mean().item()


# ─────────────────────────────────────────────────────────────────────────────
# 图片保存
# ─────────────────────────────────────────────────────────────────────────────

def save_image(tensor: torch.Tensor, path: str):
    """[C,H,W] float32 [0,1] -> PNG."""
    try:
        import cv2
        import numpy as np
        arr = tensor.cpu().clamp(0, 1).permute(1, 2, 0).numpy()
        arr = (arr * 255).round().astype('uint8')
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, arr)
    except Exception as e:
        print(f"    [警告] 保存图片失败 {path}: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 单数据集评估
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_dataset(
    model:        PGUFNet,
    dataset_name: str,
    data_root:    str,
    device:       str,
    patch_size:   int | None,
    save_dir:     str | None,
    lpips_fn=None,
) -> dict:
    """
    在单个数据集的 test split 上评估.
    返回 {'psnr', 'ssim', 'lpips', 'n', 'time_per_img'}
    """
    ds = LOLDatasetV3(
        data_root=data_root,
        datasets=[dataset_name],
        split='test',
        patch_size=patch_size,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        pin_memory=torch.cuda.is_available())

    ssim_fn = SSIMLoss().to(device)
    model.eval()

    psnr_list, ssim_list, lpips_list, time_list = [], [], [], []

    for i, batch in enumerate(loader):
        I_low = batch['input'].to(device)
        J_gt  = batch['target'].to(device)
        name  = batch['name'][0]

        t0  = time.perf_counter()
        out = model(I_low)
        elapsed = time.perf_counter() - t0

        J_pred = out['J_final']

        p = compute_psnr(J_pred, J_gt)
        s = compute_ssim(J_pred, J_gt, ssim_fn)

        # LPIPS 计算 (如果可用)
        if lpips_fn is not None:
            try:
                l = compute_lpips(J_pred, J_gt, lpips_fn)
            except Exception as e:
                print(f"    [警告] LPIPS 计算失败: {e}")
                l = float('nan')
            lpips_list.append(l)
        else:
            l = None

        psnr_list.append(p)
        ssim_list.append(s)
        time_list.append(elapsed)

        if save_dir:
            img_path = os.path.join(save_dir, dataset_name, f'{name}_enhanced.png')
            save_image(J_pred[0], img_path)
            cmp_path = os.path.join(save_dir, dataset_name, f'{name}_input.png')
            save_image(I_low[0], cmp_path)

        if (i + 1) % 5 == 0 or (i + 1) == len(loader):
            lpips_str = f"  LPIPS={l:.4f}" if l is not None else ""
            print(f"    [{i+1:03d}/{len(loader)}] {name}: "
                  f"PSNR={p:.2f} dB  SSIM={s:.4f}{lpips_str}  "
                  f"{elapsed*1000:.0f}ms")

    n = len(psnr_list)
    avg_lpips = (sum(lpips_list) / len(lpips_list)) if lpips_list else None
    return {
        'psnr':         sum(psnr_list) / n if n else 0.0,
        'ssim':         sum(ssim_list) / n if n else 0.0,
        'lpips':        avg_lpips,                      # 可能为 None
        'n':            n,
        'time_per_img': sum(time_list) / n if n else 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────

def load_model(ckpt_path: str, device: str) -> tuple[PGUFNet, dict]:
    """从检查点加载模型, 返回 (model, cfg)."""
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg = ckpt.get('cfg', {})
    model_cfg = cfg.get('model', {})

    model = PGUFNet(
        K=model_cfg.get('K', 3),
        j_channels=model_cfg.get('j_channels', 48),
        l_channels=model_cfg.get('l_channels', 32),
        alpha=model_cfg.get('alpha', 0.5),
        beta=model_cfg.get('beta', 0.5),
    )
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()

    epoch      = ckpt.get('epoch', '?')
    best_psnr  = ckpt.get('best_psnr', 0.0)
    print(f"[检查点] {ckpt_path}")
    print(f"         epoch={epoch}  best_psnr={best_psnr:.4f}  "
          f"K={model_cfg.get('K', 3)}  "
          f"j_ch={model_cfg.get('j_channels', 48)}  "
          f"l_ch={model_cfg.get('l_channels', 32)}")
    return model, cfg


def load_lpips(device: str):
    """
    初始化 LPIPS 度量 (AlexNet 版, 标准做法).
    返回 lpips 模型或 None (失败时).
    """
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(device)
        lpips_fn.eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)
        print(f"[LPIPS] 已加载 (AlexNet)")
        return lpips_fn
    except ImportError:
        print(f"[LPIPS] 未安装 lpips 包, 跳过 LPIPS 评估")
        print(f"        安装方法: pip install lpips")
        return None
    except Exception as e:
        print(f"[LPIPS] 初始化失败: {e}")
        return None


def print_summary(results: dict[str, dict]):
    """打印汇总表格."""
    sep = "─" * 78
    print(f"\n{sep}")

    # 表头 (根据是否有 LPIPS 动态调整)
    has_lpips = any(r.get('lpips') is not None for r in results.values())
    if has_lpips:
        print(f"{'数据集':<20} {'样本数':>6} {'PSNR (dB)':>10} {'SSIM':>8} "
              f"{'LPIPS':>9} {'ms/张':>8}")
    else:
        print(f"{'数据集':<20} {'样本数':>6} {'PSNR (dB)':>10} {'SSIM':>8} "
              f"{'ms/张':>8}")
    print(sep)

    # 各数据集结果
    all_psnr, all_ssim, all_lpips, all_n = [], [], [], 0
    for name, r in results.items():
        lpips_str = ""
        if has_lpips:
            if r.get('lpips') is not None:
                lpips_str = f" {r['lpips']:>9.4f}"
                all_lpips.extend([r['lpips']] * r['n'])
            else:
                lpips_str = f" {'N/A':>9}"
        print(f"{name:<20} {r['n']:>6} {r['psnr']:>10.4f} {r['ssim']:>8.4f}"
              f"{lpips_str} {r['time_per_img']*1000:>7.0f}ms")
        all_psnr.extend([r['psnr']] * r['n'])
        all_ssim.extend([r['ssim']] * r['n'])
        all_n += r['n']

    # 全部平均
    if len(results) > 1:
        print(sep)
        avg_psnr  = sum(all_psnr) / len(all_psnr) if all_psnr else 0
        avg_ssim  = sum(all_ssim) / len(all_ssim) if all_ssim else 0
        if has_lpips:
            avg_lpips_str = (f" {sum(all_lpips)/len(all_lpips):>9.4f}"
                             if all_lpips else f" {'N/A':>9}")
            print(f"{'全部平均':<20} {all_n:>6} {avg_psnr:>10.4f} "
                  f"{avg_ssim:>8.4f}{avg_lpips_str}")
        else:
            print(f"{'全部平均':<20} {all_n:>6} {avg_psnr:>10.4f} "
                  f"{avg_ssim:>8.4f}")
    print(sep)

    if has_lpips:
        print("\n[注] LPIPS 越低越好 (基于 AlexNet 深度特征的感知距离)")


def main():
    parser = argparse.ArgumentParser(description='PGUFNet v3.0 评估脚本 (含 LPIPS)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径 (.pth)')
    parser.add_argument('--config', type=str, default=None,
                        help='配置文件路径 (可选, 用于覆盖数据根目录等)')
    parser.add_argument('--data_root', type=str, default=None,
                        help='数据根目录 (覆盖检查点内嵌配置)')
    parser.add_argument('--datasets', nargs='+',
                        default=['lolv1', 'lolv2_real', 'lolv2_synthetic'],
                        choices=['lolv1', 'lolv2_real', 'lolv2_synthetic'],
                        help='要评估的数据集列表')
    parser.add_argument('--save_images', type=str, default=None,
                        help='保存增强图片的目录 (None 则不保存)')
    parser.add_argument('--full_res', action='store_true',
                        help='整图评估 (不裁剪); 默认用 256x256 中心裁剪')
    parser.add_argument('--patch_size', type=int, default=256,
                        help='评估裁剪尺寸, --full_res 时忽略 (默认 256)')
    parser.add_argument('--no_lpips', action='store_true',
                        help='禁用 LPIPS 评估 (节省时间或环境缺包时使用)')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[设备] {device}")

    # 加载模型
    model, ckpt_cfg = load_model(args.checkpoint, device)

    # 加载 LPIPS (如未禁用)
    lpips_fn = None if args.no_lpips else load_lpips(device)

    # 确定数据根目录 (优先级: 命令行 > --config > 检查点内嵌)
    data_root = args.data_root
    if data_root is None and args.config:
        import yaml
        with open(args.config, 'r', encoding='utf-8') as f:
            ext_cfg = yaml.safe_load(f)
        data_root = ext_cfg.get('data', {}).get('root')
    if data_root is None:
        data_root = ckpt_cfg.get('data', {}).get('root', 'F:\\low_light\\data')
    print(f"[数据根目录] {data_root}")

    patch_size = None if args.full_res else args.patch_size
    mode_str   = "整图" if patch_size is None else f"{patch_size}x{patch_size} 中心裁剪"
    print(f"[评估模式] {mode_str}")
    print(f"[数据集] {args.datasets}")
    if args.save_images:
        print(f"[保存图片] {args.save_images}")

    # 逐数据集评估
    results = {}
    for ds_name in args.datasets:
        print(f"\n── {ds_name} ──")
        try:
            r = evaluate_dataset(
                model=model,
                dataset_name=ds_name,
                data_root=data_root,
                device=device,
                patch_size=patch_size,
                save_dir=args.save_images,
                lpips_fn=lpips_fn,
            )
            results[ds_name] = r
        except FileNotFoundError as e:
            print(f"  [跳过] 数据集目录不存在: {e}")

    if results:
        print_summary(results)
    else:
        print("[错误] 没有成功评估任何数据集, 请检查数据路径.")


if __name__ == '__main__':
    main()
