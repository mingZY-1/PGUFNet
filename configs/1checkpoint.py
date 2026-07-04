# /mnt/f/low_light/code/configs/1checkpoint.py
import torch
import sys

# ★ WSL 路径写法
ckpt_path = '/mnt/f/low_light/code/checkpoints/best.pth'

ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

print("=" * 60)
print("CHECKPOINT 元信息")
print("=" * 60)

# 1. 基本信息
print(f"\n[基本]")
print(f"epoch: {ckpt.get('epoch', 'N/A')}")
print(f"best_psnr: {ckpt.get('best_psnr', 'N/A'):.4f} dB")

# 2. 训练配置
print(f"\n[配置]")
cfg = ckpt.get('cfg', {})
if cfg:
    print(f"K: {cfg.get('model', {}).get('K')}")
    print(f"j_channels: {cfg.get('model', {}).get('j_channels')}")
    print(f"l_channels: {cfg.get('model', {}).get('l_channels')}")
    print(f"lr: {cfg.get('train', {}).get('lr')}")
    print(f"batch_size: {cfg.get('train', {}).get('batch_size')}")
    print(f"epochs: {cfg.get('train', {}).get('epochs')}")
    print(f"mixed_precision: {cfg.get('train', {}).get('mixed_precision')}")
    print(f"patch_size: {cfg.get('data', {}).get('patch_size')}")
    print(f"datasets: {cfg.get('data', {}).get('train_datasets')}")
    print(f"loss weights: {cfg.get('loss', {})}")

# 3. 模型参数统计
print(f"\n[模型]")
state_dict = ckpt['model']
total_params = sum(p.numel() for p in state_dict.values())
print(f"总参数量: {total_params/1e6:.2f}M")
print(f"参数键数: {len(state_dict)}")

# 4. Stage 学到的超参
print(f"\n[Stage 超参 (学到的值)]")
import torch.nn.functional as F
K = cfg.get('model', {}).get('K', 3) if cfg else 3
for k in range(K):
    prefix = f"stages.{k}."
    lambda_raw = state_dict.get(f"{prefix}lambda_raw")
    gamma_raw = state_dict.get(f"{prefix}gamma_raw")
    zeta_raw = state_dict.get(f"{prefix}zeta_raw")
    eta_raw = state_dict.get(f"{prefix}eta_raw")
    rho_raw = state_dict.get(f"{prefix}rho_raw")
    if lambda_raw is not None:
        print(f"Stage {k+1}:")
        print(f"  lambda = {F.softplus(lambda_raw).item():.4f}")
        print(f"  gamma  = {F.softplus(gamma_raw).item():.4f}")
        print(f"  zeta   = {F.softplus(zeta_raw).item():.4f}")
        print(f"  eta    = {F.softplus(eta_raw).item():.4f}")
        print(f"  rho    = {F.softplus(rho_raw).item():.4f}")

# 5. 创新 1: ell_gate 演化
print(f"\n[创新 1: ell_gate (初始 0.1)]")
ell_gate_keys = [k for k in state_dict.keys() if 'ell_gate' in k]
print(f"  总数: {len(ell_gate_keys)}")
if ell_gate_keys:
    vals = [state_dict[k].item() for k in ell_gate_keys]
    print(f"  最小: {min(vals):.4f}")
    print(f"  最大: {max(vals):.4f}")
    print(f"  平均: {sum(vals)/len(vals):.4f}")
    print(f"  变化大的 (|val - 0.1| > 0.05):")
    for k in ell_gate_keys:
        val = state_dict[k].item()
        if abs(val - 0.1) > 0.05:
            print(f"    {k}: {val:.4f}")

# 6. L-Block update_scale
print(f"\n[L-Block update_scale (初始 0.1)]")
for k_stage in range(K):
    key = f"stages.{k_stage}.l_block.update_scale"
    if key in state_dict:
        val = state_dict[key].item()
        print(f"  Stage {k_stage+1}: {val:.4f}")

# 7. RetinexGuidedMambaBlock 的 scale (残差缩放)
print(f"\n[Mamba Block scale (残差缩放, 初始 1e-3)]")
scale_keys = [k for k in state_dict.keys() if k.endswith('.scale') and 'rgm' not in k.lower()]
if scale_keys:
    vals = [state_dict[k].item() for k in scale_keys]
    print(f"  总数: {len(scale_keys)}")
    print(f"  最小: {min(vals):.6f}")
    print(f"  最大: {max(vals):.6f}")
    print(f"  平均: {sum(vals)/len(vals):.6f}")

print(f"\n[完成]")