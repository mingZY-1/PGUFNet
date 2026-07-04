import os
import sys
import time
import yaml
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from networks.pguf_net import PGUFNet
from losses.total_loss import TotalLoss, SSIMLoss
from data.dataset import LOLDatasetV3


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_model(cfg):
    return PGUFNet(
        K=cfg['model']['K'],
        j_channels=cfg['model']['j_channels'],
        l_channels=cfg['model']['l_channels'],
        alpha=cfg['model']['alpha'],
        beta=cfg['model']['beta'],
    )


def build_loss(cfg, device):
    return TotalLoss(
        weight_rec=cfg['loss']['rec'],
        weight_perc=cfg['loss']['perc'],
        weight_ssim=cfg['loss']['ssim'],
        weight_retinex=cfg['loss']['retinex'],
        weight_inter=cfg['loss']['inter'],
        weight_admm=cfg['loss']['admm'],
        alpha=cfg['model']['alpha'],
        beta=cfg['model']['beta'],
        use_perceptual=cfg['loss']['use_perceptual'],
    ).to(device)


def build_loaders(cfg):
    train_ds = LOLDatasetV3(
        data_root=cfg['data']['root'],
        datasets=cfg['data']['train_datasets'],
        split='train',
        patch_size=cfg['data']['patch_size'],
        augment=cfg['data']['augment'],
    )
    val_ds = LOLDatasetV3(
        data_root=cfg['data']['root'],
        datasets=cfg['data']['val_datasets'],
        split='test',
        patch_size=None,   # 验证用整图
        augment=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg['train']['batch_size'],
        shuffle=True,
        num_workers=cfg['data']['num_workers'],
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def compute_psnr(pred, target, max_val=1.0):
    """pred, target: [B, C, H, W] 值域 [0,1]，返回平均 PSNR (dB)。"""
    mse = ((pred - target) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return (10 * torch.log10(max_val ** 2 / mse)).mean().item()


@torch.no_grad()
def validate(model, val_loader, device):
    model.eval()
    ssim_fn = SSIMLoss().to(device)
    psnr_list, ssim_list = [], []

    for batch in val_loader:
        I_low = batch['input'].to(device)
        J_gt  = batch['target'].to(device)
        out   = model(I_low)
        J_pred = out['J_final']

        psnr_list.append(compute_psnr(J_pred, J_gt))
        ssim_list.append((1.0 - ssim_fn(J_pred, J_gt)).item())

    model.train()
    n = len(psnr_list)
    return (sum(psnr_list) / n if n else 0.0,
            sum(ssim_list) / n if n else 0.0)


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def train(cfg, args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[设备] {device}")

    train_loader, val_loader = build_loaders(cfg)
    print(f"[数据] 训练: {len(train_loader.dataset)} 张  验证: {len(val_loader.dataset)} 张")

    model = build_model(cfg).to(device)
    total_p    = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[模型] 参数总量: {total_p:.2f}M  可训练: {trainable_p:.2f}M")

    loss_fn = build_loss(cfg, device)

    optimizer = AdamW(
        model.parameters(),
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay'],
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg['train']['epochs'],
        eta_min=cfg['train']['lr'] * 0.01,
    )

    use_amp = cfg['train']['mixed_precision'] and torch.cuda.is_available()
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None

    start_epoch = 0
    best_psnr   = 0.0

    if args.resume and os.path.exists(args.resume):
        print(f"[恢复] 从 {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr   = ckpt.get('best_psnr', 0.0)
        print(f"         起始 epoch={start_epoch}  best_psnr={best_psnr:.4f}")

    save_dir = cfg['checkpoint']['save_dir']
    os.makedirs(save_dir, exist_ok=True)

    total_epochs = cfg['train']['epochs']
    print_every  = cfg['log']['print_interval_steps']
    val_every    = cfg['val']['interval_epochs']
    save_every   = cfg['checkpoint']['save_interval_epochs']

    print(f"[训练] epochs {start_epoch + 1} → {total_epochs}  "
          f"batch={cfg['train']['batch_size']}  lr={cfg['train']['lr']:.1e}  amp={use_amp}")

    for epoch in range(start_epoch, total_epochs):
        model.train()
        accum = {k: 0.0 for k in ('total', 'rec', 'perc', 'ssim', 'retinex', 'inter', 'admm')}
        n_steps = 0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            I_low = batch['input'].to(device)
            J_gt  = batch['target'].to(device)

            optimizer.zero_grad()

            if use_amp:
                with torch.cuda.amp.autocast():
                    out = model(I_low)
                    loss, loss_dict = loss_fn(out, I_low, J_gt)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['train']['grad_clip_norm'])
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(I_low)
                loss, loss_dict = loss_fn(out, I_low, J_gt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['train']['grad_clip_norm'])
                optimizer.step()

            for k in accum:
                accum[k] += loss_dict.get(k, 0.0)
            n_steps += 1

            if step % print_every == 0:
                lr = optimizer.param_groups[0]['lr']
                print(f"  E{epoch+1:03d} S{step:04d}/{len(train_loader)}: "
                      f"loss={loss_dict['total']:.4f}  "
                      f"rec={loss_dict['rec']:.4f}  "
                      f"ssim={loss_dict['ssim']:.4f}  "
                      f"retinex={loss_dict['retinex']:.4f}  "
                      f"lr={lr:.2e}")

        for k in accum:
            accum[k] /= max(n_steps, 1)
        scheduler.step()

        elapsed = time.time() - t0
        print(f"[E{epoch+1:03d}/{total_epochs}] "
              f"loss={accum['total']:.4f}  rec={accum['rec']:.4f}  "
              f"ssim={accum['ssim']:.4f}  retinex={accum['retinex']:.4f}  "
              f"inter={accum['inter']:.4f}  admm={accum['admm']:.4f}  "
              f"耗时={elapsed:.1f}s")

        # 验证
        do_val = ((epoch + 1) % val_every == 0) or (epoch == total_epochs - 1)
        if do_val:
            psnr, ssim = validate(model, val_loader, device)
            print(f"  [Val] PSNR={psnr:.4f} dB  SSIM={ssim:.4f}")

            ckpt_state = {
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_psnr': best_psnr,
                'cfg': cfg,
            }

            if cfg['checkpoint']['save_best'] and psnr > best_psnr:
                best_psnr = psnr
                ckpt_state['best_psnr'] = best_psnr
                save_checkpoint(ckpt_state, os.path.join(save_dir, 'best.pth'))
                print(f"  ★ 保存最佳模型 PSNR={best_psnr:.4f}")

        # 保存最新
        if cfg['checkpoint']['save_latest']:
            save_checkpoint({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_psnr': best_psnr,
                'cfg': cfg,
            }, os.path.join(save_dir, 'latest.pth'))

        # 定期备份
        if (epoch + 1) % save_every == 0:
            save_checkpoint({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_psnr': best_psnr,
                'cfg': cfg,
            }, os.path.join(save_dir, f'epoch_{epoch+1:04d}.pth'))

    print(f"\n[完成] 训练结束，最佳 PSNR: {best_psnr:.4f} dB")


def main():
    parser = argparse.ArgumentParser(description='PGUFNet v3.0 训练脚本')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                        help='从检查点恢复 (路径)')
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg, args)


if __name__ == '__main__':
    main()
