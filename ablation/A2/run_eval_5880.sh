#!/bin/bash
# A2 消融评估：可独立运行或由 run_train_5880.sh 调用
# 用法:
#   bash run_eval_5880.sh             # 独立运行（自动 patch/restore）
#   bash run_eval_5880.sh --skip-patch # 由 run_train 调用（已 patch）
set -e
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/code"
DATA_ROOT="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/data"
CKPT="$ABL_DIR/checkpoints/best.pth"
OUTPUT_DIR="$ABL_DIR/results"
ABLATION_SUMMARY="$ABL_DIR/../ABLATION_SUMMARY.txt"

SKIP_PATCH=0
[[ "$1" == "--skip-patch" ]] && SKIP_PATCH=1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lsmamba

[ "$SKIP_PATCH" -eq 0 ] && bash "$ABL_DIR/patch.sh"

mkdir -p "$OUTPUT_DIR"
[ -f "$CKPT" ] || { echo "Checkpoint not found: $CKPT"; exit 1; }

echo "=== A2 eval ==="
python "$CODE_DIR/evaluate.py" \
    --checkpoint "$CKPT" \
    --data_root  "$DATA_ROOT" \
    --datasets lolv1 lolv2_real lolv2_synthetic \
    --full_res \
    --save_images "$ABL_DIR/results" \
    2>&1 | tee "$OUTPUT_DIR/eval_log.txt"

# 解析结果，写 summary.txt 并更新 ABLATION_SUMMARY.txt
python3 - "$OUTPUT_DIR/eval_log.txt" "$OUTPUT_DIR/summary.txt" "$ABLATION_SUMMARY" <<'PYEOF'
import re, sys

log_path     = sys.argv[1]
summary_path = sys.argv[2]
abl_path     = sys.argv[3]

# 从 evaluate.py stdout 解析每个数据集的均值行
# 格式示例: "lolv1                     15 ...   22.2100   0.8120   0.1130  ..."
# 或直接解析 "[数据集] PSNR=xx.xx SSIM=x.xxxx LPIPS=x.xxxx" 行
results = {}
with open(log_path) as f:
    content = f.read()

# 匹配 evaluate.py print_summary 输出的数据集行（格式: name  n  psnr  ssim  [lpips]）
for ds_key, ds_label in [('lolv1', 'LOLv1  '), ('lolv2_real', 'LOLv2-r'), ('lolv2_synthetic', 'LOLv2-s')]:
    # 尝试从 Val 行抓取
    pattern = rf'{ds_key}\s+\d+\s+([\d.]+)\s+([\d.]+)(?:\s+([\d.]+))?'
    m = re.search(pattern, content, re.IGNORECASE)
    if m:
        psnr = float(m.group(1))
        ssim = float(m.group(2))
        lp   = float(m.group(3)) if m.group(3) else float('nan')
        results[ds_key] = (psnr, ssim, lp, ds_label)

with open(summary_path, 'w') as f:
    f.write("=== A2 (w/o RG-Mamba) ===\n")
    for ds_key in ['lolv1', 'lolv2_real', 'lolv2_synthetic']:
        if ds_key in results:
            psnr, ssim, lp, label = results[ds_key]
            line = f"{label} : PSNR {psnr:.2f}, SSIM {ssim:.3f}, LPIPS {lp:.3f}  [retrained, mixed dataset]"
        else:
            label = {'lolv1':'LOLv1  ','lolv2_real':'LOLv2-r','lolv2_synthetic':'LOLv2-s'}[ds_key]
            line = f"{label} : N/A (parse failed — check eval_log.txt)"
        f.write(line + '\n')
        print(line)
print(f"Summary → {summary_path}")

# 更新 ABLATION_SUMMARY.txt
import os
if not os.path.isfile(abl_path):
    sys.exit(0)

def fmt(key):
    if key not in results: return '-'
    p,s,l,_ = results[key]
    return f"{p:.2f}/{s:.3f}/{l:.3f}"

v1  = fmt('lolv1')
v2r = fmt('lolv2_real')
v2s = fmt('lolv2_synthetic')

with open(abl_path) as f:
    lines = f.readlines()
new_lines = []
for line in lines:
    if '| A2' in line:
        line = f"| A2 (w/o RG-Mamba)   | {v1:<22} | {v2r:<27} | {v2s:<26} |\n"
    new_lines.append(line)
with open(abl_path, 'w') as f:
    f.writelines(new_lines)
print(f"Updated {abl_path}")
PYEOF

[ "$SKIP_PATCH" -eq 0 ] && bash "$ABL_DIR/restore.sh"
echo "=== A2 eval done ==="
