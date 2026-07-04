#!/bin/bash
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

echo "=== A3 eval ==="
python "$CODE_DIR/evaluate.py" \
    --checkpoint "$CKPT" \
    --data_root  "$DATA_ROOT" \
    --datasets lolv1 lolv2_real lolv2_synthetic \
    --full_res \
    --save_images "$ABL_DIR/results" \
    2>&1 | tee "$OUTPUT_DIR/eval_log.txt"

python3 - "$OUTPUT_DIR/eval_log.txt" "$OUTPUT_DIR/summary.txt" "$ABLATION_SUMMARY" <<'PYEOF'
import re, sys, os

log_path     = sys.argv[1]
summary_path = sys.argv[2]
abl_path     = sys.argv[3]
ABL_TAG      = 'A3'
ABL_LABEL    = 'A3 (w/o PCL)'

results = {}
with open(log_path) as f:
    content = f.read()
for ds_key in ['lolv1', 'lolv2_real', 'lolv2_synthetic']:
    m = re.search(rf'{ds_key}\s+\d+\s+([\d.]+)\s+([\d.]+)(?:\s+([\d.]+))?', content, re.IGNORECASE)
    if m:
        results[ds_key] = (float(m[1]), float(m[2]), float(m[3]) if m[3] else float('nan'))

labels = {'lolv1':'LOLv1  ','lolv2_real':'LOLv2-r','lolv2_synthetic':'LOLv2-s'}
with open(summary_path, 'w') as f:
    f.write(f"=== {ABL_LABEL} ===\n")
    for ds in ['lolv1','lolv2_real','lolv2_synthetic']:
        if ds in results:
            p,s,l = results[ds]
            line = f"{labels[ds]} : PSNR {p:.2f}, SSIM {s:.3f}, LPIPS {l:.3f}  [retrained, mixed dataset]"
        else:
            line = f"{labels[ds]} : N/A (parse failed)"
        f.write(line+'\n'); print(line)

if not os.path.isfile(abl_path): sys.exit(0)
def fmt(k):
    if k not in results: return '-'
    p,s,l = results[k]; return f"{p:.2f}/{s:.3f}/{l:.3f}"
v1,v2r,v2s = fmt('lolv1'),fmt('lolv2_real'),fmt('lolv2_synthetic')
with open(abl_path) as f: lines = f.readlines()
new = []
for ln in lines:
    if f'| {ABL_TAG}' in ln:
        ln = f"| {ABL_LABEL:<20} | {v1:<22} | {v2r:<27} | {v2s:<26} |\n"
    new.append(ln)
with open(abl_path,'w') as f: f.writelines(new)
print(f"Updated {abl_path}")
PYEOF

[ "$SKIP_PATCH" -eq 0 ] && bash "$ABL_DIR/restore.sh"
echo "=== A3 eval done ==="
