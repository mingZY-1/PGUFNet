#!/bin/bash
# A3 消融训练：去掉 PCL
set -e
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/code"
CONFIG="$ABL_DIR/config_ablation_A3.yaml"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lsmamba

bash "$ABL_DIR/patch.sh"

echo "=== Training A3 (w/o PCL) ==="
python "$CODE_DIR/train.py" --config "$CONFIG" \
    2>&1 | tee "$ABL_DIR/logs/train_A3.log"

echo "=== Evaluating A3 ==="
bash "$ABL_DIR/run_eval_5880.sh" --skip-patch

bash "$ABL_DIR/restore.sh"
echo "=== A3 done ==="
