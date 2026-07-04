#!/bin/bash
# A3 patch.sh (修复版)
# 修复：去掉 Tanh 防止 log 域 NaN
CODE_DIR="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/code"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_DIR="$ABL_DIR/backup"
mkdir -p "$BACKUP_DIR"
mkdir -p "$ABL_DIR/logs"
mkdir -p "$ABL_DIR/checkpoints"

# 先确认原文件存在
if [ ! -f "$CODE_DIR/networks/j_block.py" ]; then
    echo "[ERROR] 找不到原始 j_block.py，请先确认 code/ 目录正常"
    exit 1
fi

cp "$CODE_DIR/networks/j_block.py" "$BACKUP_DIR/j_block.py.orig"
cp "$ABL_DIR/j_block.py"           "$CODE_DIR/networks/j_block.py"
echo "Patched: A3 (fixed, no Tanh) applied to code/"
