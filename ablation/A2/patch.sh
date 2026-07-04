#!/bin/bash
# A2: 用消融版本覆盖 code/，运行前备份原文件
CODE_DIR="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/code"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_DIR="$ABL_DIR/backup"
mkdir -p "$BACKUP_DIR"
mkdir -p "$ABL_DIR/logs"
mkdir -p "$ABL_DIR/checkpoints"
cp "$CODE_DIR/networks/retinex_mamba.py" "$BACKUP_DIR/retinex_mamba.py.orig"
cp "$ABL_DIR/retinex_mamba.py"           "$CODE_DIR/networks/retinex_mamba.py"
echo "Patched: A2 applied to code/"
