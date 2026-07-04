#!/bin/bash
# A2: 从 backup/ 恢复 code/ 原文件
CODE_DIR="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/code"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_DIR="$ABL_DIR/backup"

[ -f "$BACKUP_DIR/retinex_mamba.py.orig" ] || { echo "Backup not found, run patch.sh first."; exit 1; }
cp "$BACKUP_DIR/retinex_mamba.py.orig" "$CODE_DIR/networks/retinex_mamba.py"
echo "Restored: code/ back to original"
