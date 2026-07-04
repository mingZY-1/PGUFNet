#!/bin/bash
# A5: 从 backup/ 恢复 code/networks/pguf_net.py 原文件
CODE_DIR="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/code"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_DIR="$ABL_DIR/backup"

[ -f "$BACKUP_DIR/pguf_net.py.orig" ] || { echo "Backup not found, run patch.sh first."; exit 1; }
cp "$BACKUP_DIR/pguf_net.py.orig" "$CODE_DIR/networks/pguf_net.py"
echo "Restored: code/ back to original"
