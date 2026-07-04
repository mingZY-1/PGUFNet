#!/bin/bash
CODE_DIR="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/code"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_DIR="$ABL_DIR/backup"

[ -f "$BACKUP_DIR/total_loss.py.orig" ] || { echo "Backup not found."; exit 1; }
cp "$BACKUP_DIR/total_loss.py.orig" "$CODE_DIR/losses/total_loss.py"
echo "Restored: code/ back to original"
