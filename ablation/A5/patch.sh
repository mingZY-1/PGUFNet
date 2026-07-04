#!/bin/bash
# A5: 用消融版本覆盖 code/networks/pguf_net.py
# 改动：T^(0) 固定，ell 融合不再随迭代更新 T
CODE_DIR="/media/admin12345/1c23eeb1-209a-4190-bd8b-dcd5c0596efd/zhumingyi/low_light/code"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_DIR="$ABL_DIR/backup"
mkdir -p "$BACKUP_DIR"
mkdir -p "$ABL_DIR/logs"
mkdir -p "$ABL_DIR/checkpoints"
cp "$CODE_DIR/networks/pguf_net.py" "$BACKUP_DIR/pguf_net.py.orig"
cp "$ABL_DIR/pguf_net.py"           "$CODE_DIR/networks/pguf_net.py"
echo "Patched: A5 applied to code/"
echo "  networks/pguf_net.py  ← T^(0) 固定，不随迭代更新"
