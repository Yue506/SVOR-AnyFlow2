#!/usr/bin/env bash
set -euo pipefail
# Set these environment variables on each node; all nodes must see the same data/output paths.
: "${TEACHER:?set TEACHER}"
: "${CACHE:?set CACHE}"
: "${OUT:?set OUT}"
NNODES=${NNODES:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
exec torchrun --nnodes="$NNODES" --nproc-per-node="$NPROC_PER_NODE" --node-rank="$NODE_RANK" \
 --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" train_anyflow2_svor.py \
 --teacher "$TEACHER" --cache "$CACHE" --out "$OUT" \
 --steps 1 2 4 8 --rank 64 --alpha 64 --basis 128 --shift 5 \
 --iterations 5000 --dm-warmup 200 "$@"
