#!/usr/bin/env bash
set -euo pipefail
: "${BASE:?set BASE}"
: "${MANIFEST:?set MANIFEST}"
: "${CACHE:?set CACHE}"
exec torchrun --nnodes="${NNODES:-1}" --nproc-per-node="${NPROC_PER_NODE:-1}" --node-rank="${NODE_RANK:-0}" \
 --master-addr="${MASTER_ADDR:-127.0.0.1}" --master-port="${MASTER_PORT:-29500}" \
 prepare_conditions.py --base "$BASE" --manifest "$MANIFEST" --out "$CACHE" --frames 49 --size 384 672 --dilation 0 "$@"
