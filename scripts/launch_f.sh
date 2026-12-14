#!/usr/bin/env bash
# Usage: TEACHER=... CACHE=... OUT=... bash scripts/launch_f.sh F3
set -euo pipefail
group=${1:?Specify F0 through F6}
shift
steps=(4)
iterations=1500
temporal=0
dm=1
basis=128
case "$group" in
    F0) steps=(1 2 4 8); iterations=600 ;;
    F1) steps=(1 2 4 8) ;;
    F2) ;;
    F3) temporal=0.1 ;;
    F4) temporal=0.25 ;;
    F5) dm=0.5 ;;
    F6) basis=32 ;;
    *) echo "Unknown experiment: $group" >&2; exit 2 ;;
esac
: "${OUT:?Set OUT to the parent directory for F runs}"
export OUT="${OUT%/}/$group"
cd "$(dirname "$0")/.."
exec bash scripts/launch_train.sh --steps "${steps[@]}" --iterations "$iterations" \
    --fake-steps-per-student 2 --region-weight 1 --temporal-weight "$temporal" \
    --distribution-weight "$dm" --basis "$basis" --ema-decay 0.995 \
    --save-every 300 "$@"
