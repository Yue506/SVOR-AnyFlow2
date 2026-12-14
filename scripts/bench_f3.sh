#!/usr/bin/env bash
# Run on one host, with the same teacher, cache and seed for every pass.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT:?Set OUT to a writable directory}"
: "${TEACHER:?Set TEACHER}"
: "${CACHE:?Set CACHE}"
[[ ${NNODES:-1} == 1 ]] || { echo "Single host benchmark only" >&2; exit 2; }
mkdir -p "$OUT"
root=$(mktemp -d "$OUT/bench_f3.XXXXXXXX")
echo "Benchmark logs: $root"
run_case() {
    local name=$1
    shift
    OUT="$root/$name" bash scripts/launch_f.sh F3 --iterations 16 --dm-warmup 0 \
        --benchmark-only "$@" | tee "$root/$name.log"
    python - "$root/$name.log" <<'PY'
import json, statistics, sys
rows = []
with open(sys.argv[1]) as stream:
    for line in stream:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "iteration_s" in row:
            rows.append(row)
if len(rows) != 16:
    raise SystemExit("Expected 16 rank-zero timing records")
rows = rows[4:]
print(json.dumps(dict(log=sys.argv[1],
                      median_s=statistics.median(r["iteration_s"] for r in rows),
                      total_s=sum(r["iteration_s"] for r in rows),
                      data_wait_s=sum(r["data_wait_s"] for r in rows),
                      peak_gib=max(r["peak_gib"] for r in rows))))
PY
}
shared=()
if [[ ${SHARE_FROZEN:-0} == 1 ]]; then shared+=(--share-frozen); fi
run_case baseline "${shared[@]}"
run_case fast "${shared[@]}" --fast-path
if [[ ${BENCH_CFG:-0} == 1 ]]; then
    run_case paired "${shared[@]}" --fast-path --batch-teacher-cfg
fi
