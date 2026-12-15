#!/usr/bin/env bash
# Run from repository root. Extra arguments are forwarded to predict_anyflow2_svor.py.
set -euo pipefail
: "${BASE:?set BASE}" "${VIDEO:?set VIDEO}" "${MASK:?set MASK}"
out=${OUT:-runs/hc}
args=(--base "$BASE" --video "$VIDEO" --mask "$MASK" --profile --seed "${SEED:-43}")
if [[ -n ${STUDENT:-} && -z ${TEACHER:-} ]]; then
    args+=(--student "$STUDENT")
    steps=${STEPS:-4}
elif [[ -n ${TEACHER:-} && -z ${STUDENT:-} ]]; then
    args+=(--teacher "$TEACHER")
    steps=${STEPS:-20}
else
    echo 'Set exactly one of STUDENT or TEACHER' >&2
    exit 2
fi
if [[ -n ${EMBEDS:-} ]]; then args+=(--text-embeds "$EMBEDS"); fi
read -r -a budgets <<< "$steps"
extra=("$@")
run() {
    local name=$1
    shift
    local cmd=(python predict_anyflow2_svor.py "${args[@]}" --steps "${budgets[@]}"
               --out "$out/$name" "${extra[@]}" "$@")
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        printf '%q ' "${cmd[@]}"
        printf '\n'
    else
        mkdir -p "$out/$name"
        "${cmd[@]}" | tee "$out/$name/run.log"
    fi
}
run baseline
run h1 --h1
run h2 --h2
run h2_uniform --h2 --h3 --hc-selector uniform
run h2_attention --h2 --h3 --hc-selector attention
run h2_cluster --h2 --h3
run h4 --h4
run h2_motion --h2 --h5
run h6 --h6
run h5_h6 --h5 --h6
run h1_h2 --h1 --h2
run h1_h2_h3 --h1 --h2 --h3
run h1_h2_h3_h4 --h1 --h2 --h3 --h4
run h1_h2_h3_h5 --h1 --h2 --h3 --h5
run all --h1 --h2 --h3 --h4 --h5 --h6
