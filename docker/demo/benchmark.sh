#!/usr/bin/env bash
# Low-budget half of Table I on a subset of the authors' test set, with the authors' batch scripts.
#
#   docker run --rm -v <data>/test_assembly:/asap/assets/test_assembly -v <out>:/out \
#       asap bash docker/demo/benchmark.sh
#
# <data>/test_assembly is the unpacked test_assembly.zip of the README. Both directories must be
# writable for user 1000: distance fields (.sdf) are stored beside the meshes.
# Environment: STEP, START, MAX_PARTS (subset), TIMEOUT (seconds for one run), NUM_PROC (assemblies
# at the same time), LIMIT (seconds for everything; unfinished runs count as not solved).
set -u
cd "$(dirname "$0")/../.." || exit 1
export OUT_DIR="${OUT_DIR:-/out}" TIMEOUT="${TIMEOUT:-7200}"
NUM_PROC="${NUM_PROC:-3}"

python docker/demo/select_assemblies.py --dir assets/test_assembly --step "${STEP:-8}" --start "${START:-4}" \
    --max-parts "${MAX_PARTS:-20}" --out "$OUT_DIR/ids.txt" || exit 1
# Distance fields and network weights first, so that the parallel planners only read them.
python docker/demo/prepare.py --ids "$OUT_DIR/ids.txt" --num-proc "$NUM_PROC" || exit 1

plan_one() {
    local id="$1" pair start
    mkdir -p "$OUT_DIR/text"
    echo "$id" > "$OUT_DIR/text/$id.id"
    for pair in "dfs heur-out learn" "randseq rand"; do
        start=$(date +%s)
        echo "[benchmark] $id ${pair%% *}: start"
        # shellcheck disable=SC2086
        python docker/demo/cached_batch.py --dir test_assembly --id-path "$OUT_DIR/text/$id.id" \
            --planner "${pair%% *}" --generator ${pair#* } --max-gripper 2 3 4 --budget 50 \
            --timeout "$TIMEOUT" --early-term --log-dir "$OUT_DIR/logs" > "$OUT_DIR/text/$id.${pair%% *}.txt" 2>&1
        echo "[benchmark] $id ${pair%% *}: exit $?, $(($(date +%s) - start)) s"
    done
}
export -f plan_one
# The list is sorted by the number of parts: smallest assemblies first, so that LIMIT cuts the largest ones.
echo "[benchmark] order: $(tr '\n' ' ' < "$OUT_DIR/ids.txt")"
timeout "${LIMIT:-21600}" xargs -P "$NUM_PROC" -I{} bash -c 'plan_one {}' < "$OUT_DIR/ids.txt"

for gripper in 2 3 4; do
    echo "[benchmark] check_success_rate_batch.py, max-gripper $gripper"
    python plan_sequence/check_success_rate_batch.py --log-dir "$OUT_DIR/logs/g$gripper" --budget 50
done
python docker/demo/score.py --out-dir "$OUT_DIR"
