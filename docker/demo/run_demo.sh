#!/usr/bin/env bash
# Headless demo: README simulation test, then the README beam assembly (planning and rendered results).
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
CAMERA=(--camera-pos 3.15 -1.24 1.6 --camera-lookat 2.59 -0.55 1.16)
status=0
step() {
    echo "[demo] $1"
    shift
    if ! "$@"; then
        echo "[demo] step failed: $*"
        status=1
    fi
}

step "1/5 simulation test (box_stack, 2000 steps)" \
    timeout 300 xvfb-run -a -s "-screen 0 1280x1024x24" python docker/demo/sim_test.py
PLAN=(python plan_sequence/run_seq_plan.py --dir beam_assembly --id original --planner dfs
      --max-gripper 2 --base-part 6 --log-dir "$OUT_DIR/logs" --early-term --debug 1)
step "2/5 beam assembly: DFS + outside-in heuristic" timeout 900 "${PLAN[@]}" --generator heur-out
step "3/5 beam assembly: DFS + pretrained network" timeout 900 "${PLAN[@]}" --generator learn
step "4/5 beam assembly: result generation with rendered GIFs" \
    timeout 1200 xvfb-run -a -s "-screen 0 1280x1024x24" python plan_sequence/play_logged_plan.py \
    --log-dir "$OUT_DIR/logs/dfs-heur-out/s0/original" --assembly-dir assets/beam_assembly/original \
    --result-dir "$OUT_DIR/results" --save-all "${CAMERA[@]}"
step "5/5 check of the outputs" python docker/demo/check_beam.py \
    --log-dir "$OUT_DIR/logs/dfs-heur-out/s0/original" "$OUT_DIR/logs/dfs-learn/s0/original" \
    --result-dir "$OUT_DIR/results"

echo "[demo] outputs in $OUT_DIR"
if [ "$status" -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit "$status"
