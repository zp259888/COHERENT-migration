#!/usr/bin/env bash
# Synthetic Docker boundary only; no actual sudo, Docker, Isaac or GPU is run.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROBE="$(mktemp -d "${TMPDIR:-/tmp}/merom-t3-standalone-XXXXXXXX")"
export COHERENT_HOME="$PROBE"
export COHERENT_REPO=""
unset TEST_ROOT ISAAC_DIR ASSET_DIR
mkdir -p "$PROBE"/{sim-runtime/python-deps-current,sim-runtime/data/og_dataset,sim-runtime/data/assets,isaac_sim-2022.2.0,assets}
touch "$PROBE/isaac_sim-2022.2.0/python.sh" "$PROBE/sim-runtime/data/omnigibson.key"
if [[ -n "${TEST_PYTHON:-}" ]]; then
    python3() { "$TEST_PYTHON" "$@"; }
    export -f python3
fi
sudo() {
    if [[ "$1" == chown ]]; then return 0; fi
    [[ "$1" == docker ]] || return 91
    local item repo='' out='' case_name='' skill='' task='' log_ok=false feedback_ok=false progress_ok=false
    for item in "$@"; do
        case "$item" in
            type=bind,src=*,dst=/repo,readonly) repo="${item#type=bind,src=}"; repo="${repo%,dst=/repo,readonly}" ;;
            type=bind,src=*,dst=/validation-output) out="${item#type=bind,src=}"; out="${out%,dst=/validation-output}" ;;
            T1_CASE=*) case_name="${item#T1_CASE=}" ;;
            COHERENT_SKILL_STEPS=*) skill="${item#COHERENT_SKILL_STEPS=}" ;;
            COHERENT_TASK_STEPS=*) task="${item#COHERENT_TASK_STEPS=}" ;;
            COHERENT_FEEDBACK_LOG=/validation-output/feedback-t2.jsonl) feedback_ok=true ;;
            COHERENT_PROGRESS_STEPS=7) progress_ok=true ;;
            COHERENT_EXECUTION_LOG=/validation-output/execution-t1.jsonl) log_ok=true ;;
        esac
    done
    [[ -n "$out" && -n "$case_name" && "$log_ok" == true && "$feedback_ok" == true && "$progress_ok" == true ]] || return 92
    printf '%s %s %s\n' "$case_name" "$skill" "$task" >> "$COHERENT_HOME/mock-docker-calls"
    [[ "$repo" == */Code-T3 && -f "$repo/OmniGibson/omnigibson/simulator.py" ]] || return 93
    PYTHONPATH="$repo/OmniGibson/Benchmark" python3 - "$out" "$case_name" "$T3_MOCK_TOOLS" <<'PY'
import sys
sys.path.insert(0,sys.argv[3])
from t3_trials import mock_output
mock_output(sys.argv[1], sys.argv[2])
PY
}
export -f sudo
export T3_MOCK_TOOLS="$HERE"
export COHERENT_PROGRESS_STEPS=7
for case_name in normal skill-budget task-budget; do
    bash "$HERE/run.sh" all "$case_name" > "$PROBE/$case_name.txt"
done
grep -q '^normal 1200 20000$' "$PROBE/mock-docker-calls"
grep -q '^skill-budget 1 20000$' "$PROBE/mock-docker-calls"
grep -q '^task-budget 1200 1$' "$PROBE/mock-docker-calls"
set +e
bash "$HERE/run.sh" health skill-budget > "$PROBE/invalid-mode.txt" 2>&1
invalid_mode=$?
COHERENT_SKILL_STEPS=0 bash "$HERE/run.sh" all > "$PROBE/invalid-budget.txt" 2>&1
invalid_budget=$?
set -e
[[ "$invalid_mode" -eq 2 && "$invalid_budget" -eq 2 ]]
[[ "$(wc -l < "$PROBE/mock-docker-calls")" -eq 3 ]]
echo 'PASS: bundled code without earlier packages, three cases, Docker env forwarding (T2 journal + progress interval), writable output log, finalization, invalid mode and invalid budget'
echo "MOCK_OUTPUT_DIRECTORY=$PROBE"
