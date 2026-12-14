#!/usr/bin/env bash
# Synthetic Docker boundary only; no actual sudo, Docker, Isaac or GPU is run.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROBE="$(mktemp -d "${TMPDIR:-/tmp}/merom-t1-runner-test-XXXXXXXX")"
export COHERENT_HOME="$PROBE"
export COHERENT_REPO="$PROBE/Code-T1"
unset TEST_ROOT ISAAC_DIR ASSET_DIR
mkdir -p "$PROBE"/{sim-runtime/python-deps-current,sim-runtime/data/og_dataset,sim-runtime/data/assets,isaac_sim-2022.2.0,assets}
mkdir -p "$COHERENT_REPO/OmniGibson/Benchmark/ros2_hademo_ws/src/hademo_nodes/hademo_nodes"
touch "$PROBE/isaac_sim-2022.2.0/python.sh" "$PROBE/sim-runtime/data/omnigibson.key"
touch "$COHERENT_REPO/OmniGibson/Benchmark/ros2_hademo_ws/src/hademo_nodes/hademo_nodes/action_publisher.py"
touch "$COHERENT_REPO/OmniGibson/Benchmark/execution_runtime.py" "$COHERENT_REPO/OmniGibson/Benchmark/t1_skills.py"
touch "$COHERENT_REPO/OmniGibson/Benchmark/apple_approach.py" "$COHERENT_REPO/OmniGibson/Benchmark/z1_joint_approach.py" "$COHERENT_REPO/OmniGibson/Benchmark/apple_constraint.py" "$COHERENT_REPO/OmniGibson/Benchmark/physical_agent_pose.py"
if [[ -n "${TEST_PYTHON:-}" ]]; then
    python3() { "$TEST_PYTHON" "$@"; }
    export -f python3
fi
sudo() {
    if [[ "$1" == chown ]]; then return 0; fi
    [[ "$1" == docker ]] || return 91
    local item out='' case_name='' skill='' task='' log_ok=false
    for item in "$@"; do
        case "$item" in
            type=bind,src=*,dst=/validation-output) out="${item#type=bind,src=}"; out="${out%,dst=/validation-output}" ;;
            T1_CASE=*) case_name="${item#T1_CASE=}" ;;
            COHERENT_SKILL_STEPS=*) skill="${item#COHERENT_SKILL_STEPS=}" ;;
            COHERENT_TASK_STEPS=*) task="${item#COHERENT_TASK_STEPS=}" ;;
            COHERENT_EXECUTION_LOG=/validation-output/execution-t1.jsonl) log_ok=true ;;
        esac
    done
    [[ -n "$out" && -n "$case_name" && "$log_ok" == true ]] || return 92
    printf '%s %s %s\n' "$case_name" "$skill" "$task" >> "$COHERENT_HOME/mock-docker-calls"
    python3 - "$out" "$case_name" <<'PY'
import json,sys
from pathlib import Path
out,case=Path(sys.argv[1]),sys.argv[2]
source={'skill-budget':'skill_budget','task-budget':'global_task_budget'}.get(case)
result={'status':'budget_verified' if source else 'goal_verified','exit_code':0,'case':case,
        'execution_completed':not bool(source),'failure_result':{'info':{'limit_source':source}}}
(out/'result.json').write_text(json.dumps(result))
PY
}
export -f sudo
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
echo 'PASS: three cases, Docker env forwarding, writable output log, finalization, invalid mode and invalid budget'
echo "MOCK_OUTPUT_DIRECTORY=$PROBE"
