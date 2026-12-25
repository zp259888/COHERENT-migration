#!/usr/bin/env bash
# Synthetic Docker boundary only; no actual sudo, Docker, Isaac or GPU is run.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROBE="$(mktemp -d "${TMPDIR:-/tmp}/merom-t4-standalone-XXXXXXXX")"
export COHERENT_HOME="$PROBE"
export COHERENT_REPO=""
unset TEST_ROOT ISAAC_DIR ASSET_DIR COHERENT_T4_STAGE
unset COHERENT_T4_MODEL COHERENT_VLM_API_KEY COHERENT_VLM_KEY_FILE COHERENT_VLM_URL COHERENT_VLM_MODEL
export COHERENT_T4_MODE=vlm
export COHERENT_T4_WRIST_MOUNT=offset COHERENT_T4_LIFT_SEGMENTS=6
export COHERENT_T4_FRANKA_MOUNT=wrist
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
    local received_stage='' vlm=false model=false endpoint=false secret=false mount=false segments=false station=false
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
            COHERENT_T4_MODE=vlm) vlm=true ;;
            COHERENT_T4_STAGE=*) received_stage="${item#COHERENT_T4_STAGE=}" ;;
            COHERENT_T4_WRIST_MOUNT=offset) mount=true ;;
            COHERENT_T4_FRANKA_MOUNT=wrist) station=true ;;
            COHERENT_T4_LIFT_SEGMENTS=6) segments=true ;;
            COHERENT_VLM_MODEL=qwen4-35b-a3b) model=true ;;
            COHERENT_VLM_URL=https://models.hunnu.edu.cn/v1/chat/completions) endpoint=true ;;
            type=bind,src=*,dst=/run/secrets/coherent-vlm,readonly) secret=true ;;
            *mock-key-must-not-appear*) return 94 ;;
        esac
    done
    [[ "$received_stage" == "${COHERENT_T4_STAGE:-full}" ]] || return 99
    [[ "$vlm" == true && "$model" == true && "$endpoint" == true ]] || return 95
    [[ "$mount" == true && "$segments" == true && "$station" == true ]] || return 98
    if [[ "$MODE" == all && "$case_name" == normal ]]; then
        [[ "$secret" == true ]] || return 96
    else
        [[ "$secret" == false ]] || return 97
    fi
    [[ -n "$out" && -n "$case_name" && "$log_ok" == true && "$feedback_ok" == true && "$progress_ok" == true ]] || return 92
    printf '%s %s %s\n' "$case_name" "$skill" "$task" >> "$COHERENT_HOME/mock-docker-calls"
    [[ "$repo" == "$(cd -- "$T3_MOCK_TOOLS/.." && pwd -P)" && -f "$repo/OmniGibson/omnigibson/simulator.py" ]] || return 93
    PYTHONPATH="$repo/OmniGibson/Benchmark" python3 - "$out" "$case_name" "$T3_MOCK_TOOLS" "$MODE" <<'PY'
import sys, json
from pathlib import Path
sys.path.insert(0,sys.argv[3])
if sys.argv[4]=='health':
    from t4_camera_trials import mock_health
    mock_health(json.loads((Path(sys.argv[3])/'t4_health_fixture.json').read_bytes()),
                'per_render', Path(sys.argv[1]))
else:
    from t3_trials import mock_output
    mock_output(sys.argv[1], sys.argv[2])
from test_arm_health_host import arm_log
out = Path(sys.argv[1])
(out/'manifest.json').write_text(json.dumps(dict(mode=sys.argv[4], t4_release='T4-VLM-v2.9')))
(out/'arm-pose-diagnostics.json').write_text(json.dumps(arm_log()))
PY
}
export -f sudo
export T3_MOCK_TOOLS="$HERE"
export COHERENT_PROGRESS_STEPS=7
export COHERENT_VLM_API_KEY=mock-key-must-not-appear
bash "$HERE/run.sh" health > "$PROBE/health.txt"
grep -q '^status: health_passed' "$PROBE/health.txt"
grep -q '^arm_health: {"verified": true, "samples": 8' "$PROBE/health.txt"
grep -q '^camera_health: {"verified": true, "valid_frames": 61, "missing_frames": 0' "$PROBE/health.txt"
for case_name in normal skill-budget task-budget; do
    bash "$HERE/run.sh" all "$case_name" > "$PROBE/$case_name.txt"
    grep -q '^arm_health: {"verified": true, "samples": 8' "$PROBE/$case_name.txt"
    grep -q '^t4_evidence: {"verified": true, "mode": "offline_replay"' "$PROBE/$case_name.txt"
done
grep -q '^normal 1200 20000$' "$PROBE/mock-docker-calls"
grep -q '^skill-budget 1 20000$' "$PROBE/mock-docker-calls"
grep -q '^task-budget 1200 1$' "$PROBE/mock-docker-calls"
set +e
bash "$HERE/run.sh" health skill-budget > "$PROBE/invalid-mode.txt" 2>&1
invalid_mode=$?
COHERENT_SKILL_STEPS=0 bash "$HERE/run.sh" all > "$PROBE/invalid-budget.txt" 2>&1
invalid_budget=$?
COHERENT_T4_MODE=shadow bash "$HERE/run.sh" all > "$PROBE/invalid-perception.txt" 2>&1
invalid_shadow=$?
COHERENT_T4_LIFT_SEGMENTS=0 bash "$HERE/run.sh" all > "$PROBE/invalid-segments.txt" 2>&1
invalid_segments=$?
COHERENT_T4_WRIST_MOUNT=forward bash "$HERE/run.sh" health > "$PROBE/invalid-mount.txt" 2>&1
invalid_mount=$?
COHERENT_T4_FRANKA_MOUNT=forward bash "$HERE/run.sh" health > "$PROBE/invalid-station.txt" 2>&1
invalid_station=$?
COHERENT_T4_STAGE=unknown bash "$HERE/run.sh" all normal > "$PROBE/invalid-stage.txt" 2>&1
invalid_stage=$?
COHERENT_T4_STAGE=pick bash "$HERE/run.sh" all task-budget > "$PROBE/invalid-partial-budget.txt" 2>&1
invalid_partial_budget=$?
set -e
[[ "$invalid_stage" -eq 2 && "$invalid_partial_budget" -eq 2 ]]
[[ "$invalid_station" -eq 2 ]]
[[ "$invalid_shadow" -eq 2 && "$invalid_segments" -eq 2 && "$invalid_mount" -eq 2 ]]
[[ "$invalid_mode" -eq 2 && "$invalid_budget" -eq 2 ]]
[[ "$(wc -l < "$PROBE/mock-docker-calls")" -eq 4 ]]
echo 'PASS: health with both streams, three direct cases, Docker env forwarding, output logs, finalization, invalid mode and budget'
echo "MOCK_OUTPUT_DIRECTORY=$PROBE"
