#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PACKAGE="$(cd -- "$HERE/.." && pwd -P)"
BASE="${COHERENT_HOME:-$(dirname -- "$PACKAGE")}"
ROOT="${TEST_ROOT:-$BASE/sim-runtime}"
REPO="$PACKAGE"
unset COHERENT_REPO COHERENT_TEST_REPO PYTHONPATH
ISAAC="${ISAAC_DIR:-$BASE/isaac_sim-2022.2.0}"
ASSETS="${ASSET_DIR:-$BASE/assets}"
MODE="${1:-all}"
STAGE="${COHERENT_T4_STAGE:-full}"
case "$STAGE" in
    full) ;;
    pick|handover|receive)
        if [[ "$MODE" != all || "${2:-normal}" != normal ]]; then
            echo 'Partial validation stages require all normal.' >&2; exit 2
        fi ;;
    *) echo 'COHERENT_T4_STAGE must be full, pick, handover or receive.' >&2; exit 2 ;;
esac
case "$MODE" in
    preflight|preflight-temporal|preflight-source)
        python3 -B "$HERE/verify.py"
        export COHERENT_T4_PREFLIGHT_DIR="${COHERENT_T4_PREFLIGHT_DIR:-$ROOT/logs}"
        exec python3 -B "$REPO/OmniGibson/Benchmark/t4_vlm.py" "$MODE" ;;
    health|all) ;;
    *) echo 'Usage: bash run.sh [preflight|preflight-temporal|preflight-source|health|all] [normal|skill-budget|task-budget]' >&2; exit 2 ;;
esac
PERCEPTION="${COHERENT_T4_MODE:-vlm}"
case "$PERCEPTION" in
    vlm) if [[ -n "${COHERENT_T4_MODEL:-}" ]]; then
        echo 'COHERENT_T4_MODEL is a shadow-only Python module. Use COHERENT_VLM_MODEL for the API.' >&2
        exit 2
    fi ;;
    *) echo 'T4-VLM-v2.9 requires COHERENT_T4_MODE=vlm. No scene-state fallback.' >&2; exit 2 ;;
esac
MOUNT="${COHERENT_T4_WRIST_MOUNT:-original}"
STATION="${COHERENT_T4_FRANKA_MOUNT:-wrist}"
case "$STATION" in
    wrist) ;;
    *) echo 'COHERENT_T4_FRANKA_MOUNT must be wrist (unset the old station profile).' >&2; exit 2 ;;
esac
SEGMENTS="${COHERENT_T4_LIFT_SEGMENTS:-4}"
if [[ ! "$MOUNT" =~ ^(original|offset)$ || ! "$SEGMENTS" =~ ^[1-8]$ ]]; then
    echo 'Expected wrist mount original|offset and 1..8 lift segments.' >&2
    exit 2
fi
CASE="${2:-normal}"
case "$CASE" in
    normal) SKILL_STEPS="${COHERENT_SKILL_STEPS:-1200}"; TASK_STEPS="${COHERENT_TASK_STEPS:-20000}" ;;
    skill-budget) SKILL_STEPS=1; TASK_STEPS=20000 ;;
    task-budget) SKILL_STEPS=1200; TASK_STEPS=1 ;;
    *) echo 'Unknown validation case' >&2; exit 2 ;;
esac
if [[ "$MODE" == health && "$CASE" != normal ]]; then
    echo 'Budget cases require mode all' >&2; exit 2
fi
for count in "$SKILL_STEPS" "$TASK_STEPS" "${COHERENT_STALL_STEPS:-240}" "${COHERENT_INIT_STEPS:-1200}"; do
    if [[ ! "$count" =~ ^[1-9][0-9]*$ ]]; then echo 'Invalid T1 step budget' >&2; exit 2; fi
done
if [[ ! "${COHERENT_PROGRESS_STEPS:-30}" =~ ^[0-9]+$ ]]; then
    echo "Invalid T2 progress interval" >&2; exit 2
fi
LIMIT="${VALIDATION_TIMEOUT_SECONDS:-1800}"
if [[ ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then echo 'Invalid timeout' >&2; exit 2; fi
python3 -B "$HERE/verify.py"
for file in "$HERE/run_with_deps.py" "$ISAAC/python.sh" "$ROOT/data/omnigibson.key" \
    "$REPO/OmniGibson/Benchmark/ros2_hademo_ws/src/hademo_nodes/hademo_nodes/action_publisher.py" \
    "$REPO/OmniGibson/omnigibson/__init__.py" "$REPO/OmniGibson/omnigibson/envs/env_base.py" \
    "$REPO/OmniGibson/Benchmark/skill_verifier.py" "$REPO/OmniGibson/Benchmark/t3_policy.json" "$REPO/OmniGibson/Benchmark/t3_observation.py" "$REPO/OmniGibson/Benchmark/t3_goal.py" \
    "$REPO/OmniGibson/Benchmark/feedback_protocol.py" "$REPO/OmniGibson/Benchmark/execution_runtime.py" \
    "$REPO/OmniGibson/Benchmark/apple_approach.py" "$REPO/OmniGibson/Benchmark/z1_joint_approach.py" "$REPO/OmniGibson/Benchmark/apple_constraint.py" "$REPO/OmniGibson/Benchmark/physical_agent_pose.py" \
    "$REPO/OmniGibson/Benchmark/t1_skills.py" "$HERE/t1_adapter.py"; do
    if [[ ! -f "$file" ]]; then echo "Missing file: $file" >&2; exit 1; fi
done
for directory in "$ROOT/python-deps-current" "$ROOT/data/og_dataset" "$ROOT/data/assets" "$ASSETS"; do
    if [[ ! -d "$directory" ]]; then echo "Missing directory: $directory" >&2; exit 1; fi
done
vlm_options=()
if [[ "$PERCEPTION" == vlm && "$MODE" == all && "$CASE" == normal ]]; then
    # Do not put bearer tokens into docker argv, environment metadata or run logs.
    key_path="${COHERENT_VLM_KEY_FILE:-}"
    if [[ -n "${COHERENT_VLM_API_KEY:-}" ]]; then
        if [[ -n "$key_path" ]]; then echo 'Choose one VLM credential source' >&2; exit 2; fi
        key_path="$(mktemp /tmp/coherent-vlm.XXXXXXXX)"
        trap 'rm -f -- "$key_path"' EXIT
        printf '%s' "$COHERENT_VLM_API_KEY" > "$key_path"
    fi
    if [[ -n "$key_path" ]]; then
        if [[ ! -f "$key_path" || ! -r "$key_path" || ! -s "$key_path" ]]; then
            echo 'Invalid VLM credential file' >&2
            exit 2
        fi
        vlm_options+=(--mount "type=bind,src=$(realpath -- "$key_path"),dst=/run/secrets/coherent-vlm,readonly"
                      -e COHERENT_VLM_KEY_FILE=/run/secrets/coherent-vlm)
    else
        echo 'No VLM credentials supplied. Run preflight first if the endpoint requires authentication.' >&2
    fi
fi
unset COHERENT_VLM_API_KEY
mkdir -p "$REPO/OmniGibson/Benchmark/assets" "$ROOT/logs"
OUT="$(mktemp -d "$ROOT/logs/merom-video-t4-v3-${MODE}-${CASE}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
echo "OUTPUT_DIRECTORY=$OUT"
echo "T4_PERCEPTION=$PERCEPTION"
echo "T4_VALIDATION_STAGE=$STAGE"
echo "T4-VLM-v2.9 WRIST_MOUNT=$MOUNT LIFT_SEGMENTS=$SEGMENTS FRANKA_MOUNT=$STATION"
echo "TEST_CODE=$REPO CASE=$CASE SKILL_STEPS=$SKILL_STEPS TASK_STEPS=$TASK_STEPS"
echo 'DEBUG RUN: microwave excluded; only two known door mesh warnings allowed; collision fallback NOT verified.'
set +e
sudo docker run --rm --init --pull=never --runtime=nvidia \
    --name "coherent-validation-$(date +%s)-$$" \
    --gpus "device=${OG_GPU_DEVICE:-1}" --shm-size=4g \
    -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e "VIDEO_VIEW=${VIDEO_VIEW:-top}" \
    -e "COHERENT_T4_MODEL=${COHERENT_T4_MODEL:-}" \
    -e "COHERENT_T4_MODE=$PERCEPTION" -e "COHERENT_T4_STAGE=$STAGE" "${vlm_options[@]}" \
    -e "COHERENT_T4_WRIST_MOUNT=$MOUNT" -e "COHERENT_T4_LIFT_SEGMENTS=$SEGMENTS" \
    -e "COHERENT_T4_TARGET=${COHERENT_T4_TARGET:-}" \
    -e "COHERENT_T4_PICK_SUPPORT=${COHERENT_T4_PICK_SUPPORT:-}" \
    -e "COHERENT_T4_SOURCE=${COHERENT_T4_SOURCE:-}" \
    -e "COHERENT_T4_DESTINATION=${COHERENT_T4_DESTINATION:-}" \
    -e "COHERENT_T4_FRANKA_MOUNT=$STATION" \
    -e "COHERENT_VLM_URL=${COHERENT_VLM_URL:-https://models.hunnu.edu.cn/v1/chat/completions}" \
    -e "COHERENT_VLM_MODEL=${COHERENT_VLM_MODEL:-qwen4-35b-a3b}" \
    -e "COHERENT_VLM_TIMEOUT=${COHERENT_VLM_TIMEOUT:-45}" \
    -e "T1_CASE=$CASE" -e "COHERENT_SKILL_STEPS=$SKILL_STEPS" \
    -e "COHERENT_TASK_STEPS=$TASK_STEPS" \
    -e "COHERENT_STALL_STEPS=${COHERENT_STALL_STEPS:-240}" \
    -e "COHERENT_INIT_STEPS=${COHERENT_INIT_STEPS:-1200}" \
    -e "COHERENT_SKILL_SECONDS=${COHERENT_SKILL_SECONDS:-240}" \
    -e "COHERENT_PROGRESS_STEPS=${COHERENT_PROGRESS_STEPS:-30}" \
    -e COHERENT_FEEDBACK_LOG=/validation-output/feedback-t2.jsonl \
    -e COHERENT_EXECUTION_LOG=/validation-output/execution-t1.jsonl \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e ISAAC_PATH=/isaac-sim -e COHERENT_PATH=/repo \
    -e OG_DEPS_DIR=/runtime/python-deps-current \
    -e OMNIGIBSON_NO_OMNIVERSE=0 -e OMNIGIBSON_HEADLESS=1 -e OMNIGIBSON_GPU_ID=0 \
    -e OMNIGIBSON_DATASET_PATH=/sim-data/og_dataset \
    -e OMNIGIBSON_ASSET_PATH=/sim-data/assets -e OMNIGIBSON_KEY_PATH=/sim-data/omnigibson.key \
    --mount "type=bind,src=$ISAAC,dst=/isaac-sim" \
    --mount "type=bind,src=$REPO,dst=/repo,readonly" \
    --mount "type=bind,src=$ASSETS,dst=/repo/OmniGibson/Benchmark/assets,readonly" \
    --mount "type=bind,src=$ROOT,dst=/runtime" \
    --mount "type=bind,src=$ROOT/data,dst=/sim-data,readonly" \
    --mount "type=bind,src=$HERE,dst=/validation,readonly" \
    --mount "type=bind,src=$OUT,dst=/validation-output" \
    --workdir /repo/OmniGibson/Benchmark --entrypoint /usr/bin/timeout \
    coherent/isaac-og-base:2022.2.0-v1 \
    --signal=TERM --kill-after=30s "${LIMIT}s" \
    /bin/bash /isaac-sim/python.sh /validation/run_with_deps.py \
    /validation/validate.py --mode "$MODE" --allow-root \
    2>&1 | tee "$OUT/console.log"
codes=("${PIPESTATUS[@]}")
set -e
# The simulator runs as root, as in the successful smoke test. Give only this
# newly-created run directory back to the initiating user for local analysis.
sudo chown -R "$(id -u):$(id -g)" "$OUT"
PYTHONPATH="$REPO/OmniGibson/Benchmark${PYTHONPATH:+:$PYTHONPATH}" python3 "$HERE/finalize.py" --require-v29 --validation-stage "$STAGE" --mode "$MODE" --output "$OUT" --exit-code "${codes[0]}"
