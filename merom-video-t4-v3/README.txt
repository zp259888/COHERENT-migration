T4-VLM-v2.9 | Wrist RGB-D grasp verification

Start in the extracted Code-T4-VLM-v2.9 directory on the existing Ubuntu
Isaac Sim 2022.2.0 host. See ../T4-VLM-GUIDE_zh.md for archive verification,
environment setup, field meanings and debugging. Reuse one configured API key
source, COHERENT_VLM_API_KEY or COHERENT_VLM_KEY_FILE.

    export COHERENT_T4_MODE=vlm COHERENT_T4_FRANKA_MOUNT=wrist
    unset COHERENT_T4_MODEL COHERENT_T4_STAGE
    python3 -B merom-video-t4-v3/verify.py &&
    python3 -B merom-video-t4-v3/validate_motion.py --settle &&
    bash merom-video-t4-v3/run.sh preflight &&
    bash merom-video-t4-v3/run.sh preflight-temporal &&
    bash merom-video-t4-v3/run.sh preflight-source &&
    bash merom-video-t4-v3/run.sh health &&
    COHERENT_T4_STAGE=pick bash merom-video-t4-v3/run.sh all normal &&
    COHERENT_T4_STAGE=handover bash merom-video-t4-v3/run.sh all normal &&
    COHERENT_T4_STAGE=receive bash merom-video-t4-v3/run.sh all normal &&
    COHERENT_T4_STAGE=full bash merom-video-t4-v3/run.sh all normal

A successful task exits with code 0 and reports goal_verified. Save the
OUTPUT_DIRECTORY for each step. The preflights use synthetic RGB. Health
probes the rig. Each partial run starts from scratch and reports
stage_verified. The default full run requires goal_verified.

The two arms use the existing wrist cameras. Before grasping, the robot must
localize the target visually. Franka may search for the source in up to five
views. After skill completion and three stable wrist samples, the VLM sees
the accepted pre-grasp image, closure (K3) and the latest stable image.
At most one additional post-grasp check can replace the last image with a
measured new view. RGB-D tracking and gripper readings stay local. Optical
flow is diagnostic only. The visual policy has no object poses, attachment
flags, scene camera or evaluation labels. The simulator retains its own
physics, safety checks and independent task evaluation.

After a measured change of view, hold, check encoder speeds against
joint differences and require three stable RGB-D observations. A persistent
velocity disagreement can only supply a diagnostic frame. The original
support patch must be registered before its reappearance can corroborate
a retained target. The model only reports visible identity, finger position,
slip, occlusion and the support view.

For a run that reached a grasp, inspect evaluation/review.html and run

    read -rp 'Run OUTPUT_DIRECTORY ' OUT
    python3 -B merom-video-t4-v3/validate_motion.py --history "$OUT"
    python3 -B merom-video-t4-v3/pack_debug.py "$OUT"

The debug ZIP stays local. Review its images, logs and evaluation data
before sharing.
