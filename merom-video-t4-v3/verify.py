"""Read-only integrity check of the bundled code. No prior checkout is required."""
import hashlib
import json
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "T4-v3-manifest.json"
    if not manifest.is_file():
        raise SystemExit("Missing merged manifest: " + str(manifest))
    files = json.loads(manifest.read_text(encoding="utf-8"))
    required = {"OmniGibson/omnigibson/__init__.py",
                "OmniGibson/omnigibson/envs/env_base.py",
                "OmniGibson/omnigibson/simulator.py",
                "OmniGibson/Benchmark/t1_skills.py",
                "OmniGibson/Benchmark/physical_agent_pose.py",
                "OmniGibson/Benchmark/skill_verifier.py",
                "OmniGibson/Benchmark/t3_policy.json",
                "OmniGibson/Benchmark/t3_observation.py",
                "OmniGibson/Benchmark/t3_goal.py",
                "OmniGibson/Benchmark/feedback_protocol.py",
                "merom-video-t4-v3/run.sh", "merom-video-t4-v3/validate.py",
                "merom-video-t4-v3/t4_health.py", "merom-video-t4-v3/t4_route.py",
                "merom-video-t4-v3/finalize.py", "merom-video-t4-v3/replay_wrist.py",
                "merom-video-t4-v3/replay_source.py", "merom-video-t4-v3/validate_transfer.py",
                "merom-video-t4-v3/validate_mount.py", "merom-video-t4-v3/diagnose_source.py",
                "merom-video-t4-v3/validate_motion.py",
                "merom-video-t4-v3/compare_tracking.py", "merom-video-t4-v3/pack_debug.py"}
    required.update("OmniGibson/Benchmark/t4_" + module + ".py"
                    for module in ("contract", "evidence", "audit", "camera", "model", "vlm",
                                   "localization", "temporal", "geometry", "placement",
                                   "touch", "arm_health", "source", "source_geometry",
                                   "handover", "franka_observe", "hand", "object_geometry", "task",
                                   "tracking", "tracking_audit", "dog_observe", "preflight",
                                   "cycle", "cycle_audit", "fusion", "review_policy", "acceptance",
                                   "relative_motion", "relative_audit", "inspection",
                                   "view_memory", "search", "search_policy", "search_audit",
                                   "hand_review", "hand_audit", "source_v22", "handover_v22", "source_geometry_v22"))
    required.update("OmniGibson/Benchmark/{}t4_{}.py".format(prefix, module)
                    for module in ("support", "settle", "decision")
                    for prefix in ("", "tests/test_"))
    if len(files) != 376 or not required.issubset(files):
        raise SystemExit("Incomplete T4-VLM-v2.9 manifest")
    for name, expected in files.items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] not in (
                "OmniGibson", "merom-video-t4-v3"):
            raise SystemExit("Unexpected manifest entry")
        path = root / rel
        if not path.is_file():
            raise SystemExit("Incomplete T4 v3 extraction. Missing " + str(path))
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit("Changed file, left untouched: " + str(path))
    print("T4_CODE_VERIFIED={} ({} files)".format(root, len(files)))


if __name__ == "__main__":
    verify()
