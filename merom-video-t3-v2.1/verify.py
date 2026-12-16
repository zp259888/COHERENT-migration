"""Read-only integrity check of the bundled code. No prior checkout is required."""
import hashlib
import json
from pathlib import Path


def verify():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "T3-v2.1-manifest.json"
    if not manifest.is_file():
        raise SystemExit("Extract the complete T3-v2.1-standalone.zip. Missing " + str(manifest))
    files = json.loads(manifest.read_text(encoding="utf-8"))
    required = {"OmniGibson/omnigibson/__init__.py",
                "OmniGibson/omnigibson/envs/env_base.py",
                "OmniGibson/omnigibson/simulator.py",
                "OmniGibson/Benchmark/t1_skills.py",
                "OmniGibson/Benchmark/skill_verifier.py",
                "OmniGibson/Benchmark/t3_policy.json",
                "OmniGibson/Benchmark/t3_observation.py",
                "OmniGibson/Benchmark/t3_goal.py",
                "OmniGibson/Benchmark/feedback_protocol.py",
                "merom-video-t3-v2.1/run.sh", "merom-video-t3-v2.1/validate.py"}
    if not required.issubset(files):
        raise SystemExit("Incomplete T3 v2.1 manifest")
    for name, expected in files.items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] not in (
                "OmniGibson", "merom-video-t3-v2.1"):
            raise SystemExit("Unexpected manifest entry")
        path = root / rel
        if not path.is_file():
            raise SystemExit("Incomplete T3 v2.1 extraction. Missing " + str(path))
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit("Changed file, left untouched: " + str(path))
    print("T3_CODE_VERIFIED={} ({} files)".format(root, len(files)))


if __name__ == "__main__":
    verify()
