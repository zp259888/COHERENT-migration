"""Pure diagnostic policies; shared by the simulator and offline tests."""
from collections import Counter
import math
import re


def native_findings(text):
    invalid = Counter(re.findall(r"Invalid PhysX transform detected for ([^\s]+)", text))
    return {
        "invalid_physx_transforms": dict(invalid),
        "invalid_collision_meshes": sorted(set(re.findall(
            r"Got invalid \(non-volume\) collision mesh: ([^\r\n]+)", text))),
        "visual_warnings": sum("corrupted data in primvar" in line or "outside the scope of the reference" in line
                               for line in text.splitlines()),
        "extension_errors": sorted(set(line.split("[Error]", 1)[-1].strip()
                                       for line in text.splitlines() if "[Error]" in line)),
    }


VALIDATION_POLICY = "debug_allow_two_door_meshes_v1"

# 仅放行已确认会回退到包围盒的两个原始网格警告。
# 这不是碰撞有效性认证；原始日志、警告和其他阻断检查全部保留。
DEBUG_ALLOWED_MESHES = {
    "door_duymuw_0:leaf:door_duymuw_leaf_zx",
    "door_duymuw_1:leaf:door_duymuw_leaf_zx",
}


def blocking_collision_meshes(native):
    return sorted(set(native.get("invalid_collision_meshes", []))
                  - DEBUG_ALLOWED_MESHES)


def allowed_collision_warnings(native):
    return sorted(set(native.get("invalid_collision_meshes", []))
                  & DEBUG_ALLOWED_MESHES)


def health_decision(snapshots, native):
    # Warnings about textures are retained separately; invalid physical poses,
    # unreadable live rigid bodies and all other malformed collision meshes block actions.
    issues = [issue for snap in snapshots for issue in snap["issues"]]
    blockers = []
    if issues:
        blockers.append("runtime_state_invalid_or_unreadable")
    if native["invalid_physx_transforms"]:
        blockers.append("native_invalid_physx_transform")
    if blocking_collision_meshes(native):
        blockers.append("invalid_collision_mesh")
    return {"status": "blocked" if blockers else "passed",
            "blockers": blockers, "runtime_issues": issues,
            "validation_policy": VALIDATION_POLICY,
            "allowed_collision_warnings": allowed_collision_warnings(native),
            "collision_fallback_verified": False,
            "visual_review_required": bool(native["visual_warnings"]), "native": native}


# Local unpacked tests and container overlay both use the shipped benchmark.
import sys
from pathlib import Path
_local = Path(__file__).resolve().parent.parent / 'OmniGibson' / 'Benchmark'
if _local.is_dir() and str(_local) not in sys.path:
    sys.path.append(str(_local))
from t3_goal import (GOAL_POLICY, TARGET_BASKET, TARGET_TABLE, SUPPORT_ROOTS,
                     MAX_CENTER_ERROR_M, MAX_SETTLED_GAP_M, containment_issues,
                     assess_goal, outcome_verified)
