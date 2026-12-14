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


# Final acceptance only. Keep the robot's approach, release and retreat
# tolerances independent from this settled-contact measurement.
GOAL_POLICY = 't1_wicker_basket_v20'
TARGET_BASKET = 'wicker_basket_dgkhyn_0'
TARGET_TABLE = 'breakfast_table_skczfi_0'
SUPPORT_ROOTS = ('/World/'+TARGET_BASKET, '/World/'+TARGET_TABLE)
MAX_CENTER_ERROR_M = .040  # same extent as container_place.measure
MAX_SETTLED_GAP_M = .001  # contact tolerance in either direction


def _finite_measurement(value):
    return type(value) in (int, float) and math.isfinite(value)


def containment_issues(evidence):
    """Validate the final physical probe, never an earlier placement sample."""
    probe = evidence.get('basket_probe')
    if evidence.get('basket_probe_error') or not isinstance(probe, dict):
        return ['basket_probe_unavailable']
    issues = []
    # container_place.observe queries this task's named basket. Its wall
    # measurement requires both inner faces along X and both along Y.
    if probe.get('floor_enclosed') is not True:
        issues.append('basket_walls_unconfirmed')
    source = probe.get('floor_source')
    if not (isinstance(source, str) and any(
            source == root or source.startswith(root + '/') for root in SUPPORT_ROOTS)):
        issues.append('unexpected_support')
    xy = probe.get('xy_error_m')
    if not _finite_measurement(xy) or not 0. <= xy <= MAX_CENTER_ERROR_M:
        issues.append('invalid_or_excessive_xy_error')
    gap = probe.get('gap_m')
    if not _finite_measurement(gap) or abs(gap) > MAX_SETTLED_GAP_M:
        issues.append('settled_contact_unconfirmed')
    return issues


def assess_goal(evidence):
    """Keep native and physical conclusions separately auditable."""
    native = evidence.get('inside') is True or evidence.get('on_top') is True
    issues = containment_issues(evidence)
    physical = not issues
    blockers = []
    # released already includes the carry-joint test in validate.goal_evidence.
    if evidence.get('released') is not True or evidence.get('carry_joint_present', False) is not False:
        blockers.append('release_unconfirmed')
    if evidence.get('stable') is not True:
        blockers.append('stability_unconfirmed')
    if not (native or physical):
        blockers.append('basket_relation_unconfirmed')
    basis = 'none'
    if not blockers:
        basis = 'both' if native and physical else ('native' if native else 'physical_containment')
    return dict(goal_policy=GOAL_POLICY, native_relation_verified=native,
                physical_containment_verified=physical, physical_issues=issues,
                verification_basis=basis, goal_blockers=blockers,
                goal_conditions_met=not blockers)


def outcome_verified(evidence):
    return assess_goal(evidence)['goal_conditions_met']
