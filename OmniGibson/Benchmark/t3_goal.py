"""Merom evaluation route shared by direct and ROS execution."""
import math
from t3_config import POLICY, VERSION

APPLE = 'apple_agveuv_0'

# Final acceptance only. Keep the robot's approach, release and retreat
# tolerances independent from this settled-contact measurement.
GOAL_POLICY = VERSION
TARGET_BASKET = POLICY['goal']['basket']
TARGET_TABLE = POLICY['goal']['table']
SUPPORT_ROOTS = ('/World/'+TARGET_BASKET, '/World/'+TARGET_TABLE)
MAX_CENTER_ERROR_M = POLICY['goal']['xy_m']
MAX_SETTLED_GAP_M = POLICY['goal']['gap_m']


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
    if evidence.get('released') is not True or evidence.get('carry_joint_present') is not False:
        blockers.append('release_unconfirmed')
    if evidence.get('within_budget') is not True:
        blockers.append('outside_task_budget')
    if evidence.get('stable') is not True:
        blockers.append('stability_unconfirmed')
    if not physical:
        blockers.append('basket_relation_unconfirmed')
    basis = 'none'
    if not blockers:
        basis = 'both' if native and physical else 'physical_containment'
    return dict(goal_policy=GOAL_POLICY, native_relation_verified=native,
                physical_containment_verified=physical, physical_issues=issues,
                verification_basis=basis, goal_blockers=blockers,
                goal_conditions_met=not blockers)


def outcome_verified(evidence):
    return assess_goal(evidence)['goal_conditions_met']


BASKET = TARGET_BASKET


def rigid_sample(path):
    """读取真实PhysX刚体；失败显式记录，绝不回退到父Xform。"""
    import numpy as np
    row = {'path': path, 'source': 'PhysX_dynamic_control'}
    try:
        from omni.isaac.dynamic_control import _dynamic_control
        from pxr import UsdGeom
        import omni.usd
        units = float(UsdGeom.GetStageMetersPerUnit(omni.usd.get_context().get_stage()))
        dc = _dynamic_control.acquire_dynamic_control_interface()
        handle = dc.get_rigid_body(path)
        if handle == _dynamic_control.INVALID_HANDLE:
            raise RuntimeError('No live rigid body handle')
        p = dc.get_rigid_body_pose(handle)
        row.update(position_m=(np.array(list(p.p))*units).tolist(),
                   quaternion_xyzw=list(p.r),
                   linear_velocity_m_s=(np.array(list(dc.get_rigid_body_linear_velocity(handle)))*units).tolist(),
                   angular_velocity_rad_s=list(dc.get_rigid_body_angular_velocity(handle)))
        values = sum([row[k] for k in ('position_m','quaternion_xyzw','linear_velocity_m_s','angular_velocity_rad_s')], [])
        if not np.isfinite(values).all(): raise ValueError('Nonfinite live rigid state')
        if units <= 0 or abs(np.linalg.norm(row['quaternion_xyzw'])-1.) > .02:
            raise ValueError('Invalid live pose units or orientation')
        row['valid'] = True
    except Exception as exc:
        # 丢弃非有限数值，避免把无效状态写成不可解析的JSON。
        row = {'path': path, 'source':'PhysX_dynamic_control', 'valid':False, 'error':repr(exc)}
    return row


def stability(samples):
    # Also runs on the Docker host using only the Python standard library.
    thresholds = dict(POLICY['stability'])
    result = dict(stable=False, thresholds=thresholds,
                  definition='Consecutive live-body samples with pairwise displacement and speed limits')
    if len(samples) != thresholds['window_samples'] or not all(s.get('valid') is True for s in samples):
        return dict(result, reason='insufficient_or_invalid_rigid_samples')

    def norm(v):
        if len(v) != 3 or not all(_finite_measurement(x) for x in v):
            raise ValueError('Invalid sensor vector')
        return math.sqrt(sum(x*x for x in v))

    try:
        positions = [s['position_m'] for s in samples]
        for p in positions:
            norm(p)
        size = max(norm([x-y for x, y in zip(a, b)]) for a in positions for b in positions)
        speed = max(norm(s['linear_velocity_m_s']) for s in samples)
        spin = max(norm(s['angular_velocity_rad_s']) for s in samples)
    except (KeyError, TypeError, ValueError, OverflowError):
        return dict(result, reason='invalid_rigid_vectors')
    return dict(result, position_diameter_m=size, max_linear_speed_m_s=speed,
                max_angular_speed_rad_s=spin, stable=(size < thresholds['position_diameter_m'] and
                    speed < thresholds['max_linear_speed_m_s'] and spin < thresholds['max_angular_speed_rad_s']))


def goal_evidence(env, samples):
    import numpy as np
    from omnigibson.object_states import Inside, OnTop
    objects = {o.name:o for o in env.scene.objects}
    evidence = {'released':not any('/World/'+APPLE in paths for paths in (a.attached_prim_list for a in env.agents))}
    from apple_constraint import JOINT
    import omnigibson as og
    evidence['carry_joint_present'] = og.sim.stage.GetPrimAtPath(JOINT).IsValid()
    evidence['released'] = evidence['released'] and not evidence['carry_joint_present']
    evidence.update(stability(samples))
    for name, cls in [('inside',Inside),('on_top',OnTop)]:
        try: evidence[name]=bool(objects[APPLE].states[cls].get_value(objects[BASKET]))
        except Exception as exc: evidence[name]=None; evidence[name+'_error']=repr(exc)
    # Re-measure after return, at the end of the live-body stability window.
    # Preserve raw Inside and OnTop even when the independent probe passes.
    try:
        from container_place import observe
        fruit, obs = observe('/World/'+APPLE, '/World/'+BASKET)
        evidence['basket_probe'] = dict(
            xy_error_m=float(np.linalg.norm(fruit[:2]-obs['center_xy'])),
            gap_m=obs['gap'],floor_source=obs['source'],floor_enclosed=obs['enclosed'])
    except Exception as exc:
        evidence['basket_probe_error']=repr(exc)
    evidence['apple_rigid_samples']=samples
    evidence['state_source']='/World/'+APPLE+'/base_link; PhysX, not parent Xform'
    evidence['sample_dt_seconds']=0.04
    evidence['definition']='released AND stable AND physical_containment_verified AND within_budget'
    evidence['physical_thresholds']=dict(target_basket='/World/'+BASKET,require_four_walls=True,
        support_roots=list(SUPPORT_ROOTS),max_xy_error_m=MAX_CENTER_ERROR_M,
        max_absolute_settled_gap_m=MAX_SETTLED_GAP_M)
    return evidence
