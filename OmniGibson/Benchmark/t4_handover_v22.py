# Legacy v2.2 offline replay only.
"""Franka source gate shared by the controller and the stdlib replay auditor."""
from t4_source_v22 import source_state, validate_source
from t4_source_geometry_v22 import valid_inspection

MAX_OBSERVE_STEPS = 80


def source_gate(output, inspection, fit_failed=False):
    """Return (effective state, reason, need_motion). No target may be generated here."""
    if not validate_source(output) or not valid_inspection(inspection):
        raise ValueError('invalid_source_evidence')
    visual = source_state(output)
    depth = inspection['status']
    if depth == 'occluded':
        return 'unknown', 'source_occluded', True
    if output['source_container'] != 'uav_tray':
        return 'unknown', 'source_not_identified', True
    if output['visibility'] != 'clear':
        return 'unknown', 'source_not_clear', True
    if inspection['reason'] == 'source_box_misaligned':
        return 'unknown', 'source_box_misaligned', True
    if depth != 'clear':
        return 'unknown', inspection['reason'], False
    if visual == 'failed':
        return 'failed', 'confirmed_empty_source', False
    if visual != 'succeeded':
        return 'unknown', 'source_inconclusive', False
    if fit_failed:
        return 'unknown', 'invalid_depth_target', False
    if inspection['reason'] != 'source_consistent':
        return 'unknown', 'source_geometry_unconfirmed', False
    return 'succeeded', 'source_and_depth_confirmed', False


def inspect_frame(geometry, rgb, output):
    """Local, same-frame veto. Only a current VLM pixel can seed the fit."""
    from t4_source_geometry_v22 import inspect_source
    from t4_localization import locate_apple
    check = inspect_source(geometry, rgb, output)
    detail = dict(inspection=check)
    point = None
    if source_state(output) == 'succeeded' and check['status'] == 'clear':
        try:
            point = locate_apple(geometry, output['apple_xy'])
        except (ValueError, KeyError, TypeError):
            detail['fit_failed'] = True
        else:
            check = inspect_source(geometry, rgb, output, point=point)
            detail['inspection'] = check
    state, reason, move = source_gate(output, check, detail.get('fit_failed', False))
    if state == 'succeeded':
        if point is None:
            raise ValueError('missing_current_source_fix')
        detail['localization'] = point
    return dict(detail, state=state, reason=reason, need_motion=move)
