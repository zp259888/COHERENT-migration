"""Franka RGB-D gate and replay rules, importable by a stdlib-only host."""
import math
from t4_source import source_state, validate_source
from t4_source_geometry import valid_inspection

MAX_OBSERVE_STEPS = 80
MIN_RISE = .025
MAX_DRIFT = .015


def source_gate(output, inspection, fit_failed=False):
    """Return (effective state, reason, need_motion). Never generate a point here."""
    if not validate_source(output) or not valid_inspection(inspection):
        raise ValueError('invalid_source_evidence')
    visual = source_state(output)
    depth = inspection['status']
    if depth == 'occluded':
        return 'unknown', 'source_occluded', True
    if output['source_container'] != 'source':
        return 'unknown', 'source_not_identified', True
    if output['visibility'] != 'clear':
        return 'unknown', 'source_not_clear', True
    if inspection['reason'] == 'source_box_misaligned':
        return 'unknown', 'source_box_misaligned', True
    if depth != 'clear':
        return 'unknown', inspection['reason'], True
    if visual == 'failed':
        return 'failed', 'confirmed_empty_source', False
    if visual != 'succeeded':
        return 'unknown', 'source_inconclusive', True
    if fit_failed:
        return 'unknown', 'invalid_depth_target', True
    if inspection['reason'] != 'source_consistent':
        return 'unknown', 'source_geometry_unconfirmed', True
    return 'succeeded', 'source_and_depth_confirmed', False


def inspect_frame(geometry, rgb, output):
    """Only a current visual region and a same-frame metric fit may seed a grasp."""
    from t4_source_geometry import inspect_source
    from t4_object_geometry import localize
    import numpy as np
    check = inspect_source(geometry, rgb, output)
    detail = dict(inspection=check)
    point = None
    if source_state(output) == 'succeeded' and check['status'] == 'clear':
        try:
            point = localize(geometry, rgb, output)
        except (ValueError, KeyError, TypeError, IndexError, FloatingPointError, np.linalg.LinAlgError):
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


def motion_verdict(rows):
    """Require measured upward co-motion and a supported terminal surface."""
    mid, end, final = rows[1], rows[2], rows[-1]
    if end['wrist_rise_m'] < MIN_RISE or not .001 < mid['wrist_rise_m'] < end['wrist_rise_m']-.001:
        return 'unknown', 'insufficient_wrist_motion'
    if (abs(final['rise_m']) <= .006 and final['static_error_m'] <= MAX_DRIFT
            and final['drift_m'] > MAX_DRIFT):
        return 'failed', ('returned_to_support' if max(r['rise_m'] for r in rows[:-1])>.015
                          else 'remained_on_support')
    if (end['rise_m'] >= MIN_RISE and final['rise_m'] >= MIN_RISE
            and mid['rise_m'] >= .5*mid['wrist_rise_m']
            and end['rise_m']-mid['rise_m'] >= .5*(end['wrist_rise_m']-mid['wrist_rise_m'])
            and all(row['drift_m'] <= MAX_DRIFT for row in rows)
            and all(row['static_error_m'] >= MIN_RISE for row in rows[2:])):
        return 'succeeded','follows_wrist_above_support'
    return 'unknown','inconsistent_motion'


def valid_motion(record, steps):
    """Verify clocks, numeric domains and terminal verdict from recorded measurements."""
    if (not isinstance(record,dict) or not isinstance(steps,(tuple,list)) or len(steps) not in (3,4)
            or any(type(s) is not int or s<0 for s in steps)
            or any(a>=b for a,b in zip(steps,steps[1:]))):
        return False
    rows=record.get('measurements')
    if not isinstance(rows,list) or len(rows)>len(steps):
        return False
    if 'skipped' in record:
        skip=record['skipped']
        if (len(steps)!=4 or len(rows)!=3 or type(skip) is not dict
                or set(skip)!={'step','reason','camera_travel_m'}
                or type(skip['step']) is not int or skip['step']!=steps[2]
                or skip['reason'] not in ('missing_support','missing_surface')
                or type(skip['camera_travel_m']) not in (int,float)
                or not .010<=skip['camera_travel_m']<=.12
                or record.get('state') not in ('succeeded','failed')):
            return False
        steps = [steps[0],steps[1],steps[3]]
    fields=('rise_m','wrist_rise_m','drift_m','static_error_m','table_z_m','rms_m')
    for i,row in enumerate(rows):
        if (type(row) is not dict or type(row.get('step')) is not int or row['step']!=steps[i]
                or (i and row['step']<=steps[i-1]) or type(row.get('samples')) is not int
                or row['samples']<24 or any(type(row.get(f)) not in (int,float)
                or not math.isfinite(row[f]) for f in fields)
                or not 0<=row['rms_m']<=MAX_DRIFT
                or min(row['drift_m'],row['static_error_m'])<0
                or abs(row['rise_m'])>row['static_error_m']+.00001
                or abs(row['rise_m']-row['wrist_rise_m'])>row['drift_m']+.00001
                or abs(row['table_z_m']-rows[0]['table_z_m'])>.007):
            return False
    if rows and any(rows[0][k]!=0 for k in fields[:4]):
        return False
    if len(rows)==len(steps):
        return (record.get('state'),record.get('reason'))==motion_verdict(rows)
    return (record.get('state')=='unknown' and type(record.get('reason')) is str
            and record['reason'] in ('invalid_input','invalid_rgbd','invalid_sequence','inconsistent_camera',
                'missing_support','missing_surface','no_initial_surface','ambiguous_surfaces',
                'weak_object_patch','stale_observation','inconsistent_pose'))
