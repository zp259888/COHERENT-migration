"""Visual dead reckoning between a localized pick and its planned release.

The estimate never authorizes release. Loss of support, slip or failed
verification can stop the actuator, but cannot supply correction vectors.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _pose(wrist, wxyz):
    p, q = np.asarray(wrist, float), np.asarray(wxyz, float)
    if (p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all()
            or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.) > .02):
        raise ValueError('invalid_wrist_localization')
    return p, Rotation.from_quat(q[[1, 2, 3, 0]])


def offset_from_fix(center, wrist, wxyz):
    p, rotation = _pose(wrist, wxyz)
    delta = np.asarray(center, float) - p
    if delta.shape != (3,) or not np.isfinite(delta).all() or np.linalg.norm(delta) > .30:
        raise ValueError('invalid_visual_load_offset')
    return rotation.inv().apply(delta)


def carried_point(offset, wrist, wxyz):
    if offset is None:
        raise ValueError('missing_visual_load_offset')
    p, rotation = _pose(wrist, wxyz)
    delta = np.asarray(offset, float)
    if delta.shape != (3,) or not np.isfinite(delta).all() or np.linalg.norm(delta) > .30:
        raise ValueError('invalid_visual_load_offset')
    return p + rotation.apply(delta)


def bin_motion(waypoint, estimated, descending):
    """Use the published approach point and a bounded vertical search.

    The T1 release guard can veto or arrest descent. It cannot provide the
    next motor target, inferred basket centre, fruit pose or floor height.
    """
    waypoint = np.asarray(waypoint, float)
    if waypoint.shape != (3,) or not np.isfinite(waypoint).all():
        raise ValueError('invalid_bin_waypoint')
    offset = waypoint - estimated
    if descending:
        if offset[2] > .21:
            raise ValueError('visual_lower_limit')
        offset[2] = -.0025
    return offset
