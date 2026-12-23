"""Offline RGB shadow model for an Aliengo wrist approach and Merom flight.

The basket-mounted camera must look at the basket centre. A single red,
round candidate near that centre is the visual proxy for the payload.
Results describe apparent retention between views, never physical support,
intermediate drops, pose, arrival, or the outcome of an entire flight.
The wrist proxy estimates a pick from apparent approach into the gripper
region. Neither of these uncalibrated image heuristics verifies contact.
"""
from importlib import import_module

import numpy as np
from scipy import ndimage


FLIGHT = ('quadrotor_takeoff', 'quadrotor_move_with_waypoints', 'quadrotor_land')


def load_predictor(spec=None):
    """Resolve a trusted local module:function explicitly chosen by the caller.

    The function receives (planner_packet, rgb_arrays) and returns a dict with
    visual, reason and optional scope. Local Python runs in-process, so this
    import is for trusted code only. Never take spec from a command or packet.
    """
    if not spec:
        return predict
    module, _, name = spec.partition(':')
    if not name.isidentifier() or not all(part.isidentifier() for part in module.split('.')):
        raise ValueError('Expected a local module:function')
    fn = getattr(import_module(module), name)
    if not callable(fn):
        raise TypeError('The specified predictor is not callable')
    return fn


def _candidate(rgb):
    """Require a unique visible patch. Reject ambiguous scenes and clipping."""
    h, w = rgb.shape[:2]
    short = min(h, w)
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    other = np.maximum(g, b)
    red = (r >= 70) & (r - other >= 35) & (5*r >= 7*other)
    labels, _ = ndimage.label(red, structure=np.ones((3, 3), dtype=bool))
    count = np.bincount(labels.ravel())
    ids = np.flatnonzero(count[1:] >= max(12, .0015*short**2)) + 1
    if len(ids) != 1:
        return None
    y, x = np.nonzero(labels == ids[0])
    width, height = np.ptp(x)+1, np.ptp(y)+1
    if (x.min() == 0 or y.min() == 0 or x.max() == w-1 or y.max() == h-1
            or min(width, height) < max(7, .7*max(width, height))
            or max(width, height) > .38*short
            or not .50 <= len(x)/(width*height) <= .92):
        return None
    offset = (np.array([x.mean(), y.mean()]) - [(w-1)/2., (h-1)/2.]) / short
    return offset, len(x), red


def _compare(first, last, start, wrist=False):
    end = _candidate(last)
    if end is None:
        return 'unknown', 'ambiguous_post_view'
    p0, area0, red0 = start
    p1, area1, red1 = end
    if not wrist and not .65 <= area1/area0 <= 1.5:
        return 'unknown', 'scale_changed'
    # An unchanged frame, motion of just the red blob, a uniform surface
    # or a global brightness shift is inadequate evidence for a flight.
    background = ~(red0 | red1)
    gray0, gray1 = first.mean(axis=2)[background], last.mean(axis=2)[background]
    delta = gray1 - gray0
    if (min(gray0.std(), gray1.std()) < 8
            or np.mean(np.abs(delta - np.median(delta)) > 20) < .02):
        return 'unknown', 'insufficient_scene_change'
    shift = np.linalg.norm(p1-p0)
    distance = np.linalg.norm(p1)
    if wrist:
        # Fixed wrist mount. Approach should carry a visible candidate from
        # the periphery toward the fingers, increasing apparent size.
        if distance <= .13 and shift >= .20 and 1.15 <= area1/area0 <= 6:
            return 'succeeded', 'candidate_entered_gripper_region'
        if distance >= .35 and area1 < .8*area0:
            return 'failed', 'candidate_receding'
        return 'unknown', 'uncertain_wrist_motion'
    if distance <= .20 and shift <= .055:
        return 'succeeded', 'payload_near_centre'
    if distance >= .30 and shift >= .20:
        return 'failed', 'payload_displaced'
    return 'unknown', 'inconclusive_displacement'


def predict(packet, images):
    """Read only the robot/skill and ordered RGB frames (pre, post, retries)."""
    wrist = packet.get('agent') == 'aliengo_0' and packet.get('skill') == 'aliengo_arm_pick'
    if not wrist and (packet.get('agent') != 'quadrotor_0' or packet.get('skill') not in FLIGHT):
        return dict(visual='unknown', reason='unsupported_view')
    result = dict(visual='unknown', scope='skill_outcome' if wrist else 'payload_retention')
    if (len(images) < 2 or any(
            not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 48 or rgb.shape != images[0].shape
            for rgb in images)):
        return dict(result, reason='invalid_rgb_pair')
    start = _candidate(images[0])
    if start is None or (np.linalg.norm(start[0]) < .25 if wrist else np.linalg.norm(start[0]) > .18):
        return dict(result, reason='ambiguous_pre_view')
    seen = set()
    for frame in images[1:]:
        visual, reason = _compare(images[0], frame, start, wrist)
        if visual != 'unknown':
            seen.add(visual)
    if len(seen) > 1:
        return dict(result, reason='inconsistent_post_views')
    return dict(result, visual=visual, reason=reason)
