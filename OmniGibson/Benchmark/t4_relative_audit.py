"""Audit relative-motion evidence from recorded counts without importing OpenCV."""
import math

MAX_FEATURES = 192
_ERRORS = ('flow_unavailable', 'invalid_input', 'stale_observation',
           'weak_texture', 'missing_reference', 'missing_anchor')
_COUNTS = ('targets', 'background', 'tracked', 'held', 'stationary', 'reference')
_METRICS = ('baseline_m', 'parallax_px', 'reference_px', 'target_px', 'reference_error_px')


def _vote(row):
    # Count against the original features. A disappearing patch must never
    # become a unanimous vote on the strength of one surviving corner.
    if (row['baseline_m'] < .008 or row['parallax_px'] < 6 or
            row['reference'] < max(8, .15*row['background']) or
            row['reference_px'] < 3 or row['reference_error_px'] > 1.8):
        return 'unknown'
    threshold = max(6, .25*row['targets'], .72*row['tracked'])
    if (row['stationary'] >= threshold and row['held'] <= .1*row['tracked']
            and row['target_px'] >= 3):
        return 'failed'
    if (row['held'] >= threshold and row['stationary'] <= .1*row['tracked']
            and row['target_px'] <= 2.5):
        return 'succeeded'
    return 'unknown'


def verdict(rows):
    votes = [_vote(row) for row in rows]
    if 'failed' in votes:
        return 'failed', 'static_target_observed'
    # An extra view can supply missing parallax at one earlier instant. The
    # last observation must agree, and a static interval is never forgotten.
    if votes.count('succeeded') >= 2 and votes[-1]=='succeeded':
        return 'succeeded', 'moves_with_wrist'
    return 'unknown', 'inconclusive_motion'


def valid_motion(record, steps):
    """Recompute the decision from bounded, time-aligned flow measurements."""
    try:
        if (type(record) is not dict or set(record) != {'state','reason','steps','measurements'}
                or not isinstance(steps,(list,tuple)) or len(steps) not in (3,4)
                or type(record['steps']) is not list or record['steps'] != list(steps)
                or any(type(x) is not int or x < 0 for x in list(steps)+record['steps'])
                or any(a>=b for a,b in zip(steps,steps[1:]))):
            return False
        rows = record['measurements']
        if type(rows) is not list:
            return False
        if not rows:
            return record['state']=='unknown' and record['reason'] in _ERRORS
        if len(rows) != len(steps)-1:
            return False
        for step,row in zip(steps[1:],rows):
            if (type(row) is not dict or set(row) != set(_COUNTS+_METRICS+('step',))
                    or type(row['step']) is not int or step != row['step']
                    or any(type(row[k]) is not int or not 0<=row[k]<=MAX_FEATURES for k in _COUNTS)
                    or any(type(row[k]) not in (int,float) or not math.isfinite(row[k])
                           or not 0<=row[k]<=8192 for k in _METRICS)
                    or any(row[k]!=rows[0][k] for k in ('targets','background'))
                    or row['targets'] < 6 or row['background'] < 8
                    or row['held']+row['stationary'] > row['tracked']
                    or row['tracked'] > row['targets'] or row['reference'] > row['background']
                    or (not (row['held']+row['stationary']) and row['target_px'])
                    or row['reference_error_px']>2.5
                    or (row['held']>row['stationary'] and row['target_px']>2.5)
                    or (not row['reference'] and (row['reference_px'] or row['reference_error_px']))):
                return False
        return (record['state'],record['reason']) == verdict(rows)
    except (KeyError, ValueError, TypeError, OverflowError):
        return False


def matches_motion(record, recomputed):
    """Compare raw replay with recorded metrics. Missing flow never proves a match."""
    if not isinstance(record,dict) or not valid_motion(record,record.get('steps')):
        return False
    if not valid_motion(recomputed,record['steps']):
        return False
    if any(record[k]!=recomputed[k] for k in ('state','reason')):
        return False
    # OpenCV builds and host floating point paths can differ at corner and
    # aperture boundaries. Geometry-derived baselines have a tighter limit.
    for old,new in zip(record['measurements'],recomputed['measurements']):
        for key in _COUNTS+_METRICS:
            limit = (1.e-5 if key=='baseline_m' else .01 if key=='parallax_px'
                     else 1 if key in _COUNTS else .25)
            if abs(old[key]-new[key]) > limit:
                return False
    return True
