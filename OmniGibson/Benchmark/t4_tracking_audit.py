"""Portable audit of measured wrist trajectories, no array package on the host."""
import math

from t4_handover import valid_motion

_FRACTIONS = ('held_fraction', 'static_fraction', 'free_fraction', 'occluded_fraction')


def valid_track(record, steps):
    """Check the temporal verdict and local support for each registered patch."""
    try:
        return _valid_track(record, steps)
    except (ValueError, TypeError, OverflowError):
        return False


def _valid_track(record, steps):
    if not valid_motion(record, steps):
        return False
    rows = record['measurements']
    for i, row in enumerate(rows):
        if row['samples'] > 3000:
            return False
        if any(type(row.get(k)) not in (float, int) or not math.isfinite(row[k])
               or not 0 <= row[k] <= 1 for k in _FRACTIONS):
            return False
        held, still, free, hidden = (row[k] for k in _FRACTIONS)
        # Reprojection into a closer surface censors the stationary prediction.
        if still + free + hidden > 1.000002:
            return False
        if not i:
            if (held, still, free, hidden) != (1., 1., 0., 0.):
                return False
            count = row['samples']
            continue
        if max(held, still) < .50 or abs(held - still) + 1.e-6 < .15:
            return False
        if abs(row['samples'] - max(held, still) * count) > .002:
            return False
        # A point's mean residual upper-bounds the magnitude of its
        # coordinate-wise median up to sqrt(2). Check the correct hypothesis.
        if row['drift_m' if held > still else 'static_error_m'] > math.sqrt(2.)*row['rms_m']+.00001:
            return False
        if record['state']=='succeeded' and held <= still:
            return False
        if record['state']=='failed' and i == len(rows)-1 and still <= held:
            return False
    return True


def strong_track(record):
    """A high-quality motion witness only, never a grasp verdict by itself.

    Reprojection must match the held hypothesis, independently disfavor the
    static hypothesis on visible rays and include the terminal observation.
    An unmeasurable lift-end gap must first be resolved by a real new view.
    """
    if not isinstance(record,dict) or record.get('state')!='succeeded':
        return False
    rows = record.get('measurements')
    if not isinstance(rows,list) or len(rows) not in (3,4) or not all(isinstance(r,dict) for r in rows):
        return False
    steps = [r.get('step') for r in rows]
    if 'skipped' in record:
        if not isinstance(record['skipped'],dict):
            return False
        steps.insert(2,record['skipped'].get('step'))
    if not valid_track(record,steps):
        return False
    return (rows[0]['samples'] >= 80 and all(
            r['held_fraction'] >= .75 and r['static_fraction'] <= .20
            and r['free_fraction'] >= .10 and r['drift_m'] <= .007
            and r['rms_m'] <= .004 for r in rows[1:]))
