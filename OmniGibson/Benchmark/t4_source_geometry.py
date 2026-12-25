"""Local source-region checks, independent of room, carrier or released target.

The camera reports its own calibration, wrist and jaw telemetry. The only
source and object references are normalized regions in this observation.
The host imports valid_inspection with stdlib alone.
"""
import math


_GRID = 13
_MIN_VALID = .75
_BLOCKED = .25
_MIN_SUPPORT = .50
_MIN_OVERLAP = .75
_REASONS = {
    'clear': ('source_visible', 'source_consistent'),
    'occluded': ('source_foreground', 'candidate_foreground', 'robot_foreground', 'candidate_on_arm'),
    'outside': ('source_box_misaligned', 'candidate_outside_box'),
    'uncertain': ('invalid_rgbd', 'sparse_source_depth', 'unsupported_source_depth',
                  'missing_source_box', 'invalid_source_box', 'invalid_candidate',
                  'candidate_depth_mismatch'),
}
_RATIOS = ('valid_fraction', 'foreground_fraction', 'surface_fraction', 'box_fraction', 'arm_fraction')


def valid_inspection(record):
    if (type(record) is not dict or set(record) != {'status', 'reason', 'samples', *_RATIOS}):
        return False
    status, reason = record['status'], record['reason']
    if (type(status) is not str or type(reason) is not str or reason not in _REASONS.get(status, ())
            or type(record['samples']) is not int or not 0 <= record['samples'] <= _GRID**2
            or any(type(record[k]) not in (int, float) or not 0 <= record[k] <= 1 for k in _RATIOS)):
        return False
    valid, foreground, surface, overlap, arm = [record[k] for k in _RATIOS]
    if (not math.isclose(valid, record['samples']/float(_GRID**2), abs_tol=1.e-8)
            or foreground + surface > 1.000001 or arm > foreground):
        return False
    if reason == 'source_foreground':
        return valid >= _MIN_VALID and foreground >= _BLOCKED
    if reason == 'robot_foreground':
        return valid >= _MIN_VALID and arm >= _BLOCKED
    if status == 'clear':
        return (valid >= _MIN_VALID and foreground < _BLOCKED and surface >= _MIN_SUPPORT
                and overlap >= _MIN_OVERLAP)
    return True


def arm_chain(base, wxyz, joints, measured_tcp):
    """Panda joint origins, Isaac 2022.2 lula_franka_gen.urdf. Robot encoders only."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from t4_localization import _vector
    p = _vector(base, 3)
    frame = Rotation.from_quat(_vector(wxyz, 4)[[1,2,3,0]])
    points = [p]
    offsets = [(0,0,.333), (0,0,0), (0,-.316,0), (.0825,0,0),
               (-.0825,.384,0), (0,0,0), (.088,0,0)]
    for offset, turn, angle in zip(offsets, (0,-1,1,1,-1,1,1), _vector(joints, 7)):
        p = p + frame.apply(offset)
        frame = frame * Rotation.from_euler('x', turn*np.pi/2) * Rotation.from_euler('z', angle)
        points.append(p)
    points.extend([p + frame.apply([0.,0.,length]) for length in (.107,.207)])
    if np.linalg.norm(points[-1]-_vector(measured_tcp, 3)) > .015:
        raise ValueError('inconsistent_franka_proprioception')
    return np.array(points).tolist()


def inspect_source(geometry, rgb, output, point=None):
    """Check source visibility and consistency. This function cannot create a grasp."""
    import numpy as np
    from t4_object_geometry import View, box_pixels
    from t4_localization import _vector
    stats = dict(samples=0, valid_fraction=0., foreground_fraction=0.,
                 surface_fraction=0., box_fraction=0., arm_fraction=0.)

    def result(status, reason):
        return dict(stats, status=status, reason=reason)

    try:
        view = View(geometry, rgb)
        source = output.get('source_box')
        if source is None:
            # Health probe only. A positive source verdict requires an observed box.
            low, high = .15*view.extent, .85*view.extent
        else:
            try:
                low, high = box_pixels(source, view.extent)
            except ValueError:
                return result('uncertain', 'invalid_source_box')
        grid = np.linspace(low, high, _GRID).round().astype(int)
        x, y = np.meshgrid(grid[:,0], grid[:,1])
        z, _, arm, valid = view.cloud(x.ravel(), y.ravel())
        count = int(valid.sum())
        stats.update(samples=count, valid_fraction=count/float(valid.size))
        if stats['valid_fraction'] < _MIN_VALID:
            return result('uncertain', 'sparse_source_depth')
        near = arm | (z < view.near)
        stats.update(foreground_fraction=float(near[valid].mean()),
                     arm_fraction=float(arm[valid].mean()),
                     surface_fraction=float((~near[valid]).mean()))
        if stats['arm_fraction'] >= _BLOCKED:
            return result('occluded', 'robot_foreground')
        if stats['foreground_fraction'] >= _BLOCKED:
            return result('occluded', 'source_foreground')
        if source is None:
            return result('uncertain', 'missing_source_box')
        if stats['surface_fraction'] < _MIN_SUPPORT:
            return result('uncertain', 'unsupported_source_depth')
        if 'object_xy' not in output and point is None:
            stats['box_fraction'] = 1.
            return result('clear', 'source_visible')
        try:
            pix = _vector(output.get('object_xy'), 2)*view.extent
            lo, hi = box_pixels(output.get('object_box'), view.extent)
        except ValueError:
            return result('uncertain', 'invalid_candidate')
        overlap = np.maximum(0., np.minimum(high,hi)-np.maximum(low,lo))
        stats['box_fraction'] = float(np.prod(overlap/(hi-lo)))
        if stats['box_fraction'] < _MIN_OVERLAP:
            return result('outside', 'source_box_misaligned')
        if not (np.all(pix > np.maximum(lo, low)) and np.all(pix < np.minimum(hi, high))):
            return result('outside', 'candidate_outside_box')
        x, y = np.rint(pix).astype(int)
        if min(x, y, *(view.extent-[x,y])) < 3:
            return result('uncertain', 'invalid_candidate')
        px, py = np.meshgrid(np.arange(x-2,x+3), np.arange(y-2,y+3))
        z, _, arm, valid = view.cloud(px.ravel(), py.ravel())
        if valid.sum() < 16:
            return result('uncertain', 'candidate_depth_mismatch')
        if arm[12] or arm.sum() >= 5:
            return result('occluded', 'candidate_on_arm')
        if np.median(z[valid]) < view.near:
            return result('occluded', 'candidate_foreground')
        if point is None:
            return result('clear', 'source_visible')
        center = _vector(point['center_m'],3)
        measured = view.pixel_depth(pix)
        if (point['source'] != geometry['source'] or
                point['object_box'] != output['object_box'] or
                not math.isclose(measured,point['surface_depth_m'],abs_tol=1.e-5) or
                not np.allclose(pix, _vector(point['pixel_xy'],2), atol=1.e-6,rtol=0.)):
            return result('uncertain','candidate_depth_mismatch')
        projected = view.project(center)
        if (np.any(projected < np.maximum(lo,low)) or np.any(projected > np.minimum(hi,high))
                or np.max(np.abs((projected-pix)/(hi-lo))) > .35):
            return result('outside','candidate_outside_box')
        return result('clear', 'source_consistent')
    except (ValueError, KeyError, AttributeError, IndexError, TypeError, OverflowError):
        return result('uncertain','invalid_rgbd')
