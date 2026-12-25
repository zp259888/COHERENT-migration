# Legacy pre-v2.3 replay only. Never imported by a live controller.
"""A veto for Franka's current RGB-D view. No pose is produced here.

The reference is the published UAV landing *command* in the Merom route.
A small patch of the airspace above it is useful for testing visibility,
even if there is no UAV or no fruit. It cannot identify a container, pick a
pixel, replace a missing observation or correct the location of a grasp.
The schema checker must remain usable on the standard-library-only host.
"""
import math


_LANDING = (-.65, 7.42, .83)
_GRID = 13
_MIN_VALID = .80
_BLOCKED = .20
_MIN_SUPPORT = .45
_MIN_OVERLAP = .35
_REASONS = {
    'clear': ('source_visible', 'source_consistent'),
    'occluded': ('handover_foreground', 'candidate_foreground', 'robot_foreground', 'candidate_on_arm'),
    'outside': ('source_box_misaligned', 'candidate_outside_box', 'candidate_outside_handover'),
    'uncertain': ('invalid_rgbd', 'handover_out_of_view', 'sparse_handover_depth',
                  'unsupported_handover_depth', 'missing_source_box', 'invalid_source_box',
                  'invalid_candidate', 'candidate_depth_mismatch'),
}
_RATIOS = ('valid_fraction', 'foreground_fraction', 'surface_fraction', 'box_fraction', 'arm_fraction')


def valid_inspection(record):
    """Validate serialized diagnostics without importing a simulator or NumPy."""
    if (type(record) is not dict or
            set(record) != {'status', 'reason', 'samples', *_RATIOS}):
        return False
    status, reason = record['status'], record['reason']
    if (type(status) is not str or type(reason) is not str or reason not in _REASONS.get(status, ())
            or type(record['samples']) is not int or not 0 <= record['samples'] <= _GRID**2
            or any(type(record[k]) not in (int, float) or not 0 <= record[k] <= 1 for k in _RATIOS)):
        return False
    valid, foreground, surface, overlap, arm = [record[k] for k in _RATIOS]
    if (not math.isclose(valid, record['samples']/float(_GRID**2), abs_tol=1.e-8)
            or foreground + surface > 1.000001):
        return False
    if reason == 'handover_foreground':
        return valid >= _MIN_VALID and foreground >= _BLOCKED
    if reason == 'robot_foreground':
        return valid >= _MIN_VALID and arm >= _BLOCKED
    if status == 'clear':
        return (valid >= _MIN_VALID and foreground < _BLOCKED and arm < _BLOCKED and surface >= _MIN_SUPPORT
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


def _on_arm(points, chain):
    """Conservative proximity test on actual RGB-D surfaces, never a segmentation label."""
    import numpy as np
    covered = np.zeros(len(points), dtype=bool)
    for start, stop in zip(chain, chain[1:]):
        delta = stop-start
        t = np.clip((points-start) @ delta / max(1.e-10, delta @ delta), 0., 1.)
        covered |= np.linalg.norm(points-start-t[:, None]*delta, axis=1) < .085
    return covered


def inspect_source(geometry, rgb, output, point=None):
    """Check line of sight, then a VLM source box and optionally a fitted point.

    'source_visible' only clears the regional visibility check. A pick also
    requires semantic success and a new same-image fit ('source_consistent').
    The camera reader authenticates the RGB-D pair and binds it to the command.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    from t4_localization import _vector

    stats = dict(samples=0, valid_fraction=0., foreground_fraction=0.,
                 surface_fraction=0., box_fraction=0., arm_fraction=0.)

    def result(status, reason):
        return dict(stats, status=status, reason=reason)

    if not isinstance(geometry, dict) or geometry.get('source') not in (
            'DistanceToImagePlane', 'DepthLinear'):
        return result('uncertain', 'invalid_rgbd')
    try:
        depth = np.asarray(geometry.get('depth_m'))
        image = np.asarray(rgb)
        eye = _vector(geometry.get('position_m'), 3)
        quat = _vector(geometry.get('usd_wxyz'), 4)
        f = geometry.get('focal_px')
        if (depth.ndim != 2 or depth.dtype.kind != 'f' or min(depth.shape) < 48
                or image.shape != depth.shape + (3,) or image.dtype != np.uint8
                or abs(np.linalg.norm(quat)-1.) > .001
                or type(f) not in (int, float) or not 1 < f < 10000):
            return result('uncertain', 'invalid_rgbd')
        rot = Rotation.from_quat(quat[[1, 2, 3, 0]])
        chain = None
        if 'arm_chain_m' in geometry:
            chain = np.asarray(geometry['arm_chain_m'], dtype=float)
            if chain.shape != (10,3) or not np.isfinite(chain).all():
                return result('uncertain', 'invalid_rgbd')
    except (ValueError, TypeError, OverflowError):
        return result('uncertain', 'invalid_rgbd')
    h, w = depth.shape
    extent = np.array([w-1, h-1])
    principal = extent / 2.

    # Sample a nominal 10 cm square over the public landing waypoint. This
    # is deliberately independent of a possibly mistaken VLM box (e.g. the
    # final wicker basket). DepthLinear and DistanceToImagePlane are axial.
    grid = np.linspace(-.05, .05, _GRID)
    dx, dy = np.meshgrid(grid, grid)
    probe = _LANDING + np.column_stack((dx.ravel(), dy.ravel(), np.full(dx.size, .15)))
    local = rot.inv().apply(probe - eye)
    z = -local[:, 2]
    if not np.isfinite(local).all() or np.any(z <= .06):
        return result('uncertain', 'handover_out_of_view')
    uv = principal + [f, -f]*local[:, :2]/z[:, None]
    view = ((uv >= 0) & (uv <= extent)).all(axis=1)
    pixels = np.rint(uv[view]).astype(int)
    if view.mean() < _MIN_VALID or len(np.unique(pixels, axis=0)) < 40:
        return result('uncertain', 'handover_out_of_view')
    observed = depth[pixels[:, 1], pixels[:, 0]]
    valid = np.isfinite(observed) & (observed > .01)
    count = int(valid.sum())
    stats.update(samples=count, valid_fraction=count/float(z.size))
    if stats['valid_fraction'] < _MIN_VALID:
        return result('uncertain', 'sparse_handover_depth')
    residual = observed[valid] - z[view][valid]
    # Allow the fruit, rim, floor and perspective to differ from this
    # reference plane. A much nearer surface can be the arm or an obstacle.
    stats.update(foreground_fraction=float(np.mean(residual < -.115)),
                 surface_fraction=float(np.mean((residual >= -.115) & (residual <= .13))))
    if chain is not None:
        rays = np.column_stack(((pixels[valid]-principal)/[f, -f], -np.ones(count)))
        surfaces = eye + rot.apply(rays*observed[valid, None])
        stats['arm_fraction'] = float(_on_arm(surfaces, chain).mean())
        if stats['arm_fraction'] >= _BLOCKED:
            return result('occluded', 'robot_foreground')
    if stats['foreground_fraction'] >= _BLOCKED:
        return result('occluded', 'handover_foreground')
    if stats['surface_fraction'] < _MIN_SUPPORT:
        return result('uncertain', 'unsupported_handover_depth')

    if not isinstance(output, dict) or output.get('source_box') is None:
        return result('uncertain', 'missing_source_box')
    try:
        box = _vector(output['source_box'], 4)
    except (ValueError, TypeError, OverflowError):
        return result('uncertain', 'invalid_source_box')
    lo, hi = box[:2]*extent, box[2:]*extent
    if np.any(box < 0) or np.any(box > 1) or np.any(hi-lo < 8):
        return result('uncertain', 'invalid_source_box')
    stats['box_fraction'] = float(np.mean(((uv >= lo) & (uv <= hi)).all(axis=1)))
    # Reject unrelated boxes, including the trivial whole-frame box.
    scale = float(np.median(z))/f
    if (stats['box_fraction'] < _MIN_OVERLAP or np.max(hi-lo)*scale > .37
            or np.linalg.norm((lo+hi)/2. - np.median(uv, axis=0))*scale > .13
            or np.prod((hi-lo)/extent) > .60):
        return result('outside', 'source_box_misaligned')
    if point is None and 'apple_xy' not in output:
        return result('clear', 'source_visible')
    try:
        pixel = _vector(output.get('apple_xy'), 2)*extent
    except (ValueError, TypeError, OverflowError):
        return result('uncertain', 'invalid_candidate')
    if np.any(pixel <= lo) or np.any(pixel >= hi):
        return result('outside', 'candidate_outside_box')
    x, y = np.rint(pixel).astype(int)
    if min(x, y, w-1-x, h-1-y) < 3:
        return result('uncertain', 'invalid_candidate')
    patch = depth[y-2:y+3, x-2:x+3]
    patch = patch[(patch > .06) & (patch < 1.2)]
    if patch.size < 16:
        return result('uncertain', 'candidate_depth_mismatch')
    measured = float(np.median(patch))
    if chain is not None:
        hit = eye + rot.apply(np.r_[(pixel-principal)/[f, -f], -1.]*measured)
        if _on_arm(hit[None, :], chain)[0]:
            return result('occluded', 'candidate_on_arm')
    if measured < float(np.median(z)) - .115:
        return result('occluded', 'candidate_foreground')
    if point is None:
        return result('clear', 'source_visible')

    # Recheck the fitted centre against this exact depth patch, both
    # projections and the coarse delivery envelope. Do not snap a bad
    # estimate to the landing waypoint, the basket or any previous frame.
    try:
        centre = _vector(point.get('center_m'), 3)
        fitted_pixel = _vector(point.get('pixel_xy'), 2)
        surface, radius = point.get('surface_depth_m'), point.get('radius_m')
        if (point.get('source') != geometry['source'] or type(radius) not in (float, int)
                or not .020 <= radius <= .055 or type(surface) not in (float, int)
                or not math.isclose(measured, surface, abs_tol=1.e-5)
                or not np.allclose(fitted_pixel, pixel, atol=1.e-6, rtol=0.)):
            return result('uncertain', 'candidate_depth_mismatch')
    except (ValueError, TypeError, OverflowError, AttributeError):
        return result('uncertain', 'invalid_candidate')
    delta = centre - _LANDING
    if np.linalg.norm(delta[:2]) > .115 or not .045 <= delta[2] <= .225:
        return result('outside', 'candidate_outside_handover')
    camera = rot.inv().apply(centre-eye)
    ray = np.r_[(pixel-principal)/[f, -f], -1.]
    seed = ray*(measured + radius/np.linalg.norm(ray))
    if -camera[2] <= .06 or np.linalg.norm(camera-seed) > .58*radius + 1.e-6:
        return result('uncertain', 'candidate_depth_mismatch')
    projected = principal + camera[:2]*[f, -f]/-camera[2]
    if np.any(projected <= lo) or np.any(projected >= hi):
        return result('outside', 'candidate_outside_box')
    return result('clear', 'source_consistent')
