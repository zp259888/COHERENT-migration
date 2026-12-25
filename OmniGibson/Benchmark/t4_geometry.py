"""Check a wrist lift using three registered RGB-D frames and a visual seed.

The calibrated camera moves with the gripper. Compare two predictions for
where to search in *each measured cloud*: stationary on the table or rigid
in the wrist frame. Neither prediction by itself counts as an observation.
The local table is assumed horizontal in the camera calibration's +Z-up
reference frame. No simulator, scene object lookup or model verdict is used.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from t4_localization import _vector


MIN_RISE = .025
MAX_DRIFT = .015
TABLE_TOL = .006


def _view(frame, center, radius):
    g = frame['geometry']
    eye = _vector(g['position_m'], 3)
    quat = _vector(g['usd_wxyz'], 4)
    depth, rgb = np.asarray(g['depth_m']), np.asarray(frame['rgb'])
    f = g['focal_px']
    if (g['source'] not in ('DistanceToImagePlane', 'DepthLinear')
            or abs(np.linalg.norm(quat) - 1.) > .001
            or type(f) not in (float, int) or not 1 < f < 10000
            or depth.ndim != 2 or depth.dtype.kind != 'f'
            or not 48 <= min(depth.shape) <= max(depth.shape) <= 4096
            or rgb.shape != depth.shape + (3,) or rgb.dtype != np.uint8
            or not np.any(np.ptp(rgb, axis=(0, 1)))
            or any(k in frame and frame[k] != g[k] for k in ('frame_id', 'camera_id'))):
        raise ValueError('invalid_rgbd')

    # Uniform spatial sampling caps CPU/memory cost. Reject invalid samples
    # before unprojection: a missing depth is neither table nor free space.
    h, w = depth.shape
    stride = max(1, max(h, w) // 240)
    y, x = np.mgrid[:h:stride, :w:stride]
    z = depth[y, x]
    good = (z > .01) & (z < 1.2)
    z, x, y = z[good], x[good], y[good]
    local = np.column_stack(((x - (w-1)/2.) * z/f, ((h-1)/2. - y) * z/f, -z))
    q = Rotation.from_quat(quat[[1, 2, 3, 0]])
    points = eye + q.apply(local)

    # Estimate the table height from a broad patch outside the fruit and
    # gripper. The visual seed only bounds the search, not the plane height.
    distance = np.linalg.norm(points[:, :2] - center[:2], axis=1)
    patch = points[(distance > 1.7 * radius) & (distance < .23)
                   & (np.abs(points[:, 2] - (center[2] - radius)) < .016)]
    if len(patch) < 80:
        raise ValueError('no_table_patch')
    patch = patch[np.abs(patch[:, 2] - np.median(patch[:, 2])) < .003]
    if (len(patch) < 80 or
            np.linalg.svd(patch[:, :2] - patch[:, :2].mean(0), compute_uv=False)[-1]
            < .018 * np.sqrt(len(patch))):
        raise ValueError('weak_table_patch')
    table = float(np.median(patch[:, 2]))
    close = (distance < .14) & (points[:, 2] > table + .005)
    colors = rgb[y[close], x[close]].astype(float)
    chroma = colors / np.maximum(colors.sum(axis=1, keepdims=True), 1.)
    return eye, q, table, points[close], chroma, f/stride


def _surface(view, seed, radius, color):
    """Fit a visible cap, including off-centre caps with the centre hidden."""
    eye, q, _, points, chroma, f = view
    z = -q.inv().apply(seed - eye)[2]
    if not .06 < z < 1.2:
        return None
    # Use the observed surface's chromaticity, not a hard-coded apple colour.
    # This helps reject similar-radius gripper surfaces entering the search.
    offset = points - seed
    near = (np.abs(np.linalg.norm(offset, axis=1) - radius) < .33 * radius)
    near &= np.einsum('ij,j->i', offset, eye - seed) > 0.
    if color is not None:
        near &= np.linalg.norm(chroma - color, axis=1) < .20
    p, c = points[near], chroma[near]
    area = np.pi * (f * radius / z)**2
    minimum = max(36, .16 * area)
    if len(p) < minimum:
        return None
    fit = least_squares(lambda v: np.linalg.norm(p-v, axis=1) - radius,
                        seed, loss='soft_l1', f_scale=.07 * radius, max_nfev=20)
    if not fit.success or np.linalg.norm(fit.x - seed) > MAX_DRIFT:
        return None
    residual = np.linalg.norm(p-fit.x, axis=1) - radius
    mask = np.abs(residual) < .19 * radius
    if mask.sum() < minimum:
        return None
    surface = p[mask]
    rms = float(np.sqrt(np.mean(residual[mask]**2)))
    # Even a planar obstruction may intersect the sphere in a ring. Require
    # two-dimensional support and measurable curvature beyond sensor noise.
    spread = np.linalg.svd(surface - surface.mean(0), compute_uv=False) / np.sqrt(len(surface))
    if (spread[1] < .15 * radius or spread[2] < max(.045 * radius, rms * 1.25)
            or rms > .11 * radius):
        return None
    return fit.x, np.median(c[mask], axis=0), int(len(surface)), rms


def _measure(frames, center, radius, rows):
    steps = [v['step'] for v in frames]
    if not (all(type(v) is int and v >= 0 for v in steps) and steps[0] < steps[1] < steps[2]):
        raise ValueError('invalid_step_sequence')
    geometries = [v['geometry'] for v in frames]
    for key in ('camera_id', 'source', 'focal_px'):
        if any(g.get(key) != geometries[0].get(key) for g in geometries):
            raise ValueError('inconsistent_camera')
    stamps = [g.get('frame_id') for g in geometries]
    if any(v is not None for v in stamps) and not (
            all(type(v) is int and v >= 0 for v in stamps) and stamps[0] < stamps[1] < stamps[2]):
        raise ValueError('invalid_frame_sequence')
    if any(np.shape(g['depth_m']) != np.shape(geometries[0]['depth_m']) for g in geometries):
        raise ValueError('inconsistent_resolution')

    for i, frame in enumerate(frames):
        view = _view(frame, center, radius)
        eye, q, table = view[:3]
        if not i:
            first = _surface(view, center, radius, None)
            if first is None:
                raise ValueError('no_initial_surface')
            anchor, color, _, _ = first
            height = anchor[2] - table
            if abs(height - radius) > .014:
                raise ValueError('unsupported_start')
            relative = q.inv().apply(anchor - eye)
            floor = table
            observed = first
        else:
            if abs(table - floor) > TABLE_TOL:
                raise ValueError('inconsistent_table')
            held = eye + q.apply(relative)
            moving = _surface(view, held, radius, color)
            still = _surface(view, anchor, radius, color)
            if moving and still and np.linalg.norm(moving[0] - still[0]) > .008:
                raise ValueError('ambiguous_surfaces')
            observed = moving or still
            if not observed:
                raise ValueError('no_supported_surface')
        point, _, count, rms = observed
        drift = np.linalg.norm(q.inv().apply(point-eye) - relative)
        rise = point[2] - table - height
        travel = (eye + q.apply(relative))[2] - anchor[2]
        rows.append(dict(step=steps[i], samples=count, table_z_m=round(table, 6),
                         rms_m=round(rms, 6), rise_m=round(float(rise), 6),
                         wrist_rise_m=round(float(travel), 6), drift_m=round(float(drift), 6),
                         static_error_m=round(float(np.linalg.norm(point-anchor)), 6)))

    mid, end = rows[1:]
    if end['wrist_rise_m'] < MIN_RISE or not .001 < mid['wrist_rise_m'] < end['wrist_rise_m'] - .001:
        raise ValueError('insufficient_wrist_motion')
    # A short first segment could be entirely stationary and still fit the
    # absolute drift tolerance. Require positive co-motion in both intervals.
    if (end['rise_m'] >= MIN_RISE and mid['rise_m'] >= .5 * mid['wrist_rise_m']
            and end['rise_m'] - mid['rise_m'] >= .5 * (end['wrist_rise_m'] - mid['wrist_rise_m'])
            and max(mid['drift_m'], end['drift_m']) <= MAX_DRIFT):
        return 'succeeded', 'follows_wrist_above_table'
    if (end['static_error_m'] <= MAX_DRIFT and abs(end['rise_m']) <= TABLE_TOL
            and end['drift_m'] > MAX_DRIFT):
        return 'failed', 'returned_to_table' if mid['rise_m'] > MAX_DRIFT else 'remained_on_table'
    return 'unknown', 'inconsistent_motion'


def evaluate(frames, center_m, *, radius_m=.035):
    """Return local geometry evidence only. Missing/ambiguous data fail closed."""
    rows = []
    try:
        if (not isinstance(frames, (tuple, list)) or len(frames) != 3
                or type(radius_m) not in (int, float) or not .020 <= radius_m <= .055):
            raise ValueError('invalid_input')
        state, reason = _measure(frames, _vector(center_m, 3), radius_m, rows)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError, FloatingPointError,
            np.linalg.LinAlgError):
        state, reason = 'unknown', 'invalid_input'
    except ValueError as exc:
        reason = str(exc)
        state = 'unknown'
        if not (reason.isidentifier() and len(reason) <= 40):
            reason = 'invalid_input'
    return dict(state=state, reason=reason, measurements=rows)
