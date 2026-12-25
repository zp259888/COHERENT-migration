"""Fit a nominal apple to the local RGB-D patch selected by the VLM.

Only the robot camera's metric depth, pinhole calibration and mount pose
are used. A weak or flat patch is an observation failure. No fallback pose.
"""
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _vector(values, size):
    v = np.asarray(values)
    if (v.shape != (size,) or v.dtype.kind not in 'iuf' or not np.isfinite(v).all()
            or any(isinstance(x, (bool, np.bool_)) for x in values)):
        raise ValueError('invalid_localization_vector')
    return v.astype(float)


def locate_apple(geometry, apple_xy):
    """Return a world-frame estimate in metres. Coordinates start at top left.

    The visible front surface is offset from the desired grasp centre. A
    robust fit of a fixed-radius sphere also corrects modest pixel errors.
    The patch must surround the selected pixel and show convexity. This
    checks geometric plausibility, not semantic identity or reachability.
    """
    xy = _vector(apple_xy, 2)
    if (xy < 0).any() or (xy > 1).any():
        raise ValueError('invalid_apple_xy')
    if not isinstance(geometry, dict) or geometry.get('source') not in (
            'DistanceToImagePlane', 'DepthLinear'):
        raise ValueError('missing_metric_depth')
    eye = _vector(geometry.get('position_m'), 3)
    quat = _vector(geometry.get('usd_wxyz'), 4)
    depth = np.asarray(geometry.get('depth_m'))
    f = geometry.get('focal_px')
    if (depth.ndim != 2 or depth.dtype.kind != 'f' or min(depth.shape) < 48
            or type(f) not in (int, float) or not 1 < f < 10000
            or abs(np.linalg.norm(quat) - 1.) > .001):
        raise ValueError('invalid_depth_calibration')
    radius = float(os.environ.get('COHERENT_APPLE_RADIUS_M', '0.035'))
    if not .020 <= radius <= .055:
        raise ValueError('invalid_apple_radius_m')

    h, w = depth.shape
    cx, cy = (w - 1) / 2., (h - 1) / 2.
    u, v = xy * [w - 1, h - 1]
    x, y = int(round(u)), int(round(v))
    if min(x, w - 1 - x, y, h - 1 - y) < 3:
        raise ValueError('clipped_apple')
    # The wrist and station cameras see their pick areas at sub-metre range.
    samples = depth[y-2:y+3, x-2:x+3]
    samples = samples[(samples > .06) & (samples < 1.2)]
    if samples.size < 16 or np.ptp(np.percentile(samples, [15, 85])) > .30 * radius:
        raise ValueError('ambiguous_center_depth')
    z = float(np.median(samples))
    ray = np.array([(u - cx) / f, (cy - v) / f, -1.])
    seed = ray * (z + radius / np.linalg.norm(ray))
    r_px = f * radius / -seed[2]
    if r_px < 6 or min(u, w - 1 - u, v, h - 1 - v) < .85 * r_px:
        raise ValueError('insufficient_apple_extent')

    # Restrict the fit to the VLM neighbourhood. Keep the number of points
    # bounded even at close range. USD camera axes are +X right, +Y up, -Z in.
    margin = int(np.ceil(1.6 * r_px))
    stride = max(1, int(r_px / 18))
    yy, xx = np.mgrid[max(0, y-margin):min(h, y+margin+1):stride,
                      max(0, x-margin):min(w, x+margin+1):stride]
    rays = np.column_stack(((xx.ravel() - cx) / f, (cy - yy.ravel()) / f,
                            -np.ones(xx.size)))
    d = depth[yy, xx].ravel()
    valid = (d > .01) & (d < 2.)
    points = rays * np.where(valid, d, 0.)[:, None]
    local = points[np.linalg.norm(points - seed, axis=1) < 1.32 * radius]
    if len(local) < 40:
        raise ValueError('sparse_apple_depth')
    fit = least_squares(lambda c: np.linalg.norm(local - c, axis=1) - radius,
                        seed, loss='soft_l1', f_scale=.09 * radius, max_nfev=30)
    centre = fit.x
    if not fit.success or np.linalg.norm(centre - seed) > .58 * radius:
        raise ValueError('inconsistent_apple_center')

    # Test the visible hemisphere using all rays, including any depth holes.
    # A wall/table must not pass just because its centre depth is plausible.
    unit = rays / np.linalg.norm(rays, axis=1)[:, None]
    along = unit @ centre
    radial = np.linalg.norm(centre - unit * along[:, None], axis=1) / radius
    front = (along - np.linalg.norm(points, axis=1)) / radius
    error = np.abs(np.linalg.norm(points - centre, axis=1) / radius - 1.)
    supported = valid & (front > 0) & (error < .22)
    inner = radial < .45
    shoulder = (radial > .68) & (radial < .92)
    if (inner.sum() < 12 or shoulder.sum() < 20
            or supported[inner].mean() < .65 or supported[shoulder].mean() < .50):
        raise ValueError('insufficient_surface_support')
    # Measure protrusion above the plane fitted to the shoulders. Merely
    # comparing ray lengths can mistake an oblique flat surface for a dome.
    ring = points[shoulder & supported]
    origin = ring.mean(axis=0)
    normal = np.linalg.svd(ring - origin, full_matrices=False)[2][-1]
    if np.dot(normal, origin) > 0:
        normal = -normal
    bulge = float(np.median((points[inner & supported] - origin) @ normal))
    if bulge < .10 * radius:
        raise ValueError('insufficient_convex_surface')
    world = eye + Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(centre)
    if not np.isfinite(world).all():
        raise ValueError('invalid_world_estimate')
    return dict(center_m=world.tolist(), radius_m=radius, surface_depth_m=z,
                pixel_xy=[float(u), float(v)], source=geometry['source'],
                inner_support=float(supported[inner].mean()),
                shoulder_support=float(supported[shoulder].mean()),
                correction_m=float(np.linalg.norm(centre - seed)), bulge_m=bulge)
