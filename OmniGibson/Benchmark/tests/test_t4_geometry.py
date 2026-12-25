"""Analytic pinhole observations of a partly hidden fruit over a table."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t4_geometry import evaluate


def wrist(step, travel, lift, *, occlusion=.52, noise=0., radius=.035, tint=(125, 150, 15)):
    # Optical axis tilted by 31 degrees. The wrist image centre is blocked
    # even when the foreground fruit follows it perfectly.
    q = Rotation.from_euler('y', 31., degrees=True)
    eye = q.apply([0., 0., .2]) + [0., 0., radius + travel]
    y, x = np.indices((240, 320))
    f = 192.
    u, v = (x - 159.5)/f, (119.5 - y)/f
    table = eye[2] / (q.as_matrix()[2, 2] - u * q.as_matrix()[2, 0])
    cx, cy, cz = q.inv().apply(np.array([0., 0., radius+lift]) - eye)
    a = u*u + v*v + 1.
    b = cx*u + cy*v - cz
    delta = b*b - a * (cx*cx + cy*cy + cz*cz - radius*radius)
    depth = np.where(delta > 0, (b - np.sqrt(np.maximum(0., delta)))/a, table)
    rgb = np.empty((240, 320, 3), np.uint8)
    rgb[:] = [125, 74, 42]
    rgb[delta > 0] = tint
    mask = (u > (.5 - occlusion)*2*radius/.2) & (np.abs(v) < 1.4*radius/.2)
    depth[mask] = .13
    rgb[mask] = [180, 176, 167]
    if noise:
        rng = np.random.RandomState(step)
        depth += rng.normal(0., noise, depth.shape)
        depth[rng.random_sample(depth.shape) < .08] = np.inf
    g = dict(position_m=eye.tolist(), usd_wxyz=q.as_quat()[[3, 0, 1, 2]].tolist(),
             depth_m=depth.astype(np.float32), focal_px=f, source='DistanceToImagePlane',
             frame_id=step*5, camera_id='wrist')
    return dict(rgb=rgb, geometry=g, step=step)


def sequence(mid=.030, end=.060, **kwargs):
    return [wrist(1, 0., 0., **kwargs), wrist(2, .030, mid, **kwargs),
            wrist(3, .060, end, **kwargs)]


class GeometryTests(unittest.TestCase):
    def check(self, frames, expected, **kwargs):
        out = evaluate(frames, [.003, -.001, .033], **kwargs)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out['state'], expected, out)
        return out

    def test_half_hidden_lift_with_off_center_seed_and_missing_depth(self):
        for tint in ((120, 140, 16), (140, 20, 10)):
            out = self.check(sequence(occlusion=.58, noise=.0009, tint=tint), 'succeeded')
            self.assertEqual(len(out['measurements']), 3)
            self.assertAlmostEqual(out['measurements'][-1]['rise_m'], .06, delta=.003)

    def test_motion_alone_never_passes_a_stationary_apple_or_a_drop(self):
        # Mask on opposite side would hide an apple that was left behind.
        for mid, reason in ((0., 'remained_on_table'), (.03, 'returned_to_table')):
            out = self.check(sequence(mid, 0., occlusion=-.6), 'failed')
            self.assertEqual(out['reason'], reason)

    def test_unresolved_partial_slip(self):
        self.check(sequence(end=.035, occlusion=-.6), 'unknown')

    def test_midpoint_support_is_required_even_for_short_lift_segments(self):
        for travel in (.012, .048):
            frames = sequence(occlusion=-.6)
            frames[1] = wrist(2, travel, travel, occlusion=-.6)
            self.check(frames, 'succeeded')
            frames[1] = wrist(2, travel, 0. if travel < .03 else .06, occlusion=-.6)
            self.check(frames, 'unknown')

    def test_coverage_too_small_or_gripper_only(self):
        frames = sequence()
        for occlusion in (.94, 1.5):
            frames[-1] = wrist(3, .06, .06, occlusion=occlusion)
            self.check(frames, 'unknown')

    def test_color_swap_is_not_a_track(self):
        frames = sequence()
        frames[-1] = wrist(3, .06, .06, tint=(140, 20, 10))
        self.check(frames, 'unknown')

    def test_depth_holes_stale_buffer_and_flat_obstruction(self):
        frames = sequence()
        last = frames[-1]['geometry']
        original = last['depth_m']
        for depth in (np.full_like(original, np.nan),
                      frames[0]['geometry']['depth_m'],
                      np.where(original < .24, .17, original)):
            last['depth_m'] = depth
            self.check(frames, 'unknown')

    def test_camera_must_have_moved_during_the_sequence(self):
        frames = sequence()
        frames[1] = wrist(2, 0., 0.)
        self.check(frames, 'unknown')
        frames[1] = wrist(2, .010, .010)
        frames[2] = wrist(3, .018, .018)
        self.check(frames, 'unknown')

    def test_invalid_sequence_and_sensor_metadata(self):
        frames = sequence()
        self.check(frames[:2], 'unknown')
        self.check(frames[::-1], 'unknown')
        self.check(frames, 'unknown', radius_m=float('nan'))
        for patch in (dict(camera_id='other'), dict(frame_id=5), dict(source='Depth'),
                      dict(usd_wxyz=[0.]*4), dict(position_m=[1., 2., np.nan]),
                      dict(focal_px=999.), dict(depth_m=None)):
            bad = dict(frames[-1], geometry=dict(frames[-1]['geometry'], **patch))
            self.check(frames[:2] + [bad], 'unknown')
        self.check(frames[:2]+[dict(frames[-1], frame_id=14)], 'unknown')


if __name__ == '__main__':
    unittest.main()
