"""CPU-only active view ranking tests. No robot, evaluation labels or network."""
from pathlib import Path
import sys
import unittest

import numpy as np

BASE = Path(__file__).resolve().parents[1] / 'OmniGibson' / 'Benchmark'
sys.path[:0] = [str(BASE), str(BASE / 'tests')]
from t4_inspection import inspection_moves, _coverage, _footprint
from t4_tracking import _Image
from test_t4_relative_motion import scene


UP = np.array([0., 0., 1.])


def masked(left):
    """A foreground half-plane masks either side of the same support."""
    h, w = 241, 321
    depth = np.full((h, w), .20)
    depth[:, slice(0, w//2+1) if left else slice(w//2, w)] = .10
    y, x = np.mgrid[:h, :w]
    rgb = np.repeat((((x+2*y)*7) % 256).astype(np.uint8)[:, :, None], 3, axis=2)
    geometry = dict(position_m=[0., 0., .20], usd_wxyz=[1., 0., 0., 0.],
                    camera_id='test', source='DepthLinear', depth_m=depth, focal_px=240.)
    fix = dict(center_m=[0., 0., .035], span_m=.045, support_m=0.)
    return geometry, rgb, fix


class ViewRankingTests(unittest.TestCase):
    def test_opposite_occlusions_reverse_the_direction(self):
        for left in (True, False):
            g, rgb, fix = masked(left)
            choices = inspection_moves(g, UP, .033, (rgb, fix))
            self.assertGreater(len(choices), 1)
            self.assertEqual(choices[0][0] < 0., left)
            view, area = _Image(g, rgb), _footprint(fix)
            self.assertGreater(_coverage(view, area, choices[0], fix['support_m']),
                               _coverage(view, area, choices[-1], fix['support_m']))

    def test_missing_or_unrelated_support_falls_back_without_lateral_motion(self):
        g, rgb, fix = masked(True)
        for context in (None, (rgb, {}), (rgb, dict(fix, span_m=float('nan'))),
                        (rgb, dict(fix, support_m=2.)), (rgb*0, fix),
                        (rgb, dict(fix, center_m=[1., 2., .035]))):
            np.testing.assert_allclose(inspection_moves(g, UP, .035, context), [UP*.035])
        g['depth_m'][:] = np.nan
        np.testing.assert_allclose(inspection_moves(g, UP, .035, (rgb, fix)), [UP*.035])

    def test_both_mounts_distinct_worlds_retain_corridor_and_source(self):
        for panda, opts in [
                (False, dict(position=(1., 2., .7), yaw=33., tilt=36., size=.030)),
                (True, dict(position=(6., -.15, 1.4), yaw=-56., shape='box', color=(82, 75, 122)))]:
            frames, fix = scene(panda=panda, **opts)
            g, rgb = frames[-1]['geometry'], frames[-1]['rgb']
            view, area = _Image(g, rgb), _footprint(fix)
            for stroke in (.033, .045):
                moves = inspection_moves(g, UP, stroke, (rgb, fix))
                self.assertLessEqual(len(moves), 3)
                np.testing.assert_allclose(moves[-1], stroke*UP)
                base = _coverage(view, area, moves[-1], fix['support_m'])
                for move in moves:
                    self.assertAlmostEqual(move[2], stroke)
                    self.assertLessEqual(np.linalg.norm(move[:2]), .004001)
                    self.assertGreaterEqual(_coverage(view, area, move, fix['support_m']), base)


if __name__ == '__main__':
    unittest.main()
