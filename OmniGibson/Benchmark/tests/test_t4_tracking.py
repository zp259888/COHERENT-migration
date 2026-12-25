"""Cross-scene and failure-injection tests for RGB-D surface transfer."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_t4_object_geometry import make_frame, source_output
from t4_handover import inspect_frame
from t4_tracking import localize, evaluate
from t4_tracking_audit import strong_track, valid_track


def free_mount(frame):
    """An external wrist without the calibrated finger mask of the Panda."""
    g = frame['geometry']
    for key in ('hand_m', 'hand_wxyz', 'tcp_m', 'arm_chain_m', 'jaw_m'):
        del g[key]
    g['camera_id'] = 'other_arm_wrist'
    return frame


def sequence():
    frame = make_frame(pre=True)
    fix = inspect_frame(frame['geometry'], frame['rgb'],
                        dict(source_output(), scope='precondition'))['localization']
    frames = [make_frame(seq=i+1, travel=h) for i, h in enumerate((0., .03, .06, .06))]
    return frames, fix


class SurfaceTrackingTests(unittest.TestCase):
    def verify(self, frames, fix, expected):
        record = evaluate(frames, fix)
        self.assertEqual(record['state'], expected, record)
        record = json.loads(json.dumps(record, allow_nan=False))
        self.assertTrue(valid_track(record, [f['step'] for f in frames]), record)
        return record

    def test_new_positions_sizes_colors_angles_and_shapes(self):
        for location, shape, size, tilt, color in [
                ((6., -2., .64), 'box', .025, 48., (140, 30, 113)),
                ((-.17, .64, 1.8), 'round', .034, 75., (20, 190, 30)),
                ((3., 2., .42), 'box', .032, 65., (8, 42, 112)),
                ((3., -7., .1), 'round', .046, 15., (124, 124, 124))]:
            with self.subTest(shape=shape, tilt=tilt, size=size):
                args = dict(position=location, shape=shape, size=size, color=color, yaw=22.)
                f = free_mount(make_frame(pre=True, tilt=tilt, **args))
                fix = localize(f['geometry'], f['rgb'], [.5, .5])
                np.testing.assert_allclose(fix['center_m'], location, atol=.004)
                frames = [free_mount(make_frame(seq=i+1, travel=h, **args))
                          for i, h in enumerate((0., .024, .06, .09))]
                result = self.verify(frames, fix, 'succeeded')
                self.assertAlmostEqual(result['measurements'][1]['rise_m'], .024, places=3)
                self.assertAlmostEqual(result['measurements'][-1]['rise_m'], .09, places=3)

    def test_flat_missing_and_unassociated_seed(self):
        f = free_mount(make_frame(pre=True))
        g = f['geometry']
        for xy in ([.02, .7], [0., .1], [True, .5]):
            with self.assertRaises(ValueError):
                localize(g, f['rgb'], xy)
        for constant in (.45, np.nan):
            g['depth_m'].fill(constant)
            with self.assertRaises(ValueError):
                localize(g, f['rgb'], [.5, .5])

    def test_return_to_support_and_static_object(self):
        frames, fix = sequence()
        frames[3] = make_frame(seq=4, held=False, travel=.09)
        self.assertEqual(self.verify(frames, fix, 'failed')['reason'], 'returned_to_support')
        frames[1] = make_frame(seq=2, held=False, travel=.03)
        frames[2] = make_frame(seq=3, held=False, travel=.06)
        result = self.verify(frames, fix, 'failed')
        self.assertEqual(result['reason'], 'remained_on_support')
        self.assertFalse(strong_track(result))

    def test_depth_only_rgb_only_and_obstruction_cannot_vote(self):
        frames, fix = sequence()
        for flag in ('rgb', 'depth', 'arm'):
            with self.subTest(flag=flag):
                f = deepcopy(frames[2])
                item = f['rgb'][:, :, 0] == 174
                if flag == 'rgb':
                    f['rgb'][item] = [15, 152, 87]
                elif flag == 'depth':
                    f['geometry']['depth_m'][item] = .02
                else:
                    f['geometry']['arm_chain_m'][0] = f['geometry']['tcp_m']
                result = self.verify(frames[:2]+[f], fix, 'unknown')
                self.assertEqual(len(result['measurements']), 2)
                self.assertFalse(strong_track(result))

    def test_gap_requires_new_view_and_measured_baseline(self):
        frames, fix = sequence()
        frames[2]['rgb'][:] = [0, 220, 8]
        self.verify(frames, fix, 'unknown')
        frames[3] = make_frame(seq=4, travel=.09)
        result = self.verify(frames, fix, 'succeeded')
        self.assertEqual(result['skipped']['step'], 3)
        self.assertEqual([r['step'] for r in result['measurements']], [1, 2, 4])
        result['skipped']['camera_travel_m'] = .001
        self.assertFalse(valid_track(result, [1, 2, 3, 4]))
        frames[2] = make_frame(seq=3, travel=.06, held=False)
        self.verify(frames, fix, 'unknown')
        frames[1]['rgb'][:] = [0, 220, 8]
        self.verify(frames, fix, 'unknown')

    def test_mismatched_or_frozen_frames(self):
        frames, fix = sequence()
        f = deepcopy(frames[2])
        f['geometry']['camera_id'] = 'unrelated'
        self.verify(frames[:2]+[f], fix, 'unknown')
        f = deepcopy(frames[2])
        f['rgb'] = frames[1]['rgb']
        f['geometry']['depth_m'] = frames[1]['geometry']['depth_m']
        result = self.verify(frames[:2]+[f], fix, 'unknown')
        self.assertEqual(result['reason'], 'stale_observation')
        self.assertEqual(evaluate(frames[:2]+[frames[1]], fix)['reason'], 'invalid_sequence')
        self.verify(frames, dict(fix, source='other'), 'unknown')

    def test_replay_rejects_false_confidence(self):
        frames, fix = sequence()
        record = self.verify(frames, fix, 'succeeded')
        self.assertTrue(strong_track(record))
        for key, value in [('free_fraction', 1.2), ('held_fraction', .71),
                           ('samples', 20), ('static_fraction', True),
                           ('occluded_fraction', float('nan')), ('rms_m', .21),
                           ('rise_m', 10**500), ('drift_m', .006)]:
            with self.subTest(key=key):
                edited = deepcopy(record)
                edited['measurements'][-1][key] = value
                self.assertFalse(valid_track(edited, [1, 2, 3, 4]))
                self.assertFalse(strong_track(edited))
        # The appearance of an occluding surface does not prove an empty source.
        row = record['measurements'][1]
        row['occluded_fraction'] += row['free_fraction']
        row['free_fraction'] = 0.
        self.assertTrue(valid_track(record, [1, 2, 3, 4]))
        self.assertFalse(strong_track(record))

    def test_transient_static_surface_vetoes_clean_endpoints(self):
        from t4_fusion import _interrupted, _contrary_track
        frames, fix = sequence()
        frames[1] = make_frame(seq=2, held=False, travel=.03)
        mid = self.verify(frames[:3],fix,'unknown')
        self.assertTrue(_contrary_track(mid))
        self.assertTrue(_interrupted({'kl01':mid}))
        self.assertFalse(_interrupted({'kl01':dict(state='unknown',measurements=[])}))

