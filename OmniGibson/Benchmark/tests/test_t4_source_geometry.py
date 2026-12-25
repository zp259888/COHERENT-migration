"""Non-omniscient source visibility, including the Mu8z7E foreground failure."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from test_t4_localization import sphere
from t4_camera import _mount_pose, _usd_quaternion
from t4_localization import locate_apple
from t4_source_geometry_v22 import arm_chain, inspect_source, valid_inspection


class LegacySourceGeometryTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, COHERENT_APPLE_RADIUS_M='0.035')
        env.start()
        self.addCleanup(env.stop)
        self.frame = dict(position_m=[-.64, 7.43, 1.45], usd_wxyz=[1., 0., 0., 0.],
                          depth_m=sphere(319.5, 239.5, .45)[0], focal_px=384.,
                          source='DepthLinear')
        self.rgb = np.zeros((480, 640, 3), np.uint8)
        self.rgb[self.frame['depth_m'] < .5, 2] = 125
        self.output = dict(source_box=[.30, .30, .70, .70], apple_xy=[.5, .5])
        self.point = locate_apple(self.frame, self.output['apple_xy'])

    def inspect(self, point=None):
        info = inspect_source(self.frame, self.rgb, self.output, point)
        self.assertTrue(valid_inspection(json.loads(json.dumps(info, allow_nan=False))), info)
        self.assertNotIn('center_m', info)
        self.assertNotIn('apple_xy', info)
        return info

    def mount(self, offset):
        eye, q = _mount_pose('franka_0', np.array([-1.15, 7.553, .78]), [1., 0., 0., 0.],
                             mount=('panda_link0', offset, (.50, .04, .14), (0., 0., 1.)))
        quat = _usd_quaternion(q)
        self.frame.update(position_m=eye.tolist(), usd_wxyz=quat.tolist(),
                          source='DistanceToImagePlane')
        return eye, Rotation.from_quat(np.roll(quat, -1))

    def test_encoder_chain_is_base_relative_and_must_agree_with_tcp(self):
        p = np.array([-1.15, 7.553, .78])
        q = [2**-.5, 0., 0., 2**-.5]
        tcp = p + [0., .088, .826]
        chain = arm_chain(p, q, np.zeros(7), tcp)
        self.assertEqual(len(chain), 10)
        np.testing.assert_allclose(chain[-1], tcp)
        np.testing.assert_allclose(chain[1], p+[0.,0.,.333])
        with self.assertRaisesRegex(ValueError, 'inconsistent_franka'):
            arm_chain(p, q, np.zeros(7), tcp+[0., .03, 0.])

    def test_arm_surface_at_plausible_depth_cannot_authorize_a_grasp(self):
        self.frame['arm_chain_m'] = [[-.64, 7.43, 1.]]*10
        info = self.inspect(self.point)
        self.assertEqual(info['foreground_fraction'], 0.)
        self.assertIn(info['reason'], ('robot_foreground', 'candidate_on_arm'))
        self.frame['arm_chain_m'] = [[-1.,7.7,1.]]*10
        self.assertEqual(self.inspect(self.point)['reason'], 'source_consistent')
        self.frame['arm_chain_m'].pop()
        self.assertEqual(self.inspect(self.point)['reason'], 'invalid_rgbd')

    def test_geometry_alone_cannot_provide_a_target(self):
        self.assertEqual(self.inspect()['reason'], 'source_visible')
        self.assertEqual(self.inspect(self.point)['reason'], 'source_consistent')
        self.output.pop('apple_xy')
        self.assertEqual(self.inspect()['reason'], 'source_visible')
        self.assertEqual(self.inspect(self.point)['status'], 'uncertain')

    def test_moving_estimate_is_not_snapped_to_waypoint(self):
        for offset in ((.14, .26, .65), (.34, .26, .78)):
            eye, camera = self.mount(offset)
            for target in ([-.632, 7.406, .98], [-.62, 7.40, .96]):
                x, y, z = camera.inv().apply(np.subtract(target, eye))
                u, v = 319.5-384*x/z, 239.5+384*y/z
                px, py = u/639., v/479.
                self.output = dict(apple_xy=[px, py], source_box=[px-.115, py-.12, px+.115, py+.12])
                self.frame['depth_m'] = sphere(u, v, -z)[0]
                point = locate_apple(self.frame, self.output['apple_xy'])
                before = list(point['center_m'])
                self.assertEqual(self.inspect(point)['reason'], 'source_consistent')
                self.assertEqual(point['center_m'], before)
                np.testing.assert_allclose(before, target, atol=.001)

    def test_mu8z7e_curved_obstruction_vetoes_even_a_good_sphere_fit(self):
        self.mount((.14, .26, .65))
        # Sensor-only reproduction of the old frame: the surface at (403,180)
        # was about .295 m from the lens. A curved foreground can pass the fit.
        self.frame['depth_m'] = sphere(403, 180, .329)[0]
        xy = [403/639., 180/479.]
        point = locate_apple(self.frame, xy)
        self.assertLess(abs(point['surface_depth_m']-.295), .002)
        for box in (None, [.19, .41, .48, .82], [.50, .22, .74, .51]):
            self.output = dict(source_box=box)
            self.assertEqual(self.inspect()['reason'], 'handover_foreground')
            self.output['apple_xy'] = xy
            record = self.inspect(point)
            self.assertEqual(record['status'], 'occluded')
            self.assertEqual(record['foreground_fraction'], 1.)

    def test_source_box_cannot_be_absent_entire_image_or_wrong_basket(self):
        for box in (None, [0., 0., 1., 1.], [.02, .1, .22, .6], [.5]*4,
                    [.2, 0., .8, True], [float('nan')]*4, [1., 1., 0., 0.]):
            self.output['source_box'] = box
            self.assertNotEqual(self.inspect(self.point)['status'], 'clear')

    def test_outside_and_unrelated_candidates(self):
        self.output['apple_xy'] = [.2, .5]
        self.assertEqual(self.inspect(self.point)['reason'], 'candidate_outside_box')
        self.output['apple_xy'] = [.5, .5]
        self.assertEqual(self.inspect(dict(self.point, center_m=[-.44, 7.42, 1.]))['reason'],
                         'candidate_outside_handover')
        for bad in (dict(pixel_xy=[310., 230.]), dict(source='other'), dict(surface_depth_m=.22),
                    dict(center_m=[-.6, 7.42, 1.]), dict(center_m=[0., float('inf'), 0.])):
            self.assertNotEqual(self.inspect(dict(self.point, **bad))['status'], 'clear')

    def test_small_foreground_on_candidate_still_blocked(self):
        self.frame['depth_m'][235:245, 315:325] = .20
        self.assertEqual(self.inspect(self.point)['reason'], 'candidate_foreground')

    def test_missing_depth_far_background_and_wrong_view(self):
        for value in (np.inf, np.nan, 0., 2.):
            self.frame['depth_m'][:] = value
            self.assertEqual(self.inspect()['status'], 'uncertain')
        self.frame['usd_wxyz'] = [0., 1., 0., 0.]
        self.assertEqual(self.inspect()['reason'], 'handover_out_of_view')
        self.frame['usd_wxyz'] = [1., 0., 0., 0.]
        self.rgb = self.rgb[:100]
        self.assertEqual(self.inspect()['reason'], 'invalid_rgbd')

    def test_replay_does_not_trust_overridden_flags(self):
        record = self.inspect(self.point)
        for update in (dict(status='occluded'), dict(samples=True), dict(apple_xy=[.5, .5]),
                       dict(foreground_fraction=.9), dict(surface_fraction=float('nan')),
                       dict(box_fraction=.01), dict(reason='unknown'), dict(valid_fraction=.49)):
            self.assertFalse(valid_inspection(dict(record, **update)))
        for malformed in ([], None, {}, dict(record, status=[])):
            self.assertFalse(valid_inspection(malformed))
