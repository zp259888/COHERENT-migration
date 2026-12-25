"""CPU coverage of the same-viewport RGB-D read and VLM-guided geometry."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t4_camera as cameras
from t3_observation import Live
from t4_contract import CameraUnavailable, PhysicsAdvanced
from t4_localization import locate_apple


AGENT = 'aliengo_0'


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock(frame_info={'frame_number': 1})
        self.api.get_active_camera.return_value = cameras.CAMERA_PREFIX + AGENT
        self.api.get_texture_resolution.return_value = (640, 480)
        self.depth = np.full((480, 640, 1), .42, np.float32)
        self.sensor = NS(create_or_retrieve_sensor=Mock(),
                         get_depth_linear=Mock(return_value=self.depth))
        self.kind = NS(DepthLinear='legacy')
        sd = NS(SensorType=self.kind)
        omni = NS(syntheticdata=NS(sensors=self.sensor, _syntheticdata=sd))
        modules = {'omni': omni, 'omni.syntheticdata': omni.syntheticdata,
                   'omni.syntheticdata._syntheticdata': sd}
        for obj in (patch.dict(sys.modules, modules),
                    patch.object(Live, 'pose', return_value=(np.zeros(3), [1., 0., 0., 0.]))):
            obj.start()
            self.addCleanup(obj.stop)
        self.sim = NS(current_time=2., current_time_step_index=800,
                      render=Mock(side_effect=self.render))
        self.cam = cameras.RobotCamera(NS(sim=self.sim), NS(agents=[NS(name=AGENT)]))
        viewport = cameras._ViewportCamera('unused', Mock(), Mock(), Mock())
        viewport.api = self.api
        viewport.path = cameras.CAMERA_PREFIX + AGENT
        viewport.set_world_pose = Mock()
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[:, ::2, 1] = 220
        viewport.read_rgb = Mock(return_value=rgb)
        self.cam.cameras[AGENT] = viewport

    def render(self):
        self.api.frame_info['frame_number'] += 1

    def test_depth_optional_shared_clock_and_copied_buffer(self):
        self.assertNotIn('geometry', self.cam.capture(AGENT))
        self.sensor.create_or_retrieve_sensor.assert_not_called()
        a = self.cam.capture(AGENT, depth=True)
        b = self.cam.capture(AGENT, depth=True)
        self.sensor.create_or_retrieve_sensor.assert_called_once_with(self.api, 'legacy')
        self.sensor.get_depth_linear.assert_called_with(viewport=self.api)
        self.assertEqual((a['frame_id'], b['frame_id']), (9, 12))
        self.depth.fill(np.nan)
        geometry = a['geometry']
        self.assertEqual(geometry['source'], 'DepthLinear')
        self.assertEqual(geometry['frame_id'], a['frame_id'])
        self.assertEqual(geometry['camera_id'], a['camera_id'])
        self.assertEqual(geometry['focal_px'], 384.)
        self.assertEqual(geometry['depth_m'].shape, (480, 640))
        self.assertAlmostEqual(float(geometry['depth_m'][0, 0]), .42)
        self.assertNotIn('depth_m', json.dumps(self.cam.diagnostics))

    def test_explicit_plane_depth_preferred_if_exposed(self):
        self.kind.DistanceToImagePlane = 'plane'
        self.sensor.get_distance_to_image_plane = Mock(return_value=self.depth[:, :, 0])
        shot = self.cam.capture(AGENT, depth=True)
        self.sensor.create_or_retrieve_sensor.assert_called_once_with(self.api, 'plane')
        self.assertEqual(shot['geometry']['source'], 'DistanceToImagePlane')
        self.sensor.get_depth_linear.assert_not_called()

    def test_no_linear_depth_does_not_fall_back_to_rgb_or_object_pose(self):
        del self.kind.DepthLinear
        with self.assertRaisesRegex(CameraUnavailable, 'metric'):
            self.cam.capture(AGENT, depth=True)
        Live.pose.assert_called_once_with('/World/aliengo_0/gripperStator')

    def test_advance_during_read_rejected(self):
        def step(viewport):
            self.sim.current_time_step_index += 1
            return self.depth
        self.sensor.get_depth_linear.side_effect = step
        with self.assertRaises(PhysicsAdvanced):
            self.cam.capture(AGENT, depth=True)

    def test_rgb_depth_race_is_not_a_valid_pair(self):
        def race(viewport):
            self.render()
            return self.depth
        self.sensor.get_depth_linear.side_effect = race
        with self.assertRaisesRegex(CameraUnavailable, 'changed'):
            self.cam.capture(AGENT, depth=True)
        self.assertFalse(self.cam.last)

    def test_missing_or_invalid_depth_rejected(self):
        for bad in (None, self.depth[:3], np.zeros_like(self.depth),
                    self.depth.astype(np.uint16), np.full_like(self.depth, np.inf)):
            self.cam.stopped = None
            self.sensor.get_depth_linear.return_value = bad
            with self.assertRaisesRegex(CameraUnavailable, 'depth'):
                self.cam.capture(AGENT, depth=True)


def sphere(u, v, z, radius=.035):
    """Ray trace an ideal sphere over a plane using independent +Z-intrinsics."""
    f = 384.
    y, x = np.indices((480, 640))
    dx, dy = (x - 319.5) / f, (y - 239.5) / f
    cx, cy = (u - 319.5) / f * z, (v - 239.5) / f * z
    a = dx*dx + dy*dy + 1.
    b = cx*dx + cy*dy + z
    delta = b*b - a * (cx*cx + cy*cy + z*z - radius*radius)
    image = np.where(delta > 0, (b - np.sqrt(np.maximum(delta, 0.))) / a, z + .08)
    return image.astype(np.float32), np.array([cx, -cy, -z])


class LocalizationTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, COHERENT_APPLE_RADIUS_M='0.035')
        env.start()
        self.addCleanup(env.stop)
        self.q = Rotation.from_euler('xyz', [.8, .02, -.65])
        self.eye = [1., 2., .6]
        self.geom = dict(position_m=self.eye, usd_wxyz=self.q.as_quat()[[3, 0, 1, 2]],
                         focal_px=384., source='DepthLinear')

    def test_wrist_and_station_views_with_off_centre_seed(self):
        for u, v, z, r in ((150, 415, .39, .035), (328, 220, .74, .032),
                           (512, 251, .63, .038)):
            with self.subTest(u=u):
                depth, center = sphere(u, v, z, r)
                depth[v, u] = np.inf
                self.geom['depth_m'] = depth
                result = locate_apple(self.geom, [(u + 4) / 639., (v - 3) / 479.])
                expected = self.eye + self.q.apply(center)
                self.assertLess(np.linalg.norm(result['center_m'] - expected), .006)
                json.dumps(result, allow_nan=False)

    def test_configurable_radius_and_central_depth_holes(self):
        os.environ['COHERENT_APPLE_RADIUS_M'] = '.030'
        depth, _ = sphere(320, 240, .65, .030)
        depth[239:242, 319:322] = np.nan
        self.geom['depth_m'] = depth
        result = locate_apple(self.geom, [.5, .5])
        self.assertEqual(result['radius_m'], .03)
        depth[238:243, 318:323] = 0
        with self.assertRaisesRegex(ValueError, 'depth'):
            locate_apple(self.geom, [.5, .5])
        os.environ['COHERENT_APPLE_RADIUS_M'] = 'nan'
        with self.assertRaisesRegex(ValueError, 'radius'):
            locate_apple(self.geom, [.5, .5])

    def test_flat_table_background_and_occlusion_rejected(self):
        depth, _ = sphere(150, 415, .39)
        self.geom['depth_m'] = depth
        for xy in ([.5, .5], [.74, .62], [.0, .5], [1., .5]):
            with self.assertRaises(ValueError):
                locate_apple(self.geom, xy)
        depth[400:430, 110:150] = .1
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            locate_apple(self.geom, [150/639., 415/479.])

    def test_invalid_inputs_do_not_produce_estimates(self):
        self.geom['depth_m'] = sphere(320, 240, .65)[0]
        for xy in (None, [True, .5], [0., np.nan], [-.1, .32], [320, 240], ['.5', '.5']):
            with self.assertRaises(ValueError):
                locate_apple(self.geom, xy)
        for bad in (None, {}, dict(self.geom, focal_px=None), dict(self.geom, source='Depth'),
                    dict(self.geom, usd_wxyz=[0, 0, 0, 0]), dict(self.geom, depth_m=None)):
            with self.assertRaises(ValueError):
                locate_apple(bad, [.5, .5])


if __name__ == '__main__':
    unittest.main()
