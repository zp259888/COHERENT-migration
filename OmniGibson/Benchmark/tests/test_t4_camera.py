"""Offline tests at the live body and dedicated viewport boundaries."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t4_camera as cameras
from t4_contract import PhysicsAdvanced
from t3_observation import Live


DOG, UAV, ARM = 'aliengo_0', 'quadrotor_0', 'franka_0'


class Sensor:
    """Isaac updates a shared dictionary and can recycle the pixel buffer."""
    def __init__(self):
        self.rgba = np.full((480, 640, 4), 255, np.uint8)
        self.rgba[::2, :, 0] = 60
        self.frame = dict(rendering_frame=np.uint64(200), rendering_time=12.4, rgba=self.rgba)
        self.set_world_pose = Mock()

    def initialize(self, render):
        pass

    def get_rgb(self):
        return self.frame['rgba']

    def get_current_frame(self):
        return self.frame

    def update(self):
        self.frame['rendering_frame'] += np.uint64(1)


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.sensor = Sensor()
        self.sim = NS(render=Mock(side_effect=self.sensor.update), current_time=12.4,
                      current_time_step_index=4960, viewer_camera=Mock(), step=Mock())
        self.agents = [NS(name=agent, _sensors={}) for agent in (DOG, ARM, UAV)]
        self.cam = cameras.RobotCamera(NS(sim=self.sim), NS(agents=self.agents))
        pose = patch.object(Live, 'pose', return_value=(np.zeros(3), [1., 0., 0., 0.]))
        self.pose = pose.start()
        self.addCleanup(pose.stop)
        make = patch.object(cameras, '_new_camera', return_value=self.sensor)
        self.make = make.start()
        self.addCleanup(make.stop)

    def test_empty_agent_sensors_and_unrelated_viewer_are_never_used(self):
        ids = []
        for agent, name in [(DOG, 'gripperStator'), (UAV, 'basket'), (ARM, 'panda_link0')]:
            shot = self.cam.capture(agent)
            self.pose.assert_called_with('/World/{}/{}'.format(agent, name))
            self.make.assert_called_with(self.sim, agent)
            self.assertEqual(set(shot), {'camera_id', 'frame_id', 'rgb'})
            ids.append(shot['camera_id'])
            self.assertEqual(shot['rgb'].shape, (480, 640, 3))
            self.assertEqual(shot['rgb'].dtype, np.uint8)
            self.assertIs(type(shot['frame_id']), int)
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(self.sim.viewer_camera.mock_calls, [])
        self.sim.step.assert_not_called()
        self.sensor.rgba.fill(0)
        self.assertEqual(shot['rgb'][0, 0].tolist(), [60, 255, 255])

    def test_fresh_ids_even_if_stationary_scene_and_repeated_sim_step(self):
        a, b = self.cam.capture(UAV), self.cam.capture(UAV)
        self.assertEqual(self.make.call_count, 1)
        np.testing.assert_array_equal(a['rgb'], b['rgb'])
        self.assertEqual((a['frame_id'], b['frame_id']), (203, 206))
        self.assertEqual(a['camera_id'], b['camera_id'])

    def test_old_queue_and_two_unpropagated_frames_discarded(self):
        frames = iter((200, 200, 201, 202, 202, 203))
        def render():
            seq = next(frames)
            self.sensor.frame.update(rendering_frame=seq)
            self.sensor.rgba[0, 0, 0] = seq
        self.sim.render.side_effect = render
        shot = self.cam.capture(UAV)
        self.assertEqual(shot['rgb'][0, 0, 0], 203)
        self.assertEqual(self.sim.render.call_count, 6)

    def test_missing_invalid_frozen_or_rolled_back_stamps_rejected(self):
        self.cam.capture(UAV)
        self.sim.render.side_effect = None
        for bad in (None, True, 1.1, '1', 201, 203, 700):
            with self.subTest(stamp=bad):
                self.cam.stopped = None  # each subcase starts a separate failure
                self.sensor.frame['rendering_frame'] = bad
                self.sim.render.reset_mock()
                with self.assertRaisesRegex(RuntimeError, 'viewport.frame_number'):
                    self.cam.capture(UAV)
                self.assertEqual(self.sim.render.call_count, cameras.MAX_RENDERS)

    def test_wrong_time_rejected_even_if_sensor_count_advances(self):
        for t in (12.36, float('nan'), 12.44):
            self.cam.stopped = None
            self.sensor.frame.update(rendering_time=t)
            with self.assertRaisesRegex(RuntimeError, 'frame time'):
                self.cam.capture(UAV)

    def test_wrong_robot_missing_body_or_physics_tick_rejected(self):
        with self.assertRaises(ValueError):
            self.cam.capture('aliengo_1')
        self.pose.side_effect = ValueError('Missing rigid body')
        with self.assertRaises(ValueError):
            self.cam.capture(ARM)
        self.make.assert_not_called()
        self.pose.side_effect = None
        self.sim.render.side_effect = lambda: setattr(self.sim, 'current_time_step_index', 4961)
        with self.assertRaisesRegex(PhysicsAdvanced, 'Physics advanced'):
            self.cam.capture(ARM)
        self.assertEqual(self.sim.render.call_count, 1)

    def test_advancing_then_throwing_during_initialization_or_render_is_fatal(self):
        def advance_then_fail(*args):
            self.sim.current_time += .0025
            raise ValueError('Camera error after a tick')
        self.make.side_effect = advance_then_fail
        with self.assertRaises(PhysicsAdvanced):
            self.cam.capture(ARM)
        self.sim.render.assert_not_called()
        self.cam.stopped = None
        self.make.side_effect = None
        self.sim.render.side_effect = advance_then_fail
        with self.assertRaises(PhysicsAdvanced):
            self.cam.capture(DOG)
        self.assertEqual(self.sim.render.call_count, 1)

    def test_advancement_during_last_sensor_read_invalidates_complete_frame(self):
        def read():
            if self.sensor.frame['rendering_frame'] == 203:
                self.sim.current_time_step_index += 1
            return self.sensor.frame
        self.sensor.get_current_frame = read
        with self.assertRaises(PhysicsAdvanced):
            self.cam.capture(UAV)

    def test_bad_rgba_and_solid_colour_rejected_even_with_valid_clock(self):
        black = self.sensor.rgba.copy()
        black[:, :, :3] = 0
        for invalid in (None, black, black[..., :3], self.sensor.rgba.astype(np.float32),
                        self.sensor.rgba[:5], np.full_like(black, [128, 80, 50, 255])):
            self.cam.stopped = None
            self.sensor.frame.update(rgba=invalid)
            with self.assertRaises(RuntimeError):
                self.cam.capture(DOG)

    def test_fixed_mount_rotates_with_basket_and_looks_down_inside(self):
        # Measured T3 Merom basket and a representative 90 degree yaw.
        origin = np.array([1.77455, 7., .174])
        yaw = Rotation.from_euler('z', 90, degrees=True)
        eye, q = cameras._mount_pose(UAV, origin, yaw.as_quat()[[3, 0, 1, 2]])
        np.testing.assert_allclose(eye, origin + [0., -.10, .21])
        camera = Rotation.from_quat(q[[1, 2, 3, 0]])
        expected = origin + [0., 0., .01] - eye
        np.testing.assert_allclose(camera.apply([1., 0., 0.]), expected/np.linalg.norm(expected),
                                   atol=1e-8)
        # Entire rim inside the pinhole frustum. This does not test occlusion.
        for x in (-.076, .076):
            for y in (-.065, .065):
                point = origin + yaw.apply([x, y, .026])
                depth, left, up = camera.inv().apply(point - eye)
                self.assertGreater(depth, .01)
                self.assertLess(abs(left/depth), 10./12.)
                self.assertLess(abs(up/depth), 7.5/12.)

    def test_station_view_covers_unload_and_final_basket_with_arm_home(self):
        eye, q = cameras._mount_pose(ARM, np.array([-1.15, 7.553, .78]), [1., 0., 0., 0.])
        camera = Rotation.from_quat(q[[1, 2, 3, 0]])
        for target in ([-.65, 7.42, .959], [-.565, 7.777, .839]):
            depth, left, up = camera.inv().apply(target - eye)
            self.assertGreater(depth, .01)
            self.assertLess(abs(left/depth), 10./12.)
            self.assertLess(abs(up/depth), 7.5/12.)


class IsaacCameraSetupTests(unittest.TestCase):
    def test_reserved_path_and_metre_scale_before_native_creation(self):
        stage = Mock()
        sim = NS(stage=stage)
        prim = stage.GetPrimAtPath.return_value
        geom = Mock()
        geom.GetStageMetersPerUnit.return_value = 1.
        with patch.dict(sys.modules, {'pxr': NS(UsdGeom=geom, Gf=NS(Vec2f=lambda *x: x))}):
            prim.IsValid.return_value = True
            with self.assertRaisesRegex(RuntimeError, 'occupied'):
                cameras._new_camera(sim, UAV)
            prim.IsValid.return_value = False
            geom.GetStageMetersPerUnit.return_value = .01
            with self.assertRaisesRegex(ValueError, 'metre'):
                cameras._new_camera(sim, UAV)
            geom.Camera.Define.assert_not_called()
            geom.GetStageMetersPerUnit.return_value = 1.
            camera = cameras._new_camera(sim, UAV)
        geom.Camera.Define.assert_called_once_with(stage, '/World/T4_RGB_quadrotor_0')
        geom.Camera.Define.return_value.GetClippingRangeAttr().Set.assert_called_once_with((.01, 100.))
        self.assertIsNone(camera.window)


if __name__ == '__main__':
    unittest.main()
