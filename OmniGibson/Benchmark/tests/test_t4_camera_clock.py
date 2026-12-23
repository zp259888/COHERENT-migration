"""Check the camera mount, actual viewport adapter and the v2 crash boundary."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import json

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t3_observation import Live
from t4_contract import CAMERA_PREFIX, FRAME_SOURCES, PhysicsAdvanced, CameraUnavailable
import t4_camera as cameras

AGENT = 'aliengo_0'


class ViewportTests(unittest.TestCase):
    def setUp(self):
        self.stage = Mock()
        self.stage.GetPrimAtPath.return_value.IsValid.return_value = False
        self.sim = NS(current_time=2.,current_time_step_index=800,render=Mock(side_effect=self.render),
                      step=Mock(),stage=self.stage,viewer_camera=Mock())
        self.snapshots = []
        self.cam = cameras.RobotCamera(NS(sim=self.sim),NS(agents=[NS(name=n) for n in cameras.MOUNTS]),
                                     checkpoint=lambda d:self.snapshots.append(json.loads(json.dumps(d))))
        self.lens = Mock()
        self.geom = NS(Camera=NS(Define=Mock(return_value=self.lens)),XformOp=NS(PrecisionDouble=1),
                       GetStageMetersPerUnit=lambda stage:1.)
        vec = lambda *a:a
        self.pxr = NS(UsdGeom=self.geom,Gf=NS(Vec2f=vec, Vec3d=vec, Quatd=vec))
        self.stamp = 41
        self.api = Mock()
        self.api.frame_info = {'frame_number':self.stamp}
        self.api.get_texture_resolution.return_value = (640,480)
        self.api.get_active_camera.return_value = CAMERA_PREFIX+AGENT
        self.rgba = np.zeros((480,640,4),np.uint8)
        self.rgba[::2,:,1] = 220
        self.sensors = NS(create_or_retrieve_sensor=Mock(),get_rgb=Mock(return_value=self.rgba))
        utility = NS(create_viewport_window=Mock(return_value=NS(viewport_api=self.api)))
        sd = NS(SensorType=NS(Rgb='rgb'))
        omni = NS(kit=NS(viewport=NS(utility=utility)),syntheticdata=NS(sensors=self.sensors,_syntheticdata=sd))
        modules = {'omni':omni,'omni.syntheticdata':omni.syntheticdata,'omni.syntheticdata._syntheticdata':sd,
                   'omni.kit':omni.kit,'omni.kit.viewport':omni.kit.viewport,'omni.kit.viewport.utility':utility,
                   'omni.replicator.core':None,'omni.isaac.sensor':None,'pxr':self.pxr}
        self.mock(patch.dict(sys.modules,modules))
        self.pose = self.mock(patch.object(Live,'pose',return_value=(np.zeros(3),[1.,0.,0.,0.])))

    def mock(self, obj):
        self.addCleanup(obj.stop)
        return obj.start()

    def render(self):
        self.stamp += 3
        self.api.frame_info.update(frame_number=np.uint64(self.stamp))

    def test_window_receives_only_its_camera_and_rgb_sensor(self):
        a = self.cam.capture(AGENT)
        self.api.set_active_camera.assert_called_once_with(CAMERA_PREFIX+AGENT)
        self.api.set_texture_resolution.assert_called_once_with((640,480))
        self.sensors.create_or_retrieve_sensor.assert_called_once_with(self.api,'rgb')
        self.sensors.get_rgb.assert_called_once_with(viewport=self.api)
        self.assertEqual(a['frame_id'],41+12*3)
        self.assertEqual(self.sim.render.call_count,12)
        self.assertEqual(self.cam.diagnostics[AGENT]['frame_source'],FRAME_SOURCES[0])
        self.assertFalse(self.sim.viewer_camera.mock_calls)
        self.sim.step.assert_not_called()

    def test_camera_axis_and_spatial_offset_on_all_rotated_mounts(self):
        origin = np.array([1.2,7.,3.5])
        yaw = Rotation.from_euler('xyz',[35.,12.,-75.],degrees=True)
        self.pose.return_value = (origin,yaw.as_quat()[[3,0,1,2]])
        for agent,(link,eye,aim,up) in cameras.MOUNTS.items():
            self.api.get_active_camera.return_value = CAMERA_PREFIX+agent
            self.cam.capture(agent)
            self.pose.assert_called_with('/World/'+agent+'/'+link)
            actual = self.lens.AddTranslateOp.return_value.Set.call_args[0][0]
            w,v = self.lens.AddOrientOp.return_value.Set.call_args[0][0]
            usd = Rotation.from_quat(list(v)+[w])
            delta = yaw.apply(np.subtract(aim,eye))
            np.testing.assert_allclose(usd.apply([0.,0.,-1.]),delta/np.linalg.norm(delta),atol=1.e-9)
            self.assertGreater(np.dot(usd.apply([0.,1.,0.]),yaw.apply(up)),0.)
            np.testing.assert_allclose(actual,origin+yaw.apply(eye))

    def test_updates_mount_at_same_physics_time(self):
        self.cam.capture(AGENT)
        self.pose.return_value = (np.array([1.,2.,3.]),[1.,0.,0.,0.])
        self.cam.capture(AGENT)
        meta = self.cam.diagnostics[AGENT]
        np.testing.assert_allclose(np.subtract(meta['last']['position_m'],meta['first']['position_m']),[1,2,3])
        self.assertEqual(meta['last']['renders'],3)
        self.geom.Camera.Define.assert_called_once()
        self.assertEqual(meta['mount_link'],'/World/aliengo_0/gripperStator')

    def test_supported_lossless_frame_ids(self):
        for stamp in (1,np.uint64(1),1.,np.float32(1.),np.asarray(1.),np.array([1])):
            self.assertEqual(cameras._number(stamp),1)
        for bad in (-1,True,np.bool_(1),3.2,np.nan,np.inf,np.float32(2**24),2.**53,
                    '9',None,np.array([1,2]),np.array([True])):
            self.assertEqual(cameras._number(bad),-1)

    def test_frozen_sensor_never_reenters_render(self):
        self.sim.render.side_effect = None
        with self.assertRaisesRegex(CameraUnavailable,'0 updates'):
            self.cam.capture(AGENT)
        n = self.sim.render.call_count
        for agent in cameras.MOUNTS:
            with self.assertRaises(CameraUnavailable):
                self.cam.capture(agent)
        self.assertEqual(n,9+cameras.MAX_RENDERS)
        self.assertEqual(n,self.sim.render.call_count)
        self.sensors.get_rgb.assert_not_called()
        self.sim.step.assert_not_called()

    def test_second_sample_freeze_stops_even_after_success(self):
        self.cam.capture(AGENT)
        self.sim.render.side_effect = None
        with self.assertRaises(CameraUnavailable):
            self.cam.capture(AGENT)
        self.assertEqual(self.sensors.get_rgb.call_count,1)
        self.assertEqual(self.snapshots[-1][AGENT]['failures'],1)

    def test_no_substitute_from_global_counters(self):
        self.api.frame_info = {'app_frame':910,'fps':50}
        self.sim.render.side_effect = None
        with self.assertRaises(CameraUnavailable):
            self.cam.capture(AGENT)
        data = self.snapshots[-1][AGENT]['last']['attempts'][0]
        self.assertEqual(data['stamps'],[-1]*cameras.MAX_RENDERS)
        self.assertEqual(data['initial']['fields'],['app_frame','fps'])

    def test_missing_frame_info(self):
        self.sim.render.side_effect = None
        self.api.frame_info = None
        with self.assertRaises(CameraUnavailable):
            self.cam.capture(AGENT)
        self.sensors.get_rgb.assert_not_called()

    def test_crosswired_viewport_rejected_before_attachment(self):
        self.api.get_active_camera.return_value = '/World/viewer_camera'
        with self.assertRaisesRegex(CameraUnavailable,'camera mismatch'):
            self.cam.capture(AGENT)
        self.sensors.create_or_retrieve_sensor.assert_not_called()

    def test_retarget_after_first_image(self):
        self.cam.capture(AGENT)
        self.api.get_active_camera.return_value = CAMERA_PREFIX+'franka_0'
        with self.assertRaisesRegex(CameraUnavailable,'camera mismatch'):
            self.cam.capture(AGENT)
        self.assertEqual(self.sensors.get_rgb.call_count,1)

    def test_wrong_resolution_stops_before_attachment(self):
        self.api.get_texture_resolution.return_value = (320,240)
        with self.assertRaisesRegex(CameraUnavailable,'resolution'):
            self.cam.capture(AGENT)
        self.sensors.create_or_retrieve_sensor.assert_not_called()

    def test_image_copy_rejects_changing_frame_number(self):
        def race(viewport):
            self.render()
            return self.rgba
        self.sensors.get_rgb.side_effect = race
        with self.assertRaisesRegex(CameraUnavailable,'changed during RGB'):
            self.cam.capture(AGENT)

    def test_rgb_three_channels_copied(self):
        self.sensors.get_rgb.return_value = self.rgba[:,:,:3]
        row = self.cam.capture(AGENT)
        self.rgba.fill(0)
        self.assertEqual(int(row['rgb'][0,0,1]),220)

    def test_physics_advance_during_warmup_fatal(self):
        self.sim.render.side_effect = lambda:setattr(self.sim,'current_time',2.04)
        with self.assertRaises(PhysicsAdvanced):
            self.cam.capture(AGENT)
        self.assertEqual(self.sim.render.call_count,1)

    def test_crash_marker_precedes_native_render(self):
        class AbruptStop(BaseException):
            pass
        def stop():
            if self.sim.render.call_count == 11:
                raise AbruptStop()
            self.render()
        self.sim.render.side_effect = stop
        with self.assertRaises(AbruptStop):
            self.cam.capture(AGENT)
        data = self.snapshots[-1][AGENT]['last']
        self.assertEqual((data['stage'],data['renders']),('wait_viewport',11))
        self.assertEqual(data['attempts'][0]['stamps'],[71])

    def test_no_replicator_camera_or_rate_override_in_runtime(self):
        source = Path(cameras.__file__).read_text(encoding='utf-8')
        for api in ('PostProcessDispatch','omni.replicator','omni.isaac.sensor','set_frequency('):
            self.assertNotIn(api,source)


if __name__ == '__main__':
    unittest.main()
