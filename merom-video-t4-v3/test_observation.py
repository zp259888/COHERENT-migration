"""离线回归测试：不需要Isaac；编码测试使用合成图像，不代表真实相机验证。"""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import observation as ob


def sample(speed=0.,spin=0.,x=0.):
    return {'valid':True,'position_m':[x,0.,0.],
            'linear_velocity_m_s':[speed,0.,0.], 'angular_velocity_rad_s':[spin,0.,0.]}


class Tests(unittest.TestCase):
    def test_basket_camera_is_fixed_across_exit_and_goal(self):
        from scipy.spatial.transform import Rotation
        bounds=np.array([[-.63284,7.701851,.809],[-.47284,7.861851,.837824]])
        rec=object.__new__(ob.Recorder)
        rec.frames=432
        rec.meta={}
        rec.og=SimpleNamespace(sim=SimpleNamespace(scene=SimpleNamespace(
            object_registry=lambda k,n:SimpleNamespace(aabb=bounds))))
        rec.focus('action 9: franka_place','franka_0')
        eye,quat,target=rec.basket_view
        axes=Rotation.from_quat(quat).inv()
        np.testing.assert_allclose(axes.apply(target-eye)[:2],0.,atol=1e-9)
        # Conservative central portion of the close-up for logged apple and TCP.
        for point in [[-.5659073,7.7793136,.838853],[-.576372,7.777489,.932618]]:
            x,y,z=axes.apply(np.asarray(point)-eye)
            self.assertLess(z,0.)
            self.assertLess(abs(x/z),.3)
            self.assertLess(abs(y/z),.17)
        view=rec.basket_view
        rec.focus('action 9: franka_move_with_waypoints','franka_0')
        rec.focus('goal verification: live apple rigid body')
        self.assertIs(rec.basket_view,view)
        self.assertEqual(rec.meta['basket_view_start_frame'],432)
        with self.assertRaises(ValueError):
            ob.basket_camera(np.zeros((2,3)))

    def test_stability(self):
        self.assertTrue(ob.stability([sample() for _ in range(20)])['stable'])
        # 旧缺陷：父节点完全不动，但真实刚体有很大速度，必须拒绝稳定。
        self.assertFalse(ob.stability([sample(2.741,43.613) for _ in range(20)])['stable'])
        self.assertFalse(ob.stability([sample(spin=1.) for _ in range(20)])['stable'])
        self.assertFalse(ob.stability([sample(x=i*.01) for i in range(20)])['stable'])
        self.assertFalse(ob.stability([{'valid':False}]*20)['stable'])
        self.assertFalse(ob.stability([sample()]*19)['stable'])

    def test_two_encoded_videos_and_partial_view(self):
        import cv2
        original=ob.rigid_sample;ob.rigid_sample=lambda path:sample()
        try:
            with tempfile.TemporaryDirectory() as td:
                sim=SimpleNamespace(step=lambda:None)
                rec=ob.Recorder(SimpleNamespace(sim=sim),SimpleNamespace(agents=[]),td,lambda *a,**kw:None)
                if len(rec.writers)!=2:
                    rec.close();self.fail('Video encoder unavailable')
                rec.basket_view=ob.basket_camera([[-.08,-.08,.8],[.08,.08,.84]])
                rec.third_rgb=lambda:(np.full((180,320,3),90,dtype=np.uint8),
                                       {'source':'test_scene','shot':'basket_closeup'})
                count=[0]
                def first():
                    count[0]+=1
                    if count[0]==3:raise RuntimeError('simulated camera failure')
                    return np.full((180,320,3),150,dtype=np.uint8),{'source':'test_robot','sensor':'test'}
                rec.first_rgb=first
                rec.install()
                for _ in range(58):sim.step()
                rec.close()
                meta=json.loads((Path(td)/'video.json').read_text())
                self.assertEqual(meta['frames'],30)
                self.assertEqual(meta['status'],'partial_or_failed')
                self.assertEqual(meta['streams']['first_person']['missing_frames'],1)
                self.assertEqual(meta['streams']['third_person']['valid_frames'],30)
                self.assertEqual(meta['basket_last_frame'],29)
                self.assertEqual(cv2.imread(str(Path(td)/meta['basket_last_file'])).shape,(540,960,3))
                for row in meta['streams'].values():
                    cap=cv2.VideoCapture(str(Path(td)/row['file']));frames=0
                    while True:
                        ok,frame=cap.read()
                        if not ok:break
                        frames+=1;self.assertEqual(frame.shape[:2],(540,960))
                    cap.release();self.assertEqual(frames,30)
                entries=[json.loads(l) for l in (Path(td)/'video-index.jsonl').read_text().splitlines()]
                self.assertEqual([e['frame'] for e in entries],list(range(30)))
                self.assertEqual(entries[-1]['apple_basket_xy_m'],0.)
        finally:ob.rigid_sample=original

    def test_robot_rgb_selection(self):
        robot=SimpleNamespace(_sensors={'head':SimpleNamespace(modalities={'rgb'},
            prim_path='/robot/head/camera',get_obs=lambda:{'rgb':np.zeros((8,8,4),dtype=np.uint8)})})
        rec=object.__new__(ob.Recorder);rec.agent='aliengo_0';rec.label='action';rec.selected={}
        rec.agents={'aliengo_0':robot}
        _,meta=rec.first_rgb()
        self.assertEqual(meta['agent'],'aliengo_0');self.assertEqual(meta['sensor'],'head')
        robot._sensors={}
        with self.assertRaises(RuntimeError):rec.first_rgb()


if __name__=='__main__':unittest.main()
