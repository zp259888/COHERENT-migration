"""Sensor-only optical flow checks. No simulator, credentials or downloaded data."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_t4_object_geometry import make_frame, source_output
from test_t4_tracking import free_mount
from t4_handover import inspect_frame
from t4_tracking import localize
from t4_relative_motion import measure_motion
from t4_relative_audit import valid_motion, matches_motion

try:
    import cv2
except (ImportError,OSError,AttributeError):
    cv2=None


def textured(frame,held=True):
    """Shade make_frame's local surfaces with a continuous spatial pattern.

    In this vertical-lift test the material coordinates X,Y of the target
    are constant in both the held and stationary cases. Only the observed
    depth and camera calibration determine their pixel locations.
    """
    from scipy.spatial.transform import Rotation
    g=frame['geometry']
    im=frame['rgb']
    h,w=im.shape[:2]
    cam=Rotation.from_quat(np.roll(g['usd_wxyz'],-1)).as_matrix()
    yy,xx=np.ogrid[:h,:w]
    u=(xx-(w-1)*.5)/g['focal_px']
    v=((h-1)*.5-yy)/g['focal_px']
    x,y=[p+(a*u+b*v-c)*g['depth_m'] for (a,b,c),p in zip(cam[:2],g['position_m'])]
    # Replace the synthetic striped background by a non-repeating texture.
    desk=np.logical_or(np.all(im==[119,124,137],axis=2),np.all(im==[64,72,83],axis=2))
    im[desk]=[110,105,124]
    shade=1.+.16*np.sin(410*x+505*y)+.12*np.cos(787*x-288*y)+.12*np.sin(222*y-431*x)
    im[:]=np.clip(im*shade[:,:,None],0,255).astype(np.uint8)
    return frame


def scene(panda=True,anchors=(True,True,True),steps=(0.,.03,.06),**kw):
    pre=make_frame(pre=True,**kw)
    if panda:
        fix=inspect_frame(pre['geometry'],pre['rgb'],dict(source_output(),scope='precondition'))['localization']
    else:
        free_mount(pre)
        fix=localize(pre['geometry'],pre['rgb'],[.5,.5])
    frames=[textured(make_frame(seq=i+1,travel=rise,held=held,**kw),held)
            for i,(rise,held) in enumerate(zip(steps,anchors))]
    return (frames if panda else [free_mount(frame) for frame in frames]),fix


class MotionValidation(unittest.TestCase):
    def test_inspection_uses_observed_support_and_rejects_textureless_hint(self):
        from t4_inspection import inspection_moves,flow_capability
        for panda in (False,True):
            frames,fix=scene(panda=panda)
            g,im=frames[-1]['geometry'],frames[-1]['rgb']
            up=np.array([0.,0.,1.])
            choices=inspection_moves(g,up,.035,(im,fix['support_m']))
            self.assertEqual(len(choices),2)
            self.assertAlmostEqual(np.linalg.norm(choices[0][:2]),.004)
            self.assertTrue(np.allclose(choices[-1],.035*up))
            self.assertEqual(len(inspection_moves(g,up,.035,(im*0,fix['support_m']))),1)
            self.assertEqual(len(inspection_moves(g,up,.035,(im,fix['support_m']+5))),1)
        with patch.dict(sys.modules,{'cv2':None}):
            self.assertFalse(flow_capability()['available'])

    def test_missing_flow_library_never_supplies_an_observation(self):
        frames,fix=scene()
        with patch.dict(sys.modules,{'cv2':None}):
            record=measure_motion(frames,fix)
        self.assertEqual(record['reason'],'flow_unavailable')
        self.assertEqual(record['state'],'unknown')
        self.assertTrue(valid_motion(record,[1,2,3]))
        self.assertFalse(valid_motion(dict(record,state='succeeded'),[1,2,3]))

    def test_mismatched_camera_or_frame_clock(self):
        frames,fix=scene()
        for key,value in [('camera_id','other'),('frame_id',2),('focal_px',328.)]:
            with self.subTest(key=key):
                invalid=deepcopy(frames)
                invalid[-1]['geometry'][key]=value
                self.assertEqual(measure_motion(invalid,fix)['reason'],'invalid_input')

    def test_repeated_frame_and_invalid_pose(self):
        frames,fix=scene()
        frames[-1]['rgb']=frames[0]['rgb']
        self.assertEqual(measure_motion(frames,fix)['reason'],'stale_observation')
        frames[0]['geometry']['position_m']=[float('inf'),0.,0.]
        self.assertEqual(measure_motion(frames,fix)['reason'],'invalid_input')


@unittest.skipUnless(cv2 is not None, 'OpenCV video module unavailable')
class RelativeMotionTests(unittest.TestCase):
    def check(self,frames,fix,expected):
        flow=measure_motion(frames,fix)
        self.assertEqual(flow['state'],expected,flow)
        restored=json.loads(json.dumps(flow,allow_nan=False))
        self.assertTrue(valid_motion(restored,[f['step'] for f in frames]),restored)
        self.assertTrue(matches_motion(flow,restored))
        return restored

    def test_different_worlds_colours_and_mounts(self):
        for panda,opts in [(True,dict(position=(6.,-.15,1.4),yaw=-56.,shape='box',color=(82,75,122))),
                           (False,dict(position=(1.,2.,.7),tilt=36.,yaw=33.,size=.030,color=(63,114,193)))]:
            with self.subTest(panda=panda):
                frames,fix=scene(panda,**opts)
                r=self.check(frames,fix,'succeeded')['measurements'][-1]
                self.assertLess(r['target_px'],1.)
                self.assertGreater(r['reference_px'],5.)
                self.assertGreater(r['parallax_px'],6.)
                self.assertGreater(r['held'],r['stationary'])

    def test_no_depth_or_current_texture_is_inconclusive(self):
        frames,fix=scene()
        for fault in ('texture','occlusion','no_depth'):
            with self.subTest(fault=fault):
                f=deepcopy(frames)
                if fault=='texture':
                    f[-1]['rgb'][:]=127
                else:
                    f[-1]['geometry']['depth_m'][:]=.02 if fault=='occlusion' else np.nan
                self.check(f,fix,'unknown')

    def test_no_initial_object_texture(self):
        frames,fix=scene()
        frames[0]=make_frame(seq=1)
        self.assertEqual(self.check(frames,fix,'unknown')['reason'],'weak_texture')

    def test_closure_cannot_be_replaced(self):
        frames,fix=scene()
        frames[0]['geometry']['depth_m'][:]=np.nan
        self.assertEqual(self.check(frames,fix,'unknown')['reason'],'missing_anchor')

    def test_stationary_or_returned_surface(self):
        for phase in ((False,False,False),(True,True,False),(True,False,True)):
            with self.subTest(phase=phase):
                frames,fix=scene(anchors=phase)
                flow=self.check(frames,fix,'failed')
                self.assertTrue(any(r['stationary']>r['held'] for r in flow['measurements']))

    def test_late_drop_cannot_use_earlier_positives(self):
        frames,fix=scene(anchors=(True,True,True,False),steps=(0.,.02,.05,.07))
        self.check(frames[:3],fix,'succeeded')
        self.check(frames,fix,'failed')
        frames[-1]['rgb'][:]=128
        self.check(frames,fix,'unknown')

    def test_inadequate_baseline_recovers_only_with_new_motion(self):
        frames,fix=scene(anchors=(True,)*4,steps=(0.,.003,.04,.065))
        self.check(frames[:3],fix,'unknown')
        self.check(frames,fix,'succeeded')
        frames[-1]['rgb']=frames[2]['rgb']
        self.check(frames,fix,'unknown')

    def test_host_audit_recomputes_motion_verdict(self):
        frames,fix=scene()
        record=self.check(frames,fix,'succeeded')
        steps=[1,2,3]
        for key,value in [('reference',0),('targets',1),('stationary',True),
                          ('parallax_px',float('inf')),('target_px',45.),
                          ('baseline_m',.0001),('step',1),('held',0)]:
            with self.subTest(key=key):
                bad=deepcopy(record)
                bad['measurements'][-1][key]=value
                self.assertFalse(valid_motion(bad,steps))
                self.assertFalse(matches_motion(record,bad))
        edited=deepcopy(record)
        edited['measurements'][-1]['reference_px']+=2.
        self.assertTrue(valid_motion(edited,steps))
        self.assertFalse(matches_motion(record,edited))
        self.assertFalse(valid_motion(record,[1,2,4]))
        self.assertFalse(valid_motion(dict(record,state='failed'),steps))


if __name__=='__main__':
    unittest.main()

