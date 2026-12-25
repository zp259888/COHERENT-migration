"""Synthetic wrist observations with arbitrary worlds and independently moving objects."""
from pathlib import Path
import sys
import unittest
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def source_output():
    return dict(visual='succeeded', reason='one item', source_container='source',
                visibility='clear', target='unique', source_box=[.30,.30,.70,.70],
                object_box=[.445,.425,.555,.575], object_xy=[.5,.5])


def make_frame(position=(-.64,7.43,1.), travel=0., held=True, shape='round', pre=False,
               seq=1, size=.035, color=(174,81,39), shift=0., yaw=0., tilt=0.,
               distance=.45, view_offset=(0.,0.)):
    """Calibrated wrist, tiled local floor and a freely movable shape."""
    from scipy.spatial.transform import Rotation
    from t4_camera import _mount_pose, _usd_quaternion
    from t4_contract import FRANKA_MOUNTS, FRANKA_AIM
    from t4_hand import check_mount
    mount=('panda_hand',FRANKA_MOUNTS['wrist'], FRANKA_AIM, (1.,0.,0.))
    center=np.array(position)+[shift,0.,travel]
    forward=np.subtract(FRANKA_AIM,mount[1])
    if pre:
        _,q=_mount_pose('franka_0',np.zeros(3),[1.,0.,0.,0.],mount=mount)
        hand_rot=Rotation.from_quat(np.roll(_usd_quaternion(q),-1)).inv()
        hand_rot=Rotation.from_euler('y',tilt,degrees=True)*hand_rot
        # Calibrate the desired optical view directly. The TCP need not lie
        # on the optical axis (the dorsal rig looks beyond the finger gap).
        delta=np.subtract([0.,0.,.1],mount[1])-distance*forward/np.linalg.norm(forward)
        tcp=center+Rotation.from_euler('z',yaw,degrees=True).apply(hand_rot.apply(delta))
        tcp[:2] += view_offset
    else:
        hand_rot=Rotation.from_quat([1.,0.,0.,0.])
        tcp=center+[0.,0.,.010]
    hand_rot=Rotation.from_euler('z',yaw,degrees=True)*hand_rot
    hand_q=np.roll(hand_rot.as_quat(),1)
    hand=tcp-hand_rot.apply([0.,0.,.10])
    eye,q=_mount_pose('franka_0',hand,hand_q,mount=mount)
    usd_q=_usd_quaternion(q)
    camera=Rotation.from_quat(np.roll(usd_q,-1))
    yy,xx=np.ogrid[:480,:640]
    x,y=(xx-319.5)/384., (239.5-yy)/384.
    rays=np.array([a*x+b*y-c for a,b,c in camera.as_matrix()])
    goal=center if held else np.array(position)
    d=eye-goal
    depth=np.full((480,640),10.)
    np.divide(position[2]-size-eye[2],rays[2],where=rays[2]<-.05,out=depth)
    stripes=np.floor((rays[1]*depth+eye[1]+.7*(rays[0]*depth+eye[0]))/.009)
    rgb=np.empty((480,640,3),np.uint8)
    rgb[:]=(119,124,137)
    rgb[(stripes%2)==0]=(64,72,83)
    if shape=='round':
        a,b=np.sum(rays**2,axis=0),-np.einsum('i,ijk->jk',d,rays)
        disc=b*b-a*(d@d-size*size)
        target=(b-np.sqrt(np.maximum(disc,0.)))/a
        target[disc<0]=np.inf
    elif shape=='box':
        half=np.array([.9*size,size,size])
        slope=np.where(abs(rays)<1.e-10,1.e-10,rays)
        a=(-half-d)[:,None,None]/slope
        b=(half-d)[:,None,None]/slope
        target=np.min([a,b],axis=0).max(axis=0)
        target[target>np.max([a,b],axis=0).min(axis=0)]=np.inf
    else:
        raise ValueError(shape)
    mask=(target<depth)&(target>0)
    depth[mask]=target[mask]
    rgb[mask]=color
    chain=[tcp+[-.45,0.,.4]]*7+[tcp+[-.15,0.,.21],hand,tcp]
    g=dict(depth_m=depth.astype(np.float32),source='DepthLinear', camera_id='/World/T4_RGB_franka_0',
           frame_id=seq, position_m=eye.tolist(), usd_wxyz=usd_q.tolist(), focal_px=384.,
           hand_m=hand.tolist(), hand_wxyz=hand_q.tolist(), tcp_m=tcp.tolist(),
           arm_chain_m=np.array(chain).tolist(), jaw_m=[.04,.04] if pre else [.034,.033])
    check_mount(g)
    return dict(step=seq, rgb=rgb, geometry=g)


from t4_handover import inspect_frame, valid_motion
from t4_object_geometry import evaluate
from t4_source_geometry import valid_inspection


class ObjectGeometryTests(unittest.TestCase):
    def precheck(self, frame, answer=None):
        answer = source_output() if answer is None else answer
        record = inspect_frame(frame['geometry'], frame['rgb'], dict(answer,scope='precondition'))
        self.assertTrue(valid_inspection(record['inspection']),record)
        json.dumps(record,allow_nan=False)
        self.assertEqual('localization' in record,record['state']=='succeeded')
        return record

    def setup_sequence(self, count=3, **kwargs):
        first=make_frame(pre=True,**kwargs)
        fix=self.precheck(first)['localization']
        frames=[make_frame(seq=i+1,travel=rise,**kwargs)
                for i,rise in enumerate((0.,.03,.06,.06)[:count])]
        return frames,fix

    def verify(self,frames,fix,state):
        result=evaluate(frames,fix)
        self.assertEqual(result['state'],state,result)
        json.dumps(result,allow_nan=False)
        self.assertTrue(valid_motion(result,[f['step'] for f in frames]), result)
        return result

    def test_tilted_wrist_source_has_no_map_or_nominal_radius_dependency(self):
        for position,shape,size,angle,color in [
            ((6.,-2.,.64),'box',.025,48.,(140,30,113)),
            ((-.17,.64,1.8),'round',.034,75.,(20,190,30)),
            ((3.,2.,.42),'box',.032,65.,(8,42,112)),
            ((3.,-7.,.1),'round',.046,15.,(124,124,124))]:
            with self.subTest(shape=shape,angle=angle):
                frame=make_frame(position,shape=shape,size=size,tilt=angle,color=color,pre=True,yaw=22.)
                answer=source_output()
                k=size/.035
                answer['object_box']=[.5-.055*k,.5-.075*k,.5+.055*k,.5+.075*k]
                check=self.precheck(frame,answer)
                self.assertEqual(check['state'],'succeeded',check)
                fix=check['localization']
                np.testing.assert_allclose(fix['center_m'],position,atol=.005)
                self.assertAlmostEqual(fix['height_m'],2*size,delta=.004)
                self.assertNotIn('radius_m',fix)

    def test_precheck_rejects_flat_depth_missing_hand_and_center_on_arm(self):
        frame=make_frame(pre=True)
        frame['geometry']['depth_m'].fill(.45)
        self.assertEqual(self.precheck(frame)['state'],'unknown')
        frame=make_frame(pre=True)
        for key in ('hand_m','hand_wxyz','jaw_m','tcp_m','arm_chain_m'):
            altered=dict(frame['geometry'],camera_id='other_wrist')
            del altered[key]
            self.assertEqual(self.precheck(dict(frame,geometry=altered))['state'],'unknown')
        frame['geometry']['arm_chain_m'][0]=[-.64,7.43,1.]
        result=self.precheck(frame)
        self.assertEqual(result['reason'],'source_occluded')
        self.assertGreater(result['inspection']['arm_fraction'],0.)
        self.assertTrue(result['need_motion'])

    def test_ambiguous_and_missing_depth_both_request_a_new_view(self):
        frame=make_frame(pre=True)
        answer=source_output()
        answer.pop('object_xy')
        answer.pop('object_box')
        answer.update(visual='unknown',target='uncertain')
        check=self.precheck(frame,answer)
        self.assertEqual(check['reason'],'source_inconclusive')
        self.assertTrue(check['need_motion'])
        frame['geometry']['depth_m'].fill(np.nan)
        self.assertTrue(self.precheck(frame)['need_motion'])

    def test_region_and_calibration_veto(self):
        frame=make_frame(pre=True)
        check=self.precheck(frame,dict(source_output(),source_box=[.49,.48,.6,.63]))
        self.assertEqual(check['reason'],'source_box_misaligned')
        frame['geometry']['position_m'][0]+=.1
        self.assertEqual(self.precheck(frame)['state'],'unknown')

    def test_held_box_and_curved_object_at_unrelated_coordinates(self):
        for position,shape,color in [((.4,-1.,.7),'box',(16,113,191)),
                                     ((-6.9,8.,2.7),'round',(183,132,11))]:
            frames,fix=self.setup_sequence(shape=shape,position=position,color=color)
            record=self.verify(frames,fix,'succeeded')
            self.assertAlmostEqual(record['measurements'][-1]['rise_m'],.06,places=3)
            record['measurements'][-1]['rise_m']=.4
            self.assertFalse(valid_motion(record,[1,2,3]))

    def test_extra_lift_and_fourth_passive_frame(self):
        frames,fix=self.setup_sequence(count=4)
        self.verify(frames,fix,'succeeded')
        frames[-1]=make_frame(travel=.094,seq=4)
        self.verify(frames,fix,'succeeded')
        frames[-1]=make_frame(travel=.06,seq=4,shift=.03)
        self.verify(frames,fix,'succeeded')

    def test_static_and_drop_have_terminal_visual_measurements(self):
        frames,fix=self.setup_sequence()
        frames[-1]=make_frame(travel=.06,held=False,seq=3)
        self.assertEqual(self.verify(frames,fix,'failed')['reason'],'returned_to_support')
        frames[1]=make_frame(travel=.03,held=False,seq=2)
        self.assertEqual(self.verify(frames,fix,'failed')['reason'],'remained_on_support')

    def test_only_active_view_can_replace_hidden_lift_end(self):
        frames,fix=self.setup_sequence(count=4)
        frames[2]['rgb'][:]=[24,157,84]
        self.assertEqual(self.verify(frames[:3],fix,'unknown')['reason'],'missing_surface')
        self.verify(frames,fix,'unknown')
        frames[-1]=make_frame(travel=.09,seq=4)
        record=self.verify(frames,fix,'succeeded')
        self.assertEqual(record['skipped']['step'],3)
        self.assertEqual(record['skipped']['reason'],'missing_surface')
        self.assertEqual([v['step'] for v in record['measurements']],[1,2,4])
        record['skipped']['camera_travel_m']=.001
        self.assertFalse(valid_motion(record,[1,2,3,4]))
        frames[2]=make_frame(travel=.06,seq=3,held=False)
        # A measured drop cannot be replaced, even by a positive final frame.
        self.verify(frames,fix,'unknown')

    def test_active_view_recovers_missing_support_not_missing_baseline(self):
        frames,fix=self.setup_sequence(count=4)
        frames[-1]=make_frame(travel=.09,seq=4)
        covered=frames[2]
        covered['geometry']['depth_m'][covered['rgb'][:,:,0]!=174]=.12
        self.assertEqual(self.verify(frames[:3],fix,'unknown')['reason'],'missing_support')
        self.assertEqual(self.verify(frames,fix,'succeeded')['skipped']['reason'],'missing_support')
        frames[1]['rgb'][:]=[24,157,84]
        self.verify(frames,fix,'unknown')

    def test_missing_target_has_no_inferred_center(self):
        frames,fix=self.setup_sequence()
        frames[-1]['rgb'][:]=[24,157,84]
        self.assertEqual(self.verify(frames,fix,'unknown')['reason'],'missing_surface')
        frames[-1]=make_frame(travel=.06,seq=3)
        frames[-1]['geometry']['depth_m'].fill(np.nan)
        self.verify(frames,fix,'unknown')

    def test_held_region_covered_by_proprioception_fails_closed(self):
        frames,fix=self.setup_sequence()
        frames[2]['geometry']['arm_chain_m'][0]=[-.64,7.43,1.06]
        result=self.verify(frames,fix,'unknown')
        self.assertNotEqual(result['reason'],'follows_wrist_above_support')

    def test_repeated_pixels_wrong_stamp_and_static_wrist_fail_closed(self):
        frames,fix=self.setup_sequence()
        frames[2]['geometry']['depth_m']=frames[1]['geometry']['depth_m'].copy()
        frames[2]['rgb']=frames[1]['rgb'].copy()
        self.assertEqual(self.verify(frames,fix,'unknown')['reason'],'stale_observation')
        frames[2]=make_frame(travel=.06,seq=2)
        record=evaluate(frames,fix)
        self.assertEqual((record['state'],record['reason']),('unknown','invalid_sequence'))
        self.assertFalse(valid_motion(record,[1,2,2]))
        frames[2]=make_frame(travel=.06,seq=3)
        frames[2]['geometry']['camera_id']='different'
        self.assertEqual(self.verify(frames,fix,'unknown')['reason'],'inconsistent_camera')
