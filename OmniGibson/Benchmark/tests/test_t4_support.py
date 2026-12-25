"""Two-arm support reappearance and bounded inspection proposal tests."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE)]
from test_t4_relative_motion import scene
from t4_inspection import inspection_moves, _project
from t4_support import (assess, matches_support, support_plane, support_grid,
                        valid_support, unavailable)
from t4_tracking import _Image


class SupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames,cls.fix=scene()

    def check(self,a,b,fix,state):
        result=assess(a,b,fix)
        self.assertEqual(result['state'],state,result)
        steps=[f['step'] if f else None for f in (a,b)]
        self.assertTrue(valid_support(result,steps),result)
        encoded=json.loads(json.dumps(result,allow_nan=False))
        self.assertTrue(matches_support(encoded,result))
        return result

    def test_pose_size_material_and_both_wrists(self):
        for panda,args in ((False,dict(position=(2.,.7,.46),tilt=35.,size=.030,color=(63,114,193))),
                           (True,dict(position=(-3.,.45,.83),shape='box',size=.035,color=(110,90,77),yaw=57.))):
            with self.subTest(panda=panda):
                frames,fix=scene(panda=panda,**args)
                with patch.dict(sys.modules,{'cv2':None}):
                    record=self.check(frames[0],frames[-1],fix,'exposed')
                self.assertGreater(record['after_fraction'],record['before_fraction'])
                self.assertGreater(record['samples'],24)

    def test_tilted_reference_fit_and_rigid_change_of_frame(self):
        frames,fix=scene(panda=False)
        turn=Rotation.from_euler('x',13,degrees=True)
        center=np.asarray(fix['center_m'])
        for f in frames:
            g=f['geometry']
            g['position_m']=(center+turn.apply(g['position_m']-center)).tolist()
            q=turn*Rotation.from_quat(np.roll(g['usd_wxyz'],-1))
            g['usd_wxyz']=np.roll(q.as_quat(),1).tolist()
        fix['support_m']=center[2]-.5*fix['height_m']/turn.as_matrix()[2,2]
        view=_Image(frames[0]['geometry'],frames[0]['rgb'])
        _,normal,_=support_plane(view,fix)
        np.testing.assert_allclose(normal,turn.apply([0.,0.,1.]),atol=.002)
        self.check(frames[0],frames[-1],fix,'exposed')

    def test_item_left_behind_and_moved_or_unregistered_support(self):
        frames,fix=scene(anchors=(True,False,False))
        record=self.check(frames[0],frames[-1],fix,'unknown')
        self.assertGreater(record['static_fraction'],.5)
        for change in ('vertical','lateral','blank','missing'):
            with self.subTest(change=change):
                a=self.frames[0]
                b=deepcopy(self.frames[-1])
                if change=='vertical':
                    b['geometry']['depth_m']+=.022
                if change=='lateral':
                    b['rgb']=np.roll(b['rgb'],11,axis=1)
                if change=='blank':
                    b['rgb'][:]=117
                if change=='missing':
                    b['geometry']['depth_m'][:]=np.nan
                self.check(a,b,self.fix,'unknown')

    def test_holes_and_nearer_occluders_do_not_reveal_a_surface(self):
        a=self.frames[0]
        for depth in (np.nan, .018, 1.75):
            with self.subTest(depth=depth):
                b=deepcopy(self.frames[-1])
                view=_Image(b['geometry'],b['rgb'])
                start=_Image(a['geometry'],a['rgb'])
                core,_=support_grid(support_plane(start,self.fix),self.fix['span_m'])
                uv,visible=_project(view,core,np.zeros(3))
                x,y=np.rint(uv[visible]).astype(int).T
                b['geometry']['depth_m'][y,x]=depth
                m=self.check(a,b,self.fix,'unknown')
                self.assertEqual(m['samples'],0)

    def test_incomplete_or_reused_inputs_cannot_authorize_a_change(self):
        a=self.frames[0]
        self.assertEqual(self.check(a,None,self.fix,'unknown'),unavailable([a['step'],None]))
        for mode in ('older','duplicate','unpaired','mount','bad_fix'):
            b=deepcopy(self.frames[-1])
            fix=deepcopy(self.fix)
            if mode=='older':
                b['geometry']['frame_id']=a['geometry']['frame_id']
            if mode=='duplicate':
                b['rgb']=a['rgb']
                b['geometry']['depth_m']=a['geometry']['depth_m']
            if mode=='unpaired':
                b['geometry']['depth_m']=b['geometry']['depth_m'][1:]
            if mode=='mount':
                b['geometry']['camera_id']='other'
            if mode=='bad_fix':
                del fix['center_m']
            self.check(a,b,fix,'unknown')

    def test_host_detects_stale_or_edited_measurements(self):
        m=self.check(self.frames[0],self.frames[-1],self.fix,'exposed')
        for corrupt in (dict(samples=-1),dict(static_fraction=.9),dict(steps=[1,4]),
                        dict(texture_correlation=0.),dict(reason='other'),dict(flow='yes'),
                        dict(reference_fraction=float('nan')),dict(valid_fraction=True),
                        dict(offset_m=1.),dict(revealed_fraction=.001)):
            self.assertFalse(valid_support(dict(m,**corrupt),[1,3]))
        self.assertFalse(matches_support(m,dict(m,reference_fraction=.6)))
        self.assertTrue(matches_support(m,dict(m,offset_m=m['offset_m']+1.e-7)))

    def test_depth_only_rank_preserves_safety_corridor_and_changes_with_yaw(self):
        rotations=[]
        for angle in (0.,90.):
            frames,fix=scene(yaw=angle)
            b=frames[-1]
            u=np.array([0.,0.,1.])
            flat=np.full_like(b['rgb'],127)
            with patch.dict(sys.modules,{'cv2':None}):
                moves=inspection_moves(b['geometry'],u,.034,(flat,fix))
            self.assertIn(len(moves),(2,3))
            np.testing.assert_allclose(moves[-1],.034*u)
            for move in moves:
                self.assertAlmostEqual(move[2],.034)
                self.assertLessEqual(np.linalg.norm(move[:2]),.004001)
            rotations.append(moves[0])
            bad=dict(b['geometry'],depth_m=np.full_like(b['geometry']['depth_m'],np.nan))
            self.assertEqual(len(inspection_moves(bad,u,.034,(flat,fix))),1)
        self.assertAlmostEqual(float(rotations[0][:2].dot(rotations[1][:2])),0.,places=8)


if __name__=='__main__':
    unittest.main()
