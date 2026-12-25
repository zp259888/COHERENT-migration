"""Acceptance requires independent, consistent wrist observations on both arms."""
import unittest
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
from t4_contract import VERSION, PICKS, readings
from t4_cycle import stable_view
from t4_fusion import resolve
from t4_support import unavailable
from test_t4_fusion26 import trajectory


def answer(visual='succeeded',**facts):
    obs=dict(target_identity='yes',between_fingers='yes',occlusion='partial',
             slipping='no',support_view='obscured')
    obs.update(facts)
    return dict(scope='skill_outcome',visual=visual,reason='Visible evidence only',observations=obs)


def exposed():
    return dict(unavailable([11,23]),state='exposed',reason='support_revealed',
                before_fraction=.1,after_fraction=.45,revealed_fraction=.35,samples=73,
                valid_fraction=.95,reference_fraction=.9,texture_correlation=.85)


class WristDecisionTests(unittest.TestCase):
    def decide(self,output,retry=None,support=None,track=None,**kw):
        both=[]
        for agent,skill,jaw in (('aliengo_0',PICKS[0],[-.74]),('franka_0',PICKS[1],[.033,.034])):
            lift=readings(agent,jaw)
            packet=dict(version=VERSION,agent=agent,skill=skill,feedback=dict(after=lift))
            support=support or unavailable([11,23],'missing_plane')
            first=trajectory()
            first['measurements'].pop()
            a=dict(output=output,geometry=first,settled_encoder=lift,lift_trace={},
                   roles=['before','k3','k6' if retry else 'after'],support=support)
            attempts=[a]
            if retry:
                a.update(settled_geometry=trajectory(),image_stable=True)
                attempts.append(dict(output=retry,geometry=track or trajectory(),
                                     roles=['before','k3','after'],terminal_support=support))
            else:
                a.update(terminal_geometry=track or trajectory())
            a.update(kw)
            both.append(resolve(packet,lift,attempts))
        self.assertEqual(*both)
        return both[0]

    def test_direct_retention_needs_no_inferred_motion_from_vlm(self):
        clear=self.decide(answer())
        self.assertEqual(clear['path'],'visual_and_depth')
        self.assertEqual(clear,self.decide(answer(),flow=dict(state='failed'),terminal_flow=None))
        self.assertEqual(clear['separation']['source_vacated'],'unknown')
        self.assertEqual(self.decide(answer(),settled_encoder=None)['state'],'unknown')

    def test_registration_and_step_binding(self):
        weak=answer('unknown')
        for patch in (None,dict(exposed(),steps=[11,22]),dict(exposed(),texture_correlation=0.),
                      dict(exposed(),valid_fraction=.4),dict(exposed(),offset_m=.02)):
            self.assertTrue(self.decide(weak,support=patch)['review']['requested'])
        self.assertEqual(self.decide(weak,support=exposed())['path'],'measured_motion')
        self.assertEqual(self.decide(answer('unknown',support_view='gap'))['path'],'measured_motion')

    def test_exposure_never_supplies_identity_or_explains_loss(self):
        for facts in (dict(target_identity='unknown'),dict(target_identity='no'),
                      dict(between_fingers='unknown'),dict(between_fingers='no'),
                      dict(occlusion='severe'),dict(slipping='yes'),dict(slipping='unknown')):
            result=self.decide(answer('unknown',**facts),support=exposed())
            self.assertEqual(result['state'],'unknown')
        bad=dict(visual='unknown',scope='skill_outcome',reason='model_error')
        self.assertEqual(self.decide(bad,support=exposed())['reason'],'model_error')

    def test_no_retry_can_override_a_static_witness(self):
        failure=deepcopy(trajectory())
        failure['measurements'][1].update(held_fraction=0.,static_fraction=1.,static_error_m=0.)
        for kwargs in (dict(witness_geometry=failure),dict(lift_trace={'kl1':failure}),
                       dict(track=failure)):
            result=self.decide(answer(),support=exposed(),**kwargs)
            self.assertEqual(result['state'],'unknown')
            self.assertFalse(result['review']['requested'])

    def test_direct_same_site_requires_a_new_correction(self):
        same=answer('unknown',support_view='same_site')
        self.assertEqual(self.decide(same,answer())['state'],'unknown')
        self.assertEqual(self.decide(same,same,exposed())['state'],'unknown')
        self.assertEqual(self.decide(same,answer(),exposed())['path'],'reobserved_motion')
        gap=answer(support_view='gap')
        self.assertEqual(self.decide(same,gap)['path'],'reobserved_motion')
        self.assertEqual(self.decide(same,gap,image_stable=False)['state'],'unknown')
        diag=self.decide(same,gap,exposed(),capture_only=True)
        self.assertEqual(diag['state'],'unknown')
        self.assertEqual(diag['reason'],'observation_velocity_disagreement')

    def test_three_fresh_stable_rgbd_exposures_required(self):
        def quiet():
            return [dict(step=i,rgb=np.zeros((20,20,3),dtype=np.uint8),
                         geometry=dict(camera_id='wrist',frame_id=100+i,depth_m=np.ones((20,20)),
                                       position_m=[0.,0.,0.],usd_wxyz=[1.,0.,0.,0.])) for i in range(3)]
        self.assertTrue(stable_view(quiet()))
        for bad in (dict(frame_id=100),dict(usd_wxyz=[0.,0.,1.,0.]),dict(camera_id='other'),
                    dict(position_m=[0.,.02,0.]),dict(depth_m=np.full((20,20),np.nan)),
                    dict(depth_m=np.full((20,20),.98))):
            frames=quiet()
            frames[1]['geometry'].update(bad)
            self.assertFalse(stable_view(frames))
        frames=quiet()
        frames[1]['rgb'][:]=255
        self.assertFalse(stable_view(frames))


if __name__=='__main__':
    unittest.main()
