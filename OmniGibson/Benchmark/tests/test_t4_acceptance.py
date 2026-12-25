"""v2.8 decisions are independent of archived truth, text and optical flow."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE)]
from t4_acceptance import steady
from t4_contract import V28 as VERSION, PICKS, readings
from t4_fusion import resolve, inspection_needed
from test_t4_fusion26 import trajectory, response, confirmed


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.track=trajectory()
        self.first=dict(self.track, measurements=self.track['measurements'][:3])

    def decision(self, answer, retry=None, *, flow=None, final=None, encoder=None):
        both=[]
        for agent,skill,jaw in (('aliengo_0',PICKS[0],[-.74]),('franka_0',PICKS[1],[.033,.034])):
            lift=readings(agent,jaw)
            packet=dict(version=VERSION,agent=agent,skill=skill,feedback=dict(after=lift))
            a=dict(output=answer,roles=['before','k3','k6' if retry else 'after'],
                   lift_trace={},settled_encoder=encoder or lift,geometry=self.first)
            attempts=[a]
            if retry:
                a['settled_geometry']=self.track
                attempts.append(dict(output=retry,roles=['before','k3','after'],geometry=final or self.track))
            else:
                a['terminal_geometry']=final or self.track
            if flow is not None:
                a['flow']=deepcopy(flow)
                attempts[-1]['terminal_flow']=deepcopy(flow)
            both.append(resolve(packet,lift,attempts))
        self.assertEqual(*both)
        return both[0]

    def test_hold_requires_consecutive_stationary_poses(self):
        rows=[dict(step=i,position_m=[.4,.2,.7],usd_wxyz=[(-1.)**i,0.,0.,0.]) for i in range(7,10)]
        self.assertTrue(steady(rows,9))
        self.assertFalse(steady(rows[:-1],9))
        self.assertFalse(steady(rows,10))
        for changes in (dict(step=7),dict(position_m=[.41,.2,.7]),
                        dict(usd_wxyz=[0.,0.,1.,0.]),dict(position_m=[float('nan')]*3)):
            self.assertFalse(steady([rows[0],dict(rows[1],**changes),rows[2]],9))

    def test_v24_motion_complement_preserves_identity_gate(self):
        self.assertEqual(self.decision(response('unknown'))['path'],'measured_motion')
        for change in (dict(between_fingers='unknown'),dict(occlusion='severe'),dict(slipping='unknown')):
            self.assertNotEqual(self.decision(response('unknown',**change))['state'],'succeeded')

    def test_prose_or_flow_alone_never_changes_decision_or_supplement(self):
        for answer,retry in ((confirmed(),None),(response(),None),(response(),confirmed()),
                             (response('unknown'),None),(response(slipping='yes'),confirmed())):
            expected=self.decision(answer,retry)
            for flow in ('broken',{},dict(state='failed'),dict(state='succeeded'),dict(state='unknown')):
                self.assertEqual(expected,self.decision(dict(answer,reason='unrelated prose'),retry,flow=flow))

    def test_lift_only_cannot_request_an_inspection(self):
        p=dict(version=VERSION,agent='aliengo_0',skill=PICKS[0])
        lift=readings(p['agent'],[-.74])
        for flow in (None,dict(state='failed'),dict(state='succeeded')):
            self.assertFalse(inspection_needed(p,lift,response(),self.first,flow=flow))
            self.assertTrue(inspection_needed(p,lift,response(),self.first,flow=flow,
                                              settled=self.track,encoder=lift))

    def test_conflict_requires_explicit_fresh_correction(self):
        denial=response('no','failed',between_fingers='no')
        first=self.decision(denial)
        self.assertTrue(first['review']['requested'])
        self.assertEqual(first['state'],'unknown')
        self.assertEqual(self.decision(denial,confirmed())['path'],'reobserved_motion')
        for answer in (response('unknown'),denial,response(slipping='yes')):
            self.assertEqual(self.decision(denial,answer)['state'],'unknown')
        gap=response('unknown',separates_from_table='no')
        self.assertEqual(self.decision(gap,confirmed())['state'],'unknown')
        self.assertEqual(self.decision(gap,response('yes','succeeded',separates_from_table='yes'))['state'],
                         'succeeded')

    def test_loss_and_insufficient_depth_block_transport(self):
        for out in (response(slipping='yes'),dict(scope='skill_outcome',reason='model_error',visual='unknown')):
            self.assertFalse(self.decision(out)['review']['requested'])
            self.assertEqual(self.decision(out,confirmed())['state'],'unknown')
        for state in ('failed','unknown'):
            contrary=dict(state=state,reason='no_surface')
            self.assertEqual(self.decision(confirmed(),final=contrary)['state'],'unknown')
            self.assertEqual(self.decision(response(),confirmed(),final=contrary)['state'],'unknown')

    def test_missing_encoder_and_stale_result_cannot_pass(self):
        for agent,skill,jaw in (('aliengo_0',PICKS[0],[-.74]),('franka_0',PICKS[1],[.033,.034])):
            lift=readings(agent,jaw)
            a=dict(output=confirmed(),roles=['before','k3','after'],lift_trace={},settled_encoder=lift,
                   geometry=self.first,terminal_geometry=self.track)
            for after in (None,readings(agent,[v*.6 for v in jaw])):
                p=dict(version=VERSION,agent=agent,skill=skill,feedback=dict(after=after))
                self.assertEqual(resolve(p,lift,[a])['state'],'unknown')

    def test_optical_backend_exception_is_diagnostic(self):
        from t4_cycle import relative
        notes=[]
        with patch('t4_relative_motion.measure_motion',side_effect=OSError('unavailable')):
            record=relative([dict(step=1),dict(step=2)],{},lambda where,exc:notes.append(where))
        self.assertEqual(record['reason'],'flow_unavailable')
        self.assertEqual(notes,['relative_motion'])


if __name__=='__main__':
    unittest.main()
