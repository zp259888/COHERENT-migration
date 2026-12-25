"""Safety checks on both arms using sensor-only records, no simulator."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from t4_contract import V27 as VERSION, V26, PICKS, readings
from t4_review_policy import review_plan, needs_context
from t4_fusion import inspection_needed, resolve, round_gate
from test_t4_fusion26 import trajectory, response, confirmed


def optical(rows):
    metrics = []
    for row in rows[1:]:
        shift = row['rise_m'] * 500.
        metrics.append(dict(step=row['step'], targets=80, background=100, tracked=70,
                            held=70, stationary=0, reference=80, baseline_m=row['rise_m'],
                            parallax_px=shift, reference_px=shift, reference_error_px=.2,
                            target_px=.45))
    return dict(state='succeeded', reason='moves_with_wrist', measurements=metrics,
                steps=[x['step'] for x in rows])


def dispute(reason='物体始终留在桌面上，缺乏可靠参照。'):
    return response('unknown', separates_from_table='no', reason=reason)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.use_arm(0)
        self.end = trajectory()
        self.start = dict(self.end,measurements=deepcopy(self.end['measurements'][:3]))
        self.flow = optical(self.start['measurements'])

    def use_arm(self, index):
        name, pos = [('aliengo_0',[-.76]), ('franka_0',[.028,.028])][index]
        self.lift = readings(name,pos)
        self.packet = dict(version=VERSION, agent=name, skill=PICKS[index],
                           feedback=dict(after=deepcopy(self.lift)))

    def plan(self, out, **kwargs):
        kwargs.setdefault('flow', self.flow)
        return review_plan(self.packet, self.lift, out, self.start, **kwargs)

    def votes(self, answer, context=None, second=None):
        def vote(out, roles, geo, first):
            return dict(output=out, roles=roles, geometry=geo, reason=out['reason'],
                        **round_gate(self.packet,self.lift,out,geo,first))
        first=vote(answer,['k2','k3','k5'],self.start,True)
        first['flow']=deepcopy(self.flow)
        if context:
            first['motion_context']=context
        latest=optical(self.end['measurements'])
        if second is None:
            return [dict(first,terminal_geometry=self.end,terminal_flow=latest)]
        return [first,dict(vote(second,['k2','k4','after'],self.end,False),terminal_flow=latest)]

    def decide(self, rows):
        original=deepcopy(rows)
        value=resolve(self.packet,self.lift,rows)
        self.assertEqual(original,rows)
        return value

    def test_equivalent_phrases_and_no_reference_keep_review_on_both_arms(self):
        for index in (0,1):
            self.use_arm(index)
            for text in ('目标始终留在桌面上。','目标自始至终留在桌面上。','仍在原处。','不可判定。',
                         'No reference is visible.', 'Still on the table.'):
                out=dispute(text)
                plan=self.plan(out)
                self.assertTrue(plan['semantic_geometry_conflict'])
                self.assertTrue(plan['requested'])
                self.assertTrue(needs_context(['k2','k3','k5'],plan))
                self.assertFalse(needs_context(['k3','k4','k5'],plan))
                self.assertEqual(self.decide(self.votes(out,confirmed()))['reason'],
                                 'inspection_incomplete')
                self.assertEqual(self.decide(self.votes(out,confirmed(),confirmed()))['path'],
                                 'reobserved_motion')

    def test_old_rule_replays_unchanged(self):
        for version, expected in ((V26,False),(VERSION,True)):
            packet=dict(self.packet,version=version)
            self.assertIs(inspection_needed(packet,self.lift,dispute(),self.start,
                                            flow=self.flow),expected)

    def test_prose_only_is_advisory_and_cannot_suppress_review(self):
        out=response('yes','succeeded',reason='目标仍在原处。')
        plan=self.plan(out)
        self.assertTrue(plan['requested'] and plan['prose_alert'])
        self.assertFalse(plan['motion_conflict'])
        self.assertEqual(self.decide(self.votes(out,confirmed(),confirmed()))['state'],'succeeded')
        self.assertTrue(self.plan(response('unknown',reason='仍在原支撑面。'))['requested'])

    def test_prose_never_cancels_an_otherwise_available_view(self):
        for reason in ('夹指附近的目标不够清晰。','无法辨认目标。','目标仍在桌面上。'):
            view=response('unknown', reason=reason, between_fingers='unknown')
            self.assertTrue(self.plan(view)['requested'])
            self.assertEqual(self.decide(self.votes(view))['path'],'blocked')
        loss=response('unknown',reason='看不到目标。',slipping='yes')
        self.assertFalse(self.plan(loss)['requested'])

    def test_reobserved_motion_can_be_clear_even_if_the_gap_is_not(self):
        end=response('yes',reason='同一目标保持随动，底部间隙不可见。')
        result=self.decide(self.votes(dispute(),confirmed(),end))
        self.assertEqual(result['state'],'succeeded')
        self.assertEqual(result['separation']['visible_gap'],'unknown')

    def test_unknown_gap_preserved_and_motion_can_be_measured_after_real_review(self):
        vote=response('unknown',reason='同一物体在夹指之间，支撑面局部不可见。')
        result=self.decide(self.votes(dispute(),dispute(),vote))
        self.assertEqual(result['state'],'succeeded')
        self.assertEqual(result['separation']['visible_gap'],'unknown')
        self.assertEqual(result['separation']['relative_motion'],'yes')
        self.assertEqual(result['separation']['source_vacated'],'partial')

    def test_apparent_support_change_and_insufficient_new_motion_block(self):
        for mode in ('flat','rays','noise','unregistered'):
            self.setUp()
            end=self.end['measurements'][-1]
            if mode=='flat':
                end.update(wrist_rise_m=.0485,rise_m=.0485,static_error_m=.0485)
            if mode=='rays':
                end.update(free_fraction=.11,occluded_fraction=.89)
            if mode=='noise':
                end.update(table_z_m=.64)
            votes=self.votes(dispute(),confirmed(),confirmed())
            if mode=='unregistered':
                votes[-1]['terminal_flow']['measurements'][0]['target_px']=1.
            self.assertEqual(self.decide(votes)['path'],'blocked',mode)

    def test_negative_signals_are_not_overwritten(self):
        for out in (dispute(),response('no'),response('unknown',slipping='yes'),
                    response('unknown',between_fingers='no'),response('unknown',occlusion='severe'),
                    response('unknown',between_fingers='unknown')):
            self.assertEqual(self.decide(self.votes(dispute(),confirmed(),out))['path'],'blocked')
        for cause in ('identity','slip','invalid'):
            context=(dict(visual='unknown',reason='model_error',scope='skill_outcome')
                     if cause=='invalid' else response('unknown',**(
                         {'slipping':'yes'} if cause=='slip' else {'between_fingers':'no'})))
            self.assertFalse(self.plan(dispute(),context=context)['requested'])
            self.assertEqual(self.decide(self.votes(dispute(),context,confirmed()))['path'],'blocked')

    def test_sensor_contradictions_and_moving_jaws(self):
        self.assertFalse(self.plan(dispute(),flow={'state':'failed'})['requested'])
        self.assertFalse(self.plan(dispute(),witness={'state':'failed'})['requested'])
        self.assertFalse(self.plan(dispute(),trace={'kl00':{'state':'failed'}})['requested'])
        for index,after in ((0,[-.3]),(1,[.02,.028])):
            self.use_arm(index)
            self.packet['feedback']['after']['positions']=after
            self.assertEqual(self.decide(self.votes(dispute(),confirmed(),confirmed()))['reason'],
                             'inconsistent_encoder')

    def test_no_gain_from_missing_flow_or_repeated_readings(self):
        for case in ('context','flow','stale','no_view'):
            votes=self.votes(dispute(),confirmed(),confirmed())
            if case=='flow':
                votes[-1]['terminal_flow']['state']='unknown'
            elif case=='context':
                del votes[0]['motion_context']
            elif case=='stale':
                votes[-1]['roles']=['k3','k4','k5']
            else:
                votes=self.votes(dispute(),confirmed())
            self.assertEqual(self.decide(votes)['path'],'blocked')

    def test_no_future_feedback_needed_to_issue_a_review(self):
        original=self.plan(dispute())
        del self.packet['feedback']
        self.assertEqual(self.plan(dispute()),original)


if __name__ == '__main__':
    unittest.main()
