"""Two-arm sensor arbitration, independent of the simulator and VLM service."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t4_contract import PICKS, readings, V26
from t4_fusion import inspection_needed, legacy_motion_conflict as motion_conflict, resolve, round_gate
from t4_tracking_audit import strong_track


def trajectory():
    """A valid surface trajectory with a distinct observation after lifting."""
    samples = []
    for i, rise in enumerate((0., .023, .048, .079)):
        samples.append(dict(step=11 + 4*i, samples=100, table_z_m=.6, rise_m=rise,
                            wrist_rise_m=rise, drift_m=0., static_error_m=rise, rms_m=0.,
                            held_fraction=1., static_fraction=float(i == 0),
                            occluded_fraction=0., free_fraction=float(i > 0)))
    return dict(state='succeeded', reason='follows_wrist_above_support', measurements=samples)


def response(follows='no', visual='unknown', reason=None, **facts):
    observed = dict(between_fingers='yes', slipping='no', follows_gripper=follows,
                    separates_from_table='unknown', occlusion='partial')
    observed.update(facts)
    return dict(scope='skill_outcome', visual=visual, observations=observed, reason=reason or
                ('同一物体随夹指运动，末帧仍在两指间。' if follows == 'yes' else
                 '夹指间目标未滑脱，但相对支撑面未见随动，无法确认抓取成功或夹空失败。'))


def confirmed():
    return response('yes', 'succeeded')


class ArbitrationTests(unittest.TestCase):
    def setUp(self):
        self.packet_for('aliengo_0', PICKS[0], [-.8])
        self.end = trajectory()
        self.start = dict(self.end, measurements=deepcopy(self.end['measurements'][:3]))
        self.assertTrue(strong_track(self.start))
        self.assertTrue(strong_track(self.end))
        self.flow = dict(state='succeeded')

    def packet_for(self, agent, skill, positions):
        self.lift = readings(agent, positions)
        self.packet = dict(version=V26, agent=agent, skill=skill, feedback=dict(after=deepcopy(self.lift)))

    def inspect(self, out, **kw):
        kw.setdefault('flow', self.flow)
        return inspection_needed(self.packet, self.lift, out, self.start, **kw)

    def votes(self, first, last=None):
        def attempt(out, track, roles, primary):
            return dict(output=out, visual=out['visual'], reason=out['reason'],
                        geometry=track, roles=roles,
                        **round_gate(self.packet, self.lift, out, track, primary))
        first = attempt(first, self.start, ['k3','k4','k5'], True)
        first['flow'] = self.flow.copy()
        records = [first]
        if last is None:
            first['terminal_geometry'] = self.end
        else:
            records.append(attempt(last, self.end, ['k2','k4','after'], False))
        records[-1]['terminal_flow'] = self.flow.copy()
        return records

    def fuse(self, votes):
        original = deepcopy(votes)
        result = resolve(self.packet, self.lift, votes)
        self.assertEqual(original, votes, 'Arbitration must not rewrite a previous answer')
        return result

    def blocked(self, votes):
        self.assertEqual(self.fuse(votes)['path'], 'blocked')

    def test_single_motion_denial_requests_new_evidence_on_both_arms(self):
        for agent, skill, enc in [('aliengo_0', PICKS[0], [-.8]),
                                  ('franka_0', PICKS[1], [.029,.030])]:
            with self.subTest(agent=agent):
                self.packet_for(agent, skill, enc)
                self.assertTrue(motion_conflict(response()))
                self.assertTrue(self.inspect(response()))
                solo = self.fuse(self.votes(response()))
                self.assertEqual((solo['state'], solo['reason']), ('unknown', 'inspection_incomplete'))
                both = self.fuse(self.votes(response(), confirmed()))
                self.assertEqual((both['state'], both['reason'], both['path']),
                                 ('succeeded', 'motion_conflict_resolved', 'reobserved_motion'))

    def test_conflict_recovery_needs_fresh_affirmative_visual(self):
        for last in (response(), response('unknown'), response('yes'),
                     response('yes', between_fingers='unknown'), response(slipping='yes'),
                     response('yes', occlusion='severe'), response(reason='model_error')):
            with self.subTest(last=last):
                self.blocked(self.votes(response(), last))
        votes = self.votes(response(), confirmed())
        votes[-1]['roles'] = votes[0]['roles']
        self.blocked(votes)

    def test_strong_motion_never_reverses_critical_negatives(self):
        examples = [response(**{key: value}) for key, value in (
            ('between_fingers','unknown'), ('between_fingers','no'), ('slipping','unknown'),
            ('slipping','yes'), ('occlusion','severe'), ('occlusion','unknown'),
            ('separates_from_table','no'))]
        examples.extend(dict(response(), reported_visual=state) for state in ('failed','succeeded'))
        examples.extend(response(reason=phrase) for phrase in
                        ('目标已滑脱', '目标仍在原处', '不是同一目标', '夹空', 'model_error'))
        for first in examples:
            with self.subTest(first=first):
                self.assertFalse(self.inspect(first))
                self.blocked(self.votes(first, confirmed()))

    def test_isolated_separation_denial_needs_visible_correction(self):
        first=response('yes',separates_from_table='no',reason='相对夹爪稳定，间隙不清。')
        self.assertTrue(self.inspect(first))
        self.blocked(self.votes(first))
        self.blocked(self.votes(first,confirmed()))
        final=response('yes','succeeded',separates_from_table='yes')
        self.assertEqual(self.fuse(self.votes(first,final))['path'],'reobserved_motion')
        self.assertFalse(self.inspect(response('no',separates_from_table='no')))

    def test_explicit_static_evidence_not_erasable_by_newer_success(self):
        for reason in ('目标仍在桌面', '目标已滑脱', 'wrong object'):
            out = response('unknown', reason=reason)
            self.assertFalse(self.inspect(out))
            self.blocked(self.votes(out, confirmed()))
        trace = {'kl00': deepcopy(self.start)}
        trace['kl00']['measurements'][1].update(static_fraction=.9, held_fraction=.1,
                                               static_error_m=0.)
        for key, value in [('lift_trace', trace), ('witness_geometry', trace['kl00'])]:
            votes = self.votes(response(), confirmed())
            votes[0][key] = value
            self.blocked(votes)
        self.assertFalse(self.inspect(response(), trace=trace))
        self.assertFalse(self.inspect(response(), witness=trace['kl00']))

    def test_invisibility_alone_can_seek_evidence_but_cannot_resolve_denial(self):
        missing = response('unknown', reason='遮挡，看不到目标。', between_fingers='unknown',
                           slipping='unknown', occlusion='severe')
        self.assertTrue(self.inspect(missing))
        self.blocked(self.votes(missing))
        self.blocked(self.votes(response(), missing))
        self.assertFalse(self.inspect(response(reason='看不到目标，无法确认。')))
        self.assertTrue(self.inspect(response(reason='物体未随动。')))

    def test_optical_counterevidence_overrides_motion_and_apparent_success(self):
        for first, last in [(response(), confirmed()), (confirmed(), None),
                            (response('unknown'), None)]:
            self.assertFalse(self.inspect(first, flow={'state':'failed'}))
            for index,key in [(0,'flow'), (-1,'terminal_flow')]:
                votes = self.votes(first, last)
                votes[index][key] = {'state':'failed'}
                self.assertEqual(self.fuse(votes)['reason'], 'contrary_flow')

    def test_sparse_texture_can_trigger_motion_but_cannot_resolve_conflict(self):
        self.flow = {'state':'unknown'}
        self.assertTrue(self.inspect(response()))
        votes = self.votes(response(), confirmed())
        self.assertEqual(self.fuse(votes)['reason'], 'motion_conflict_unresolved')
        votes[1]['terminal_flow'] = {'state':'succeeded'}
        self.assertEqual(self.fuse(votes)['state'], 'succeeded')
        del votes[1]['terminal_flow']
        self.blocked(votes)
        # Texture-poor scenes still have the established non-conflict paths.
        self.assertEqual(self.fuse(self.votes(confirmed()))['path'], 'visual_and_depth')
        self.assertEqual(self.fuse(self.votes(response('unknown')))['path'], 'measured_motion')

    def test_both_encoder_samples_must_support_the_hold(self):
        votes = self.votes(response(), confirmed())
        self.packet['feedback']['after'] = None
        self.blocked(votes)
        self.packet['feedback']['after'] = self.lift
        self.lift = readings('aliengo_0', [-1.57])
        self.assertFalse(self.inspect(response()))
        self.blocked(votes)

    def test_preserve_track_and_check_whole_extension(self):
        votes = self.votes(response(), confirmed())
        for mutation in ('moved_anchor', 'no_extension', 'weak_endpoint', 'lost'):
            with self.subTest(mutation=mutation):
                changed = deepcopy(votes)
                terminal = changed[1]['geometry']
                rows = terminal['measurements']
                if mutation == 'moved_anchor':
                    rows[0]['table_z_m'] += .001
                    self.assertTrue(strong_track(terminal))
                elif mutation == 'no_extension':
                    rows.pop()
                elif mutation == 'weak_endpoint':
                    rows[-1].update(free_fraction=0., occluded_fraction=1.)
                else:
                    terminal.update(state='failed', reason='returned_to_support')
                self.blocked(changed)
        self.start['measurements'][-1].update(free_fraction=0., occluded_fraction=1.)
        self.assertFalse(self.inspect(response()))
        self.blocked(self.votes(response(), confirmed()))

    def test_legacy_branch_respects_original_denials_and_reason_filter(self):
        for out, inspect, reason in [(response(), False, 'contrary_observation'),
                                     (response('unknown'), True, 'inspection_incomplete')]:
            self.assertEqual(self.inspect(out, flow=None), inspect)
            votes = self.votes(out)
            del votes[0]['flow'], votes[0]['terminal_flow']
            self.assertEqual(self.fuse(votes)['reason'], reason)


if __name__ == '__main__':
    unittest.main()
