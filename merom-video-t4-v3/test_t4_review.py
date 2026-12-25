"""Offline wrist review is kept separate from the model's original inputs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'OmniGibson'/'Benchmark'))
from t4_review import write_review


def _view(key, step):
    return dict(path='rgb/'+key+'.png', sim_step=step)


def _wrist(agent):
    views = [_view('before', 0), _view('after', 12)]
    frames = {k:_view(k, i) for i,k in enumerate(('k2','k3','k4','k5'), 1)}
    roles = ['k3','k4','k5']
    if agent == 'aliengo_0':
        frames.pop('k5')
        roles[-1] = 'after'
    packet = dict(agent=agent, skill='pick', subtask_id='1', command_id='id', images=views,
                  feedback=dict(start_step=0, end_step=12),
                  sequence=dict(frames=frames, trials=[roles]))
    attempt = dict(visual='succeeded', output=dict(observations={}), image_count=3,
                   roles=roles, geometry=dict(state='succeeded', reason='follows'),
                   state='succeeded', conflict=False, reason='visible')
    decision = dict(scope='skill_outcome', state='succeeded', attempts=[attempt])
    truth = dict(labels=dict(skill_outcome='succeeded'), status='succeeded', info={}, keyframes={},
                 wrist=dict(samples=10,missing=0), issues=[])
    return packet,decision,truth


class ReviewTests(unittest.TestCase):
    def render(self, *commands):
        summary = dict(mode='offline_replay', verified=True, commands=len(commands),
                       frames=10, reobservations=0, conflicts=0, control=True,
                       visual_checks=1, pre_reobservations=0, vlm_requests=2, vlm_seconds=1.)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for file,rows in zip(('planner/inputs.jsonl','model/decisions.jsonl',
                                  'evaluation/truth.jsonl'), zip(*commands)):
                path = root/file
                path.parent.mkdir()
                path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
            original = (root/'planner/inputs.jsonl').read_bytes()
            write_review(root,summary)
            self.assertEqual((root/'planner/inputs.jsonl').read_bytes(), original)
            self.assertEqual(len(list((root/'planner').iterdir())),1)
            return (root/'evaluation/review.html').read_text(encoding='utf-8')

    def test_both_wrist_timelines_and_terminal_veto(self):
        arm = _wrist('franka_0')
        attempt = arm[1]['attempts'][0]
        arm[1]['state'] = attempt['state'] = 'unknown'
        attempt['terminal_geometry'] = dict(state='unknown', reason='missing_surface')
        html = self.render(_wrist('aliengo_0'),arm)
        for text in ('franka_0 腕部', 'aliengo_0 腕部','K5 抬升末端', 'AFTER 稳定末帧',
                     '末帧几何复核　无法确认', 'missing_surface','融合无法确认'):
            self.assertIn(text,html)
        self.assertNotIn('持物主动补观测',html)

    def test_source_and_moved_hold_images_distinct_from_lift_endpoint(self):
        p,d,t = _wrist('franka_0')
        obs = dict(source_container='source', target='unique', visual='succeeded', visibility='clear',
                   reason='<test>', source_box=[.1,.1,.9,.9], object_box=[.2,.2,.8,.8], object_xy=[.5,.5])
        d['prechecks'] = [dict(image=p['images'][0], state='succeeded', reason='confirmed',
                         output=obs, inspection=dict(foreground_fraction=0., arm_fraction=.01,
                                                    reason='source_consistent'))]
        t['info']['held_observation'] = dict(status='ready', steps_used=5, reason='completed',
                                             motion=dict(travel_m=.03))
        roles = ['k2','k4','after']
        p['sequence']['trials'].append(roles)
        d['attempts'].append(dict(d['attempts'][0], roles=roles))
        d['attempts'][0].update(visual='unknown', state='unknown')
        html = self.render((p,d,t))
        for text in ('class="source-box"','class="object-box"','class="apple-point"',
                     '持物主动补观测 · 5 步 · 实测行程 30.0 mm','第 2 轮','K2 闭合前',
                     'K5 抬升末端','AFTER 稳定末帧','&lt;test&gt;'):
            self.assertIn(text,html)
        self.assertNotIn('<test>',html)
        self.assertNotIn('未提交第二组',html)

    def test_v22_source_without_wrist_sequence(self):
        p,d,t = _wrist('franka_0')
        p.pop('sequence')
        d['landing_visual'] = 'succeeded'
        obs = dict(source_container='uav_tray', apple='unique', visual='succeeded', visibility='clear',
                   reason='visible', source_box=[.1,.1,.9,.9], apple_xy=[.5,.5])
        d['prechecks'] = [dict(image=p['images'][0], state='succeeded', reason='confirmed',
                         output=obs, inspection=dict(foreground_fraction=0., arm_fraction=.01,
                                                    reason='source_consistent'))]
        html = self.render((p,d,t))
        self.assertIn('class="apple-point"',html)
        self.assertIn('uav_tray',html)
        self.assertNotIn('class="object-box"',html)
        self.assertNotIn('末帧几何复核',html)


if __name__ == '__main__':
    unittest.main()
