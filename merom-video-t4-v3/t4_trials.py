"""Reproducible CPU checks of the T4 evidence path, never a GPU/VLM score.

The unmodified T3 v2 T2 journals and motion samples are historical. No camera
pixels or finger encoder streams were present in those files. The image and
encoder stimuli here are deliberately independent of the evaluator. The same
two RGB pairs are crossed with both retained and slipped payloads.
"""
import argparse
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'OmniGibson'/'Benchmark'))
from feedback_protocol import header, replay
from t4_audit import audit
from t4_contract import labels, require, FLIGHT
from t4_evidence import Evidence
from t4_model import predict
from t4_review import write_review


SEED = 4126
CASES = {
    # Each pair specifies a source trace and an independent camera treatment.
    'normal': ('normal', 'centre'),
    'skill-budget': ('skill-budget', 'centre'),
    'task-budget': ('task-budget', 'centre'),
    'missing-sensors': ('normal', 'missing'),
    'stale-frame': ('normal', 'stale'),
    'transient-dropout': ('normal', 'dropout'),
    'occlusion': ('normal', 'occluded'),
    'grasp-conflict': ('normal', 'conflict'),
    'normal-displaced': ('normal', 'displaced'),
    'cpu-slip': ('slip', 'centre'),
    'cpu-slip-displaced': ('slip', 'displaced'),
    'cpu-unknown': ('unreadable', 'centre'),
}


def source_trace(source, historical):
    if source in historical:
        entry = historical[source]
        data = entry['feedback'].encode('utf-8')
        require(sha256(data).hexdigest() == entry['feedback_sha256'], 'T3 journal changed')
        return data, entry['motion'], entry['source']
    # Use the production T3 verifier with the earlier CPU plant. It supplies
    # failure/unknown terminals missing from the historical nominal episode.
    from t3_trials import trial
    _, ends, rows = trial(source)
    data = ''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows).encode('utf-8')
    motion = {e['command_id']: [e['motion_before'], e['motion_after']] for e in ends}
    return data, motion, 't3_trials.cpu.'+source


class SyntheticCamera:
    """No access to the trace, labels, skill result, simulator state or encoder."""
    def __init__(self, stimulus):
        self.stimulus = stimulus
        self.frame_id = 0
        self.dropped = 0
        self.texture = np.random.RandomState(SEED).randint(45, 180, (20, 20)).astype('uint8')
        self.pixels = {}

    def boundary(self, index, after):
        self.index, self.after, self.attempt = index, after, 0

    def capture(self, agent):
        self.attempt += 1
        treatment = self.stimulus
        if ((treatment == 'missing' and agent in ('aliengo_0', 'quadrotor_0')) or
                (treatment == 'dropout' and self.index == 5 and self.after and self.attempt == 1)):
            self.dropped += 1
            raise RuntimeError('simulated sensor unavailable')
        # Keep the timestamp frozen even as pixel content changes.
        if not (treatment == 'stale' and self.index == 14 and self.after):
            self.frame_id += 1
        offset = 7*self.index + 3*int(self.after) + self.attempt
        grey = np.roll(self.texture, offset, axis=1).repeat(8, 0).repeat(8, 1)
        rgb = np.repeat(grey[..., None], 3, axis=2)
        y, x = np.ogrid[:160, :160]
        cruise_post = self.index == 14 and self.after
        cx = 136 if cruise_post and treatment == 'displaced' else 80
        rgb[(x-cx)**2 + (y-80)**2 <= 13**2] = (190, 40, 35)
        if cruise_post and treatment == 'occluded':
            rgb[56:104, 54:106] = (52, 54, 57)
        if self.index == 5 and treatment == 'conflict':
            # Wrist approach looks positive, but encoder stays fully open.
            if not self.after:
                rgb[65:96, 65:96] = 142
                rgb[(x-30)**2 + (y-120)**2 <= 9**2] = (190, 40, 35)
        if self.index == 14:
            self.pixels['after' if self.after else 'before'] = sha256(rgb.tobytes()).hexdigest()
        return dict(rgb=rgb, camera_id='synthetic_'+agent, frame_id=self.frame_id)


def experiment(folder, case, history):
    source, stimulus = CASES[case]
    raw, motions, provenance = source_trace(source, history)
    rows = list(map(json.loads, raw.splitlines()))
    replay(rows)
    folder.mkdir()
    (folder/'feedback-t2.jsonl').write_bytes(raw)
    camera = SyntheticCamera(stimulus)
    conflict = stimulus == 'conflict'

    def truth(agent):
        return dict(source=provenance, motion=motions[context['command_id']][int(camera.after)])

    def encoder(agent):
        if conflict and agent == 'aliengo_0' and camera.index == 5:
            return [-math.pi/2]
        return None

    evidence = Evidence(folder, camera, truth, encoder, model=predict, mode='offline_replay')
    terminals = [r['message'] for r in rows if r['message']['type'] == 'result']
    step = 0
    cruise = None
    for index, message in enumerate(terminals, 1):
        context = header(message)
        (agent, item), = message['results'].items()
        require(step + item['steps_used'] == item['sim_step'], 'Discontinuous replay')
        camera.boundary(index, False)
        evidence.begin(context, agent, item['skill'], step)
        step = item['sim_step']
        camera.boundary(index, True)
        evidence.end(item)
        if item['skill'] == FLIGHT[1]:
            require(index == 14, 'Cruise stimulus no longer aligned')
            cruise = labels(item)['payload_retention']

    report = audit(folder)
    write_review(folder, report)
    require(report['commands'] == len(terminals), 'Incomplete command evidence')
    require(report['verified'] is (stimulus not in ('missing', 'stale')), 'Wrong evidence verdict')
    decisions = list(map(json.loads, (folder/'model/decisions.jsonl').read_bytes().splitlines()))
    require(len(decisions) == len(terminals), 'Missing decision')
    if conflict:
        pick = decisions[4]
        require(report['conflicts'] and pick['attempts'][0]['conflict'] and
                len(pick['attempts']) == 2 and pick['state'] == 'unknown', 'Conflict not contained')
    if stimulus == 'dropout':
        require(camera.dropped == 1, 'Missed the transient sensor failure')
    if stimulus == 'occluded':
        require(len(decisions[13]['attempts']) == 2 and decisions[13]['state'] == 'unknown',
                'Occlusion not handled conservatively')
    if source == 'task-budget':
        require(step == 1 and labels(item)['skill_outcome'] == 'not_evaluated', 'Zero-step label')
    if source == 'normal':
        require(step == 948 and len(terminals) == 22, 'Wrong historical trace')
    if source == 'unreadable':
        require(item['status'] == 'unknown', 'Expected an inconclusive T3 evaluation')
    return dict(case=case, source=provenance, episode_id=context['episode_id'],
                stimulus=stimulus, steps=step, terminal=item['status'], last_labels=labels(item),
                cruise_truth=cruise, cruise_rgb=camera.pixels, dropped=camera.dropped,
                cruise_visual=decisions[13]['attempts'][-1]['visual'] if cruise else None,
                audit=report)


def main(output):
    history = json.loads(gzip.decompress((HERE/'t4_t3_history.json.gz').read_bytes()))
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), 'Choose an empty output folder')
    reports = {}
    for case in CASES:
        result = reports[case] = experiment(output/case, case, history)
        a = result['audit']
        print(case, result['terminal'], result['steps'], 'evidence_verified=', a['verified'],
              'frames=', a['frames'], 'conflicts=', a['conflicts'])
    for suffix, visual in [('', 'succeeded'), ('-displaced', 'failed')]:
        normal, slip = reports['normal'+suffix], reports['cpu-slip'+suffix]
        require(normal['cruise_rgb'] == slip['cruise_rgb'] and
                normal['cruise_truth'] == 'succeeded' and slip['cruise_truth'] == 'failed' and
                normal['cruise_visual'] == slip['cruise_visual'] == visual, 'RGB crossover failed')
    summary = dict(seed=SEED, offline_replay=True, gpu=False, crossed_rgb_check=True,
                   note='Synthetic RGB and conflict encoder stimuli. Never use for accuracy estimates. '
                        'Historical T3 v2 task-budget raw arrival is preserved, zero-step outcome excluded.',
                   cases=reports)
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n',
                                       encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
