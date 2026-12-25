"""A moving-wrist lift trial. Only sensors, actuator commands and anonymous images.

No calls to physics, the skill verifier or the simulation object registry. The
runner may request one extra observation BEFORE the stability window. The final
posture must itself be supported by a measured surface, including on a clean run.
"""
import numpy as np

from feedback_protocol import plain
from t4_contract import STATES, digest, fuse_wrist, hand_gate, require
from t4_temporal import different


def moved_view(a, b):
    """Require measured camera baseline and a useful change near the fingers.

    A held object can remain fixed relative to a rigid camera. Check the
    surrounding depth as well as RGB. Do not infer visibility from motion.
    """
    if not a or not b or a['step'] >= b['step']:
        return False
    x, y = a['geometry'], b['geometry']
    if x['camera_id'] != y['camera_id'] or y['frame_id'] <= x['frame_id']:
        return False
    delta = np.linalg.norm(np.subtract(y['position_m'], x['position_m']))
    if not .010 <= delta <= .12:
        return False
    h, w = a['rgb'].shape[:2]
    roi = np.s_[h//5:h-h//5:2, w//5:w-w//5:2]
    u, v = x['depth_m'][roi], y['depth_m'][roi]
    valid = np.isfinite(u) & np.isfinite(v) & (u>.01) & (v>.01)
    if valid.mean() < .30:
        return False
    shifted = valid & (np.abs(np.where(valid,u,0.)-np.where(valid,v,0.)) > .006)
    changed = np.abs(a['rgb'][roi].astype(np.int16) - b['rgb'][roi]).max(axis=2) > 16
    return bool(shifted.mean() >= .02 and (changed & valid).mean() >= .005)


def measure(frames, fix, note):
    from t4_object_geometry import evaluate
    try:
        result = plain(evaluate(frames, fix))
        require(result['state'] in STATES and type(result['reason']) is str, 'Invalid object geometry')
        digest(result)
        return result
    except (KeyError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        note('geometry', exc)
        return dict(state='unknown', reason='invalid_geometry')


class HandReview:
    def __init__(self):
        self.frames = {}
        self.first = None
        self.inspect = False
        self.ready = False

    def _ask(self, evidence, roles):
        from t4_vlm import validate_temporal_output
        images = [self.frames[k]['rgb'] for k in roles]
        refs = [self.refs[k] for k in roles]
        try:
            output = evidence._observe(sequence=(images, refs))
            require(validate_temporal_output(output), 'Invalid temporal response')
            return output
        except Exception as exc:
            evidence._note('model', exc)
            return dict(visual='unknown', scope='skill_outcome', reason='model_error')

    def preview(self, evidence, sample):
        """After last issued lift. Never use a skill verdict to ask for a view."""
        require(self.first is None, 'Repeated lift-end probe')
        frames, trials = evidence.wrist.select(sample)
        if not trials or not sample or evidence.source_step is None:
            return
        self.frames = {k:v for k,v in frames.items() if k != 'k4b'}
        self.frames['k5'] = sample
        self.primary = ['k3','k4','k5']
        self.refs, self.stamps = evidence._save_history(self.frames)
        self.fix = evidence.prechecks[-1]['localization']
        self.base = [self.frames[k] for k in self.primary]
        self.first = self._ask(evidence, self.primary)
        self.initial = measure(self.base, self.fix, evidence._note)
        self.lift_jaw = sample['geometry']['jaw_m']
        self.inspect = hand_gate(evidence.active, self.first, self.initial, self.lift_jaw)

    def finish(self, evidence, stop):
        """Seal trial against the exact terminal sensor frame. No new physics."""
        packet, window = evidence.active, evidence.wrist
        final = (dict(step=stop, rgb=evidence.images[1], geometry=evidence.geometry)
                 if evidence.images[1] is not None else None)
        trials, records = [], []
        if self.first is None:
            history, _ = window.select(None)
            self.refs, self.stamps = evidence._save_history(history)
            why = 'no_pick_step' if evidence.source_step is None else 'insufficient_motion'
            records.append((dict(visual='unknown', scope='skill_outcome', reason=why),
                            dict(state='unknown', reason=why), []))
        else:
            self.frames['after'] = final
            self.refs = dict(self.refs)
            trials.append(self.primary)
            records.append((self.first, self.initial, self.primary))
            if self.inspect and self.ready and moved_view(self.base[-1], final):
                roles = ['k3','k4','after']
                if 'k2' in self.frames and all(different(self.frames['k2'], f)
                                               for f in self.base+[final]):
                    roles[0] = 'k2'
                if all(different(f, final) for f in self.base):
                    refs = dict(self.refs)
                    self.refs['after'] = packet['images'][1]
                    output = self._ask(evidence, roles)
                    self.refs = refs
                    trials.append(roles)
                    records.append((output, measure(self.base+[final], self.fix, evidence._note), roles))
        packet['sequence'] = dict(frames=self.refs, trials=trials)
        evidence.private['wrist'] = dict(stamps=self.stamps, samples=window.samples, missing=window.missing)
        attempts = []
        for out, geo, roles in records:
            gate = (hand_gate(packet,out,geo,self.lift_jaw,final=True) if roles
                    else fuse_wrist(packet,out['visual'],geo['state']))
            attempts.append(dict(visual=out['visual'], scope=out['scope'], reason=out['reason'],
                output=out, roles=roles, geometry=geo, image_count=len(roles),
                input_sha256=digest(dict(packet, selected=roles)), **gate))
        # Even a good early VLM answer cannot authorize transport if the
        # surface subsequently disappears or separates from the gripper.
        if self.first is not None and len(records)==1 and attempts[0]['state']=='succeeded':
            terminal = (measure(self.base+[final], self.fix, evidence._note)
                        if final and final['step']>self.base[-1]['step'] else
                        dict(state='unknown',reason='missing_terminal_sample'))
            attempts[0]['terminal_geometry'] = terminal
            if terminal['state'] != 'succeeded' or self.inspect:
                attempts[0]['state'] = 'unknown'
        return attempts
