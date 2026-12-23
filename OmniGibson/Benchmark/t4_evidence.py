"""Command-aligned robot images. T2/T3 stay on the trusted control/evaluation side."""
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path
import struct
import zlib

import numpy as np

from feedback_protocol import plain, dumps
from t4_contract import (sources, VERSION, STATES, identity, readings, fuse, should_observe,
                         require, labels, FINGERS, digest, FLIGHT, PhysicsAdvanced, CameraUnavailable)


def encode_rgb(rgb):
    """Minimal 8-bit RGB PNG with no metadata, overlays, palette or side channels."""
    def chunk(kind, payload):
        return (struct.pack('>I', len(payload)) + kind + payload
                + struct.pack('>I', zlib.crc32(kind + payload)))
    h, w, _ = rgb.shape
    raw = b''.join(b'\x00' + row.tobytes() for row in rgb)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 2)) + chunk(b'IEND', b''))


def append(path, data):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(dumps(data) + '\n')


class Evidence:
    """One writer per episode, one active command, never reuse an existing run."""
    def __init__(self, root, camera, truth, actuator, model=None, mode='offline_replay'):
        from t4_model import load_predictor
        self.root = Path(root)
        self.camera, self.truth, self.actuator = camera, truth, actuator
        self.model = model if model is not None else load_predictor()
        self.mode = mode
        self.model_id = getattr(self.model, '__module__', '') + ':' + getattr(
            self.model, '__qualname__', type(self.model).__name__)
        self.last_frame, self.camera_ids, self.completed = {}, {}, {}
        self.episode = self.active = None
        self.step = 0
        (self.root/'planner').mkdir(parents=True, exist_ok=False)
        for folder in ('planner/rgb', 'model', 'evaluation'):
            (self.root/folder).mkdir()

    def _note(self, where, exc):
        self.private['issues'].append(dict(source=where, detail=repr(exc)[:500]))

    def _read_truth(self):
        try:
            sample = plain(self.truth(self.active['agent']))
            require(isinstance(sample, dict) and sample, 'Empty truth sample')
            return sample
        except Exception as error:
            self._note('evaluation', error)
            return None

    def _gripper(self):
        agent = self.active['agent']
        if agent in FINGERS:
            try:
                return readings(agent, plain(self.actuator(agent)))
            except Exception as error:
                self._note('gripper', error)
        return None

    def _acquire(self, role, step, folder):
        agent = self.active['agent']
        # One immediate retry at this exact boundary. Never backfill a missing
        # before image from after the first physics step.
        for _ in range(2):
            try:
                data = self.camera.capture(agent)
                source, seq = data['camera_id'], data['frame_id']
                require(type(source) is str and source and type(seq) is int and
                        seq > self.last_frame.get(source, -1), 'Stale camera frame')
                require(source == self.camera_ids.get(agent, source) and
                        source not in {s for a, s in self.camera_ids.items() if a != agent},
                        'Robot camera changed or shared')
                self.camera_ids[agent], self.last_frame[source] = source, seq
                rgb = np.asarray(data['rgb'])
                require(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3 and
                        min(rgb.shape[:2]) >= 8 and max(rgb.shape[:2]) <= 4096 and
                        int(rgb.max()) > 3 and np.any(np.ptp(rgb, axis=(0, 1))), 'Invalid RGB')
                rgb = rgb.copy()
                if self.images and self.images[0] is not None:
                    require(rgb.shape == self.images[0].shape, 'Resolution changed')
                break
            except (PhysicsAdvanced, CameraUnavailable):
                raise
            except Exception as error:
                self._note(role, error)
        else:
            return None, None, None
        blob = encode_rgb(rgb)
        path = 'rgb/{:04d}-{}.png'.format(len(self.completed)+1, role)
        with (self.root/folder/path).open('xb') as out:
            out.write(blob)
        ref = dict(path=path, role=role, sim_step=step, sha256=hashlib.sha256(blob).hexdigest(),
                   width=rgb.shape[1], height=rgb.shape[0])
        stamp = dict(ref, camera_id=source, frame_id=seq)
        if self.mode == 'isaac':
            # The renderer's clock information is private evaluation evidence.
            stamp['frame_source'] = self.camera.diagnostics[agent]['frame_source']
        return rgb, ref, stamp

    def _capture(self, role, step):
        rgb, ref, stamp = self._acquire(role, step, 'planner')
        self.active['images'].append(ref)
        self.images.append(rgb)
        self.private['captures'].append(stamp)

    def verifier_retry(self, step):
        # T3 triggered this, so even the existence of the extra image must
        # stay private. The terminal boundary documents recovery or failure.
        if 'verifier_retry' not in self.private['keyframes']:
            (self.root/'evaluation/rgb').mkdir(exist_ok=True)
            _, _, stamp = self._acquire('verifier_retry', step, 'evaluation')
            self.private['keyframes']['verifier_retry'] = stamp

    def begin(self, context, agent, skill, sim_step, recovery_for=None):
        ident = identity(context, agent, skill)
        require(not self.active and ident['command_id'] not in self.completed and
                self.episode in (None, ident['episode_id']) and sim_step == self.step,
                'Duplicate command or broken episode clock')
        require(recovery_for is None or self.completed.get(recovery_for) in ('failed', 'timeout', 'unknown'),
                'Recovery must refer to a prior non-success in this episode')
        self.episode = ident['episode_id']
        self.images = []
        self.private = dict(ident, source='evaluation_only', mode=self.mode, recovery_for=recovery_for,
                            captures=[], issues=[], keyframes={})
        self.active = dict(ident, version=VERSION, sources=sources(self.mode), images=[],
                           feedback=dict(start_step=sim_step))
        self.active['feedback']['before'] = self._gripper()
        self._capture('before', sim_step)
        self.private['before'] = self._read_truth()

    def _predict(self):
        packet = self.active
        scope = 'payload_retention' if packet['skill'] in FLIGHT else 'skill_outcome'
        result = dict(visual='unknown', reason='missing_frame', scope=scope)
        if packet['feedback']['end_step'] == self.step:
            result['reason'] = 'no_physics_step'
        elif all(packet['images']):
            try:
                # Serialize the whitelist, never hand out a reference to mutable state.
                output = plain(self.model(deepcopy(packet), [rgb.copy() for rgb in self.images]))
                require(isinstance(output, dict) and output.get('visual') in STATES and
                        type(output.get('reason')) is str and output.get('scope', 'skill_outcome')
                        in ('skill_outcome', scope), 'Invalid model response')
                result = output
            except Exception as error:
                self._note('model', error)
                result = dict(visual='unknown', reason='model_error', scope=scope)
        return dict(visual=result['visual'], scope=result.get('scope', 'skill_outcome'),
                    reason=result['reason'], output=result, image_count=len(self.images),
                    input_sha256=digest(packet),
                    **fuse(packet, result['visual']))

    def end(self, item):
        packet, private = self.active, self.private
        stop = item['sim_step']
        require(packet and item['event'] == 'terminal' and item['agent_or_group'] == packet['agent']
                and item['skill'] == packet['skill'] and stop == self.step + item['steps_used'],
                'Terminal does not match observation')
        packet['feedback'].update(end_step=stop, after=self._gripper())
        self._capture('after', stop)
        private['after'] = self._read_truth()
        attempts = [self._predict()]
        if should_observe(packet, attempts[0]):
            # A fresh render, not a new control tick. No simulation time elapses.
            self._capture('reobserve', stop)
            attempts.append(self._predict())
        decision = dict(identity(packet, packet['agent'], packet['skill']), model=self.model_id,
                        attempts=attempts, state=attempts[-1]['state'], scope=attempts[-1]['scope'])
        # Fault/recovery tags live exclusively on the evaluation side. The
        # actual boundary image is referenced, never relabel a missing image.
        if item['status'] != 'succeeded':
            private['keyframes']['fault'] = packet['images'][1]
        elif 'verifier_retry' in private['keyframes']:
            private['keyframes']['observation_restored'] = packet['images'][1]
        if private['recovery_for']:
            private['keyframes'].update(recovery_start=packet['images'][0],
                                        recovery_end=packet['images'][1])
        private.update(labels=labels(item), status=item['status'], info=plain(item['info']))
        append(self.root/'planner/inputs.jsonl', packet)
        append(self.root/'model/decisions.jsonl', decision)
        append(self.root/'evaluation/truth.jsonl', private)
        self.completed[packet['command_id']] = item['status']
        self.step = stop
        self.active, self.images = None, []
        return decision


def live_evidence(root, camera, skill):
    """Read-only adapters. Live is a separate observer, not the verifier's state machine."""
    from t3_observation import Live
    from t4_model import load_predictor
    live = Live(skill)

    def truth(agent):
        diagnostic = live.binding_diagnostics()
        return dict(source='PhysX_dynamic_control+contact_list', apple=live.sample(),
                    contacts=diagnostic['contacts'], holder=live.owner(), basket=live.basket())

    def gripper(agent):
        return skill.agents_dict[agent].gripper.get_joint_positions()

    return Evidence(root, camera, truth, gripper,
                    model=load_predictor(os.getenv('COHERENT_T4_MODEL') or None), mode='isaac')
