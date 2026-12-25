"""Command-aligned robot images. T2/T3 stay on the trusted control/evaluation side."""
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path
import struct
import time
import zlib

import numpy as np

from feedback_protocol import plain, dumps
from t4_contract import (sources, VERSION, STATES, identity, readings, fuse, should_observe,
                         require, labels, FINGERS, digest, FLIGHT, PICKS, PRECHECK, VISUAL_SKILLS,
                         PhysicsAdvanced, CameraUnavailable)
from t4_temporal import WristHistory
from t4_contract import PLACES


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
    def __init__(self, root, camera, truth, actuator, model=None, mode='offline_replay', control=False):
        from t4_model import load_predictor
        self.root = Path(root)
        self.camera, self.truth, self.actuator = camera, truth, actuator
        self.model = model if model is not None else load_predictor()
        self.mode = mode
        self.control = control
        self.model_id = getattr(self.model, '__module__', '') + ':' + getattr(
            self.model, '__qualname__', type(self.model).__name__)
        if control:
            self.model_id = 'vlm:' + self.model.model_id
        self.last_frame, self.camera_ids, self.completed = {}, {}, {}
        self.episode = self.active = None
        self.step = 0
        self.landing_visual = None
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

    def _acquire(self, role, step, folder, buffered=False):
        agent = self.active['agent']
        depth = (buffered or (role == 'after' and self.wrist is not None)
                 or (self.control and (role in ('before', 'pre_retry') or role.startswith('pre_view'))
                     and self.active['skill'] in PICKS))
        if depth:
            self.geometry = None
        geometry = None
        # One immediate retry at this exact boundary. Never backfill a missing
        # before image from after the first physics step.
        for _ in range(2):
            try:
                data = self.camera.capture(agent, depth=True) if depth else self.camera.capture(agent)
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
                if depth:
                    geometry = data['geometry']
                    require(geometry['frame_id'] == seq and geometry['camera_id'] == source and
                            geometry['depth_m'].shape == rgb.shape[:2], 'Unpaired RGB-D')
                    if self.mode == 'isaac' and agent == 'franka_0':
                        links = np.asarray(geometry.get('arm_chain_m'), dtype=float)
                        require(links.shape == (10,3) and np.isfinite(links).all(),
                                'Missing Franka encoder chain')
                        for field, size in (('hand_m',3),('hand_wxyz',4),('jaw_m',2),('tcp_m',3)):
                            vec = np.asarray(geometry.get(field), dtype=float)
                            require(vec.shape == (size,) and np.isfinite(vec).all(),
                                    'Missing synchronous hand calibration')
                if self.images and self.images[0] is not None:
                    require(rgb.shape == self.images[0].shape, 'Resolution changed')
                break
            except (PhysicsAdvanced, CameraUnavailable):
                raise
            except Exception as error:
                self._note(role, error)
        else:
            return None if buffered else (None, None, None)
        if depth:
            geometry = dict(geometry, depth_m=geometry['depth_m'].copy())
        if buffered:
            return dict(step=step, rgb=rgb, geometry=geometry)
        self.geometry = geometry
        return self._save(role, step, folder, rgb, source, seq, geometry)

    def _save(self, role, step, folder, rgb, source, seq, geometry):
        blob = encode_rgb(rgb)
        path = 'rgb/{:04d}-{}.png'.format(len(self.completed)+1, role)
        with (self.root/folder/path).open('xb') as out:
            out.write(blob)
        ref = dict(path=path, role=role, sim_step=step, sha256=hashlib.sha256(blob).hexdigest(),
                   width=rgb.shape[1], height=rgb.shape[0])
        stamp = dict(ref, camera_id=source, frame_id=seq)
        if geometry is not None:
            # Depth and calibration stay local. Bind them to the RGB sensor clock.
            sensor = self.root/'sensor'
            sensor.mkdir(exist_ok=True)
            depth_path = sensor/(Path(path).stem+'.npy')
            with depth_path.open('xb') as out:
                np.save(out, geometry['depth_m'], allow_pickle=False)
            stamp['geometry'] = dict({k: v for k, v in geometry.items() if k != 'depth_m'},
                                     path='sensor/'+depth_path.name,
                                     sha256=hashlib.sha256(depth_path.read_bytes()).hexdigest())
        if self.mode == 'isaac':
            # The renderer's clock information is private evaluation evidence.
            stamp['frame_source'] = self.camera.diagnostics[self.active['agent']]['frame_source']
        return rgb, ref, stamp

    def _capture(self, role, step):
        # A post decision and the log must use the very same sensor exposure.
        sample=None
        if self.hand and role=='after':
            sample=self.hand.diagnostic if self.hand.inspect else self.hand.endpoint
        if sample and sample['step']==step:
            g = self.geometry = sample['geometry']
            rgb, ref, stamp = self._save(role,step,'planner',sample['rgb'],
                                         g['camera_id'],g['frame_id'],g)
        else:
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
        self.prechecks = []
        self.search_memory = []
        self.search_rgbs = []
        self.needs_source_motion = False
        self.source_retry_rgb = None
        self.accepted_rgb = None
        self.source_step = None
        self.requests = []
        self.geometry = None
        self.wrist = WristHistory() if self.control and skill in PICKS else None
        self.hand = None
        if self.wrist is not None:
            from t4_cycle import WristCycle
            self.hand = WristCycle()
        self.private = dict(ident, source='evaluation_only', mode=self.mode, recovery_for=recovery_for,
                            captures=[], issues=[], keyframes={})
        self.active = dict(ident, version=VERSION, sources=sources(self.mode), images=[],
                           feedback=dict(start_step=sim_step))
        self.active['feedback']['before'] = self._gripper()
        self._capture('before', sim_step)
        self.private['before'] = self._read_truth()

    def _view_task(self):
        return {k: self.active[k] for k in ('agent', 'skill')}

    def _observe(self, before=False, rgb=None, ref=None, sequence=None):
        """Record exact input frame references and wall time, without HTTP headers."""
        if sequence is not None:
            fn = self.model.inspect_temporal
            images, refs = sequence
        elif before:
            fn, images, refs = self.model.inspect, [rgb], [ref]
        else:
            fn, images, refs = self.model, self.images, self.active['images']
            if self.source_retry_rgb is not None:
                images = [self.source_retry_rgb] + images[1:]
                refs = [self.active['pre_retry']] + refs[1:]
        start = time.monotonic()
        try:
            return plain(fn(self._view_task(), [im.copy() for im in images]))
        finally:
            self.requests.append(dict(stage='pre' if before else 'post',
                                      images=[r['sha256'] for r in refs],
                                      seconds=time.monotonic()-start))

    def _source_check(self, args, step, retry=False):
        from t4_search import prepare_view
        return prepare_view(self,args,step,retry)

    def resume_source(self, args, step):
        require(self.needs_source_motion, 'Unrequested observation motion')
        return self._source_check(args, step, retry=True)

    def prepare(self, args):
        """Resolve a symbolic pick only after a new, command-bound observation.

        No skill, verifier precondition, attach or physics tick has run yet.
        Open-jaw search may continue only via measured, runner-charged motions.
        """
        skill = self.active['skill']
        if skill not in PRECHECK:
            return True
        require(not self.prechecks, 'Repeated visual preparation')
        if skill in PICKS:
            require('waypoint_pos' not in args, 'Precomputed visual target')
        if skill == PICKS[1]:
            return self._source_check(args, self.step)
        rgb, ref = self.images[0], self.active['images'][0]
        for attempt in range(2):
            if attempt:
                rgb, ref, stamp = self._acquire('pre_retry', self.step, 'planner')
                self.active['pre_retry'] = ref
                self.private['pre_retry'] = stamp
            check = dict(image=ref, state='unknown', reason='missing_frame')
            self.prechecks.append(check)
            if rgb is None:
                return False
            try:
                output = self._observe(before=True, rgb=rgb, ref=ref)
                require(output['scope'] == 'precondition' and output['visual'] in STATES
                        and type(output['reason']) is str, 'Invalid inspection')
            except Exception as exc:
                self._note('model', exc)
                check.update(reason='model_error')
                return False
            check.update(output=output, state=output['visual'], reason=output['reason'])
            if check['state'] == 'failed':
                return False
            if check['state'] == 'unknown':
                continue
            if skill in PICKS:
                try:
                    from t4_tracking import localize
                    point = localize(self.geometry, rgb, output['apple_xy'])
                    center = np.asarray(point['center_m'], dtype=float)
                    require(center.shape == (3,) and np.isfinite(center).all(), 'Invalid target')
                except (ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    self._note('localization', exc)
                    check.update(state='unknown', reason='invalid_depth_target')
                    continue
                check['localization'] = plain(point)
                self.accepted_rgb = rgb.copy()
                self.source_step = self.step
                args['waypoint_pos'] = center.reshape(1, 3)
                args['visual_target'] = True
            if skill in PLACES:
                args['visual_place'] = True
            return True
        return False

    def sample_wrist(self, step, command):
        if self.hand is not None and self.hand.lift_frame is not None:
            if self.hand.first is None:
                self.hand.sample_hold(self, step)
            return False
        end = self.hand is not None and command == 'lift_end'
        self.wrist.tick(step, 'lift' if end else command,
                        lambda: self._acquire('motion', step, 'planner', True))
        if end and self.wrist.rising and self.wrist.rising[-1]['step'] == step:
            self.hand.close_lift(self, self.wrist.rising[-1])
        return False

    def _save_history(self, history):
        refs, stamps = {}, {}
        for role, sample in sorted(history.items(), key=lambda pair: pair[1]['step']):
            g = sample['geometry']
            _, refs[role], stamps[role] = self._save(
                role, sample['step'], 'planner', sample['rgb'], g['camera_id'], g['frame_id'], g)
        return refs, stamps

    def _predict(self, execution_started=True):
        packet = self.active
        scope = 'payload_retention' if packet['skill'] in FLIGHT else 'skill_outcome'
        result = dict(visual='unknown', reason='missing_frame', scope=scope)
        if (self.control and packet['skill'] == PICKS[1] and
                (not execution_started or self.source_step is None or
                 packet['feedback']['end_step'] <= self.source_step)):
            result['reason'] = 'no_pick_step'
        elif packet['feedback']['end_step'] == self.step:
            result['reason'] = 'no_physics_step'
        elif self.control and packet['skill'] not in VISUAL_SKILLS:
            result['reason'] = 'not_requested'
        elif all(packet['images']):
            try:
                output = (self._observe() if self.control else
                          plain(self.model(deepcopy(packet), [rgb.copy() for rgb in self.images])))
                require(isinstance(output, dict) and output.get('visual') in STATES and
                        type(output.get('reason')) is str and output.get('scope', 'skill_outcome')
                        in ((scope,) if self.control else ('skill_outcome', scope)), 'Invalid model response')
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
        started = item['info'].get('execution_started', False)
        attempts = self.hand.finish(self, stop) if self.wrist is not None else [self._predict(started)]
        if self.wrist is None and should_observe(packet, attempts[0]):
            # A fresh render, not a new control tick. No simulation time elapses.
            self._capture('reobserve', stop)
            attempts.append(self._predict())
        decision = dict(identity(packet, packet['agent'], packet['skill']), model=self.model_id,
                        attempts=attempts, state=attempts[-1]['state'], scope=attempts[-1]['scope'])
        if self.wrist is not None:
            decision['fusion'] = self.hand.fusion
            decision['state'] = self.hand.fusion['state']
        if self.control:
            decision['prechecks'] = self.prechecks
            decision['requests'] = self.requests
            if packet['skill'] == FLIGHT[-1]:
                self.landing_visual = decision['state']
            if packet['skill'] == PICKS[1]:
                # Context for diagnosing inconsistent views only. Never a source of waypoints.
                decision['landing_visual'] = self.landing_visual
        # Fault/recovery tags live exclusively on the evaluation side. The
        # actual boundary image is referenced, never relabel a missing image.
        if self.wrist is not None:
            private['wrist'].update(execution_phase=item['phase'], execution_reason=item['reason'],
                                    temporal_requests=sum(r['stage'] == 'post' for r in self.requests))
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
        self.active, self.images, self.geometry, self.wrist, self.hand = None, [], None, None, None
        return decision


def live_evidence(root, camera, skill, control=False):
    """Use the network client only in the explicitly wired direct runner."""
    from t3_observation import Live
    from t4_model import load_predictor
    live = Live(skill)

    def truth(agent):
        diagnostic = live.binding_diagnostics()
        return dict(source='PhysX_dynamic_control+contact_list', apple=live.sample(),
                    contacts=diagnostic['contacts'], holder=live.owner(), basket=live.basket())

    def gripper(agent):
        return skill.agents_dict[agent].gripper.get_joint_positions()

    if control:
        from t4_vlm import VLM
        require(not os.getenv('COHERENT_T4_MODEL'), 'Local predictors require shadow mode')
        model = VLM.from_env()
    else:
        model = load_predictor(os.getenv('COHERENT_T4_MODEL') or None)
    return Evidence(root, camera, truth, gripper, model=model, mode='isaac', control=control)
