"""Offline T4 audit with Python stdlib only. Never used to select robot actions."""
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

from feedback_protocol import replay
from t4_contract import (STATES, VERSION, V28, V27, V26, V25, V24, PREVIOUS, CAMERA_PREFIX, FRAME_SOURCES, PICKS, PRECHECK, VISUAL_SKILLS,
                         digest, fuse, identity, labels, readings, require, should_observe, sources,
                         visual_gate, fuse_wrist)


LAST_FIXED = 'merom-apple-t4-vlm-v2.2'


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def check_png(path, ref):
    require(not path.is_symlink() and path.is_file(), 'Missing or redirected PNG')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == ref['sha256'], 'Image digest mismatch')
    w, h = ref['width'], ref['height']
    require(type(w) is int and type(h) is int and 8 <= min(h, w) <= max(h, w) <= 4096,
            'Invalid resolution')
    require(data[:8] == b'\x89PNG\r\n\x1a\n', 'Expected raw RGB PNG')
    offset = 8
    for name in (b'IHDR', b'IDAT', b'IEND'):
        size = int.from_bytes(data[offset:offset+4], 'big')
        chunk = data[offset+4:offset+8+size]
        crc = data[offset+8+size:offset+12+size]
        require(chunk[:4] == name and crc == struct.pack('>I', zlib.crc32(chunk)),
                'PNG corruption or unexpected metadata')
        if name == b'IHDR':
            require(chunk[4:] == struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0), 'Expected RGB8')
        if name == b'IDAT':
            count = h * (1 + w*3)
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(chunk[4:], count+1)
            except zlib.error as exc:
                raise ValueError('Bad image data') from exc
            require(len(raw) == count and decoder.eof and not decoder.unused_data
                    and not any(raw[::1+w*3]), 'Invalid RGB scanlines')
        if name == b'IEND':
            require(not size, 'Invalid image end')
        offset += 12 + size
    require(offset == len(data), 'Trailing data in RGB')
    return raw


def check_depth(root, index, role, capture):
    geometry = capture.get('geometry')
    name = '{:04d}-{}.npy'.format(index, role)
    path = root/'sensor'/name
    require(isinstance(geometry, dict) and geometry.get('path') == 'sensor/'+name
            and type(geometry.get('frame_id')) is int and geometry['frame_id'] == capture['frame_id']
            and geometry.get('camera_id') == capture['camera_id'], 'Unpaired RGB-D capture')
    require(not path.parent.is_symlink() and not path.is_symlink() and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == geometry.get('sha256'),
            'Missing or modified depth file')
    return name


def check_public(packet, ident, item, mode):
    fb = packet['feedback']
    clean = dict(start_step=item['sim_step']-item['steps_used'], end_step=item['sim_step'])
    for key in ('before', 'after'):
        sample = fb[key]
        clean[key] = readings(ident['agent'], None if sample is None else sample['positions'])
    require(packet.get('version') in (VERSION, V28, V27, V26, V25, V24, PREVIOUS, LAST_FIXED, 'merom-apple-t4-vlm-v2.1', 'merom-apple-t4-vlm-v2'),
            'Unknown T4 version')
    expected = dict(ident, version=packet['version'], sources=sources(mode), feedback=clean,
                    images=packet['images'])
    if 'pre_retry' in packet:
        expected['pre_retry'] = packet['pre_retry']  # checked like all other RGB references
    if 'search_views' in packet:
        require(packet['version'] in (VERSION,V28,V27,V26,V25) and packet['skill']==PICKS[1],
                'Unexpected extra source images')
        expected['search_views']=packet['search_views']
    if 'sequence' in packet:
        expected['sequence'] = packet['sequence']  # strictly checked below
    require(digest(expected) == digest(packet), 'Non-public fields or misaligned step/identity')


def check_sequence(packet, decision, truth):
    from t4_vlm import validate_temporal_output
    seq, wrist = packet['sequence'], truth['wrist']
    frames, trials = seq['frames'], seq['trials']
    attempts = decision['attempts']
    require(set(seq) == {'frames', 'trials'} and isinstance(frames, dict)
            and set(frames) <= {'k1', 'k2', 'k3', 'k4', 'k4b'}
            and set(wrist['stamps']) == set(frames) and len(packet['images']) == 2
            and isinstance(trials, list) and len(trials) <= 2 and len(attempts) in (1, 2),
            'Invalid wrist evidence layout')
    start, end = (packet['feedback'][s] for s in ('start_step', 'end_step'))
    require(type(wrist['samples']) is int and type(wrist['missing']) is int and
            0 <= wrist['missing'] <= wrist['samples'] <= end-start and
            len(frames) <= wrist['samples']-wrist['missing'], 'Invalid motion samples')
    times = {role: r['sim_step'] for role, r in frames.items()}
    require(all(type(s) is int and start < s <= end for s in times.values())
            and len(set(times.values())) == len(times), 'Misaligned wrist steps')
    for middle in ('k4', 'k4b'):
        order = [times[k] for k in ('k1', 'k2', 'k3', middle) if k in times]
        require(order == sorted(order), 'Reversed wrist steps')
    if trials:
        require(trials[0] == ['k3', 'k4', 'after'] and all(packet['images']) and
                decision['prechecks'][-1].get('localization') and times['k4'] < end,
                'Invalid primary wrist trial')
        if len(trials) == 2:
            x, y, z = trials[1]
            require(x in ('k1', 'k2', 'k3') and y in ('k4', 'k4b') and z == 'after'
                    and times[x] < times[y] < end, 'Invalid supplementary trial')
    require(('k4' in frames) == bool(trials) and
            ('k4b' in frames) == (len(trials) == 2 and trials[1][1] == 'k4b'),
            'Unlinked lift sample')
    refs = dict(frames, after=packet['images'][1])
    previous = set()
    for i, attempt in enumerate(attempts):
        require(i < len(trials) or (not trials and i == 0), 'Unbounded wrist retry')
        roles = trials[i] if trials else []
        if roles:
            hashes = {refs[k]['sha256'] for k in roles}
            require(len(hashes) == 3 and hashes-previous, 'Repeated wrist images')
            previous = hashes
        out, geo = attempt['output'], attempt['geometry']
        measures = geo.get('measurements', [])
        expected_steps = [times['k3'], times[roles[1]], end] if roles else []
        require(isinstance(measures, list) and len(measures) <= len(expected_steps)
                and [r['step'] for r in measures] == expected_steps[:len(measures)]
                and all(type(r['samples']) is int and r['samples'] >= 36 and
                        all(type(r[k]) in (int, float) and math.isfinite(r[k])
                            for k in ('rise_m', 'drift_m', 'wrist_rise_m', 'static_error_m',
                                      'table_z_m', 'rms_m')) for r in measures),
                'Inconsistent wrist measurements')
        if geo['state'] != 'unknown':
            require(len(measures) == 3 and geo['reason'] in (
                ('follows_wrist_above_table',) if geo['state'] == 'succeeded'
                else ('remained_on_table', 'returned_to_table')), 'Unsupported geometry verdict')
        require(attempt['roles'] == roles and attempt['image_count'] == len(roles)
                and attempt['input_sha256'] == digest(dict(packet, selected=roles))
                and out['visual'] == attempt['visual'] and out['reason'] == attempt['reason']
                and out['scope'] == attempt['scope'] == 'skill_outcome'
                and geo['state'] in STATES and type(geo['reason']) is str, 'Unlinked wrist verdict')
        if not roles or 'observations' not in out:
            require(out == dict(visual='unknown', scope='skill_outcome',
                                reason='model_error' if roles else 'insufficient_motion')
                    and (roles or geo['state'] == 'unknown'), 'Unsupported temporal verdict')
        else:
            require(validate_temporal_output(out,visible=False), 'Inconsistent temporal verdict')
        require(all(attempt[k] == v for k, v in fuse_wrist(packet, out['visual'], geo['state']).items()),
                'Invalid wrist fusion')
    require(should_observe(packet, attempts[0]) == (len(attempts) == 2) and
            decision['state'] == attempts[-1]['state'] and decision['scope'] == 'skill_outcome',
            'Invalid temporal observation decision')


def check_attempts(decision, packet, ident, actual):
    require(all(decision[k] == v for k, v in ident.items()) and decision['model'],
            'Model result not linked')
    if 'sequence' in packet:
        return
    attempts = decision['attempts']
    require(len(attempts) in (1, 2) and len(packet['images']) == 1+len(attempts),
            'Missing model attempt or unbounded observation')
    for n, attempt in enumerate(attempts, 2):
        partial = dict(packet, images=packet['images'][:n])
        out = attempt['output']
        require(attempt['input_sha256'] == digest(partial) and attempt['image_count'] == n and
                out['visual'] == attempt['visual'] and out['reason'] == attempt['reason'] and
                out.get('scope', 'skill_outcome') == attempt['scope'] and attempt['scope'] in actual,
                'Model input or scope mismatch')
        if not all(partial['images']) or packet['feedback']['start_step'] == packet['feedback']['end_step']:
            require(attempt['visual'] == 'unknown', 'Model inferred from missing or unstarted observation')
        require(all(attempt[k] == v for k, v in fuse(partial, attempt['visual']).items()),
                'Invalid conflict handling')
        if n == 2:
            # Older shadow runs also retried model exceptions.
            legacy = ('prechecks' not in decision and attempt['reason'] == 'model_error'
                      and len(attempts) == 2 and should_observe(partial, dict(attempt, reason='')))
            require(legacy or should_observe(partial, attempt) == (len(attempts) == 2),
                    'Inconsistent supplementary observation')
    require(attempt['state'] == decision['state'] and attempt['scope'] == decision['scope'],
            'Incorrect final prediction')


def _source_check(check, out, retry, moved, legacy, truth):
    if legacy:
        from t4_handover_v22 import source_gate
    else:
        from t4_handover import source_gate
    if retry and moved and check['image']:
        change = check.get('changed_fraction')
        require(type(change) in (int, float) and 0 <= change <= 1, 'Missing view comparison')
        from t4_hand_audit import source_baseline
        if change < .005 or (not legacy and not source_baseline(
                truth['captures'][0]['geometry'], truth['pre_retry']['geometry'])):
            require(out is None and check['reason'] == 'unchanged_source_view'
                    and check['state'] == 'unknown', 'Reused blocked view')
            return
    else:
        require('changed_fraction' not in check, 'Unexpected source comparison')
    if out is None:
        require(check['state'] == 'unknown' and
                check['reason'] == ('model_error' if check['image'] else 'missing_frame'),
                'Unexplained missing observation')
        return
    require(check['image'] is not None, 'Unlinked source image')
    state, reason, move = source_gate(out, check['inspection'], check.get('fit_failed', False))
    require(check['state'] == state and check['reason'] == reason and check['need_motion'] is move,
            'Wrong source gate')


def _source_motion(decision, packet, item):
    from t4_handover import MAX_OBSERVE_STEPS
    checks = decision['prechecks']
    motion = item['info'].get('source_observation')
    active = bool(checks and checks[0].get('need_motion'))
    require(active == (motion is not None), 'Missing or unrequested source motion')
    if not active:
        return 0
    ticks = motion['steps_used']
    require(type(ticks) is int and 0 <= ticks <= min(MAX_OBSERVE_STEPS, item['steps_used'])
            and motion['start_step'] == packet['feedback']['start_step'], 'Unaccounted observation steps')
    ready = motion['status'] == 'ready'
    require(ready == (len(checks) == 2), 'Retry requires a completed retreat')
    if ready:
        proof = motion['motion']
        require((packet['version'] in (VERSION,V28,V27,V26,V25,V24,PREVIOUS) or decision.get('landing_visual') == 'succeeded')
                and proof['status'] == 'ready'
                and proof['steps'] == ticks and ticks > 0 and proof['stable_steps'] >= 3
                and .070 <= proof['travel_m'] <= (.13 if packet['version'] in (VERSION,V28,V27,V26,V25,V24,PREVIOUS) else .12),
                'Unverified observation pose')
    else:
        require(motion['status'] in ('blocked', 'running', 'pending') and not item['success']
                and ticks == item['steps_used'], 'Action after incomplete source motion')
    return ticks


def check_prechecks(decision, packet, truth, item):
    """Replay preparation, including a single optional pre-action re-render."""
    skill, checks = item['skill'], decision['prechecks']
    if skill==PICKS[1] and packet['version'] in (VERSION,V28,V27,V26,V25):
        from t4_search_audit import check_search
        return check_search(packet,decision,truth,item)
    require(type(checks) is list and len(checks) <= 2, 'Invalid visual prechecks')
    retry = len(checks) == 2
    station = packet['version'] in (VERSION, V28, V27, V26, V25, V24, PREVIOUS, LAST_FIXED) and skill == PICKS[1]
    ticks = _source_motion(decision, packet, item) if station else 0
    require(('pre_retry' in packet) == retry == ('pre_retry' in truth),
            'Precheck retry image or stamp mismatch')
    # ExecutionRunner checks the global budget before calling prepare().
    exhausted = (item['status'] == 'timeout' and not item['steps_used']
                 and item['info'].get('limit_source') == 'global_task_budget'
                 and item['budget_remaining'] == 0)
    require(bool(checks) == (skill in PRECHECK and not exhausted), 'Missing or unexpected precheck')
    if skill in PICKS:
        require('waypoint_pos' not in item['target'], 'Precomputed visual pick position')
    for i, check in enumerate(checks):
        view = packet['pre_retry'] if i else packet['images'][0]
        require(check['image'] == view and check['state'] in STATES, 'Unlinked precheck')
        out = check.get('output')
        if station:
            _source_check(check, out, i == 1, ticks > 0, packet['version']==LAST_FIXED, truth)
        elif out is None:
            reason = 'missing_frame' if view is None else 'model_error'
            require(check['state'] == 'unknown' and check['reason'] == reason,
                    'Precheck without visual evidence')
        else:
            require(view and out['scope'] == 'precondition' and out['visual'] in STATES
                    and type(out['reason']) is str, 'Invalid precheck output')
            if skill in PICKS and out['visual'] == 'succeeded' and check['state'] == 'unknown':
                require(check['reason'] == 'invalid_depth_target', 'Unexpected localization failure')
            else:
                require(check['state'] == out['visual'] and check['reason'] == out['reason'],
                        'Changed visual precondition')
        if i == 0 and not (station and check.get('need_motion')):
            require(retry == (out is not None and check['state'] == 'unknown'),
                    'Unjustified or missing precheck retry')
        localized = skill in PICKS and check['state'] == 'succeeded'
        require(('localization' in check) == localized, 'Missing or unexpected localization')
        if localized:
            point = check['localization']
            center = point.get('center_m')
            xy = out.get('object_xy' if station and packet['version'] in (VERSION,V28,V27,V26,V25,V24,PREVIOUS) else 'apple_xy')
            require(isinstance(center, list) and len(center) == 3 and
                    all(type(v) in (float, int) and math.isfinite(v) for v in center)
                    and isinstance(xy, list) and len(xy) == 2
                    and all(type(v) in (float, int) and 0 <= v <= 1 for v in xy),
                    'Invalid visual pick coordinates')
            pixels = [xy[0]*(view['width']-1), xy[1]*(view['height']-1)]
            stamp = truth['pre_retry'] if i else truth['captures'][0]
            require(isinstance(stamp, dict) and isinstance(stamp.get('geometry'), dict)
                    and point.get('pixel_xy') == pixels and point.get('source') in
                    ('DistanceToImagePlane', 'DepthLinear') and
                    point['source'] == stamp['geometry'].get('source'),
                    'Localization does not match selected RGB-D pixel')
    if 'visual_target_m' in item['info']:
        require(checks and 'localization' in checks[-1] and
                item['info']['visual_target_m'] == checks[-1]['localization']['center_m'],
                'Visual target differs from executor target')
    if checks and checks[-1]['state'] != 'succeeded':
        motion = item['info'].get('source_observation', {}) if station else {}
        stopped = motion and motion['status'] != 'ready' and item['status'] in ('unknown','failed','timeout')
        require((stopped or (item['status'] == 'unknown' and item['reason'] == 'visual_precondition_blocked'))
                and item['steps_used'] == ticks and not item['info']['execution_started']
                and not item['info'].get('operation_started'),
                'Execution despite blocked visual precondition')
    if station:
        started = (checks and checks[-1]['state'] == 'succeeded' and item['steps_used'] > ticks
                   and item['info'].get('execution_started'))
        if not started:
            require(len(decision['attempts']) == 1 and decision['state'] == 'unknown'
                    and decision['attempts'][0]['reason'] in ('no_pick_step','insufficient_motion'),
                    'Unstarted Franka pick cannot have a postcondition')
    return ticks


def check_requests(decision, packet, ticks=0, started=True):
    station = packet['version'] in (VERSION, V28, V27, V26, V25, V24, PREVIOUS, LAST_FIXED) and packet['skill'] == PICKS[1]
    expected = [('pre', [c['image']['sha256']]) for c in decision['prechecks']
                if c['image'] and not (station and c['reason'] == 'unchanged_source_view')]
    if station and packet['version'] in (VERSION,V28,V27,V26,V25):
        from t4_search_audit import expected_requests
        expected=expected_requests(decision['prechecks'])
    if 'sequence' in packet:
        refs = dict(packet['sequence']['frames'], after=packet['images'][1])
        if packet['version'] in (VERSION,V28) and packet['sequence']['trials']:
            pre=decision['prechecks'][-1]['image']
            refs[pre['role']]=pre
        for a in decision['attempts']:
            if a['roles']:
                expected.append(('post', [refs[k]['sha256'] for k in a['roles']]))
                if 'motion_context' in a:
                    expected.append(('post', [refs[k]['sha256'] for k in ('k3','k4','k5')]))
    elif (packet['skill'] in VISUAL_SKILLS and (not station or started) and
          packet['feedback']['end_step'] > packet['feedback']['start_step'] + ticks):
        for n in range(2, len(packet['images'])+1):
            refs = packet['images'][:n]
            if station and 'pre_retry' in packet:
                refs[0] = packet['pre_retry']
            if all(refs):
                expected.append(('post', [r['sha256'] for r in refs]))
    requests = decision['requests']
    require([(r['stage'], r['images']) for r in requests] == expected and
            all(type(r['seconds']) in (float, int) and math.isfinite(r['seconds']) and
                r['seconds'] >= 0 for r in requests), 'Mismatched VLM requests or timings')
    return len(requests), sum(r['seconds'] for r in requests)


def wrist_diagnostic(index, packet, item, decision, wrist):
    """Explain an audited visual gate offline, without feeding execution data back to it."""
    calls = sum(r['stage'] == 'post' for r in decision['requests'])
    details = dict(execution_phase=item['phase'], execution_reason=item['reason'],
                   temporal_requests=calls)
    if packet['version'] != 'merom-apple-t4-vlm-v2' or any(k in wrist for k in details):
        require(digest({k: wrist.get(k) for k in details}) == digest(details),
                'Incorrect wrist execution diagnostic')
    checks, last = decision['prechecks'], decision['attempts'][-1]
    if packet['version'] in (VERSION,V28,V27,V26):
        from t4_fusion import legacy_motion_conflict
        first=decision['attempts'][0]
        details.update(
            motion_conflict=bool(packet['version']==V26 and first.get('roles')
                                 and legacy_motion_conflict(first['output'])),
            motion_observations=[a['output'].get('observations',{}).get('follows_gripper')
                                 for a in decision['attempts'] if a.get('roles')],
            separation_observations=[a['output'].get('observations',{}).get('separates_from_table')
                                     for a in decision['attempts'] if a.get('roles')],
            primary_flow=first.get('flow'), terminal_flow=last.get('terminal_flow'),
            inspection_requested=bool(item['info'].get('held_observation')))
    if packet['version'] in (VERSION,V28,V27):
        fusion = decision.get('fusion', {})
        plan = fusion.get('review') or {}
        held = item['info'].get('held_observation') or {}
        fresh = len(decision['attempts']) == 2
        cause = plan.get('reason', 'no_lift_sequence')
        if held:
            cause = ('fresh_view' if fresh else 'insufficient_view_change'
                     if held['status']=='ready' else held.get('reason') or held['status'])
        details.update(
            motion_conflict=plan.get('motion_conflict', False),
            raw_evidence_conflict=plan.get('raw_evidence_conflict', False),
            semantic_geometry_conflict=plan.get('semantic_geometry_conflict', False),
            sensor_disagreement=plan.get('sensor_disagreement', False),
            prose_alert=plan.get('prose_alert', False),
            inspection_eligible=plan.get('eligible', False),
            motion_context_read='motion_context' in first,
            review_reason=plan.get('reason'), inspection_outcome=cause,
            inspection_executed=held.get('steps_used', 0)>0,
            motion_ready=held.get('status')=='ready', new_view_valid=fresh,
            conflict_resolved=fusion.get('path')=='reobserved_motion',
            separation=fusion.get('separation'), visual_roles=packet['sequence']['trials'])
    started = item['info'].get('execution_started', bool(item['steps_used']))
    skip = None
    if not calls:
        if checks and checks[-1]['state'] != 'succeeded':
            skip = 'precondition_blocked'
        elif not started:
            skip = 'execution_not_started'
        elif item['status'] != 'succeeded':
            skip = ('execution_stopped_before_sequence' if wrist['samples']
                    else 'execution_stopped_before_sampling')
        else:
            skip = 'insufficient_motion' if wrist['samples'] else 'no_motion_samples'
    if packet['version'] in (VERSION,V28):
        if not calls and first['reason'] in ('unstable_endpoint','indistinct_frames'):
            skip=first['reason']
        details['flow_mode']='diagnostic_only'
        details['post_steps']=[]
        if calls:
            refs=dict(packet['sequence']['frames'],after=packet['images'][1])
            pre=checks[-1]['image']
            refs[pre['role']]=pre
            details['post_steps']=[[refs[k]['sim_step'] for k in trial]
                                   for trial in packet['sequence']['trials']]
    if packet['version']==VERSION:
        details.update(support=first.get('support'),terminal_support=last.get('terminal_support'),
            capture_only=first.get('capture_only',False),inspection_image_stable=first.get('image_stable'),
            motion_observations=[a['geometry']['state'] for a in decision['attempts'] if a['roles']],
            separation_observations=[a['output'].get('observations',{}).get('support_view')
                                     for a in decision['attempts'] if a['roles']])
        if held and (held.get('status')!='ready' or not first.get('image_stable')):
            details['inspection_outcome']=held.get('reason') if held['status']!='ready' else 'unsteady_images'
    # An empty trial is the safety gate's fallback. It is not a model response.
    status = ('not_requested' if not calls else
              'evaluated' if 'observations' in last['output'] else 'model_error')
    return dict(command_index=index, agent=packet['agent'], execution_status=item['status'], execution_started=started,
                held_observation=item['info'].get('held_observation'),
                fusion_reason=decision.get('fusion',{}).get('reason'),
                fusion_path=decision.get('fusion',{}).get('path'),
                lift_trace_frames=len(decision['attempts'][0].get('lift_trace',{})),
                frame_quality=wrist.get('selection'),
                primary_geometry=decision['attempts'][0]['geometry']['state'],
                terminal_geometry=decision.get('fusion',{}).get('terminal',
                                    last.get('terminal_geometry',{}).get('state')),
                operation_started=item['info'].get('operation_started'), temporal_status=status,
                skip_reason=skip, model_result=last['visual'] if status == 'evaluated' else None,
                geometry_result=last['geometry']['state'] if calls else None,
                fused_state=decision['state'], **details)


def audit(root, rows=None, control=None):
    root = Path(root)
    folder = root/'planner'
    require(not folder.is_symlink() and not (folder/'rgb').is_symlink() and
            {p.name for p in folder.iterdir()} == {'inputs.jsonl', 'rgb'} and
            not (folder/'inputs.jsonl').is_symlink(), 'Unexpected planner files')
    if rows is None:
        rows = read_rows(root/'feedback-t2.jsonl')
    replay(rows)
    dispatches = [r['message'] for r in rows if r['message']['type'] == 'dispatch']
    ends = [row['message'] for row in rows if row['message']['type'] == 'result']
    packets = read_rows(folder/'inputs.jsonl')
    require(packets and all(p.get('version') == packets[0].get('version') for p in packets),
            'Empty or mixed T4 versions')
    decisions = read_rows(root/'model/decisions.jsonl')
    truths = read_rows(root/'evaluation/truth.jsonl')
    require(len(dispatches) == len(ends) == len(packets) == len(decisions) == len(truths) > 0,
            'Incomplete trace')
    if control is None:
        control = 'prechecks' in decisions[0]
    require(all(('prechecks' in d) is control for d in decisions), 'Mixed or incorrect visual mode')
    if control:
        model = decisions[0].get('model')
        require(isinstance(model, str) and model.startswith('vlm:') and len(model) > 4
                and all(d.get('model') == model for d in decisions), 'Missing or changed VLM identity')
    require(all(p['version']==packets[0]['version'] for p in packets),'Mixed evidence versions')
    mode = truths[0]['mode']
    frame_sources = {}
    clock, mounts, files, previous, confusion = {}, {}, set(), {}, {}
    depth_files = set()
    landing_visual = None
    counts = dict(visual_checks=0, pre_reobservations=0, vlm_requests=0, vlm_seconds=0.,
                  conflicts=0, reobservations=0, wrist_samples=0, temporal_checks=0,
                  source_diagnostics=[], source_motion_steps=0, inspection_steps=0,
                  wrist_retries=0, wrist_missing=0, wrist_unknown=0, wrist_diagnostics=[],
                  verifier_retries=0, observation_restored=0,
                  fault_commands=0, recovery_commands=0,
                  missing_frames=0, missing_truth=0, model_errors=0, recovered_model_errors=0, sensor_retries=0)
    for index, (message, packet, decision, truth) in enumerate(zip(ends, packets, decisions, truths), 1):
        ((agent, item),) = message['results'].items()
        ident = identity(message, agent, item['skill'])
        check_public(packet, ident, item, mode)
        actual = labels(item)
        check_attempts(decision, packet, ident, actual)
        hand = packet['version'] in (VERSION,V28,V27,V26,V25,V24,PREVIOUS) and item['skill']==PICKS[1]
        temporal = control and (item['skill'] == PICKS[0] or hand)
        require(('sequence' in packet) == temporal == ('wrist' in truth), 'Wrong wrist policy')
        if temporal:
            if packet['version'] in (VERSION,V28,V27,V26,V25,V24):
                from t4_cycle_audit import check_cycle
                check_cycle(packet, decision, truth)
                counts['inspection_steps'] += truth['info'].get('held_observation',{}).get('steps_used',0)
            elif hand:
                from t4_hand_audit import check_hand_sequence
                check_hand_sequence(packet, decision, truth)
                counts['inspection_steps'] += truth['info'].get('held_observation',{}).get('steps_used',0)
            else:
                check_sequence(packet, decision, truth)
            counts['wrist_samples'] += truth['wrist']['samples']
            counts['wrist_missing'] += truth['wrist']['missing']
            counts['temporal_checks'] += sum(bool(a['roles']) + int('motion_context' in a)
                                             for a in decision['attempts'])
            counts['wrist_unknown'] += int(decision['state'] == 'unknown')
            counts['wrist_retries'] += len(decision['attempts'])-1
            counts['reobservations'] += len(decision['attempts'])-1
        required = control and item['skill'] in VISUAL_SKILLS
        dispatch = dispatches[index-1]
        require(dispatch['command_id'] == ident['command_id']
                and dispatch.get('visual_required', False) is required, 'Wrong visual dispatch policy')
        ticks = 0
        if control:
            ticks = check_prechecks(decision, packet, truth, item)
            calls, elapsed = check_requests(decision, packet, ticks, item['info'].get('execution_started'))
            if item['skill'] == 'quadrotor_land':
                landing_visual = decision['state']
            if item['skill'] == PICKS[1] and packet['version'] in (VERSION,V28,V27,V26,V25,V24,PREVIOUS,LAST_FIXED):
                require(decision['landing_visual'] == landing_visual, 'Wrong landing visual history')
                if packet['version'] in (VERSION,V28,V27,V26,V25):
                    from t4_search_audit import errors
                    recovered,unresolved=errors(decision['prechecks'])
                    counts['model_errors']+=unresolved
                    counts['recovered_model_errors']+=recovered
                counts['source_motion_steps'] += ticks
                counts['source_diagnostics'].append(dict(
                    command_index=index, landing_visual=landing_visual, motion_steps=ticks,
                    rounds=item['info'].get('source_observation',{}).get('rounds',[]),
                    views=len(decision['prechecks']),
                    motion=item['info'].get('source_observation', {}).get('reason'),
                    execution_started=item['info']['execution_started'],
                    checks=[dict(step=(c['image'] or {}).get('sim_step'), state=c['state'],
                                 reason=c['reason'], visual=c.get('output',{}).get('visual'),
                                 service_errors=[x['error'] for x in c.get('calls',[]) if 'error' in x],
                                 probe=c.get('probe'), coverage_cells=len(c.get('memory',{}).get('coverage',[])),
                                 relation=c.get('confirmation',{}).get('visual'), exhausted=c.get('exhausted'),
                                 identity_cue=c.get('confirmation',{}).get('identity_cue'),
                                 identity_fit=c.get('confirmation',{}).get('identity_fit'),
                                 target_inside=c.get('confirmation',{}).get('target_inside'),
                                 container=c.get('output',{}).get('source_container'),
                                 visibility=c.get('output',{}).get('visibility'),
                                 target=c.get('output',{}).get('target', c.get('output',{}).get('apple')),
                                 source_box=c.get('output',{}).get('source_box'),
                                 geometry=c.get('inspection',{}).get('reason'),
                                 arm_fraction=c.get('inspection',{}).get('arm_fraction'),
                                 changed_fraction=c.get('changed_fraction'),
                                 foreground=c.get('inspection',{}).get('foreground_fraction'))
                            for c in decision['prechecks']]))
            if temporal:
                counts['wrist_diagnostics'].append(
                    wrist_diagnostic(index, packet, item, decision, truth['wrist']))
            counts['vlm_requests'] += calls
            counts['vlm_seconds'] += elapsed
        else:
            require('pre_retry' not in packet and 'pre_retry' not in truth, 'Unexpected shadow precheck')
        info = dict(item['info'])
        if required:
            counts['visual_checks'] += 1
            require(item['evidence'].get('t4_visual') == visual_gate(decision),
                    'Visual gate does not match decision')
            # The runner appends this field *after* recording the physical result.
            # Preserve a genuinely empty evidence mapping in the original info.
            original = dict(info.pop('evidence'))
            original.pop('t4_visual')
            if original or 'evidence' in truth['info']:
                info['evidence'] = original
        else:
            require('t4_visual' not in item['evidence'], 'Unexpected visual gate')
        require(all(truth[k] == v for k, v in ident.items()) and truth['source'] == 'evaluation_only'
                and truth['mode'] == mode and truth['status'] == item['status']
                and truth['info'] == info and truth['labels'] == actual,
                'Wrong evaluator link, label or source')
        views = packet['images']
        require(len(truth['captures']) == len(views), 'Incomplete capture log')
        captures = list(zip(('before', 'after', 'reobserve'), views, truth['captures']))
        if temporal:
            captures[1:1] = sorted(((key, ref, truth['wrist']['stamps'][key])
                                     for key, ref in packet['sequence']['frames'].items()),
                                    key=lambda row: row[1]['sim_step'])
        if 'search_views' in packet:
            from t4_search_policy import role as search_role
            for j,(ref,stamp) in enumerate(zip(packet['search_views'],truth['search_views']),2):
                captures.insert(j-1,(search_role(j),ref,stamp))
                counts['pre_reobservations'] += 1
        if 'pre_retry' in packet:
            captures.insert(1, ('pre_retry', packet['pre_retry'], truth['pre_retry']))
            counts['pre_reobservations'] += 1
        for role, ref, capture in captures:
            if ref is None:
                require(capture is None, 'Missing public image')
                counts['missing_frames'] += 1
                continue
            name = '{:04d}-{}.png'.format(index, role)
            before = role in ('before', 'pre_retry')
            at = item['sim_step'] - (item['steps_used'] if before else 0)
            if role == 'pre_retry':
                at += ticks
            if temporal and packet['version'] in (VERSION,V28,V27,V26,V25) and hand and (role=='pre_retry' or role.startswith('pre_view')):
                at=ref['sim_step']  # bound by the per-motion ledger above
            if temporal and role.startswith('k'):
                at = ref['sim_step']
            expected = dict(path='rgb/'+name, role=role, sim_step=at, sha256=ref['sha256'],
                            width=ref['width'], height=ref['height'])
            require(digest(ref) == digest(expected) and all(capture[k] == v for k,v in ref.items()),
                    'Image not bound to expected command and step')
            source, seq = capture['camera_id'], capture['frame_id']
            require(type(source) is str and source and type(seq) is int and
                    seq > clock.get(source, -1), 'Stale capture')
            require(mounts.setdefault(agent, source) == source and len(set(mounts.values())) == len(mounts),
                    'Robot camera mismatch')
            if mode == 'isaac':
                require(source == CAMERA_PREFIX+agent, 'Unrecognized robot camera')
                stamp = capture.get('frame_source')
                require(stamp in FRAME_SOURCES and frame_sources.setdefault(agent, stamp) == stamp,
                        'Invalid or mixed camera clock')
            clock[source] = seq
            check_png(folder/'rgb'/name, ref)
            files.add(name)
            if temporal or (control and before and item['skill'] in PICKS):
                depth_files.add(check_depth(root, index, role, capture))
                if mode == 'isaac' and packet['version'] in (VERSION,V28,V27,V26,V25,V24,PREVIOUS,LAST_FIXED) and item['skill'] == PICKS[1]:
                    if hand:
                        from t4_hand_audit import check_sensors
                        check_sensors(capture['geometry'],packet['version'])
                    chain = capture['geometry'].get('arm_chain_m')
                    require(type(chain) is list and len(chain) == 10 and all(
                        type(p) is list and len(p) == 3 and all(type(x) in (int, float)
                        and math.isfinite(x) for x in p) for p in chain),
                        'Missing or invalid Franka encoder chain')
            else:
                require('geometry' not in capture, 'Unexpected depth capture')
        for side in ('before', 'after'):
            sample = truth[side]
            if not sample or (mode == 'isaac' and not (sample.get('apple', {}).get('valid')
                    and isinstance(sample.get('contacts'), list) and 'holder' in sample
                    and 'apple_local_m' in sample.get('basket', {}))):
                counts['missing_truth'] += 1
        keys = {}
        if 'verifier_retry' in truth['keyframes']:
            counts['verifier_retries'] += 1
            retry = keys['verifier_retry'] = truth['keyframes']['verifier_retry']
            if not retry:
                counts['missing_frames'] += 1
            else:
                filename = 'rgb/{:04d}-verifier_retry.png'.format(index)
                require(retry['path'] == filename and retry['role'] == 'verifier_retry' and
                        packet['feedback']['start_step'] <= retry['sim_step'] <= item['sim_step'],
                        'Invalid verifier keyframe clock')
                bound_start=(truth.get('search_views') or [truth.get('pre_retry') or truth['captures'][0]])[-1]
                for bound, sign in ((bound_start, -1),
                                    (truth['captures'][1], 1)):
                    if bound:
                        require(bound['camera_id'] == retry['camera_id'] and
                                sign*(bound['frame_id']-retry['frame_id']) > 0,
                                'Misordered verifier keyframe')
                check_png(root/'evaluation'/filename, retry)
                if mode == 'isaac':
                    require(retry.get('frame_source') in FRAME_SOURCES and
                            frame_sources.setdefault(agent, retry['frame_source']) == retry['frame_source'],
                            'Wrong verifier camera clock')
            if truth['status'] == 'succeeded':
                keys['observation_restored'] = views[1]
                counts['observation_restored'] += 1
        if truth['status'] != 'succeeded':
            keys['fault'] = views[1]
            counts['fault_commands'] += 1
        if truth['recovery_for'] is not None:
            require(previous.get(truth['recovery_for']) in ('failed', 'timeout', 'unknown'),
                    'Recovery not linked to earlier failure')
            keys.update(recovery_start=views[0], recovery_end=views[1])
            counts['recovery_commands'] += 1
        require(truth['keyframes'] == keys, 'Incorrect keyframe')
        previous[ident['command_id']] = truth['status']
        counts['reobservations'] += len(views)-2
        counts['conflicts'] += int(any(a['conflict'] for a in decision['attempts']))
        counts['model_errors'] += sum(i['source'] == 'model' for i in truth['issues'])
        counts['sensor_retries'] += sum(i['source'] in ('before', 'pre_retry', 'after', 'reobserve')
                                        for i in truth['issues'])
        # Navigation and open/return commands are recorded but not VLM predictions.
        if required or not control:
            scope = decision['scope']
            matrix = confusion.setdefault(scope, {})
            bucket = matrix.setdefault(actual[scope], dict.fromkeys(STATES, 0))
            bucket[decision['state']] += 1
    require(files == {f.name for f in (folder/'rgb').iterdir()}, 'Unlisted robot images')
    sensor = root/'sensor'
    if control and sensor.exists():
        require(not sensor.is_symlink() and sensor.is_dir()
                and depth_files == {p.name for p in sensor.iterdir()}, 'Unlisted depth files')
    if packets[0]['version'] in (VERSION,V28,V27,V26):
        wrist=counts['wrist_diagnostics']
        counts['motion_conflicts']=sum(int(row['motion_conflict']) for row in wrist)
        counts['resolved_motion_conflicts']=sum(int(row['fusion_path']=='reobserved_motion') for row in wrist)
        counts['inspection_requests']=sum(int(row['inspection_requested']) for row in wrist)
        if packets[0]['version'] in (VERSION,V28,V27):
            counts['resolved_motion_conflicts']=sum(int(row['motion_conflict'] and
                row['conflict_resolved']) for row in wrist)
            for key, field in (('raw_evidence_conflicts','raw_evidence_conflict'),
                               ('semantic_geometry_conflicts','semantic_geometry_conflict'),
                               ('inspection_executions','inspection_executed'),
                               ('motion_context_reads','motion_context_read'),
                               ('valid_new_views','new_view_valid'),
                               ('resolved_evidence_conflicts','conflict_resolved')):
                counts[key] = sum(int(row[field]) for row in wrist)
    ok = not any(counts[k] for k in ('missing_frames', 'missing_truth', 'model_errors'))
    return dict(verified=ok, mode=mode, control=control, commands=len(ends), frames=len(files),
                frame_sources=frame_sources,
                task_steps=ends[-1]['results'][agent]['sim_step'],
                confusion=confusion, version=packets[0]['version'], **counts)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    summary = audit(parser.parse_args().root)
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary['verified'] else 1)
