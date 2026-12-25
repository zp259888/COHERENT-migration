"""Replay Aliengo and Franka wrist measurements from a complete T4 run directory.

Requires NumPy and SciPy. Does not start Isaac or call the VLM. A verified
replay means the recorded measurements agree, including a failure or unknown.
Each attempt's state describes geometry alone. Its fused_state also accounts
for the audited visual, actuator and terminal evidence. For v2.8+ optical
flow discrepancies are reported separately and never change this verdict.
"""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'OmniGibson'/'Benchmark'))
from t4_audit import audit, check_depth, check_png, read_rows
from t4_contract import PICKS, VERSION, V28, V27, V26, V25, V24, require
from t4_geometry import evaluate
from t4_hand import check_mount
from t4_hand_review import measure, moved_view
from t4_handover import inspect_frame
from t4_localization import locate_apple
from t4_temporal import different


TOLERANCE_M = .001


def _frame(root, index, role, stamp):
    """Only pass RGB, paired depth, camera calibration and robot measurements."""
    raw = check_png(root/'planner'/'rgb'/'{:04d}-{}.png'.format(index, role), stamp)
    height, width = stamp['height'], stamp['width']
    # check_png verifies every PNG row has the zero filter.
    rgb = np.frombuffer(raw, np.uint8).reshape(height, 1 + 3*width)[:, 1:].reshape(height, width, 3)
    name = check_depth(root, index, role, stamp)
    depth = np.load(root/'sensor'/name, allow_pickle=False)
    require(isinstance(depth, np.ndarray) and depth.shape == (height, width)
            and depth.dtype.kind == 'f', 'Invalid wrist depth array')
    calibration = {k: stamp['geometry'][k] for k in
                   ('source', 'camera_id', 'frame_id', 'focal_px', 'position_m', 'usd_wxyz')}
    for key in ('arm_chain_m', 'hand_m', 'hand_wxyz', 'jaw_m', 'tcp_m'):
        if key in stamp['geometry']:
            calibration[key] = stamp['geometry'][key]
    return dict(step=stamp['sim_step'], rgb=rgb, geometry=dict(calibration, depth_m=depth))


def _localize(root, index, check, stamps):
    role = check['image']['role']
    frame = _frame(root, index, role, stamps[role])
    previous = check['localization']
    radius = previous['radius_m']
    require(type(radius) in (int, float) and .020 <= radius <= .055, 'Invalid apple radius')
    # Replay the original nominal radius independently of the reviewer's shell.
    with patch.dict(os.environ, COHERENT_APPLE_RADIUS_M=str(radius)):
        fit = locate_apple(frame['geometry'], check['output']['apple_xy'])
    delta = np.linalg.norm(np.asarray(fit['center_m']) - previous['center_m'])
    require(delta <= TOLERANCE_M, 'Recomputed wrist target differs by more than 1 mm')
    return fit, round(float(delta)*1000, 4)


def _compare(expected, measured):
    require(expected['state'] == measured['state'] and expected['reason'] == measured['reason'],
            'Wrist geometry verdict mismatch')
    if 'measurements' not in measured:
        require(expected == measured and measured['state'] == 'unknown'
                and measured['reason'] in ('invalid_geometry', 'missing_terminal_sample'),
                'Unverified wrist geometry')
        return
    require(('skipped' in expected) == ('skipped' in measured),
            'Missing or unexpected skipped lift sample')
    if 'skipped' in measured:
        prior, actual = expected['skipped'], measured['skipped']
        require(set(prior) == set(actual) and prior['step'] == actual['step']
                and prior['reason'] == actual['reason']
                and abs(prior['camera_travel_m'] - actual['camera_travel_m']) <= TOLERANCE_M,
                'Unreproducible skipped lift sample')
    old, new = expected['measurements'], measured['measurements']
    require(isinstance(old, list) and len(old) == len(new), 'Wrist measurement count mismatch')
    for a, b in zip(old, new):
        require(set(a) == set(b) and type(a['step']) is int and a['step'] == b['step']
                and type(a['samples']) is int and abs(a['samples'] - b['samples']) <= .01*b['samples'],
                'Wrist sample count or clock mismatch')
        for key in b:
            if key.endswith(('_m', '_fraction')):
                require(type(a[key]) in (float, int) and abs(a[key] - b[key]) <= (TOLERANCE_M if key.endswith('_m') else .00001),
                        'Recomputed wrist measurement mismatch for ' + key)


def _replay_pick(root, index, decision, stamps):
    fit, delta = _localize(root, index, decision['prechecks'][-1], stamps)
    roles = {role for attempt in decision['attempts'] for role in attempt['roles']}
    frames = {role: _frame(root, index, role, stamps[role]) for role in sorted(roles)}
    require(all(different(a, b) for a, b in combinations(frames.values(), 2)),
            'Wrist sequence contains repeated or near-identical frames')
    results = []
    for attempt in decision['attempts']:
        # The model may revisit approach on retry. Geometric motion always
        # starts at closure, measured against the same final RGB-D frame.
        keys = ['k3', attempt['roles'][1], 'after']
        measured = evaluate([frames[k] for k in keys], fit['center_m'], radius_m=fit['radius_m'])
        _compare(attempt['geometry'], measured)
        results.append(dict(visual_roles=attempt['roles'], geometry_roles=keys,
                            visual=attempt['visual'], fused_state=attempt['state'], **measured))
    return dict(command_index=index, center_delta_mm=delta, attempts=results)


def _replay_hand(root, index, decision, stamps):
    """Rebuild the source fix and both lift gates from this moving wrist only."""
    frames = {}
    for role, stamp in stamps.items():
        if stamp is None:
            continue
        frame = frames[role] = _frame(root, index, role, stamp)
        check_mount(frame['geometry'])
    check = decision['prechecks'][-1]
    pre = frames[check['image']['role']]
    current = inspect_frame(pre['geometry'], pre['rgb'], check['output'])
    require(check['state'] == current['state'] == 'succeeded',
            'Unable to reconstruct the current source localization')
    fix = current['localization']
    delta = np.linalg.norm(np.asarray(fix['center_m']) - check['localization']['center_m'])
    require(delta <= TOLERANCE_M, 'Recomputed wrist target differs by more than 1 mm')

    primary = ['k3', 'k4', 'k5']
    base = [frames[key] for key in primary]
    require(all(different(a, b) for a, b in combinations(base, 2)),
            'Repeated or stale lift evidence')
    final = frames.get('after')
    results = []
    for i, attempt in enumerate(decision['attempts']):
        roles = attempt['roles']
        keys = primary
        if i:
            require(moved_view(base[-1], final) and all(different(f, final) for f in base),
                    'Insufficient change in the supplementary wrist view')
            use_approach = 'k2' in frames and all(different(frames['k2'], f) for f in base+[final])
            require(roles == ['k2' if use_approach else 'k3', 'k4', 'after'],
                    'Wrong supplementary wrist selection')
            # An alternate visual context never replaces the closure reference.
            keys = primary + ['after']
        measured = measure([frames[key] for key in keys], fix, lambda *_: None)
        _compare(attempt['geometry'], measured)
        result = dict(visual_roles=roles, geometry_roles=keys, visual=attempt['visual'],
                      fused_state=attempt['state'], **measured)
        if 'terminal_geometry' in attempt:
            # A stationary endpoint can repeat K5 pixels during the stability
            # window. Only a distinct, later sensor sample can close this gate.
            if final and final['step'] > base[-1]['step']:
                terminal = measure(base+[final], fix, lambda *_: None)
            else:
                terminal = dict(state='unknown', reason='missing_terminal_sample')
            _compare(attempt['terminal_geometry'], terminal)
            result['terminal_geometry'] = dict(terminal, geometry_roles=primary+['after'])
        results.append(result)
    return dict(command_index=index, center_delta_mm=round(float(delta)*1000, 4),
                attempts=results)


def _record_flow(row, attempt, field, base, last, fix, advisory):
    """Preserve historical strict replay, isolate optional v2.8 diagnostics."""
    try:
        if field not in attempt:
            if advisory:
                row.setdefault('flow_diagnostics', {})[field] = 'missing'
            return
        from t4_cycle import relative
        from t4_relative_audit import matches_motion
        if field == 'terminal_flow' and not (last and last['step'] > base[-1]['step']):
            computed = dict(state='unknown', reason='missing_terminal_sample')
            matched = attempt[field] == computed
        else:
            samples = base+[last] if field == 'terminal_flow' else base
            computed = relative(samples, fix, lambda *_: None)
            matched = matches_motion(attempt[field], computed)
        row[field] = computed
        if not advisory:
            require(matched, 'Changed or non-reproducible ' + field)
            return
        state = 'matched' if matched else 'mismatch'
        if computed.get('reason') == 'flow_unavailable':
            state = 'unavailable'
    except Exception:
        if not advisory:
            raise
        state = 'unavailable'
    row.setdefault('flow_diagnostics', {})[field] = state


def _replay_cycle(root, index, decision, stamps, window, arm, version):
    from t4_tracking import localize
    from t4_cycle import measure as track, supplemental_roles, _quality, _region, PRIMARY
    from t4_temporal import _location
    frames = {k: _frame(root,index,k,s) for k,s in stamps.items() if s}
    check = decision['prechecks'][-1]
    pre = frames[check['image']['role']]
    if arm:
        for f in frames.values():
            check_mount(f['geometry'])
        current = inspect_frame(pre['geometry'], pre['rgb'], check['output'])
        require(current['state']=='succeeded','Cannot reproduce source precheck')
        fix = current['localization']
    else:
        fix = localize(pre['geometry'],pre['rgb'],check['output']['apple_xy'])
    saved = check['localization']
    delta = np.linalg.norm(np.subtract(fix['center_m'],saved['center_m']))
    require(delta<=TOLERANCE_M and all(np.allclose(fix[k],saved[k],rtol=0,atol=1.e-5)
            for k in ('height_m','span_m','support_m','chroma','object_box')),
            'Visual fix differs from measured source')
    base = [frames[k] for k in PRIMARY]
    require(all(different(x,y) for x,y in combinations(base,2)), 'Stale lift evidence')
    if version == V27:
        from t4_cycle import primary_roles
        require(primary_roles(frames)==decision['attempts'][0]['roles'],
                'Unverified closure comparison frames')
    masks = _region(base[0],fix)
    start = _location(base[0])
    axis = _location(base[-1])-start
    require(np.linalg.norm(axis)>=.010,'Lift baseline too small')
    for k,q in window['selection'].items():
        f = frames[k]
        metrics = _quality(f,base[0],base[-1],masks,fix)
        metrics['fraction'] = round(float((_location(f)-start).dot(axis)/axis.dot(axis)),6)
        require(all(abs(q[key]-v)<.00002 for key,v in metrics.items()),'Changed RGB-D selection')
        if k=='k4b':
            require(all(different(x,f) for x in base) and .19<=metrics['fraction']<=.81
                    and abs(q['fraction']-window['selection']['k4']['fraction'])*np.linalg.norm(axis)
                    >=.005999,'Redundant motion witness')
    def measured(keys):
        return track([frames[k] for k in keys],fix,lambda *_: None)
    last = frames.get('after')
    terminal = (measured(PRIMARY+['after']) if last and last['step']>base[-1]['step'] else
                dict(state='unknown',reason='missing_terminal_sample'))
    results = []
    first=decision['attempts'][0]
    if version==VERSION:
        from t4_support import assess,matches_support
        from t4_cycle import stable_view
        endpoint=frames.get('k6',last)
        require(matches_support(first['support'],assess(base[0],endpoint,fix)),
                'Could not reproduce settled support patch')
        if 'k6' in frames:
            proof=decision['attempts'][-1]['terminal_support']
            require(matches_support(proof,assess(base[0],last,fix)),
                    'Could not reproduce inspection support patch')
            quiet=stable_view([frames.get('ks1'),frames.get('ks2'),last])
            require(quiet==first['image_stable'],'Changed image stability')
    for i,a in enumerate(decision['attempts']):
        keys = PRIMARY+['after'] if i else PRIMARY
        if version in (VERSION,V28):
            endpoint = 'k6' if not i and 'k6' in frames else 'after'
            roles = [check['image']['role'], 'k3', endpoint]
            require(a['roles'] == roles and frames[endpoint]['step'] > base[-1]['step']
                    and all(different(frames[x], frames[y]) for x,y in combinations(roles,2)),
                    'Unverified pre-grasp or settled view')
            if i:
                require(moved_view(frames['k6'], last) and different(frames['k6'], last),
                        'No independent inspection after settling')
                local = _quality(last, frames['k6'], frames['k6'], masks, fix)
                require(local['valid'] >= .25 and local['context_change'] >= .01,
                        'Insufficient depth change near the held object')
        elif i:
            if version == V27:
                require(all(different(frames[k], last) for k in decision['attempts'][0]['roles']),
                        'Repeated closure context after inspection')
            require(supplemental_roles(frames,fix)==a['roles'],'Unverified inspection view')
        motion = terminal if i else measured(keys)
        _compare(a['geometry'],motion)
        row = dict(visual_roles=a['roles'],geometry_roles=keys,visual=a['visual'],
                   fused_state=a['state'],**motion)
        if version==VERSION:
            for key in ('support','terminal_support','image_stable','capture_only'):
                if key in a:
                    row[key]=a[key]
        if not i:
            _record_flow(row, a, 'flow', base, last, fix, version in (VERSION,V28))
        if i == len(decision['attempts'])-1:
            _record_flow(row, a, 'terminal_flow', base, last, fix, version in (VERSION,V28))
        if version in (VERSION,V28) and not i and 'k6' in frames:
            settled = measured(PRIMARY+['k6'])
            _compare(a['settled_geometry'], settled)
            row['settled_geometry'] = dict(settled, geometry_roles=PRIMARY+['k6'])
        if 'lift_trace' in a:
            for role,value in a['lift_trace'].items():
                _compare(value,measured(['k3',role,'k5']))
            row['additional_lift_frames']=len(a['lift_trace'])
        if 'witness_geometry' in a:
            other = measured(['k3','k4b','k5'])
            _compare(a['witness_geometry'],other)
            row['witness_geometry'] = other
        if 'terminal_geometry' in a:
            _compare(a['terminal_geometry'],terminal)
            row['terminal_geometry'] = dict(terminal,geometry_roles=PRIMARY+['after'])
        results.append(row)
    return dict(command_index=index, center_delta_mm=round(float(delta)*1000,4),
                attempts=results, fusion=decision['fusion'])


def replay_wrist(root):
    """Check the complete evidence chain first, then recompute using sensors only."""
    root = Path(root)
    summary = audit(root, control=True)
    # A later model outage can leave a complete earlier lift in the same
    # recording. Expose its measurements for diagnosis only. The whole run
    # remains unverified. Missing frames and all structural errors still stop.
    model_error_only = (summary['model_errors'] and not summary['missing_frames']
                        and not summary['missing_truth'])
    if not summary['verified'] and not model_error_only:
        return dict(verified=False, reason='evidence_audit_failed', attempts=0, picks=[])
    packets = read_rows(root/'planner/inputs.jsonl')
    decisions = read_rows(root/'model/decisions.jsonl')
    # Calibration stamps share the evaluation log with labels. Neither labels
    # nor simulator object/attachment data participate in the computation.
    records = read_rows(root/'evaluation/truth.jsonl')
    picks, incomplete = [], []
    for index, (packet, decision, record) in enumerate(zip(packets, decisions, records), 1):
        if 'sequence' not in packet:
            continue
        if not packet['sequence']['trials']:
            incomplete.append(index)
            continue
        stamps = dict(record['wrist']['stamps'], before=record['captures'][0],
                      pre_retry=record.get('pre_retry'), after=record['captures'][1])
        from t4_hand import replay_mount
        for stamp in record.get('search_views',[]):
            stamps[stamp['role']]=stamp
        from contextlib import nullcontext
        mount = replay_mount(packet['version']) if packet['skill']==PICKS[1] else nullcontext()
        with mount:
            if packet['version'] in (VERSION,V28,V27,V26,V25,V24):
                result = _replay_cycle(root,index,decision,stamps,record['wrist'],
                                       packet['skill']==PICKS[1],packet['version'])
                picks.append(dict(result,skill=packet['skill']))
                continue
            replay = _replay_hand if packet['skill'] == PICKS[1] else _replay_pick
            picks.append(dict(replay(root, index, decision, stamps), skill=packet['skill']))
    reason = 'matched' if picks else 'no_complete_sequence'
    if picks and incomplete:
        reason = 'incomplete_sequences'
    if not summary['verified']:
        reason = 'evidence_audit_failed'
    return dict(verified=reason == 'matched', reason=reason, incomplete_commands=incomplete,
                model_errors=summary['model_errors'],
                attempts=sum(len(p['attempts']) for p in picks), picks=picks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory containing feedback-t2.jsonl')
    args = parser.parse_args()
    try:
        report = replay_wrist(args.root)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError,
            EOFError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise SystemExit('Wrist replay failed: {}'.format(exc))
    print(json.dumps(report, allow_nan=False, indent=2))
    raise SystemExit(0 if report['verified'] else 1)
