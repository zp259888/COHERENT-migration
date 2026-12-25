"""Offline verification of Franka prechecks against recorded RGB-D and model outputs.

A match verifies the measurement and gating logic, including negative outcomes.
v2.1 has no structured container verdict; only visibility can be inspected.
This command never starts Isaac, calls a model or emits a pick coordinate.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'OmniGibson'/'Benchmark'))
from replay_wrist import _frame
from t4_audit import audit, read_rows
from t4_contract import PICKS, VERSION, V28, V27, V26, V25, V24, PREVIOUS, require
from t4_handover import inspect_frame
from t4_source import validate_source
from t4_source_geometry_v22 import inspect_source as legacy_visibility


_LEGACY = ('merom-apple-t4-vlm-v2', 'merom-apple-t4-vlm-v2.1')
_FIXED = 'merom-apple-t4-vlm-v2.2'


def _stamps(root):
    # Keep sensor registration isolated from the evaluation labels that share
    # this journal. _frame verifies PNG + NPY hashes and loads with pickle off.
    with (root/'evaluation/truth.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            samples={'before': row['captures'][0], 'pre_retry': row.get('pre_retry')}
            for view in row.get('search_views',[]):
                if view:
                    samples[view['role']]=view
            yield samples


def _compare_fit(recorded, measured):
    require(type(recorded) is dict and set(recorded) == set(measured),
            'Incorrect localization fields')
    for key, value in measured.items():
        previous = recorded[key]
        if key == 'center_m':
            require(type(previous) is list and len(previous) == 3 and
                    all(type(v) in (float, int) for v in previous), 'Invalid grasp centre')
            delta = float(np.linalg.norm(np.asarray(value) - previous))
            require(delta <= .001, 'Recomputed target differs by more than 1 mm')
        elif key in ('correction_m','bulge_m','inner_support','shoulder_support',
                     'height_m','span_m','support_m'):
            tolerance = .001 if key.endswith('_m') else .01
            require(type(previous) in (int, float) and math.isclose(previous, value, abs_tol=tolerance),
                    'Recomputed surface measurement mismatch')
        else:
            require(value == previous, 'Localization calibration or depth mismatch')
    return round(delta*1000, 4)


def _recompute(root, radius, version, index, decision, stamps):
    rows, first = [], None
    for i, check in enumerate(decision['prechecks']):
        role = 'pre_retry' if i else 'before'
        stamp = stamps[role]
        require(stamp and check['image'], 'Missing source image')
        frame = _frame(root, index, role, stamp)
        rgb, geometry = frame['rgb'], frame['geometry']
        if 'arm_chain_m' in stamp['geometry']:
            geometry['arm_chain_m'] = stamp['geometry']['arm_chain_m']
        if version in (VERSION,V28,V27,V26,V25,V24,PREVIOUS):
            from t4_hand import check_mount
            for key in ('hand_m','hand_wxyz','tcp_m','jaw_m'):
                geometry[key] = stamp['geometry'][key]
            check_mount(geometry)
        result = dict(role=role, step=frame['step'], frame_id=geometry['frame_id'])
        rows.append(result)
        if version in _LEGACY:
            # Never infer a v2.2 source category or a centre from a legacy call.
            result['inspection'] = legacy_visibility(geometry, rgb, {})
            continue
        if i == 0:
            first = frame
        elif frame['step'] > first['step']:
            change = np.abs(rgb.astype(np.int16) - first['rgb']).max(axis=2)
            fraction = float(np.mean(change >= 24))
            require(math.isclose(check['changed_fraction'], fraction, abs_tol=1.e-8),
                    'Source change fraction mismatch')
            result['changed_fraction'] = fraction
            from t4_hand_audit import source_baseline
            if fraction < .005 or (version in (VERSION,V28,V27,V26,V25,V24,PREVIOUS) and not source_baseline(first['geometry'], geometry)):
                require(check['reason'] == 'unchanged_source_view' and check['state'] == 'unknown'
                        and 'output' not in check and 'localization' not in check,
                        'Repeated image used for source confirmation')
                result.update(state='unknown', reason='unchanged_source_view')
                continue
        output = check.get('output')
        if version == _FIXED:
            from t4_handover_v22 import inspect_frame as inspect_fixed
            nominal = radius if radius is not None else check.get('localization', {}).get('radius_m', .035)
            require(type(nominal) in (int, float) and .020 <= nominal <= .055, 'Invalid nominal radius')
            with patch.dict(os.environ, COHERENT_APPLE_RADIUS_M=str(nominal)):
                current = inspect_fixed(geometry, rgb, output)
        else:
            require(validate_source(output), 'Missing or invalid structured source observation')
            current = inspect_frame(geometry, rgb, output)
        for key in ('state', 'reason', 'need_motion', 'inspection', 'fit_failed'):
            require((key in current) == (key in check) and current.get(key) == check.get(key),
                    'Source recomputation mismatch for '+key)
        require(('localization' in check) == ('localization' in current),
                'Source localization presence mismatch')
        if 'localization' in current:
            result['center_delta_mm'] = _compare_fit(check['localization'], current.pop('localization'))
        result.update(current)
    return rows


def _search(root,index,decision,stamps,legacy=False):
    from t4_search import inspect_view, candidate, crop_view
    from t4_search_policy import role, decide
    history,images,report=[],[],[]
    for i,c in enumerate(decision['prechecks']):
        name=role(i)
        frame=_frame(root,index,name,stamps[name])
        g,rgb=frame['geometry'],frame['rgb']
        check=dict(image=c['image'], calls=c['calls'], **inspect_view(g,rgb,history,images))
        row=dict(role=name,step=frame['step'],frame_id=g['frame_id'])
        if 'output' in c:
            check['output']=c['output']
            facts,fix=candidate(g,rgb,c['output'])
            check.update(facts)
            if fix:
                _,check['crop']=crop_view(rgb,c['output']['source_box'])
                if 'confirmation' in c:
                    check['confirmation']=c['confirmation']
        check.update(decide(history,check,legacy=legacy))
        if check['state']=='succeeded':
            row['center_delta_mm']=_compare_fit(c['localization'],fix)
            check['localization']=c['localization']
        require(check==c,'Non-reproducible search memory, RGB crop, or decision')
        row.update({k:check[k] for k in ('reason','state','probe','need_motion','calls','novel',
                   'changed_fraction','inspection','confirmation','exhausted') if k in check})
        row['coverage_cells']=len(check['memory']['coverage'])
        history.append(check)
        images.append(rgb)
        report.append(row)
    return report


def _replay(root):
    summary = audit(root, control=True)
    if not summary['verified']:
        return dict(verified=False, reason='evidence_audit_failed')
    version = summary['version']
    legacy = version in _LEGACY
    require(legacy or version in (VERSION, V28, V27, V26, V25, V24, PREVIOUS, _FIXED), 'Unsupported source replay version')
    manifest = root/'manifest.json'
    radius = json.loads(manifest.read_bytes()).get('apple_radius_m') if manifest.exists() else None
    packets = read_rows(root/'planner/inputs.jsonl')
    decisions = read_rows(root/'model/decisions.jsonl')
    picks = []
    for index, (packet, decision, stamps) in enumerate(zip(packets, decisions, _stamps(root)), 1):
        if packet['skill'] != PICKS[1]:
            continue
        from t4_hand import replay_mount
        from contextlib import nullcontext
        mount = replay_mount(version) if version in (VERSION,V28,V27,V26,V25,V24,PREVIOUS) else nullcontext()
        with mount:
            checks = (_search(root,index,decision,stamps,version==V25) if version in (VERSION,V28,V27,V26,V25) else
                      _recompute(root, radius, version, index, decision, stamps))
        picks.append(dict(command_index=index, prechecks=checks))
    if not picks or any(not row['prechecks'] for row in picks):
        return dict(verified=False, reason='no_source_precheck', version=version, picks=picks)
    return dict(verified=True, reason='legacy_visibility_only' if legacy else 'matched',
                version=version, source_gate_replayed=not legacy, picks=picks)


def replay(root):
    """Only return success for audited records with reproducible observations."""
    try:
        return _replay(Path(root))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError, OverflowError,
            EOFError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(verified=False, reason='source_replay_failed', error=str(exc))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory containing feedback-t2.jsonl')
    report = replay(parser.parse_args().root)
    print(json.dumps(report, allow_nan=False, indent=2))
    raise SystemExit(0 if report['verified'] else 1)
