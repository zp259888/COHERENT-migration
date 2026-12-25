"""Offline v2.2/v2.3 sensor experiment, not a v2.9 execution or acceptance test.

Only the historical lift endpoint is available on Aliengo. We cannot fabricate
a separate K5, a fresh inspection, or the model response to either view.
"""
import argparse
import json
from pathlib import Path

from replay_wrist import _frame, audit, read_rows
from t4_contract import PICKS, require
from t4_fusion import informative
from t4_tracking import evaluate, localize
from t4_tracking_audit import strong_track, valid_track


def compare(root):
    root = Path(root)
    summary = audit(root,control=True)
    require(summary['verified'] and summary['version'] in
            ('merom-apple-t4-vlm-v2.2','merom-apple-t4-vlm-v2.3'),
            'Expected a complete, audited v2.2/v2.3 log')
    packets = read_rows(root/'planner/inputs.jsonl')
    decisions = read_rows(root/'model/decisions.jsonl')
    captures = read_rows(root/'evaluation/truth.jsonl')
    results = []
    for i,(p,d,record) in enumerate(zip(packets,decisions,captures),1):
        if p['skill']!=PICKS[0] or not p.get('sequence',{}).get('trials'):
            continue
        stamps = dict(record['wrist']['stamps'],before=record['captures'][0],
                      pre_retry=record.get('pre_retry'),after=record['captures'][1])
        check = d['prechecks'][-1]
        pre = check['image']['role']
        current = _frame(root,i,pre,stamps[pre])
        fix = localize(current['geometry'],current['rgb'],check['output']['apple_xy'])
        history = []
        for mid in ('k4','k4b'):
            if mid not in stamps:
                continue
            roles = ['k3',mid,'after']
            frames = [_frame(root,i,k,stamps[k]) for k in roles]
            track = evaluate(frames,fix)
            require(valid_track(track,[f['step'] for f in frames]),'Invalid sensor trajectory')
            match = next((a for a in d['attempts'] if a['roles']==roles),None)
            history.append(dict(roles=roles,strong_track=strong_track(track),track=track,
                recorded_visual=match['visual'] if match else None,
                evidence_path=informative(match['output'],track) if match else None))
        results.append(dict(command_index=i,original_decision=d['state'],fix=fix,tests=history))
    require(results,'No usable Aliengo sequence')
    return dict(mode='sensor_test_only',version=summary['version'],independent_k5=False,
                new_model_calls=0,experiments=results)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    print(json.dumps(compare(parser.parse_args().root),indent=2,allow_nan=False))

