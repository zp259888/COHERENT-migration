"""Replay a historical rejected first source request without any new VLM call.

Try a second rejected request to exercise the conservative recovery branch.
No motion, no image synthesis, no simulator or target data. A geometric path
candidate alone cannot certify IK, clearance, rendering or pickup.
"""
import argparse
import json
from pathlib import Path
import re

from replay_wrist import _frame, audit, read_rows
import numpy as np
from scipy.spatial.transform import Rotation
from t4_contract import V24, PREVIOUS, PICKS, require
from t4_hand import hand_frame, replay_mount
from t4_franka_observe import _moves
from t4_search import inspect_view
from t4_search_policy import decide, retryable
from t4_vlm import VLMError, source_error_code


def diagnose(root):
    root=Path(root)
    old=audit(root,control=True)
    version=old['version']
    require(version in (V24,PREVIOUS),'Use a v2.3 or v2.4 wrist recording')
    records=read_rows(root/'evaluation/truth.jsonl')
    decisions=read_rows(root/'model/decisions.jsonl')
    report=[]
    for i,(row,decision) in enumerate(zip(records,decisions),1):
        if decision['skill']!=PICKS[1] or not decision['prechecks']:
            continue
        check=decision['prechecks'][0]
        if check['reason']!='model_error' or not check['image']:
            continue
        error=next((e['detail'] for e in row['issues'] if e['source']=='model'),'')
        token=re.fullmatch(r"VLMError\('([a-z0-9_]+)'\)",error)
        code=source_error_code(VLMError(token[1])) if token else 'model_error'
        # _frame verifies the image and depth hashes and whitelists only
        # calibration, wrist measurements, sensor clocks and the RGB-D pair.
        frame=_frame(root,i,'before',row['captures'][0])
        g=frame['geometry']
        calls=[dict(stage='pre',error=code)]
        if retryable(code):
            calls.append(dict(stage='pre_again',error=code))
        with replay_mount(version):
            current=inspect_view(g,frame['rgb'],[],[])
            choice=decide([],dict(current,image=check['image'],calls=calls))
            n=None
            if choice['need_motion']:
                _,rot,jaws=hand_frame(g)
                attitude=rot*Rotation.from_euler('z',np.pi)
                # A nominal level base is used only for this sweep experiment.
                try:
                    moves,_=_moves(g,np.asarray(g['tcp_m']),attitude,jaws,
                                   Rotation.identity(),False,[current['memory']])
                    n=len(moves)
                except ValueError:
                    n=0
        report.append(dict(command=i,step=frame['step'],original_error=code,
                    simulated_repeat_rejection=len(calls)==2,probe=current['probe'],
                    coverage_cells=len(current['memory']['coverage']),
                    v25_gate=choice,visible_depth_candidates=n))
    require(report,'No rejected first source observation found')
    return dict(experiment='historical_sensor_only',calibration=version,original_verified=old['verified'],
                real_new_views=0,network_requests=0,physical_movements=0,cases=report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    print(json.dumps(diagnose(parser.parse_args().root),allow_nan=False,indent=2))

