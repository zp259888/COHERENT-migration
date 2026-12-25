"""Offline sensor and gate checks. No robot, object state, VLM or network.

With --history, report the actual visual inputs and post-lift step gaps.
An earlier answer is never reinterpreted as a verdict on a newer image.
The synthetic test checks RGB-D and movement candidates. Optical flow
health is reported independently, including when OpenCV is unavailable.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

BASE=Path(__file__).resolve().parents[1]/'OmniGibson'/'Benchmark'
sys.path[:0]=[str(BASE),str(BASE/'tests')]
from t4_contract import V24, V25, V26, V27, V28, VERSION, require
from t4_cycle import PRIMARY, measure, relative
from t4_inspection import inspection_moves


def synthetic():
    from test_t4_relative_motion import scene
    from t4_relative_audit import valid_motion
    trials=[]
    up=np.array([0.,0.,1.])
    for panda,settings in (
            (False,dict(position=(1.,2.,.7),tilt=36.,yaw=33.,size=.030,color=(63,114,193))),
            (True,dict(position=(6.,-.15,1.4),yaw=-56.,shape='box',color=(82,75,122)))):
        for name,poses,expected in (
                ('held',(True,True,True,True),'succeeded'),
                ('left_behind',(True,False,False,False),'failed'),
                ('lost_at_end',(True,True,True,False),'failed'),
                ('no_texture',(True,True,True,True),'unknown')):
            frames,fix=scene(panda=panda,steps=(0.,.02,.05,.07),anchors=poses,**settings)
            if name=='no_texture':
                frames[0]['rgb'][:]=100
            geometry=measure(frames,fix,lambda *_:None)
            if name!='no_texture':
                require(geometry['state']==expected,'Unexpected RGB-D verdict: '+name)
            row=dict(camera=frames[0]['geometry']['camera_id'],case=name,
                     geometry=geometry['state'],geometry_reason=geometry['reason'])
            try:
                motion=relative(frames,fix,lambda *_:None)
                valid=valid_motion(motion,[f['step'] for f in frames])
                state='matched' if valid and motion['state']==expected else 'mismatch'
                if motion.get('reason')=='flow_unavailable':
                    state='unavailable'
                row.update(flow_check=state,result=motion['state'],reason=motion['reason'])
                if name=='held' and valid and motion['measurements']:
                    row['endpoint']=motion['measurements'][-1]
            except Exception:
                row.update(flow_check='unavailable',result='unknown',reason='flow_unavailable')
            if name=='held':
                current=frames[2]
                moves=inspection_moves(current['geometry'],up,.034,
                                       (current['rgb'],fix))
                require(all(np.linalg.norm(m[:2])<=.004001 and abs(m[2]-.034)<1.e-6
                            for m in moves) and np.allclose(moves[-1],.034*up),'Invalid corridor')
                row['candidates']=len(moves)
            trials.append(row)
    return dict(verified=True,mode='synthetic_rgbd',flow_advisory=True,
                flow_verified=all(t['flow_check']=='matched' for t in trials),trials=trials)


def _motion_summary(event,trace):
    """Report only measured motion. Missing v2.8 samples stay missing."""
    motion=event.get('motion',{})
    result={k:motion.get(k) for k in ('status','reason','steps','remaining_m','max_speed_rad_s',
                                     'stable_steps','pose_stable_steps','capture_candidate')}
    result['samples']=len(trace)
    if trace:
        last=trace[-1]
        result.update({k:last.get(k) for k in ('clock','dt_s','velocity_source','hold_seconds',
                        'test','tcp_delta_m','rotation_delta_rad','disagreement_steps')})
        result['max_difference_rad_s']=max(map(abs,last.get('difference_rad_s',[])),default=None)
        result['brakes']=sum(row.get('test')=='brake' for row in trace)
        result['phase_changes']=[]
        for row in trace:
            phase=row.get('motion_phase')
            if not result['phase_changes'] or phase!=result['phase_changes'][-1]:
                result['phase_changes'].append(phase)
        if last.get('measured_rad_s') and last.get('names'):
            index=int(np.argmax(np.abs(last['measured_rad_s'])))
            result['fastest_joint']=last['names'][index]
    return result


def settle_probe():
    """Repeat the same measured approach with a healthy or biased sensor."""
    from test_t4_dog_observe import plant, geometry, run
    from t4_dog_observe import ObserveMotion
    rows=[]
    for bias,expected in ((0.,'ready'),(.502,'blocked')):
        h=plant()
        h.agent.velocities[12]=bias
        motion=ObserveMotion(h,geometry=geometry(h.agent))
        end=run(motion,h.agent)
        row=_motion_summary(dict(motion=end),motion.trace)
        require(row['brakes']==1 and row['status']==expected and row['steps']<80,
                'Unexpected stop or premature authorization')
        if bias:
            require(end['reason']=='observation_velocity_disagreement'
                    and end['capture_candidate'] and not end['stable_steps'],
                    'Failed to isolate diagnostic-only observation')
        rows.append(row)
    return dict(verified=True,mode='simulated_actuator',cases=rows)


def _support_history(root,index,record,decision):
    from replay_wrist import _frame
    from t4_support import assess
    stamps=record['wrist']['stamps']
    anchor=_frame(root,index,'k3',stamps['k3'])
    fix=decision['prechecks'][-1]['localization']
    result={}
    for role,stamp in (('k6',stamps.get('k6')),('after',record['captures'][1])):
        if stamp:
            frame=_frame(root,index,role,stamp)
            result[role]=assess(anchor,frame,fix)
    return result


def historical(root):
    from replay_wrist import read_rows, replay_wrist
    root=Path(root)
    replay=replay_wrist(root)
    require(replay['picks'],'No reproducible lift in this recording')
    packets=read_rows(root/'planner/inputs.jsonl')
    decisions=read_rows(root/'model/decisions.jsonl')
    records=read_rows(root/'evaluation/truth.jsonl')
    checks=[]
    for pick in replay['picks']:
        i=pick['command_index']
        p,d=packets[i-1],decisions[i-1]
        require(p['version'] in (V24,V25,V26,V27,V28,VERSION),'Expected dual wrist recording')
        pre=d['prechecks'][-1]['image']
        after=p['images'][1]
        refs=dict(p['sequence']['frames'],after=after)
        refs[pre['role']]=pre
        lift_step=refs['k5']['sim_step']
        calls=[]
        for attempt in d['attempts']:
            groups=[attempt['roles']]
            if 'motion_context' in attempt:
                groups.append(PRIMARY)
            for roles in groups:
                steps=[refs[k]['sim_step'] for k in roles]
                calls.append(dict(roles=roles,steps=steps,
                                  endpoint_after_lift_steps=steps[-1]-lift_step,
                                  uses_accepted_pre=roles[0]==pre['role'],
                                  uses_terminal=roles[-1]=='after'))
        require(len(calls)==sum(req['stage']=='post' for req in d['requests']),
                'Post request count does not match the recorded roles')
        checks.append(dict(version=p['version'],command_index=i,skill=p['skill'],
                           accepted_pre=pre['role'],lift_step=lift_step,
                           terminal_step=after['sim_step'] if after else None,
                           lift_terminal_same_rgb=(after['sha256']==refs['k5']['sha256']
                                                   if after else None),
                           post_requests=calls,original_fusion=d['fusion']))
        if p['version'] in (VERSION,V28):
            record=records[i-1]
            checks[-1]['support_recomputed']=_support_history(root,i,record,d)
            event=record['info'].get('held_observation')
            if event:
                trace=record.get('observation_traces',{}).get(str(event['start_step']),[])
                checks[-1]['observation']=_motion_summary(event,trace)
                first=d['attempts'][0]
                checks[-1].update(image_stable=first.get('image_stable'),
                                  capture_only=first.get('capture_only'))
    return dict(verified=replay['verified'],mode='recorded_wrist_timing',
                original_replay=replay['reason'],incomplete_commands=replay['incomplete_commands'],
                model_errors=replay['model_errors'],
                network_requests=0,new_views=0,robot_commands=0,checks=checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--settle',action='store_true',help='exercise motion hold and velocity disagreement')
    mode.add_argument('--history',type=Path,help='v2.4 to v2.9 extracted raw run directory')
    args=parser.parse_args()
    result=historical(args.history) if args.history else (settle_probe() if args.settle else synthetic())
    print(json.dumps(result,indent=2,allow_nan=False))
    raise SystemExit(0 if result['verified'] else 1)

