"""Replay the evidence binding and both gates without simulator or array libraries."""
import math

from t4_contract import (STATES, digest, require, fuse_wrist, hand_gate, VERSION, V28, V27, V26, V25, V24, PREVIOUS,
                         FRANKA_MOUNTS, FRANKA_AIM, LEGACY_WRIST, LEGACY_AIM)
from t4_handover import MAX_OBSERVE_STEPS, valid_motion


def source_baseline(first, second):
    """Reject stale wrist poses even if an unrelated part of the RGB changed."""
    def travel(k):
        x,y=first[k],second[k]
        return math.sqrt(sum((a-b)**2 for a,b in zip(x,y)))
    return .040 <= travel('position_m') <= .16 and .065 <= travel('tcp_m') <= .135


def _cross(u,v):
    return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])


def _unit(values):
    size = math.sqrt(sum(t*t for t in values))
    return tuple(t/size for t in values)


def _rotate(q,v):
    w,*u = _unit(q)
    a = _cross(u,v)
    b = _cross(u,a)
    return [value + 2*(w*x+y) for value,x,y in zip(v,a,b)]


def _distance(a,b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))


def check_sensors(g, version=None):
    for k,n in (('hand_m',3),('hand_wxyz',4),('tcp_m',3),('jaw_m',2),('position_m',3),('usd_wxyz',4)):
        v = g.get(k)
        require(type(v) is list and len(v)==n and all(
            type(x) in (float,int) and math.isfinite(x) for x in v), 'Invalid wrist readings')
    require(all(-.002<=j<=.042 for j in g['jaw_m']) and all(
            abs(sum(x*x for x in g[k])-1.)<=.003 for k in ('hand_wxyz','usd_wxyz')),
            'Invalid wrist orientation or opening')
    # The journal version selects the one allowed calibration. Never guess
    # which calibration fits a potentially forged frame.
    require(version in (None,VERSION,V28,V27,V26,V25,V24,PREVIOUS),'Unknown wrist calibration')
    eye,aim = ((LEGACY_WRIST,LEGACY_AIM) if version in (V24,PREVIOUS) else
               (FRANKA_MOUNTS['wrist'],FRANKA_AIM))
    hand = g['hand_wxyz']
    def world(p):
        return [a+b for a,b in zip(g['hand_m'],_rotate(hand,p))]
    require(_distance(world([0.,0.,.1]),g['tcp_m'])<=.003 and
            _distance(world(eye),g['position_m'])<=1.e-5,'Wrist position mismatch')
    axis = _unit([a-b for a,b in zip(aim,eye)])
    left = _unit(_cross([1.,0.,0.],axis))
    for local,nominal in (([0.,0.,-1.],axis),([-1.,0.,0.],left)):
        require(_distance(_rotate(g['usd_wxyz'],local),_rotate(hand,nominal))<=1.e-5,
                'Wrist orientation mismatch')


def _geometry(report, steps):
    return (report == dict(state='unknown', reason='invalid_geometry')
            or valid_motion(report, steps))


def check_hand_sequence(packet, decision, private):
    from t4_vlm import validate_temporal_output
    seq, window = packet['sequence'], private['wrist']
    frames, trials = seq['frames'], seq['trials']
    attempts = decision['attempts']
    start, end = (packet['feedback'][k] for k in ('start_step','end_step'))
    require(set(seq)=={'frames','trials'} and isinstance(frames,dict)
            and set(frames)<=set(('k1','k2','k3','k4','k5'))
            and set(window['stamps'])==set(frames) and len(packet['images'])==2
            and isinstance(trials,list) and len(trials)<=2 and len(attempts)==max(1,len(trials)),
            'Invalid hand sequence')
    count, missing = window['samples'], window['missing']
    require(type(count) is int and type(missing) is int and 0<=missing<=count<=end-start
            and len(frames)<=count-missing,'Invalid hand sample count')
    pre = packet.get('pre_retry') or packet['images'][0]
    times = [frames[k]['sim_step'] for k in sorted(frames)]
    require(all(type(t) is int and (pre or {}).get('sim_step',start)<t<=end for t in times)
            and sorted(set(times))==times, 'Invalid hand frame timing')
    motion = private['info'].get('held_observation')
    if trials:
        require(trials[0]==['k3','k4','k5'] and set(trials[0])<=set(frames)
                and pre and decision['prechecks'][-1].get('localization'),
                'Missing wrist reference')
        ticks = [frames[k]['sim_step'] for k in trials[0]]
        lift_jaw = window['stamps']['k5']['geometry']['jaw_m']
        require(len({frames[k]['sha256'] for k in trials[0]})==3, 'Repeated wrist views')
    else:
        require(not {'k4','k5'}.intersection(frames) and not motion, 'Incomplete wrist trial')
    if motion:
        n=motion['steps_used']
        require(trials and type(n) is int and 0<=n<=min(MAX_OBSERVE_STEPS,end-ticks[-1])
                and motion['start_step']==ticks[-1] and attempts[0]['state']=='unknown'
                and hand_gate(packet,attempts[0]['output'],attempts[0]['geometry'],lift_jaw)
                and attempts[0]['reason']!='model_error' and attempts[0]['visual']!='failed'
                and attempts[0]['geometry']['state']!='failed', 'Unauthorised observation motion')
        if motion['status']=='ready':
            proof=motion['motion']
            require(n>0 and proof['steps']==n and proof['status']=='ready' and
                    proof['stable_steps']>=3 and .020<=proof['travel_m']<=.055,
                    'Missing inspection motion proof')
        else:
            require(not private['info']['status']=='succeeded' and len(trials)==1,
                    'Execution after blocked inspection')
    if len(trials)==2:
        require(motion and motion['status']=='ready' and packet['images'][1]
                and trials[1] in (['k3','k4','after'],['k2','k4','after'])
                and trials[1][0] in frames and end>ticks[-1]
                and packet['images'][1]['sha256'] not in {f['sha256'] for f in frames.values()},
                'Unchanged or unauthorised inspection image')
    for i,a in enumerate(attempts):
        roles = trials[i] if trials else []
        out, geo = a['output'], a['geometry']
        require(a['roles']==roles and a['image_count']==len(roles)
                and a['input_sha256']==digest(dict(packet, selected=roles))
                and out['visual']==a['visual'] and out['reason']==a['reason']
                and out['scope']==a['scope']=='skill_outcome' and geo['state'] in STATES,
                'Unlinked hand verdict')
        if not roles:
            require(out['visual']==geo['state']=='unknown' and
                    out['reason']==geo['reason'] and out['reason'] in ('no_pick_step','insufficient_motion'),
                    'Inference without a lift')
        else:
            require(_geometry(geo,ticks+([end] if i else [])), 'Inconsistent hand geometry')
            require(validate_temporal_output(out) or out==dict(visual='unknown',scope='skill_outcome',
                    reason='model_error'), 'Invalid hand model output')
        fused=(hand_gate(packet,out,geo,lift_jaw,final=True) if roles
               else fuse_wrist(packet,out['visual'],geo['state']))
        if 'skipped' in geo:
            require(i==1 and motion and motion['status']=='ready' and
                    attempts[0]['geometry']['reason']==geo['skipped']['reason'] and
                    len(attempts[0]['geometry']['measurements'])==2, 'Invalid skipped observation')
        terminal=a.get('terminal_geometry')
        if not i and len(attempts)==1 and fused['state']=='succeeded':
            require(terminal and 'skipped' not in terminal and ((_geometry(terminal,ticks+[end]) and end>ticks[-1]
                    and packet['images'][1]) or terminal==dict(state='unknown',
                    reason='missing_terminal_sample')), 'Missing terminal surface confirmation')
            if terminal['state']!='succeeded' or motion:
                fused['state']='unknown'
        else:
            require(terminal is None,'Unexpected terminal geometry')
        require(all(a[k]==v for k,v in fused.items()),'Invalid hand fusion')
    require(decision['state']==attempts[-1]['state'] and decision['scope']=='skill_outcome',
            'Changed hand visual result')

