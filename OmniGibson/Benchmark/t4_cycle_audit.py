"""Validate v2.4+ multi-round decisions using the logged sensor record only."""
from t4_acceptance import distance
from t4_contract import require, readings, digest, PICKS, VERSION, V28, V27, V26
from t4_handover import MAX_OBSERVE_STEPS
from t4_tracking_audit import valid_track
from t4_fusion import resolve, round_gate, inspection_needed
from t4_vlm import validate_temporal_output


def _track(value,steps):
    require(value==dict(state='unknown',reason='invalid_geometry') or valid_track(value,steps),
            'Invalid registered wrist trajectory')


def check_cycle(packet,decision,truth):
    seq,window=packet['sequence'],truth['wrist']
    frames,trials=seq['frames'],seq['trials']
    attempts=decision['attempts']
    latest_policy=packet['version']==VERSION
    current=packet['version'] in (VERSION,V28)
    settle_keys={'ks1','ks2'} if latest_policy else set()
    extra=sorted(k for k in frames if k.startswith('kl'))
    require(len(extra)<=38 and extra==['kl{:02d}'.format(i) for i in range(len(extra))]
            and (trials or not extra),'Unexpected lift sample')
    start,end=(packet['feedback'][k] for k in ('start_step','end_step'))
    require(set(seq)=={'frames','trials'} and isinstance(frames,dict)
            and set(frames)-set(extra)<={'k1','k2','k3','k4','k4b','k5'}|({'k6'} if current else set())|settle_keys
            and set(frames)==set(window['stamps']) and len(packet['images'])==2
            and type(trials) is list and len(trials)<=2 and len(attempts)==max(1,len(trials)),
            'Invalid multi-round layout')
    count,missing=window['samples'],window['missing']
    require(type(count) is int and type(missing) is int and 0<=missing<=count<=end-start
            and len(frames)<=count-missing,'Invalid sample counts')
    pre=(packet.get('search_views') or [packet.get('pre_retry') or packet['images'][0]])[-1]
    times={k:v['sim_step'] for k,v in frames.items()}
    require(all(type(t) is int and (pre or {}).get('sim_step',start)<t<=end for t in times.values())
            and len(set(times.values()))==len(times),'Misaligned wrist frames')
    for mid in ('k4','k4b'):
        ordered=[times[k] for k in ('k1','k2','k3',mid,'k5') if k in times]
        require(ordered==sorted(ordered),'Reversed wrist samples')
    lift=window['lift_encoder']
    held=truth['info'].get('held_observation')
    motor=(held or {}).get('motion',{})
    diagnostic=bool(latest_policy and held and held['status']=='blocked' and
                    motor.get('reason')=='observation_velocity_disagreement' and
                    motor.get('capture_candidate') is True and motor.get('pose_stable_steps',0)>=3)
    if latest_policy:
        from t4_support import valid_support
        pair=set(times)&settle_keys
        if pair:
            require(pair==settle_keys and held and (held['status']=='ready' or diagnostic)
                    and times['k6']<times['ks1']<times['ks2']<end,'Invalid image hold window')
        if held:
            require(type(attempts[0].get('image_stable')) is bool and
                    (not attempts[0]['image_stable'] or
                     pair==settle_keys and [times['ks1'],times['ks2']]==[end-2,end-1]),
                    'Nonconsecutive inspection samples')
        for index,entry in enumerate(attempts):
            require(('support' in entry)==(bool(trials) and index==0)
                    and ('capture_only' in entry)==(bool(trials) and index==0)
                    and ('image_stable' in entry)==(bool(held) and index==0)
                    and ('terminal_support' in entry)==(bool(held) and index==len(attempts)-1),
                    'Support or diagnostic evidence layout changed')
    if trials:
        anchors = ['k3','k4','k5']
        choices = [anchors]
        if current:
            from t4_acceptance import steady
            require(pre and pre==decision['prechecks'][-1]['image'] and bool(held)==('k6' in frames),
                    'Wrong preflight or hold reference')
            first_stop=times['k6'] if held else end
            rows=window['hold_poses']
            stamp=window['stamps']['k6'] if held else truth['captures'][1]
            require(first_stop>=times['k5']+3 and steady(rows,first_stop) and stamp and
                    all(rows[-1][k]==stamp['geometry'][k] for k in ('position_m','usd_wxyz')),
                    'Missing or unstable post-lift exposure')
            choices=[[pre['role'],'k3','k6' if held else 'after']]
            if latest_policy:
                require(attempts[0]['capture_only'] is diagnostic and
                        valid_support(attempts[0]['support'],[times['k3'],first_stop]),
                        'Invalid support or diagnostic flag')
                if held:
                    require(valid_support(attempts[-1]['terminal_support'],
                                          [times['k3'],end if packet['images'][1] else None]),
                            'Invalid terminal support')
        if packet['version']==V27:
            choices.extend([[k,'k3','k5'] for k in ('k2','k1') if k in frames])
        require(trials[0] in choices and set(anchors)<=set(frames) and pre
                and decision['prechecks'][-1].get('localization'),'Missing closure or lift')
        ticks=[times[k] for k in anchors]
        require(all(ticks[0]<times[k]<ticks[-1] for k in extra)
                and [times[k] for k in extra]==sorted(times[k] for k in extra)
                and len(extra)+2+int('k4b' in frames)<=40,'Invalid lift stream')
        require(lift==readings(packet['agent'],None if lift is None else lift['positions']),
                'Invalid lift encoder')
        if packet['skill']==PICKS[1]:
            require(lift==readings(packet['agent'],window['stamps']['k5']['geometry']['jaw_m']),
                    'Lift jaw differs from its frame')
        quality=window['selection']
        require(set(quality)==({'k4','k4b'}&set(frames)),'Missing selection evidence')
        for name,item in quality.items():
            require(set(item)=={'fraction','visible','valid','context_change'}
                    and all(type(x) in (int,float) and 0<=x<=1 for x in item.values())
                    and .10<=item['fraction']<=.90 and item['valid']>=.25,
                    'Invalid frame quality')
        if 'k4b' in frames:
            require(abs(quality['k4b']['fraction']-quality['k4']['fraction'])>=.16999,
                    'Redundant secondary depth sample')
        else:
            require('witness_geometry' not in attempts[0],'Unexpected witness')
    else:
        require(not held and lift is None and not window['selection'] and
                not {'k4','k4b','k5','k6'}.intersection(frames),'Phantom inspection')
    if held:
        n=held['steps_used']
        origin=times['k6'] if current else ticks[-1]
        require(trials and type(n) is int and 0<=n<=min(MAX_OBSERVE_STEPS,end-origin)
                and held['start_step']==origin,'Unaccounted inspection steps')
        if held['status']=='ready':
            proof=held['motion']
            require(n>0 and proof['steps']==n and proof['status']=='ready' and
                    proof['stable_steps']>=3 and .020<=proof['travel_m']<=.055,
                    'No measured inspection baseline')
        else:
            require(held['status'] in ('pending','blocked','running') and
                    truth['info']['status']!='succeeded' and (len(trials)==1 or diagnostic),
                    'Motion after denied inspection')
    if len(trials)==2:
        if packet['version'] in (VERSION,V28,V27):
            # Independent of the runner's ready flag. Test camera displacement,
            # then replay_wrist additionally remeasures RGB and depth changes.
            k5 = window['stamps']['k6' if current else 'k5']['geometry']
            latest = truth['captures'][1]['geometry']
            require(k5['camera_id'] == latest['camera_id']
                    and k5['frame_id'] < latest['frame_id']
                    and .010 <= distance(k5['position_m'], latest['position_m']) <= .12,
                    'Insufficient new camera baseline')
        if current:
            require(held and (held['status']=='ready' or diagnostic) and packet['images'][1]
                    and (not latest_policy or attempts[0]['image_stable'])
                    and end>times['k6'] and trials[1]==[pre['role'],'k3','after']
                    and packet['images'][1]['sha256']!=frames['k6']['sha256'],
                    'Retry without a new post-motion image')
        else:
            require(held and held['status']=='ready' and packet['images'][1] and end>ticks[-1]
                and trials[1] in ([k,'k4','after'] for k in ('k1','k2','k3') if k in frames)
                and packet['images'][1]['sha256'] not in {frames[r]['sha256'] for r in set(anchors+trials[0])},
                'Retry without an independent final image')
    refs=dict(frames,after=packet['images'][1])
    if current and trials:
        refs[pre['role']]=pre
    for i,a in enumerate(attempts):
        roles=trials[i] if trials else []
        modern=packet['version'] in (V27,V26) and bool(trials)
        require(current or ('flow' in a)==(modern and i==0) and
                ('terminal_flow' in a)==(modern and i==len(attempts)-1),
                'Unexpected or absent optical motion evidence')
        if i or not roles or packet['version'] != V27:
            require('motion_context' not in a, 'Unexpected motion reread')
        if modern:
            from t4_relative_audit import valid_motion
            if i==0:
                require(valid_motion(a['flow'],ticks),'Invalid lift flow evidence')
            if 'terminal_flow' in a:
                final_flow=a['terminal_flow']
                if end<=ticks[-1] or not packet['images'][1]:
                    require(final_flow==dict(state='unknown',reason='missing_terminal_sample'),
                            'Unexpected flow on missing endpoint')
                else:
                    require(valid_motion(final_flow,ticks+[end]),'Invalid terminal flow evidence')
                    prior=attempts[0]['flow']['measurements']
                    if final_flow['measurements']:
                        require(prior==final_flow['measurements'][:2],
                                'K3-anchored optical measurements changed between rounds')
        out,geo=a['output'],a['geometry']
        require(a['roles']==roles and a['image_count']==len(roles)
                and a['input_sha256']==digest(dict(packet,selected=roles))
                and out['scope']==a['scope']=='skill_outcome' and out['reason']==a['reason']
                and out['visual']==a['visual'],'Mismatched trial')
        if roles:
            require(len(set(refs[k]['sha256'] for k in roles))==3
                    and (validate_temporal_output(out,visible=latest_policy) or out==dict(visual='unknown',
                          scope='skill_outcome',reason='model_error')),'Stale images or invalid output')
            _track(geo,ticks+([end] if i else []))
            if i:
                require('witness_geometry' not in a and 'terminal_geometry' not in a
                        and 'lift_trace' not in a,'Extra geometry')
                if 'skipped' in geo:
                    require(geo['skipped']['reason']==attempts[0]['geometry']['reason'],
                            'Changed reason for a missing surface')
            else:
                aux=a.get('witness_geometry')
                if 'k4b' in frames:
                    _track(aux,[ticks[0],times['k4b'],ticks[-1]])
                trace=a['lift_trace']
                require(type(trace) is dict and sorted(trace)==extra,'Incomplete lift stream')
                for k,record in trace.items():
                    _track(record,[ticks[0],times[k],ticks[-1]])
                    if record.get('measurements') and geo.get('measurements'):
                        require(record['measurements'][0]==geo['measurements'][0],
                                'Lift stream changed closure anchor')
                if current:
                    encoder=a['settled_encoder']
                    require(encoder==readings(packet['agent'],None if encoder is None else encoder['positions'])
                            and encoder==rows[-1]['encoder'] and (held or encoder==packet['feedback']['after'])
                            and ('settled_geometry' in a)==bool(held),'Wrong hold sample')
                    stable=a['settled_geometry'] if held else a['terminal_geometry']
                    _track(stable,ticks+[first_stop])
                    if latest_policy:
                        from t4_decision import plan
                        need=plan(packet,lift,encoder,out,geo,stable,aux,trace,a['support'])['requested']
                    else:
                        from t4_acceptance import plan
                        need=plan(packet,lift,encoder,out,geo,stable,aux,trace)['requested']
                elif packet['version'] == V27:
                    from t4_review_policy import needs_context, review_plan
                    ctx = a.get('motion_context')
                    plan = review_plan(packet,lift,out,geo,aux,trace,a['flow'],ctx)
                    require(needs_context(roles, plan) == ('motion_context' in a),
                            'Unexpected or missing motion context')
                    if 'motion_context' in a:
                        require(len({frames[k]['sha256'] for k in anchors})==3 and
                                (validate_temporal_output(ctx,visible=False) or ctx == dict(
                                    visual='unknown',scope='skill_outcome',reason='model_error')),
                                'Invalid movement comparison')
                    need = plan['requested']
                else:
                    need=inspection_needed(packet,lift,out,geo,aux,trace,flow=a.get('flow'))
                require(need==bool(held),'Unexpected or absent inspection')
                if len(trials)==1:
                    terminal=a['terminal_geometry']
                    if end<=ticks[-1] or not packet['images'][1]:
                        require(terminal==dict(state='unknown',reason='missing_terminal_sample'),
                                'Expected an unknown terminal verdict')
                    else:
                        _track(terminal,ticks+[end])
                        require(current or 'skipped' not in terminal or need,'Silent recovery without inspection')
                else:
                    require('terminal_geometry' not in a,'Duplicate terminal measurement')
        else:
            require(out['visual']==geo['state']=='unknown' and geo['reason']==out['reason']
                    and (out['reason'] in ('no_pick_step','insufficient_motion') or
                         current and out['reason'] in ('unstable_endpoint','indistinct_frames'))
                    and 'terminal_geometry' not in a and 'witness_geometry' not in a,
                    'Prediction without movement')
        if current and not i and roles:
            g=round_gate(packet,encoder,out,stable,True)
        else:
            g=round_gate(packet,lift,out,geo,i==0 and bool(roles))
        require(all(a[k]==v for k,v in g.items()),'Changed independent round gate')
    expected=resolve(packet,lift,attempts)
    if trials:
        initial=attempts[0]['geometry'].get('measurements',[])
        terminal=(attempts[-1]['geometry'] if len(trials)==2 else
                  attempts[0]['terminal_geometry']).get('measurements',[])
        require(initial[:min(len(initial),len(terminal))]==terminal[:len(initial)],
                'Reused motion evidence changed between rounds')
        witness=attempts[0].get('witness_geometry',{}).get('measurements',[])
        if witness and initial:
            require(witness[0]==initial[0], 'Motion witness changed closure anchor')
    require(decision['fusion']==expected and decision['state']==expected['state']
            and decision['scope']=='skill_outcome','Changed sensor fusion')

