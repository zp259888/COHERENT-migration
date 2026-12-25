"""Rebuild every transition of a bounded, per-command search. Pure stdlib."""
import math
import re

from t4_contract import require, digest, V25
from t4_hand_audit import source_baseline
from t4_handover import MAX_OBSERVE_STEPS
from t4_search_policy import (MAX_ATTEMPTS, MAX_VIEWS, views, stamps, role, retryable,
                              decide, relation)
from t4_source import validate_source
from t4_source_geometry import valid_inspection
from t4_view_memory import valid_summary, novel_view
from t4_vlm import valid_confirmation, source_error_code, VLMError


def expected_requests(checks):
    result=[]
    for c in checks:
        for call in c['calls']:
            hashes=[c['image']['sha256']]
            if call['stage'].startswith('confirm'):
                hashes.append(c['crop']['sha256'])
            result.append((call['stage'],hashes))
    return result


def errors(checks):
    """Keep every rejected request; a later valid decision may resolve it."""
    pending=0
    total=0
    for c in checks:
        for call in c['calls']:
            if 'error' in call:
                pending+=1
                total+=1
        if c['calls'] and 'error' not in c['calls'][-1]:
            pending=0
    return total-pending,pending


def _requests(c, expected, legacy=False):
    calls=c['calls']
    def stage(name,key,validate,offset):
        for i in range(MAX_ATTEMPTS):
            call=calls[offset+i]
            require(call['stage']==name+('_again' if i else '')
                    and set(call) in ({'stage'},{'stage','error'}),'Unexpected service stage')
            if 'error' not in call:
                require(validate(c[key]),'Invalid structured observation')
                return offset+i+1
            code=call['error']
            require(type(code) is str and source_error_code(VLMError(code))==code,'Invalid error code')
            if not retryable(code) or i+1==MAX_ATTEMPTS:
                require(key not in c,'Cannot use rejected model evidence')
                return offset+i+1
    n=0
    if expected:
        n=stage('pre','output',validate_source,0)
    else:
        require('output' not in c,'Phantom observation')
    if 'output' in c:
        require(valid_inspection(c['inspection']),'Invalid paired inspection')
    else:
        require('inspection' not in c and 'fit_failed' not in c,'Measurement without a source answer')
    positive=bool('output' in c and relation(c)[0]=='succeeded')
    require(('candidate_m' in c)==positive==('crop' in c),'Missing or unexpected candidate')
    if positive:
        v=c['candidate_m']
        require(type(v) is list and len(v)==3 and all(type(x) in (int,float) and math.isfinite(x)
                for x in v),'Invalid candidate')
        crop=c['crop']
        a,b,x,y=crop['bounds']
        require(set(crop)=={'bounds','sha256'} and all(type(k) is int for k in (a,b,x,y))
                and 0<=a<x<=c['image']['width'] and 0<=b<y<=c['image']['height']
                and re.fullmatch('[0-9a-f]{64}',crop['sha256'])
                and (crop['sha256']!=c['image']['sha256'] or
                     calls[-1].get('error')=='duplicate_confirmation_image'),'Invalid relationship crop')
        n=stage('confirm','confirmation',lambda out:valid_confirmation(out,legacy=legacy),n)
    else:
        require('confirmation' not in c,'Unexpected confirmation')
    require(len(calls)==n,'Unaccounted model calls')


def check_search(packet,decision,truth,item):
    legacy=packet['version']==V25
    checks=decision['prechecks']
    refs,raw=views(packet),stamps(truth)
    start=packet['feedback']['start_step']
    info=item['info']
    motion=info.get('source_observation')
    legs=motion['rounds'] if motion is not None else []
    if not checks:
        require(item['status']=='timeout' and item['budget_remaining']==0
                and not item['steps_used'] and not motion and len(refs)==len(raw)==1,
                'Missing source search')
        return 0
    require(1<=len(checks)<=MAX_VIEWS and len(refs)==len(raw)==len(checks)
            and ('pre_retry' in packet)==('pre_retry' in truth)==(len(checks)>=2)
            and ('search_views' in packet)==('search_views' in truth)==(len(checks)>=3)
            and type(legs) is list and len(legs)<MAX_VIEWS and bool(legs)==bool(motion)
            and 'waypoint_pos' not in item['target'],'Invalid view ledger')
    total=0
    used=0
    memory=[]
    for i,(c,ref,stamp) in enumerate(zip(checks,refs,raw)):
        require(c['image']==ref and bool(ref)==bool(stamp),'Unlinked source view')
        if ref:
            require(ref['sim_step']==start+total and ref['role']==role(i),
                    'Wrong source observation time')
            g=stamp['geometry']
            require(valid_inspection(c['probe']) and valid_summary(c['memory'],g),
                    'Unbound observation memory')
            fresh=True
            if i:
                change=c['changed_fraction']
                require(type(change) in (int,float) and 0<=change<=1,'Invalid image change')
                fresh=(change>=.005 and source_baseline(memory[-1],g)
                       and novel_view(memory,c['memory']))
            require(c['novel'] is fresh,'Stale view')
            memory.append(c['memory'])
            _requests(c,fresh and c['memory']['valid_fraction']>0,legacy)
        else:
            _requests(c,False,legacy)
        expected=decide(checks[:i],c,legacy=legacy)
        require(all(c[k]==v for k,v in expected.items()),'Changed source search decision')
        accepted=c['state']=='succeeded'
        require(('localization' in c)==accepted,'Unverified localization')
        if accepted:
            point=c['localization']
            xy=c['output']['object_xy']
            require(point['center_m']==c['candidate_m'] and point['source']==g['source']
                    and point['pixel_xy']==[a*(ref[k]-1) for a,k in zip(xy,('width','height'))],
                    'Grasp does not match the active source')
            if 'visual_target_m' in info:
                require(point['center_m']==info['visual_target_m'],'Executor used a stale point')
        if not c['need_motion']:
            require(i==len(checks)-1,'Unrequested search')
            continue
        require(i<len(legs),'Missing search movement')
        leg=legs[i]
        ticks=leg['steps_used']
        require(type(ticks) is int and 0<=ticks<=MAX_OBSERVE_STEPS
                and leg['start_step']==start+total,'Invalid search budget')
        total+=ticks
        used+=1
        if leg['status']=='ready':
            proof=leg['motion']
            require(i+1<len(checks) and proof['steps']==ticks>0 and proof['stable_steps']>=3
                    and proof['status']=='ready' and .070<=proof['travel_m']<=.13,
                    'Search requires a completed movement')
        else:
            require(i==len(checks)-1 and leg['status'] in ('pending','running','blocked')
                    and not item['success'],'Execution despite blocked motion')
    require(used==len(legs) and total<=item['steps_used'],'Unaccounted search')
    if legs:
        require(motion['steps_used']==total and motion['start_step']==start
                and motion['status']==legs[-1]['status'],'Incorrect search totals')
    if checks[-1]['state']!='succeeded':
        require(not info['execution_started'] and not info.get('operation_started')
                and total==item['steps_used'] and not item['success']
                and not packet['sequence']['trials'],'Actuation without a current verified fix')
    return total

