"""Open-jaw wrist search. No physics or evaluation input; the runner moves the robot."""
import hashlib
import time
import numpy as np

from feedback_protocol import plain
from t4_contract import PICKS, require
from t4_hand_audit import source_baseline
from t4_handover import inspect_frame
from t4_source_geometry import inspect_source
from t4_source import validate_source
from t4_vlm import (source_error_code, source_protocol_error, valid_confirmation, VLMError)
from t4_search_policy import MAX_VIEWS, MAX_ATTEMPTS, retryable, decide, role
from t4_view_memory import summarize, novel_view


def crop_view(rgb, box):
    """Keep the visible rim and some surroundings. No annotations or labels."""
    from t4_evidence import encode_rgb
    h,w=rgb.shape[:2]
    x1,y1,x2,y2=box
    px,py=.12*(x2-x1),.12*(y2-y1)
    a,b=max(0,int((x1-px)*w)),max(0,int((y1-py)*h))
    c,d=min(w,int(np.ceil((x2+px)*w))),min(h,int(np.ceil((y2+py)*h)))
    if (a,b,c,d)==(0,0,w,h):
        # A valid large opening may touch the frame limits. Avoid sending
        # the same full image twice, retain the smaller observed region.
        a,b=int(x1*w),int(y1*h)
        c,d=int(np.ceil(x2*w)),int(np.ceil(y2*h))
    area=rgb[b:d,a:c].copy()
    return area,dict(bounds=[a,b,c,d],sha256=hashlib.sha256(encode_rgb(area)).hexdigest())


def _request(e, check, images, confirmation=False):
    methods=('confirm_source','confirm_again') if confirmation else ('inspect','inspect_again')
    key='confirmation' if confirmation else 'output'
    hashes=[check['image']['sha256']]
    if confirmation:
        hashes.append(check['crop']['sha256'])
    previous=None
    for i in range(MAX_ATTEMPTS):
        corrective=bool(i and source_protocol_error(previous))
        fn=methods[int(corrective)]
        stage=('confirm' if confirmation else 'pre')+('_again' if i else '')
        t=time.monotonic()
        call=dict(stage=stage)
        try:
            reply=plain(getattr(e.model,fn)(e._view_task(),[x.copy() for x in images]))
            if not (valid_confirmation(reply) if confirmation else validate_source(reply)):
                raise VLMError('invalid_confirmation_fields' if confirmation else 'invalid_source_fields')
            check[key]=reply
            return reply
        except Exception as exc:
            # Never persist exception text, raw completions, headers or untrusted keys.
            previous=call['error']=source_error_code(exc)
            if not retryable(previous):
                break
        finally:
            check['calls'].append(call)
            e.requests.append(dict(stage=stage,images=hashes,seconds=time.monotonic()-t))
    return None


def inspect_view(g, rgb, history, past_rgb):
    probe=inspect_source(g,rgb,{})
    summary=summarize(g,rgb,None)
    recent=[c['memory'] for c in history]
    info=dict(probe=probe,memory=summary,novel=True)
    if history:
        changes=[float(np.mean(np.max(np.abs(rgb.astype(np.int16)-old),axis=2)>=24))
                 for old in past_rgb]
        info.update(changed_fraction=min(changes),
                    novel=bool(min(changes)>=.005 and source_baseline(recent[-1],g)
                               and novel_view(recent,summary)))
    return info


def candidate(g, rgb, output):
    detail=plain(inspect_frame(g,rgb,output))
    fix=detail.pop('localization',None)
    facts={k:detail[k] for k in ('inspection','fit_failed') if k in detail}
    facts['memory']=summarize(g,rgb,output)
    if fix is not None:
        facts['candidate_m']=fix['center_m']
    return facts,fix


def guidance(check):
    # The ledger retains all raw measurements for replay. An explicitly
    # rejected crop must not steer the next move toward the wrong source.
    record=check['memory']
    answer=check.get('confirmation',{})
    if (answer.get('visual')=='failed' or ('crop' in check and answer.get('source_match')!='yes')
            or (answer and (answer.get('identity_fit')!='match'
                            or answer.get('identity_cue') in ('none','unknown')))):
        return dict(record,source_m=None,target_m=None)
    if 'crop' in check and (answer.get('target_inside')!='yes' or answer.get('visibility')!='clear'):
        return dict(record,target_m=None)
    return record


def prepare_view(e, args, step, retry):
    i=len(e.prechecks)
    require(e.active['skill']==PICKS[1] and 0<=i<MAX_VIEWS and bool(i)==retry
            and 'waypoint_pos' not in args, 'Unexpected search request')
    if retry:
        require(e.needs_source_motion and step>e.prechecks[-1]['image']['sim_step'],
                'Observation did not advance')
        rgb,ref,stamp=e._acquire(role(i),step,'planner')
        if i==1:
            e.active['pre_retry'],e.private['pre_retry']=ref,stamp
        else:
            e.active.setdefault('search_views',[]).append(ref)
            e.private.setdefault('search_views',[]).append(stamp)
    else:
        rgb,ref=e.images[0],e.active['images'][0]
    e.needs_source_motion=False
    check=dict(image=ref,calls=[])
    fix=None
    if rgb is not None:
        g=e.geometry
        check.update(inspect_view(g,rgb,e.prechecks,e.search_rgbs))
        # The full-image probe runs even if the model refuses or misformats.
        # No source box or pose is inferred from a central occlusion probe.
        if check['novel'] and check['memory']['valid_fraction']>0:
            out=_request(e,check,[rgb])
            if out is not None:
                facts,fix=candidate(g,rgb,out)
                check.update(facts)
                if fix is not None:
                    crop,check['crop']=crop_view(rgb,out['source_box'])
                    _request(e,check,[rgb,crop],True)
        e.search_memory.append(guidance(check))
        e.search_rgbs.append(rgb)
    check.update(decide(e.prechecks,check))
    e.prechecks.append(check)
    e.needs_source_motion=check['need_motion']
    if check['state']!='succeeded':
        return False
    center=np.asarray(fix['center_m'],dtype=float)
    require(center.shape==(3,) and np.isfinite(center).all(),'Invalid current fix')
    check['localization']=fix
    args.update(waypoint_pos=center.reshape(1,3),visual_target=True)
    e.accepted_rgb=rgb.copy()
    e.source_step=step
    return True

