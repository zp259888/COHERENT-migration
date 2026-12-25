"""Deterministic, stdlib-only open-gripper observation policy and budgets.

Only the current frame can supply a grasp. History can request more evidence,
never fabricate a position or convert missing evidence into a successful pick.
"""
import math

from t4_handover import source_gate
from t4_vlm import confirmed, source_protocol_error

MAX_VIEWS = 5
MAX_ATTEMPTS = 2
TRANSIENT = {'request_failed','http_408','http_429','http_500','http_502','http_503','http_504'}


def role(i):
    return ('before','pre_retry','pre_view3','pre_view4','pre_view5')[i]


def views(packet):
    return (packet['images'][:1] + ([packet['pre_retry']] if 'pre_retry' in packet else [])
            + packet.get('search_views',[]))


def stamps(truth):
    return (truth['captures'][:1] + ([truth['pre_retry']] if 'pre_retry' in truth else [])
            + truth.get('search_views',[]))


def retryable(error):
    return error in TRANSIENT or source_protocol_error(error)


def close(a,b,tol):
    return (a is not None and b is not None and len(a)==len(b)==3 and
            math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))<=tol)


def relation(check):
    """A first visual estimate is tentative until a separate relationship check."""
    if 'output' not in check:
        return None
    return source_gate(check['output'],check['inspection'],check.get('fit_failed',False))


def decide(history, check, legacy=False):
    def result(state,reason,move=False):
        remaining=MAX_VIEWS-1-len(history)
        return dict(state=state,reason=reason,need_motion=bool(move and remaining>0),
                    exhausted=bool(move and remaining==0))

    if not check['image']:
        return result('unknown','missing_frame')
    if not check['novel']:
        return result('unknown','unchanged_source_view')
    if not check['calls']:
        return result('unknown','invalid_search_geometry')
    error=check['calls'][-1].get('error')
    if error:
        # A malformed reply is not a negative observation. Only a measured
        # obstruction is grounds for motion without a parseable answer.
        obstruction=(check['probe']['status']=='occluded' or
                     check.get('inspection',{}).get('status')=='occluded')
        if source_protocol_error(error):
            return result('unknown','protocol_occluded' if obstruction else 'protocol_unresolved',
                          obstruction)
        return result('unknown','service_unavailable')
    state,reason,move=relation(check)
    if state=='unknown':
        return result(state,reason,move)
    if state=='failed':
        # Two independent clear views of the same observed source are
        # required. A single negative may be a rim hiding the target.
        same = bool(history and history[-1]['reason']=='empty_needs_confirmation' and
                    close(history[-1]['memory']['source_m'],check['memory']['source_m'],.12))
        if same:
            return result('failed','confirmed_empty_source')
        return result('unknown','empty_needs_confirmation',True)
    if not confirmed(check['confirmation'],legacy=legacy):
        return result('unknown','source_relation_unconfirmed',True)

    # A contrary empty report, rejected relationship or discontinuity needs
    # another consistent 3-D candidate. No fusion of old and new coordinates.
    # An intervening occlusion is inconclusive and must not clear a conflict.
    start=max([i+1 for i,c in enumerate(history)
               if c['reason'] in ('empty_needs_confirmation','source_relation_unconfirmed')] or [0])
    reliable=[c for c in history[start:] if c.get('candidate_m') is not None
              and confirmed(c.get('confirmation',{}),legacy=legacy)]
    if reliable:
        last=reliable[-1]
        if not close(last['candidate_m'],check['candidate_m'],.035):
            return result('unknown','target_discontinuity',True)
    if start and not reliable:
        return result('unknown','cross_view_confirmation_required',True)
    return result('succeeded','source_depth_relation_confirmed')

