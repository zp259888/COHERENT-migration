"""Shared v2.8 post-grasp policy. Pure sensor arithmetic, including host replay."""
import math

from t4_tracking_audit import strong_track
from t4_fusion import _contrary_track, _interrupted
from t4_review_policy import _route, _denied, _retained, stable_jaw


def norm(v):
    # Bundled Isaac Python 3.7 only accepts two arguments to math.hypot.
    return math.sqrt(sum(x*x for x in v))


def distance(a,b):
    return norm(x-y for x,y in zip(a,b)) if len(a)==len(b)==3 else math.inf


def steady(rows, step):
    """Three consecutive real wrist samples. Quaternions q and -q are equivalent."""
    if [r['step'] for r in rows] != [step-2, step-1, step]:
        return False
    last = rows[-1]
    for r in rows:
        if (len(r['position_m']) != 3 or len(r['usd_wxyz']) != 4
                or not distance(r['position_m'], last['position_m']) <= .006
                or not .999 <= norm(r['usd_wxyz']) <= 1.001):
            return False
        a,b = r['usd_wxyz'],last['usd_wxyz']
        dot = sum(x*y for x,y in zip(a,b))/(norm(a)*norm(b))
        if not abs(dot) >= math.cos(math.radians(4)/2):
            return False
    return True


def plan(packet, lift, encoder, out, initial, stable, witness, trace):
    """No post-motion quantities, text heuristics, skill verdicts or flow inputs."""
    obs = out.get('observations', {})
    conflict = _denied(obs) and stable['state'] == 'succeeded'
    def result(reason, ask=False):
        return dict(requested=ask, eligible=ask, reason=reason, motion_conflict=conflict,
                    raw_evidence_conflict=conflict, semantic_geometry_conflict=conflict)
    if not stable_jaw(dict(packet,feedback=dict(after=encoder)),lift):
        return result('inconsistent_encoder')
    if _interrupted(trace):
        return result('interrupted_track')
    if _contrary_track(witness):
        return result('witness_contradiction')
    if _contrary_track(initial) or _contrary_track(stable):
        return result('contrary_observation')
    if not obs:
        return result('model_error')
    if obs['slipping']=='yes':
        return result('visual_loss')
    if obs['between_fingers']=='no' or out['visual']=='failed':
        # A clean, continuous co-moving surface can justify one closer look
        # when the model says empty. It cannot supply the missing identity.
        if (conflict and obs['slipping']=='no' and strong_track(initial)
                and strong_track(stable)):
            return result('motion_conflict', True)
        return result('visual_loss')
    if initial['state']!='succeeded':
        if (len(initial.get('measurements',()))==2 and
                initial['reason'] in ('missing_surface','missing_support')):
            return result('missing_lift_surface', True)
        return result('incomplete_primary_track')
    if stable['state']!='succeeded':
        return result('uncertain_endpoint', stable.get('reason') in ('missing_surface','missing_support'))
    if conflict:
        return result('motion_conflict', True)
    if not _route(out,stable):
        return result('uncertain_visual', True)
    return result('confirmed')


def accept(packet, lift, attempts):
    first,last = attempts[0],attempts[-1]
    initial = first['geometry']
    final = last['geometry'] if len(attempts)==2 else first.get('terminal_geometry',{})
    review = None
    def result(reason, path='blocked'):
        return dict(state='unknown' if path=='blocked' else 'succeeded', reason=reason,
                    path=path, rounds=len(attempts), primary=initial['state'],
                    terminal=final.get('state','unknown'), review=review,
                    separation=dict(
                        visible_gap=last['output'].get('observations',{}).get('separates_from_table','unknown'),
                        relative_motion={'succeeded':'yes','failed':'no'}.get(final.get('state'),'unknown'),
                        source_vacated='unknown'))
    if not first['roles']:
        return result(first['reason'])
    review=plan(packet,lift,first['settled_encoder'],first['output'],initial,
                first.get('settled_geometry',final),first.get('witness_geometry'),first['lift_trace'])
    if review['requested'] != (len(attempts)==2):
        return result('inspection_incomplete')
    if not review['requested'] and review['reason']!='confirmed':
        return result(review['reason'])
    if not stable_jaw(packet,lift) or not stable_jaw(packet,first['settled_encoder']):
        return result('inconsistent_encoder')
    if final.get('state')!='succeeded' or _contrary_track(final):
        return result('terminal_'+final.get('reason','missing'))
    if initial['state']!='succeeded' and final.get('skipped',{}).get('reason')!=initial['reason']:
        return result('incomplete_primary_track')
    out=last['output']
    if not out.get('observations'):
        return result('model_error')
    route=_route(out,final)
    if review['motion_conflict']:
        # An explicit denial needs a visible correction in a genuinely new view.
        obs=out['observations']
        denied=first['output']['observations']
        if (route!='visual_and_depth' or not _retained(obs) or any(
                denied[k]=='no' and obs[k]!='yes' for k in ('follows_gripper','separates_from_table'))):
            return result('motion_conflict_unresolved')
        return result('motion_conflict_resolved','reobserved_motion')
    if not route:
        return result('unresolved_visual_evidence')
    return result('terminal_surface_confirmed',route)
