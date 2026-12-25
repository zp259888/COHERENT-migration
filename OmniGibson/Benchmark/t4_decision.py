"""v2.9 sensor decisions, shared by both arms and the stdlib host auditor.

The camera supplies visible retention. Registered depth estimates motion.
A newly exposed patch is secondary evidence, never an object detector.
"""
from t4_fusion import _contrary_track, _interrupted
from t4_review_policy import stable_jaw
from t4_tracking_audit import strong_track
from t4_vlm import validate_temporal_output


def _retained(obs):
    return (obs.get('target_identity')=='yes' and obs.get('between_fingers')=='yes'
            and obs.get('slipping')=='no' and obs.get('occlusion') in ('none','partial'))


def _loss(out):
    obs=out.get('observations',{})
    return (out.get('visual')=='failed' or out.get('reported_visual')=='failed'
            or obs.get('slipping')=='yes' or obs.get('target_identity')=='no'
            or obs.get('between_fingers')=='no')


def _exposed(geometry,support):
    from t4_support import valid_support
    rows=geometry.get('measurements',[])
    return bool(rows and support and support.get('state')=='exposed' and
                valid_support(support,[rows[0]['step'],rows[-1]['step']]))


def _route(out,track,support):
    obs=out.get('observations',{})
    if (not validate_temporal_output(out,visible=True) or _loss(out) or not _retained(obs)
            or obs['support_view']=='same_site' or track.get('state')!='succeeded'
            or _contrary_track(track)):
        return None
    # The visible verdict covers identity, finger position and slip only.
    if out['visual']=='succeeded':
        return 'visual_and_depth'
    if ('reported_visual' not in out and strong_track(track) and
            (_exposed(track,support) or obs['support_view']=='gap')):
        return 'measured_motion'
    return None


def plan(packet,lift,encoder,out,initial,stable,witness,trace,support):
    """Issue at most one request for a genuinely different view."""
    obs=out.get('observations',{})
    conflict=obs.get('support_view')=='same_site' and stable.get('state')=='succeeded'
    def result(reason,ask=False):
        return dict(requested=ask,eligible=ask,reason=reason,motion_conflict=conflict,
                    raw_evidence_conflict=conflict,semantic_geometry_conflict=conflict,
                    support_exposed=_exposed(stable,support))
    if not stable_jaw(dict(packet,feedback=dict(after=encoder)),lift):
        return result('inconsistent_encoder')
    if _interrupted(trace):
        return result('interrupted_track')
    if _contrary_track(witness):
        return result('witness_contradiction')
    if _contrary_track(initial) or _contrary_track(stable):
        return result('contrary_observation')
    if not validate_temporal_output(out,visible=True):
        return result('model_error')
    if _loss(out):
        return result('visual_loss')
    if initial['state']!='succeeded':
        if (len(initial.get('measurements',()))==2 and
                initial['reason'] in ('missing_surface','missing_support')):
            return result('missing_lift_surface',True)
        return result('incomplete_primary_track')
    if stable['state']!='succeeded':
        return result('uncertain_endpoint',stable.get('reason') in ('missing_surface','missing_support'))
    if conflict:
        return result('motion_conflict',True)
    if not _route(out,stable,support):
        return result('uncertain_visual',True)
    return result('confirmed')


def accept(packet,lift,attempts):
    """Preserve all original model observations. Never read optical diagnostics."""
    first,last=attempts[0],attempts[-1]
    initial=first['geometry']
    final=last['geometry'] if len(attempts)==2 else first.get('terminal_geometry',{})
    support=last.get('terminal_support',first.get('support'))
    obs=last['output'].get('observations',{})
    review=None
    def result(reason,path='blocked'):
        visible={'gap':'yes','same_site':'no'}.get(obs.get('support_view'),'unknown')
        return dict(state='unknown' if path=='blocked' else 'succeeded',reason=reason,
                    path=path,rounds=len(attempts),primary=initial['state'],
                    terminal=final.get('state','unknown'),review=review,
                    separation=dict(visible_gap=visible,
                        relative_motion={'succeeded':'yes','failed':'no'}.get(final.get('state'),'unknown'),
                        source_vacated='partial' if _exposed(final,support) else 'unknown'))
    if not first['roles']:
        return result(first['reason'])
    review=plan(packet,lift,first['settled_encoder'],first['output'],initial,
                first.get('settled_geometry',final),first.get('witness_geometry'),
                first['lift_trace'],first['support'])
    if first.get('capture_only'):
        return result('observation_velocity_disagreement')
    if (review['requested']!=(len(attempts)==2) or len(attempts)>2
            or (review['requested'] and first.get('image_stable') is not True)):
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
    if not validate_temporal_output(out,visible=True):
        return result('model_error')
    route=_route(out,final,support)
    if review['motion_conflict']:
        # An earlier direct same-site observation needs a visible correction,
        # or an unambiguous retained identity AND newly revealed depth support.
        if (route!='visual_and_depth' or (obs['support_view']!='gap' and not
                (strong_track(final) and _exposed(final,support)))):
            return result('motion_conflict_unresolved')
        return result('motion_conflict_resolved','reobserved_motion')
    if not route:
        return result('unresolved_visual_evidence')
    return result('terminal_surface_confirmed',route)
