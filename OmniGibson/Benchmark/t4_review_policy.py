"""v2.7 wrist arbitration, also replayed on stdlib-only hosts.

Review permission is a decision at the lift endpoint. It cannot see AFTER,
execution success, object state, or evaluation labels. The immutable sensor
path, not the number of model answers, bounds what can be confirmed.
"""
from t4_contract import actuator_agreement
from t4_fusion import _contrary_track, _interrupted, supported, motion_conflict
from t4_tracking_audit import strong_track
from t4_relative_audit import valid_motion
from t4_vlm import temporal_contradiction, validate_temporal_output


def _retained(obs):
    return (obs.get('between_fingers') == 'yes' and obs.get('slipping') == 'no'
            and obs.get('occlusion') in ('none', 'partial'))


def _loss(out):
    obs = out.get('observations', {})
    return (out.get('visual') == 'failed' or out.get('reported_visual') == 'failed'
            or obs.get('between_fingers') == 'no' or obs.get('slipping') == 'yes')


def _denied(obs):
    return obs.get('follows_gripper') == 'no' or obs.get('separates_from_table') == 'no'


def _route(out, track, *, revisiting=False):
    """Neither a closed jaw nor a tracked surface supplies visual identity."""
    obs = out.get('observations', {})
    if (_loss(out) or not _retained(obs) or _denied(obs)
            or track.get('state') != 'succeeded'):
        return None
    if out['visual'] == 'succeeded' and obs['follows_gripper'] == 'yes':
        return 'visual_and_depth'
    if (out['visual'] == 'unknown' and 'reported_visual' not in out
            and (obs['follows_gripper'] == 'unknown' or
                 (revisiting and obs['follows_gripper'] == 'yes'
                  and obs['separates_from_table'] == 'unknown'))
            and strong_track(track)):
        return 'measured_motion'
    return None


def needs_context(roles, plan):
    """Reread K3/K4/K5 only when K4 was missing from a disputed first triplet."""
    return bool(plan and plan['eligible'] and plan['raw_evidence_conflict']
                and roles in (['k2','k3','k5'], ['k1','k3','k5']))


def review_plan(packet, lift, out, track, witness=None, trace=None, flow=None, context=None):
    """Detect disagreement BEFORE applying any permission or safety filters."""
    obs = out.get('observations', {})
    measured = track.get('state') == 'succeeded'
    flow_state = (flow or {}).get('state', 'unknown')
    positive = measured or flow_state == 'succeeded'
    static = (_contrary_track(track) or _contrary_track(witness)
              or _interrupted(trace) or any(_contrary_track(x) for x in (trace or {}).values()))
    semantic = ((positive and (_denied(obs) or _loss(out))) or
                ((static or flow_state == 'failed') and
                 (out.get('visual') == 'succeeded' or obs.get('follows_gripper') == 'yes')))
    sensors = (measured and flow_state == 'failed') or (static and positive)
    # A phrase is a prompt for another look, never proof of a dropped object.
    # A structured denial remains a disagreement with ANY equivalent phrasing.
    prose = bool(obs and positive and temporal_contradiction(out['reason']))
    encoder_ok = supported(packet, lift)
    raw = bool(semantic or sensors or prose or (positive and not encoder_ok))

    def plan(ask, why):
        eligible = ask
        if context is not None:
            # Overlapping images can reveal a safety hazard. They cannot
            # resolve the disagreement or count as a fresh camera baseline.
            if not validate_temporal_output(context,visible=False):
                ask, why = False, 'motion_context_error'
            elif _loss(context):
                ask, why = False, 'motion_context_loss'
        return dict(eligible=eligible, raw_evidence_conflict=raw, semantic_geometry_conflict=bool(semantic),
                    sensor_disagreement=bool(sensors), prose_alert=prose,
                    motion_conflict=bool(positive and motion_conflict(out)),
                    requested=ask, reason=why)

    if not validate_temporal_output(out,visible=False):
        return plan(False, 'model_error')
    if not encoder_ok:
        return plan(False, 'inconsistent_encoder')
    if _loss(out):
        return plan(False, 'identity_or_retention_denied')
    if static:
        return plan(False, 'contrary_track')
    if flow_state == 'failed':
        return plan(False, 'contrary_flow')
    repairable = (len(track.get('measurements', [])) == 2 and
                  track['reason'] in ('missing_surface', 'missing_support'))
    if prose and not semantic and (measured or repairable):
        # Text alone must not turn a normally reviewable occluded view into
        # a refusal to collect evidence. All physical guards remain mandatory.
        return plan(True, 'review_prose')
    if raw:
        # Physical feasibility, live contacts and corridor are checked separately
        # by the motion controller before there is any arm movement.
        if _retained(obs) and strong_track(track):
            return plan(True, 'review_disagreement')
        return plan(False, 'insufficient_review_support')
    if _route(out, track):
        return plan(False, 'primary_sufficient')
    if measured or repairable:
        return plan(True, 'incomplete_view')
    return plan(False, 'missing_motion_anchor')


def separation(out, geometry, flow):
    """Free anchor rays are partial evidence, never a direct view of a gap."""
    obs = out.get('observations', {})
    rows = geometry.get('measurements', [])
    last = rows[-1] if len(rows) >= 2 else {}
    relative = 'unknown'
    if _contrary_track(geometry) or flow.get('state') == 'failed':
        relative = 'no' if geometry.get('state') != 'succeeded' else 'unknown'
    elif geometry.get('state') == 'succeeded' and flow.get('state') == 'succeeded':
        relative = 'yes'
    return dict(visible_gap=obs.get('separates_from_table', 'unknown'),
                follows_gripper=obs.get('follows_gripper', 'unknown'),
                relative_motion=relative,
                source_vacated=('partial' if last.get('free_fraction', 0) >= .10
                                else 'unknown'),
                free_ray_fraction=last.get('free_fraction'),
                occluded_ray_fraction=last.get('occluded_fraction'))


def _separation_confirmed(terminal, flow):
    """Test motion relative to a re-observed support, including the NEW view.

    Noise is estimated from registration residuals and support drift. Demand
    exposed old rays at BOTH endpoints, well-conditioned support parallax
    and additional displacement after K5, not a count of correlated votes.
    """
    rows = terminal['measurements']
    optical = flow.get('measurements', [])
    if len(rows) != 4 or len(optical) != 3:
        return False
    old, new = rows[-2:]
    noise = max(.001, old['rms_m'], new['rms_m'],
                abs(new['table_z_m'] - old['table_z_m']))
    if new['rise_m'] - old['rise_m'] <= 3 * noise:
        return False
    for sample, motion in zip(rows[-2:], optical[-2:]):
        if (sample['rise_m'] <= 4 * noise or
                sample['free_fraction'] < max(.15, 2 * sample['static_fraction']) or
                motion['reference_px'] - motion['target_px'] <=
                max(2., 3 * motion['reference_error_px'])):
            return False
    return True


def stable_jaw(packet, lift):
    current = packet['feedback']['after']
    if not supported(packet, lift) or actuator_agreement(packet) is not True:
        return False
    # Match the limits used by each arm's active inspection controller.
    tolerance = .003 if lift['unit'] == 'm' else .03
    return (current['unit'] == lift['unit']
            and len(lift['positions']) == len(current['positions']) > 0
            and all(abs(x-y) <= tolerance for x,y in
                    zip(lift['positions'], current['positions'])))


def arbitrate(packet, lift, attempts):
    first, last = attempts[0], attempts[-1]
    initial = first['geometry']
    terminal = last['geometry'] if len(attempts)>1 else first.get('terminal_geometry', {})
    flow, final_flow = first.get('flow', {}), last.get('terminal_flow', {})
    plan = review_plan(packet, lift, first['output'], initial, first.get('witness_geometry'),
                       first.get('lift_trace'), flow, first.get('motion_context')) if first['roles'] else None

    def result(reason, path='blocked', state='unknown'):
        return dict(state=state, reason=reason, path=path, rounds=len(attempts),
                    primary=initial['state'], terminal=terminal.get('state', 'unknown'),
                    review=plan, separation=separation(last['output'], terminal, final_flow))

    if not plan:
        return result(first['reason'])
    if needs_context(first['roles'], plan) != ('motion_context' in first):
        return result('incomplete_motion_context')
    if plan['reason'] in ('motion_context_error','motion_context_loss'):
        return result(plan['reason'])
    if any(not validate_temporal_output(a['output'],visible=False) for a in attempts):
        return result('model_error')
    if not flow or not final_flow:
        return result('missing_terminal_flow')
    if 'failed' in (flow['state'], final_flow['state']):
        return result('contrary_flow')
    if plan['reason'] == 'contrary_track' or _contrary_track(terminal):
        return result('contrary_observation')
    if not stable_jaw(packet, lift):
        return result('inconsistent_encoder')
    if any(_loss(a['output']) for a in attempts):
        return result('contrary_observation', state='failed' if last['state']=='failed' else 'unknown')
    if plan['raw_evidence_conflict'] and not plan['requested']:
        return result('unresolved_visual_evidence')
    if len(attempts) != 1 + int(plan['requested']):
        return result('inspection_incomplete')
    if terminal.get('state') != 'succeeded':
        return result('terminal_' + terminal.get('reason', 'missing'))
    if initial['state'] != 'succeeded' and not (plan['requested'] and
            terminal.get('skipped', {}).get('reason') == initial['reason']):
        return result('incomplete_primary_track')
    if any(a['conflict'] for a in attempts):
        return result('conflicting_observations')
    out = last['output']
    route = _route(out, terminal, revisiting=plan['raw_evidence_conflict'])
    if plan['raw_evidence_conflict']:
        ticks = [r['step'] for r in terminal['measurements']]
        # Runtime and replay independently verify actual camera movement,
        # image freshness, K3/K4/K5 anchoring and the new post-motion frame.
        if (not route or last['roles'] not in ([k,'k4','after'] for k in ('k1','k2','k3'))
                or not strong_track(terminal) or 'skipped' in terminal
                or len(terminal['measurements']) != 4
                or terminal['measurements'][:3] != initial['measurements']
                or not valid_motion(flow, ticks[:3])
                or not valid_motion(final_flow, ticks)
                or final_flow['measurements'][:2] != flow['measurements']
                or final_flow['state'] != 'succeeded'):
            return result('motion_conflict_unresolved')
        # A visible gap is welcome, not mandatory. An explicit second denial
        # cannot be resolved by geometry. Unknown motion additionally needs
        # new support-relative displacement and an unambiguous identity.
        if (out['observations']['separates_from_table'] != 'yes' or
                route == 'measured_motion'):
            if not _separation_confirmed(terminal, final_flow):
                return result('insufficient_separation_evidence')
        return result('motion_conflict_resolved', 'reobserved_motion', 'succeeded')
    if not route:
        return result('unresolved_visual_evidence')
    return result('terminal_surface_confirmed', route, 'succeeded')
