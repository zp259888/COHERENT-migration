"""Sensor-only decisions, shared with the standard-library host auditor.

The semantic answer and the estimated motion are independent evidence. A
supplement must extend the original trajectory through the latest frame.
Neither a successful skill nor a detected closing motion proves retention.
"""
from t4_contract import actuator_agreement, fuse_wrist, VERSION, V28, V27
from t4_tracking_audit import strong_track


def _veto(out):
    obs = out.get('observations', {})
    return (out['visual']=='failed' or out.get('reported_visual')=='failed' or
            obs.get('slipping')=='yes' or obs.get('between_fingers')=='no' or
            obs.get('follows_gripper')=='no' or obs.get('separates_from_table')=='no')


def supported(packet, lift):
    return actuator_agreement(dict(packet, feedback=dict(after=lift))) is True


def _contrary_track(track):
    # A clear stationary observation at any measured lift step is a veto
    # even if the endpoint was ambiguous or the remaining trajectory failed.
    if not track:
        return False
    return (track['state']=='failed' or any(
        r['static_fraction']>r['held_fraction'] for r in track.get('measurements',[])[1:]))


def informative(out, track, legacy=True):
    """A soft VLM answer can defer *motion only* to measured, unambiguous depth."""
    from t4_vlm import motion_complement
    if _veto(out) or track['state']!='succeeded':
        return None
    if out['visual']=='succeeded':
        return 'visual_and_depth'
    if motion_complement(out, legacy=legacy) and strong_track(track):
        return 'measured_motion'
    return None


def _interrupted(trace):
    # Very short baselines and unmeasurable samples are not negative votes.
    # An independently resolved static patch after significant travel is.
    for record in (trace or {}).values():
        rows = record.get('measurements',[])
        if len(rows)>1:
            mid = rows[1]
            if (mid['wrist_rise_m']>=.012 and mid['static_fraction']>=.75
                    and mid['held_fraction']<=.20 and mid['static_error_m']<=.006):
                return True
    return False


def motion_conflict(out):
    """Structured disagreement candidate. Never reject review using prose."""
    from t4_vlm import validate_temporal_output
    if not validate_temporal_output(out,visible=False):
        return False
    obs = out['observations']
    return obs['follows_gripper'] == 'no' or obs['separates_from_table'] == 'no'


def legacy_motion_conflict(out):
    """Exactly one motion field disagrees. Identity and retention are clear.

    Only a request for a fresh perspective may follow this result. Never
    replace the observed 'no' with 'unknown', even for an excellent track.
    """
    from t4_vlm import explicit_counterevidence, validate_temporal_output
    if (not validate_temporal_output(out,visible=False) or out['visual'] != 'unknown'
            or 'reported_visual' in out or out['reason'] == 'model_error'
            or explicit_counterevidence(out['reason'])):
        return False
    obs = out['observations']
    single=(obs['follows_gripper']=='no') != (obs['separates_from_table']=='no')
    return (single and obs['between_fingers'] == 'yes'
            and obs['slipping'] == 'no'
            and obs['occlusion'] in ('none', 'partial'))


def _inspect_conflict(out, track, trace):
    return (legacy_motion_conflict(out) and strong_track(track)
            and not any(_contrary_track(t) for t in (trace or {}).values()))


def _rejected(out, legacy):
    veto = _veto(out)
    if veto or legacy:
        return veto
    from t4_vlm import observed_failure
    return observed_failure(out['reason'])


def _fresh_confirmation(last, initial, terminal):
    """Require a new VLM observation and the entire registered K3→AFTER path.

    The sampler and host also verify motion, frame clocks and new image hashes.
    A missing K5 or repeated closure-end track cannot resolve a prior denial.
    """
    from t4_vlm import temporal_contradiction, validate_temporal_output
    out = last['output']
    return (last['roles'] in ([k, 'k4', 'after'] for k in ('k1', 'k2', 'k3'))
            and last['state'] == 'succeeded' and out['visual'] == 'succeeded'
            and validate_temporal_output(out,visible=False)
            and not temporal_contradiction(out['reason'])
            and strong_track(terminal) and 'skipped' not in terminal
            and len(terminal['measurements']) == 4
            and terminal['measurements'][:3] == initial['measurements'])


def inspection_needed(packet, lift, out, track, witness=None, trace=None, flow=None, *,
                      settled=None, encoder=None, support=None):
    # Historical lift-only callers must never start an early v2.8 inspection.
    if packet.get('version') == VERSION:
        from t4_decision import plan
        return settled is not None and plan(packet,lift,encoder,out,track,settled,
                                            witness,trace,support)['requested']
    if packet.get('version') == V28:
        from t4_acceptance import plan
        return settled is not None and plan(packet,lift,encoder,out,track,settled,
                                            witness,trace)['requested']
    if packet.get('version', V27) == V27:
        from t4_review_policy import review_plan
        return review_plan(packet, lift, out, track, witness, trace, flow)['requested']
    # None is reserved for replay of pre-flow logs. An unavailable sensor in
    # current operation has an explicit 'unknown' observation instead.
    if (_contrary_track(witness) or _interrupted(trace) or not supported(packet,lift)
            or out['reason']=='model_error' or _contrary_track(track)):
        return False
    legacy = flow is None
    if not legacy and flow['state'] == 'failed':
        return False
    if _rejected(out, legacy):
        return not legacy and _inspect_conflict(out, track, trace)
    if informative(out,track,legacy=legacy):
        return False
    # Active movement can add context or replace a hidden endpoint, never
    # recreate missing observations from closure or the start of motion.
    return (track['state']=='succeeded' or
            (len(track.get('measurements',[]))==2 and
             track['reason'] in ('missing_surface','missing_support')))


def round_gate(packet, lift, out, track, first):
    # Preserve exactly what each round independently established; a later
    # verdict is written separately and never mutates the model's label.
    source = dict(packet,feedback=dict(after=lift)) if first else packet
    return fuse_wrist(source,out['visual'],track['state'])


def resolve(packet, lift, attempts):
    """Replay every causal gate. No chronology or truth labels from the skill."""
    if packet.get('version') == VERSION:
        from t4_decision import accept
        return accept(packet, lift, attempts)
    if packet.get('version') == V28:
        from t4_acceptance import accept
        return accept(packet, lift, attempts)
    if packet.get('version', V27) == V27:
        from t4_review_policy import arbitrate
        return arbitrate(packet, lift, attempts)
    first, last = attempts[0], attempts[-1]
    initial = first['geometry']
    terminal = last['geometry'] if len(attempts)>1 else first.get('terminal_geometry',{})
    def result(state, reason, path='blocked'):
        return dict(state=state,reason=reason,path=path,rounds=len(attempts),
                    primary=initial['state'],terminal=terminal.get('state','unknown'))
    if not first['roles']:
        return result('unknown',first['reason'])
    if any(a['reason']=='model_error' for a in attempts):
        return result('unknown','model_error')
    witness=first.get('witness_geometry')
    trace=first.get('lift_trace')
    if _interrupted(trace):
        return result('unknown','interrupted_track')
    if _contrary_track(witness):
        return result('unknown','witness_contradiction')
    flow = first.get('flow')
    legacy = flow is None
    if not legacy:
        if 'terminal_flow' not in last:
            return result('unknown', 'missing_terminal_flow')
        if flow['state'] == 'failed' or last['terminal_flow']['state'] == 'failed':
            return result('failed' if last['state']=='failed' else 'unknown', 'contrary_flow')
    # The sole exception is a motion-only disagreement in the FIRST view.
    # It cannot suppress a later contradiction or an adverse measurement.
    review = not legacy and _inspect_conflict(first['output'], initial, trace)
    if any((_rejected(a['output'], legacy) and not (i == 0 and review))
           or _contrary_track(a['geometry']) for i,a in enumerate(attempts)):
        return result('failed' if last['state']=='failed' else 'unknown','contrary_observation')
    if not supported(packet,lift) or actuator_agreement(packet) is not True:
        return result('unknown','inconsistent_encoder')
    if any(a['conflict'] for a in attempts):
        return result('unknown','conflicting_observations')
    need = inspection_needed(packet,lift,first['output'],initial,witness,trace,flow=flow)
    if need != (len(attempts)==2):
        return result('unknown','inspection_incomplete')
    if terminal.get('state')!='succeeded':
        return result('unknown','terminal_'+terminal.get('reason','missing'))
    # The original geometry remains authoritative. Only recovery of an
    # explicitly missing K5 by an active new endpoint may complete it.
    if initial['state']!='succeeded' and not (need and terminal.get('skipped',{}).get(
            'reason')==initial['reason']):
        return result('unknown','incomplete_primary_track')
    if review:
        # An explicit separation denial also needs a visible correction.
        separation=first['output']['observations']['separates_from_table']=='no'
        if (not need or len(attempts) != 2 or first['roles'] != ['k3','k4','k5']
                or not _fresh_confirmation(last, initial, terminal)
                or (separation and last['output']['observations']['separates_from_table']!='yes')
                or last['terminal_flow']['state'] != 'succeeded'):
            return result('unknown', 'motion_conflict_unresolved')
        return result('succeeded', 'motion_conflict_resolved', 'reobserved_motion')
    route = informative(last['output'],terminal,legacy=legacy)
    if not route:
        return result('unknown','unresolved_visual_evidence')
    return result('succeeded','terminal_surface_confirmed',route)

