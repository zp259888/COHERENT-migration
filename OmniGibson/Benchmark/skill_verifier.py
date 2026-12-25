"""Merom acceptance gates. One verifier per episode, one Check per command.

The runner owns time and reports. Measurements here never advance the simulator.
A missing observation holds the controller, without replaying a completed command.
"""
from collections import deque

import numpy as np

from apple_constraint import APPLE
from t3_config import POLICY, VERSION, POLICY_HASH
from t3_goal import assess_goal
from t3_observation import ARM, DOG, UAV, TRAY, TARGET, Live, vector, rotation

A, B, G = POLICY['arrival'], POLICY['basket'], POLICY['grasp']
PICK, UNLOAD = 'aliengo_arm_pick', 'franka_pick'
LOAD, BIND = 'aliengo_arm_place', 'quadrotor_set_attached_prim_path'
TAKEOFF, CRUISE, LAND = 'quadrotor_takeoff', 'quadrotor_move_with_waypoints', 'quadrotor_land'
RELEASE, PLACE, GOAL = 'quadrotor_detach_prim_path', 'franka_place', 'franka_verify_apple_goal'
RETURN_ARM = 'aliengo_arm_move_with_waypoints'
FLIGHT = (TAKEOFF, CRUISE, LAND)
MOVES = FLIGHT + ('aliengo_dog_move_with_waypoints', 'aliengo_arm_move_with_waypoints',
                  'franka_move_with_waypoints')
OPERATIONS = (PICK, LOAD, BIND, UNLOAD, RELEASE, PLACE, TAKEOFF)


class Rejected(Exception):
    """A conclusive negative, distinct from unreadable or conflicting evidence."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def classify(errors):
    """Inclusive nested envelopes. A single bad dimension cannot be averaged out."""
    grade = 'sufficient'
    for key, error in errors.items():
        if not np.isfinite(error) or error < 0:
            raise ValueError('Invalid arrival measurement')
        inner, outer = A[key]
        if error > outer:
            return 'not_arrived'
        if error > inner:
            grade = 'marginal'
    return grade


def diameter(points):
    p = np.asarray(points)
    return float(np.linalg.norm(p[:, None]-p[None, :], axis=2).max())


def valid_path(args):
    try:
        p = np.asarray(args['waypoint_pos'], dtype=float)
        q = np.asarray(args['waypoint_ori'], dtype=float)
        return (p.ndim == 2 and p.shape[1:] == (3,) and len(p) > 0 and q.shape == (len(p), 4)
                and np.isfinite(p).all() and np.isfinite(q).all()
                and np.all(abs(np.linalg.norm(q, axis=1)-1.) <= .02)
                and args.get('waypoint_ind') == 0 and not isinstance(args['waypoint_ind'], bool))
    except (KeyError, TypeError, ValueError):
        return False


class MeromVerifier:
    def __init__(self, skill, live=None):
        self.skill = skill
        self.live = live or Live(skill)
        self.stage = 'initial'
        self.owner = None
        self.anchor = None
        self.released_at = None

    def command(self, name, function, args):
        return Check(self, name, function, args)

    def invalidate_payload(self):
        self.live.invalidate()
        self.stage, self.owner, self.anchor = 'invalidated', None, None


class Check:
    def __init__(self, episode, name, function, args):
        self.ep, self.live, self.name, self.fn, self.args = episode, episode.live, name, function, args
        self.log = dict(verifier=VERSION, config_sha256=POLICY_HASH, source='evaluation_only',
                        stage_before=episode.stage, extra_observations=0)
        self.ready = self.started = False
        self.retry_post = None
        self.rest, self.free, self.bound = [], [], []
        self.samples = deque(maxlen=POLICY['stability']['window_samples'])
        self.operation_at = None
        self.paused = False

    def details(self, info, used):
        result = dict(info, verification=dict(self.log, stage_after=self.ep.stage),
                      operation_started=self.operation_at is not None,
                      operation_steps=used-self.operation_at if self.operation_at is not None else 0)
        if self.fn in (PICK, UNLOAD, LOAD, PLACE) and self.operation_at is None:
            result['verification'].update(arrival_steps=used, arrival=(
                'not_arrived' if result.get('status') in ('failed', 'timeout') else 'unconfirmed'))
        if not self.started and ((not used and result.get('status') == 'timeout')
                                 or result.get('reason') == 'visual_precondition_blocked'
                                 or result.get('source_observation')):
            result['verification']['arrival'] = 'not_evaluated'
        elif self.fn in MOVES and 'arrival' not in self.log:
            result['verification']['arrival'] = ('not_arrived' if result.get('status') in
                                                  ('failed', 'timeout') else 'unconfirmed')
        return result

    def reject(self, info, reason):
        if not self.started:
            self.log.setdefault('arrival', 'not_arrived')
        return True, False, dict(info, reason=reason,
                                 phase=info.get('phase') or ('verification' if self.started else 'pre_execution'))

    def missing(self, info, error):
        self.log['observation_error'] = str(error)
        if self.log['extra_observations'] >= POLICY['extra_observation_steps']:
            return True, False, dict(info, phase='reobserve', status='unknown',
                                     reason='evidence_unconfirmed', detail=str(error))
        self.log['extra_observations'] += 1
        return False, False, dict(info, phase='reobserve')

    def pause(self):
        skill = self.ep.skill
        if not self.paused:
            skill._refresh_hold_anchor(self.name)
            self.paused = True
        skill.hold_agent(self.name)

    def before(self, used, remaining):
        """Return None to invoke control, or a non-actuating wait/terminal."""
        if self.retry_post is not None:
            self.pause()
            return False, False, {'phase': 'reobserve'}
        try:
            if not self.ready:
                if not self.preconditions():
                    self.pause()
                    return False, False, {'phase': 'await_stability'}
                self.ready = True
                if self.fn in (BIND, RELEASE, TAKEOFF):
                    self.log.update(arrival_steps=used, operation_budget_at_start=remaining)
                    self.operation_at = used
            else:
                self.monitor()
        except Rejected as exc:
            return self.reject({}, str(exc))
        except Exception as exc:
            self.rest.clear()
            self.free.clear()
            decision = self.missing({}, exc)
            if not decision[0]:
                self.pause()
            return decision
        self.allowance = remaining
        self.started, self.paused = True, False
        return None

    def after(self, response, used, remaining, held=False):
        if self.retry_post is not None:
            response = self.retry_post
            self.retry_post = None
        elif held:
            return response
        done, success, info = response
        onset = {PICK: 'close', UNLOAD: 'close', LOAD: 'lower', PLACE: 'descend'}
        if self.operation_at is None and self.fn in onset and info.get('phase') == onset[self.fn]:
            # The tick just charged issued the first manipulation command.
            self.operation_at = used-1
            self.log.update(arrival_steps=used-1, operation_budget_at_start=self.allowance,
                            task_budget_at_arrival=remaining+1)
        if done and not success:
            return response
        try:
            self.monitor()
            if self.fn == GOAL:
                result = self.goal(remaining)
                if not result[0] and used >= self.samples.maxlen+POLICY['extra_observation_steps']:
                    return True, False, dict(result[2], status='unknown', reason='observation_window_exhausted')
                return result
            if done:
                if self.fn in onset:
                    require(self.operation_at is not None, 'operation_not_observed')
                if self.fn == BIND and info.get('joint_frames'):
                    self.log['joint_frames'] = info['joint_frames']
                if self.fn == BIND and not self.verify_binding():
                    self.retry_post = response
                    return False, False, dict(info, phase='verify_binding')
                self.confirm(info, used, remaining)
            return response
        except Rejected as exc:
            return self.reject(info, str(exc))
        except Exception as exc:
            self.retry_post = response
            if self.fn == GOAL:
                if used >= self.samples.maxlen+POLICY['extra_observation_steps']:
                    return True, False, dict(info, status='unknown', reason='observation_window_exhausted')
                if len(self.samples) < self.samples.maxlen:
                    self.samples.clear()
            return self.missing(info, exc)

    def require_owner(self, wanted):
        actual = self.live.owner()
        self.log.update(expected_holder=wanted, measured_holder=actual)
        if actual != wanted:
            if actual == 'inconsistent' or (actual is None and wanted is not None):
                self.ep.invalidate_payload()
            raise Rejected('holder_mismatch')

    def payload(self):
        ep = self.ep
        self.require_owner(ep.owner)
        if ep.owner is None:
            return
        if ep.owner == UAV:
            tray = self.live.basket()
            self.log['basket'] = tray
            offset = vector(tray['apple_local_m'])
            limit = B['flight_drift_m']
            inside = tray['inside']
        else:
            offset = vector(self.live.offset(ep.owner))
            limit = G['relative_drift_m']
            inside = True
        drift = float(np.linalg.norm(offset-ep.anchor))
        self.log.update(payload_samples=self.log.get('payload_samples', 0)+1,
                        max_payload_drift_m=max(self.log.get('max_payload_drift_m', 0.), drift))
        if not inside or drift > limit:
            ep.invalidate_payload()
            raise Rejected('payload_outside_basket' if not inside else 'payload_slipped')

    def check_clearance(self, tray):
        tcp = vector(self.live.agents[DOG].get_ee_position_orientation()[0])
        gap = float(np.linalg.norm(tcp[:2]-vector(tray['position_m'])[:2]))
        self.log['arm_clearance_m'] = gap
        require(gap >= A['arm_clearance_m'], 'arm_in_flight_column')

    def free_load(self, tray):
        require(not self.live.agents[UAV].active, 'aircraft_not_landed')
        point = vector(tray['apple_local_m'])
        drift = float(np.linalg.norm(point-self.ep.released_at))
        self.log.update(basket=tray, max_free_drift_m=max(drift,self.log.get('max_free_drift_m',0.)))
        require(tray['inside'], 'load_outside_basket')
        require(drift <= B['release_drift_m'], 'load_moved')
        return point

    def binding_sample(self, phase, tray):
        sample = dict(phase=phase, apple_local_m=tray['apple_local_m'], inside=tray['inside'],
                      basket_position_m=tray['position_m'])
        try:
            collect = getattr(self.live,'binding_diagnostics',None)
            if collect:
                sample.update(collect())
        except Exception as exc:
            # Supplemental contact/velocity details never replace the pose checks.
            sample['diagnostic_error'] = repr(exc)
        self.log.setdefault('binding_trace', []).append(sample)

    def monitor(self):
        # Physical hand-off and opening happen inside the skill before a step.
        # Only allow a change at the corresponding recorded transition.
        skill = self.ep.skill
        if self.ep.stage == 'released_in_tray':
            self.free_load(self.live.basket())
        if self.fn in (LOAD, UNLOAD, BIND):
            tray = self.live.basket()
            if self.fn == BIND:
                self.check_clearance(tray)
            position = vector(tray['position_m'])
            require(not self.live.agents[UAV].active and
                    np.linalg.norm(position-self.rest[-1]) <= A['landing_motion_m'],
                    'aircraft_moved_during_handover')
        if self.fn in (PICK, UNLOAD) and skill._pick_states.get(self.name, {}).get('attached'):
            self.require_owner(self.name)
        elif self.fn == BIND and self.live.owner() == UAV:
            self.require_owner(UAV)
        elif self.fn in (LOAD, PLACE):
            key = 'placement' if self.fn == LOAD else 'container_place'
            phase = skill.agents_memory_dict[self.name].get(key, {}).get('phase')
            if phase in ('verify_release', 'settle', 'clear_basket'):
                self.require_owner(None)
            else:
                self.payload()
        else:
            self.payload()

    def seated(self, tray):
        require(not self.live.agents[UAV].active, 'aircraft_not_landed')
        rot = rotation(tray['orientation_wxyz'])
        tilt = float(np.arccos(np.clip(rot.as_matrix()[2, 2], -1., 1.)))
        require(tilt <= A['flight_tilt_rad'][1], 'basket_tilted')
        self.rest.append(vector(tray['position_m']))
        self.rest = self.rest[-A['landing_frames']:]
        motion = diameter(self.rest)
        self.log.update(landing_frames=len(self.rest), landing_motion_m=motion, landing_tilt_rad=tilt)
        if len(self.rest) < A['landing_frames']:
            return False
        require(motion <= A['landing_motion_m'], 'aircraft_unsettled')
        return True

    def preconditions(self):
        f, args, ep = self.fn, self.args, self.ep
        require(self.name in (ARM, DOG, UAV) and f.startswith(self.name.split('_')[0]+'_'),
                'wrong_role')
        if (f in MOVES and f != TAKEOFF) or f in (PICK, UNLOAD, LOAD, PLACE):
            require(valid_path(args), 'invalid_path_or_goal')
        if f in (PICK, BIND, UNLOAD):
            require(args.get('attached_prim_path') == APPLE, 'wrong_payload')
        if f in (LOAD, PLACE):
            require(args.get('support_path') == (TRAY if f == LOAD else TARGET), 'wrong_support')
        self.payload()
        required = {PICK: 'initial', LOAD: 'picked', BIND: 'arm_clear', TAKEOFF: 'loaded',
                    CRUISE: 'airborne', LAND: 'transported', UNLOAD: 'landed', RELEASE: 'received',
                    PLACE: 'unloaded', GOAL: 'placed'}
        require(f not in required or ep.stage == required[f], 'prerequisite_unverified')
        if ep.stage == 'released_in_tray':
            require(f == RETURN_ARM and self.name == DOG, 'arm_withdrawal_required')
            self.free_load(self.live.basket())
        if f in (CRUISE, LAND):
            require(self.live.agents[UAV].active, 'not_airborne')
        if f in (LOAD, BIND, TAKEOFF, UNLOAD):
            tray = self.live.basket()
            self.log['basket'] = tray
            if not self.seated(tray):
                return False
            if f == LOAD:
                require(not self.live.agents[UAV].attached_prim_list, 'basket_occupied')
            if f in (BIND, TAKEOFF):
                self.check_clearance(tray)
            if f == BIND:
                point = self.free_load(tray)
                support = self.live.support()
                self.log['support_links'] = support
                if not support:
                    raise ValueError('Missing physical basket support')
                self.free.append(point)
                self.log.update(free_frames=len(self.free), free_diameter_m=diameter(self.free))
                if len(self.free) < B['stable_frames']:
                    return False
                require(diameter(self.free) <= B['stable_diameter_m'], 'load_unstable')
                self.binding_sample('before_bind', tray)
        if f in (PICK, UNLOAD, LOAD, PLACE):
            if f in (PICK, UNLOAD):
                require(not self.live.agents[self.name].attached_prim_list, 'gripper_occupied')
                target = args['waypoint_pos'][0] if args.get('visual_target') else self.live.apple()
            elif f == LOAD:
                target = tray['position_m']
            else:
                target = self.live.target()
            reach = self.live.reach(self.name, target)
            errors = {self.name.split('_')[0]+'_reach_m': reach}
            grade = classify(errors)
            self.log.update(arrival=grade, reach=errors, target_m=vector(target).tolist())
            require(grade != 'not_arrived', 'target_out_of_reach')
        return True

    def pose_check(self, info, used, remaining):
        agent, f = self.live.agents[self.name], self.fn
        if f == TAKEOFF:
            target, quat = self.ep.skill.agents_memory_dict[self.name]['takeoff_goal']
        else:
            target = vector(self.args['waypoint_pos'][-1]).copy()
            quat = self.args['waypoint_ori'][-1]
            if f == 'aliengo_dog_move_with_waypoints':
                target[2] = agent.default_begin_to_move_height
            elif f == CRUISE:
                from constants import quadrotor_defaults
                target[2] = quadrotor_defaults['hover_height']
        base = f in FLIGHT or '_dog_' in f
        p, q = agent.get_curr_position_orientation() if base else agent.get_ee_position_orientation()
        distance = float(np.linalg.norm(vector(p)-target))
        r, goal = rotation(q), rotation(quat)
        if f in FLIGHT:
            yaw = r.as_euler('xyz')[2]-goal.as_euler('xyz')[2]
            errors = dict(flight_m=distance, flight_yaw_rad=float(abs((yaw+np.pi)%(2*np.pi)-np.pi)),
                          flight_tilt_rad=float(np.linalg.norm(r.as_euler('xyz')[:2])))
            require(bool(agent.active) == (f != LAND), 'flight_role_not_ready')
        else:
            errors = dict(position_m=distance, orientation_rad=float(np.linalg.norm((goal.inv()*r).as_rotvec())))
        grade = classify(errors)
        self.log.setdefault('arrival_steps', used)
        self.log.update(arrival=grade, errors=errors, pose_checked_at_step=used, task_budget_at_arrival=remaining,
                        goal_m=list(target), measured_m=list(p))
        require(grade != 'not_arrived', 'post_step_pose_mismatch')

    def verify_binding(self):
        self.require_owner(UAV)
        tray = self.live.basket()
        anchor = vector(tray['apple_local_m'])
        shift = float(np.linalg.norm(anchor-self.free[-1]))
        self.binding_sample('bound', tray)
        self.bound.append(anchor)
        self.log.update(basket=tray, bind_shift_m=shift, before_bind_m=self.free[-1].tolist(),
                        max_bind_shift_m=max(shift, self.log.get('max_bind_shift_m', 0.)),
                        bound_frames=len(self.bound), bound_diameter_m=diameter(self.bound))
        issues = []
        if not tray['inside']:
            issues.append('outside_basket')
        if shift > B['max_bind_shift_m']:
            issues.append('excessive_bind_shift')
        if diameter(self.bound) > B['stable_diameter_m']:
            issues.append('unstable_after_bind')
        self.log['binding_issues'] = issues
        if issues:
            self.ep.invalidate_payload()
            raise Rejected('binding_displaced_payload')
        return len(self.bound) >= B['stable_frames']

    def confirm(self, info, used, remaining):
        ep, f = self.ep, self.fn
        if f in MOVES:
            self.pose_check(info, used, remaining)
            if f == RETURN_ARM and ep.stage == 'released_in_tray':
                self.check_clearance(self.live.basket())
                ep.stage = 'arm_clear'
        if f in (PICK, UNLOAD):
            self.require_owner(self.name)
            proof = info.get('verified_contact', {})
            fingers = (('gripperMover', 'gripperStator') if f == PICK else
                       ('panda_leftfinger', 'panda_rightfinger'))
            require(all(t in proof.get('touching_fingers', []) for t in fingers)
                    and proof.get('both_fingers') is True and proof.get('frames', 0) >= G['contact_frames']
                    and proof.get('gap_m', np.inf) <= G['aliengo_gap_m' if f == PICK else 'panda_gap_m']
                    and (f != UNLOAD or proof.get('finger_travel_m', 0) >= G['panda_travel_m']),
                    'contact_not_verified')
            require(info.get('verification_frames', 0) >= G['stable_frames'] and
                    info.get('lift_height', 0) >= G['lift_min_m'], 'unstable_grasp')
            state = ep.skill._pick_states[self.name]
            p = vector(self.live.apple())
            tcp = vector(self.live.agents[self.name].get_ee_position_orientation()[0])
            self.log.update(lift_m=float(p[2]-state['start_object'][2]),
                            grasp_drift_m=float(np.linalg.norm(p-tcp-state['relative'])))
            require(self.log['lift_m'] >= G['lift_min_m'] and self.log['grasp_drift_m'] <= G['relative_drift_m'],
                    'post_step_grasp_lost')
            ep.anchor = vector(self.live.offset(self.name))
            ep.owner = self.name
        elif f == LOAD:
            self.require_owner(None)
            tray = self.live.basket()
            self.log['basket'] = tray
            require(tray['inside'] and info.get('release_verification_frames', 0) >= B['stable_frames'],
                    'release_outside_basket')
            ep.released_at = vector(tray['apple_local_m'])
            ep.owner = ep.anchor = None
        elif f == BIND:
            ep.anchor, ep.owner = self.bound[-1], UAV
        elif f == RELEASE:
            self.require_owner(ARM)
        elif f == PLACE:
            self.require_owner(None)
            ep.owner = ep.anchor = None
        stages = {PICK: 'picked', LOAD: 'released_in_tray', BIND: 'loaded', TAKEOFF: 'airborne',
                  CRUISE: 'transported', LAND: 'landed', UNLOAD: 'received', RELEASE: 'unloaded',
                  PLACE: 'placed'}
        ep.stage = stages.get(f, ep.stage)

    def goal(self, remaining):
        self.samples.append(self.live.sample())
        info = dict(phase='goal_verification', observed_frames=len(self.samples))
        if len(self.samples) < self.samples.maxlen:
            return False, False, info
        evidence = self.live.goal(self.samples)
        evidence.update(within_budget=remaining >= 0, budget_remaining=remaining)
        evidence.update(assess_goal(evidence))
        info['goal_checks'] = evidence
        if evidence['goal_conditions_met']:
            self.ep.stage = 'goal_verified'
            return True, True, info
        if (evidence['stable'] and evidence['released'] and
                (evidence['native_relation_verified'] or 'basket_probe_unavailable' in evidence['physical_issues'])):
            return self.missing(info, 'Conflicting or unavailable basket evidence')
        return True, False, dict(info, reason='goal_unverified')
