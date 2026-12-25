"""Bounded wrist-view acquisition with either an empty or a holding gripper.

Only the runner advances physics. A ready result means the robot moved and
settled, never that a target is present, held or released. A holding motion
can change background parallax; it cannot clear a rigid hand/load occlusion.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from physical_agent_pose import PoseUnavailable
from t4_touch import finger_contact_reader, FingerContactError
from t4_handover import MAX_OBSERVE_STEPS as MAX_STEPS
from t4_hand import hand_frame, check_mount, hand_volume, orientation, self_mask
from t4_settle import MotionBlocked as _Blocked, SettleWindow, STABLE_STEPS


MIN_TRAVEL_M = .070
INSPECT_TRAVEL_M = .020
_FINGERS = ('panda_leftfinger', 'panda_rightfinger')
# Isaac 2022.2 motion_policy_configs/franka/lula_franka_gen.urdf, arm joints 1..7.
_LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973])
_HIGH = np.array([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973])
_SPEED = np.array([2.175] * 4 + [2.61] * 3)
_JOINT_STEP = .020


def _check(condition, reason):
    if not condition:
        raise _Blocked(reason)


def _vec(value, n):
    vec = np.asarray(value, dtype=float)
    _check(vec.shape == (n,) and np.isfinite(vec).all(), 'invalid_proprioception')
    return vec.copy()


def _rotation(wxyz):
    q = _vec(wxyz, 4)
    _check(abs(np.linalg.norm(q)-1.) <= .02, 'invalid_proprioception')
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def _workspace(local):
    # Generic Panda reach from the base. Never move through the pedestal.
    _check(np.linalg.norm(local[:2]) >= .15 and local[2] >= .045
           and np.linalg.norm(local) <= .86,
           'outside_observation_workspace')


def _scene_points(geometry, pos, attitude, jaw):
    """Visible obstacles only. No scene query, privileged range or collision labels."""
    _check(isinstance(geometry, dict)
           and geometry.get('source') in ('DepthLinear', 'DistanceToImagePlane'),
           'missing_observation_depth')
    try:
        check_mount(geometry)
        hand, rot, gaps = hand_frame(geometry)
        lens, cam = _vec(geometry['position_m'], 3), orientation(geometry['usd_wxyz'])
        focal = float(geometry['focal_px'])
        depth = np.asarray(geometry['depth_m'])
    except (TypeError, KeyError, ValueError, OverflowError):
        raise _Blocked('invalid_observation_calibration')
    _check(np.linalg.norm(geometry['tcp_m']-pos) <= .004
           and np.max(np.abs(gaps-jaw)) <= .002
           and (rot.inv()*attitude*Rotation.from_euler('z', np.pi)).magnitude() < .04,
           'stale_observation_pose')
    _check(depth.ndim == 2 and min(depth.shape) >= 48 and depth.dtype.kind == 'f'
           and 1 < focal <= 10000, 'invalid_observation_depth')
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > .01) & (depth < 100.)
    _check(valid.mean() >= .65, 'sparse_observation_depth')
    y, x = np.nonzero(valid)
    rays = np.column_stack(((x-(w-1)/2.)/focal, ((h-1)/2.-y)/focal, -np.ones(len(x))))
    world = lens + cam.apply(rays*depth[valid,None])
    external = world[~self_mask(geometry, world)]
    _check(len(external) >= .10*h*w, 'no_external_observation')
    reach = np.linalg.norm(external-pos, axis=1)
    scale = float(np.clip(np.median(reach), .20, .60))
    radius = max(.40, np.linalg.norm(lens-pos) + .13 + .03)
    return external[reach <= radius], hand, rot, gaps, lens, scale


def _moves(geometry, pos, attitude, jaw, base_frame, held, memory=None, ranking=None, context=None):
    """Generate baselines from visible depth, reach and the jaw opening direction.

    Check sampled visible surfaces against a padded hand and lens sweep. This
    veto cannot certify unobserved space or whole-arm clearance. Stay inside
    the kinematic corridor and keep independent physical interlocks enabled.
    """
    cloud, hand, rot, gaps, lens, scale = _scene_points(geometry, pos, attitude, jaw)
    up = base_frame.apply([0., 0., 1.])
    side = attitude.apply([0.,1.,0.])
    side -= np.dot(side,up)*up
    if np.linalg.norm(side) < .1:
        side = base_frame.apply([0.,1.,0.])
    side /= np.linalg.norm(side)
    # A held scan never deliberately yaws or opens the jaws.
    # The stroke stays below 50 mm and is useful only for relative motion.
    if held:
        from t4_inspection import inspection_moves
        stroke = float(np.clip(.10*scale, .033, .045))
        directions = [delta/stroke for delta in inspection_moves(geometry,up,stroke,context)]
    else:
        stroke = float(np.clip(.31*scale, .094, .117))
        directions = [.85*up + k*.52*side for k in [1., -1.]] + [up]
        if memory is not None:
            from t4_view_memory import search_candidates
            try:
                ranked = search_candidates(memory, geometry, up, side, stroke)
            except ValueError as exc:
                code = str(exc)
                raise _Blocked(code if code in ('inconsistent_view_history',
                    'insufficient_view_coverage') else 'invalid_observation_calibration')
            _check(bool(ranked),'search_workspace_exhausted')
            directions = [delta/stroke for delta,_ in ranked]
    if held and len(cloud):
        # Exclude the *aperture* from external sweep tests, not a named
        # object. Check a swept envelope of the same size outside it.
        local = rot.inv().apply(cloud-hand)
        gap = float(max(gaps)) + .009
        extent = np.array([gap, gap, gap])
        aperture = np.all(np.abs(local-[0.,0.,.100]) <= extent, axis=1)
        cloud = cloud[~aperture]
    hand_from_tcp = rot.inv()*attitude
    tcp_local, lens_local = rot.inv().apply([pos-hand, lens-hand])

    def clear(point, pose):
        # Apply this test to the nominal sweep, FK interpolation and live
        # pose. Joint interpolation need not produce a straight TCP path.
        if not len(cloud):
            return True
        shifted = (hand_from_tcp*pose.inv()).apply(cloud-point) + tcp_local
        return not (hand_volume(shifted, gaps, margin=.009).any()
                    or np.any(np.sum((shifted-lens_local)**2, axis=1) < .023**2)
                    or (held and np.any(np.all(np.abs(shifted-[0.,0.,.100]) <= extent, axis=1))))

    choices = []
    for i,direction in enumerate(directions):
        delta = direction*stroke
        angle = ranked[i][1]['pitch_rad'] if not held and memory is not None else 0.
        axis = orientation(geometry['usd_wxyz']).apply([1.,0.,0.]) if angle else None
        def along(t):
            pose = Rotation.from_rotvec(axis*(angle*t))*attitude if angle else attitude
            return clear(pos+delta*t,pose)
        if all(along(t) for t in np.linspace(.0, 1., 13)):
            choices.append(delta)
            if ranking is not None and not held and memory is not None:
                ranking.append(ranked[i][1])
    _check(bool(choices), 'obstructed_observation_path')
    return choices, clear


class ObserveMotion:
    def __init__(self, skillset, name='franka_0', mode='search', geometry=None, memory=None,
                 context=None, clock=None):
        self.skillset, self.name = skillset, name
        self.context=context
        self.mode, self.geometry = mode, geometry
        self.held = mode == 'inspect'
        self.memory = None if self.held else memory
        self.min_travel = INSPECT_TRAVEL_M if self.held else MIN_TRAVEL_M
        self.steps = self.stable = 0
        self.contact = self.terminal = None
        self.info = dict(travel_m=0., mode=mode)
        self.sent = self.braked = False
        self.settle = SettleWindow(clock)
        self.trace = []

    def _measure(self, agent):
        if self.contact is None:
            self.contact = finger_contact_reader(agent, _FINGERS)
        # Read only encoders and anonymous finger bits. In particular do not
        # query a holder, constraint, contacted identity or verification label.
        jaw = _vec(agent.gripper.get_joint_positions(), 2)
        self.sample['jaw_m'] = jaw.tolist()
        if not self.steps:
            self.start_jaw = jaw.copy()
        if self.held:
            _check(np.all((jaw >= .002) & (jaw <= .038))
                   and np.max(np.abs(jaw-self.start_jaw)) <= .003, 'jaw_not_stable')
            touching = set(self.contact())
            self.sample['contact_bits'] = [k in touching for k in _FINGERS]
            _check(touching == set(_FINGERS), 'lost_finger_contact')
        else:
            _check(agent.is_gripper_fully_opened() and np.all(np.abs(jaw-.040) <= .0015),
                   'jaw_not_open')
            touching = set(self.contact())
            self.sample['contact_bits'] = [k in touching for k in _FINGERS]
            _check(not touching, 'finger_contact')
        base, bq = agent.get_arm_base_position_orientation()
        base, frame = _vec(base, 3), _rotation(bq)
        if self.steps:
            _check(np.linalg.norm(self.base-base) <= .003 and
                   (self.frame.inv()*frame).magnitude() <= .01, 'arm_base_moved')
        else:
            self.base, self.frame = base, frame
        pos, quat = agent.get_ee_position_orientation()
        pos, attitude = _vec(pos, 3), _rotation(quat)
        agent._ik_solver.get_kinematics_solver().set_robot_base_pose(base, bq)
        fk, fq = agent.get_ee_fk_position_orientation()
        _check(np.linalg.norm(pos-_vec(fk, 3)) <= .015 and
               (attitude.inv()*_rotation(fq)).magnitude() <= .10, 'arm_model_pose_mismatch')
        # FrankaAgent.cache_joints_with_check verifies seven arm then two jaw DOFs.
        joints = _vec(agent.get_joint_positions(), 9)[:7]
        speeds = _vec(agent.get_joint_velocities(), 9)[:7]
        self._readout(pos, attitude, joints, speeds, agent.arm_joint_names)
        _check(np.all(np.abs(speeds) <= _SPEED), 'observation_overspeed')
        _check(np.all(joints >= _LOW-.002) and np.all(joints <= _HIGH+.002),
               'observation_joint_limit')
        _workspace(self.frame.inv().apply(pos-self.base))
        return pos, attitude, joints, speeds

    def _readout(self, pos, attitude, joints, speeds, names):
        self.sample.update(tcp_m=pos.tolist(), wrist_wxyz=np.roll(attitude.as_quat(),1).tolist(),
                           names=list(names), joints_rad=joints.tolist(), measured_rad_s=speeds.tolist())
        self.info.update(tcp_m=pos.tolist(), max_speed_rad_s=float(np.max(np.abs(speeds))))

    def _observe_arrival(self, joints, speeds, limits, pos, attitude, arrived):
        self.sample['at_goal'] = bool(arrived)
        reason = self.settle.update(joints,speeds,limits,pos,attitude,arrived,self.held,self.sample)
        self.stable = self.settle.stable
        if reason:
            raise _Blocked(reason)
        if self.settle.phase == 'ready':
            return 'ready', 'observation_pose_settled'
        _check(self.steps < MAX_STEPS, 'observation_motion_timeout')
        if self.settle.phase == 'move':
            return None
        if not self.braked:
            # Once, at the measured pose. hold_agent commands the current
            # aperture and zero velocity targets, never resets a measured DOF.
            try:
                self.skillset.hold_agent(self.name)
            except Exception:
                raise _Blocked('observation_hold_failed')
            self.sample['command_rad'] = joints.tolist()
            self.braked = True
        elif self.name == 'aliengo_0':
            # Keep the base stationary without issuing a new arm target.
            self.skillset.aliengo_dog_stand_still(self.name)
        self.steps += 1
        return 'running', 'observation_' + self.settle.phase

    def _check_path(self, pos, attitude):
        local = self.frame.inv().apply(pos-self.base)
        _workspace(local)
        delta = pos-self.start
        if self.held:
            _check(np.linalg.norm(self.frame.inv().apply(delta)[:2])<=.009,
                   'unsafe_observation_path')
        t = np.clip(delta.dot(self.shift)/self.shift.dot(self.shift), 0., 1.)
        _check(np.linalg.norm(delta - t*self.shift) <= (.009 if self.held else .020)
               and self.frame.inv().apply(delta)[2] >= -.006
               and (self.initial.inv()*attitude).magnitude() <= (.08 if self.held else .13),
               'unsafe_observation_path')
        _check(self.clear(pos, attitude), 'obstructed_observation_path')
        if self.memory is not None:
            total = pos - self.memory[0]['tcp_m']
            actual_cam = attitude*self.cam_local
            _check(np.linalg.norm(total) <= .22 and -.008 <= self.frame.inv().apply(total)[2] <= .18
                   and (self.first_cam.inv()*actual_cam).magnitude() <= .13,
                   'outside_search_envelope')

    def _predict(self, joints):
        point, matrix = self.kinematics.compute_forward_kinematics('right_gripper', joints)
        point = _vec(point, 3)
        matrix = np.asarray(matrix, dtype=float)
        _check(matrix.shape == (3, 3) and np.isfinite(matrix).all()
               and abs(np.linalg.det(matrix)-1.) < .01, 'invalid_observation_fk')
        attitude = Rotation.from_matrix(matrix)
        self._check_path(point, attitude)
        return point, attitude

    def _plan(self, agent, pos, attitude, joints):
        self.start, self.initial = pos, attitude
        ranking = []
        moves, self.clear = _moves(self.geometry, pos, attitude, self.start_jaw, self.frame,
                                   self.held, self.memory, ranking, self.context)
        self.geometry = None
        self.info['candidate_count'] = len(moves)
        if ranking:
            cam = orientation(self.memory[-1]['usd_wxyz'])
            self.cam_local = attitude.inv()*cam
            self.first_cam = orientation(self.memory[0]['usd_wxyz'])
            axis = cam.apply([1.,0.,0.])
            self.info.update(search_views=len(self.memory),
                             seen_cells=len({tuple(c) for m in self.memory for c in m['coverage']}))
        for i, shift in enumerate(moves):
            self.shift = shift
            self.angle = ranking[i]['pitch_rad'] if ranking else 0.
            self.facing = Rotation.from_rotvec(axis*self.angle)*attitude if self.angle else attitude
            try:
                self._solve(agent, pos, self.facing, joints)
                self.info['candidate_index'] = i
                if ranking:
                    self.info['view_score'] = ranking[i]
                return
            except _Blocked as exc:
                if i+1 >= len(moves) or str(exc) not in (
                        'observation_ik_failed', 'observation_ik_jump', 'observation_ik_residual',
                        'outside_observation_workspace', 'observation_joint_limit',
                        'obstructed_observation_path','outside_search_envelope',
                        'unsafe_observation_path'):
                    raise

    def _solve(self, agent, pos, attitude, joints):
        self.goal = pos + self.shift
        self.info.update(start_m=pos.tolist(), goal_m=self.goal.tolist())
        self._check_path(self.goal, attitude)
        solver = agent._ik_solver
        self.kinematics = solver.get_kinematics_solver()
        _check(list(self.kinematics.get_joint_names()) == list(agent.arm_joint_names),
               'arm_joint_order')
        # Use the existing Lula solver directly. The general motion helper
        # applies its action before checking arrival and also calls attach().
        action, ok = solver.compute_inverse_kinematics(
            target_position=self.goal, target_orientation=attitude.as_quat()[[3, 0, 1, 2]],
            position_tolerance=.002)
        _check(ok, 'observation_ik_failed')
        # Isaac 2022.2 returns an articulation-wide object array padded
        # with None for the two fingers. Never apply a jaw target from IK.
        target = np.asarray(action.joint_positions)
        if action.joint_indices is None:
            _check(target.shape == (9,) and all(x is None for x in target[7:]),
                   'non_arm_observation_ik')
            target = target[:7]
            action.joint_indices = list(range(7))
        _check(np.array_equal(action.joint_indices, np.arange(7)), 'non_arm_observation_ik')
        self.target = _vec(target, 7)
        _check(np.all(self.target >= _LOW) and np.all(self.target <= _HIGH),
               'observation_joint_limit')
        self.action = action
        size = float(np.max(np.abs(self.target-joints)))
        _check(size <= .85, 'observation_ik_jump')
        # Check the entire joint interpolation and endpoint before sending
        # even the first command. Recheck each bounded command from live q.
        for sample in np.linspace(joints, self.target, 2 + int(size/.02)):
            end, rot = self._predict(sample)
        _check(np.linalg.norm(end-self.goal) <= .006 and
               (rot.inv()*attitude).magnitude() <= (.025 if self.angle else .08),
               'observation_ik_residual')

    def _advance(self):
        _check(self.name == 'franka_0', 'invalid_observation_agent')
        _check(self.mode in ('search', 'scan', 'inspect'), 'invalid_observation_mode')
        agent = self.skillset.agents_dict[self.name]
        pos, attitude, joints, speeds = self._measure(agent)
        if not self.steps:
            self._plan(agent, pos, attitude, joints)
        self._check_path(pos, attitude)
        error = float(np.linalg.norm(self.goal-pos))
        travel = float(np.linalg.norm(self.start-pos))
        self.info.update(travel_m=travel, remaining_m=error)
        at_goal = self.min_travel <= travel <= (.055 if self.held else .13) and error <= .008
        if self.angle:
            self.info['pointing_error_rad'] = float((attitude.inv()*self.facing).magnitude())
            at_goal = at_goal and self.info['pointing_error_rad'] <= .035
        state = self._observe_arrival(joints,speeds,_SPEED,pos,attitude,at_goal)
        if state is not None:
            return state
        delta = self.target - joints
        limit = _JOINT_STEP * (.55 if self.held else 1.)
        command = joints + delta*min(1., limit/max(float(np.max(np.abs(delta))), 1.e-9))
        self._predict(command)
        self.action.joint_positions = command
        self.action.joint_velocities = None
        self.action.joint_efforts = None
        self.sent = True
        agent.apply_action(self.action)
        self.sample['command_rad'] = command.tolist()
        self.steps += 1
        return 'running', 'observation_retreat'

    def tick(self):
        """Call once per runner boundary. Each running result requires one step."""
        if self.terminal is not None:
            return dict(self.terminal)
        self.sample = dict(step=self.steps,command_rad=None)
        # A failed read must not duplicate the previous measurement.
        for key in ('tcp_m','remaining_m','max_speed_rad_s','pointing_error_rad'):
            self.info.pop(key,None)
        try:
            self.settle.begin(self.steps,self.sample)
            status, reason = self._advance()
        except PoseUnavailable as exc:
            status, reason = 'blocked', exc.reason
        except FingerContactError:
            status, reason = 'blocked', 'finger_contact_unavailable'
        except _Blocked as exc:
            status, reason = 'blocked', str(exc)
        except Exception as exc:
            status, reason = 'blocked', 'observation_interface_error'
            self.info['error_type'] = type(exc).__name__
        if status == 'blocked':
            self.stable = 0
        if status == 'blocked' and self.sent:
            try:
                self.skillset.hold_agent(self.name)
            except Exception:
                status, reason = 'blocked', 'observation_hold_failed'
        # Keep the full trajectory in the private diagnostic ledger only.
        candidate = self.settle.capture_candidate and reason == 'observation_velocity_disagreement'
        result = dict(self.info, status=status, reason=reason, steps=self.steps,
                      stable_steps=self.stable, pose_stable_steps=self.settle.quiet,
                      motion_phase=self.settle.phase, capture_candidate=candidate)
        self.sample.update(result)
        self.trace.append(self.sample)
        if status != 'running':
            self.terminal = result
        return dict(result)
