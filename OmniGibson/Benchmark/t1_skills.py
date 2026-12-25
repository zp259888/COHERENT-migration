"""Execution semantics shared by the existing SkillSet; Python 3.7 compatible."""
import os

import numpy as np
from t3_config import POLICY
from physical_agent_pose import PoseUnavailable
from t4_touch import FingerContactError, finger_contact_reader as _finger_contact_reader

GRASP, TRAY_LIMITS = POLICY["grasp"], POLICY["basket"]

from execution_runtime import ExecutionPolicy


def _lift_segments():
    # Read once per visual pick, before issuing any motion.
    raw = os.getenv('COHERENT_T4_LIFT_SEGMENTS', '4')
    if raw not in ('1', '2', '3', '4', '5', '6', '7', '8'):
        raise ValueError('COHERENT_T4_LIFT_SEGMENTS must be 1..8')
    return int(raw)


def _lift_waypoint(state, ee):
    """One fixed-path setpoint per runner tick, advanced by wrist feedback."""
    goal = state['lift']
    count = state.get('lift_segments', 1)
    if count == 1:
        return goal, True, None
    dz = .060 / count
    tolerance = min(.006, dz / 3)
    segment = state.get('lift_segment', 1)
    target = goal.copy()
    target[2] -= (count - segment) * dz
    # A 30 mm generic arrival threshold exceeds the default 15 mm spacing.
    # Wait for actual movement, including at the final waypoint. A stalled
    # wrist consumes the normal runner's progress and command budgets.
    if segment < count and np.linalg.norm(ee - target) <= tolerance:
        segment += 1
        target[2] = goal[2] - (count - segment) * dz
    state['lift_segment'] = segment
    return target, segment == count, tolerance


def _jaw_poses(agent, fingers):
    """Read only the named robot links, for the open-jaw alignment check."""
    from omni.isaac.dynamic_control import _dynamic_control
    dc = _dynamic_control.acquire_dynamic_control_interface()
    finger_poses = {}
    for finger in fingers:
        body = agent.prim_path+'/'+finger
        try:
            body_handle = dc.get_rigid_body(body)
            if body_handle == _dynamic_control.INVALID_HANDLE:
                finger_poses[body] = {'valid': False, 'reason': 'rigid_body_unavailable'}
            else:
                point = np.asarray(dc.get_rigid_body_pose(body_handle).p, dtype=float)
                valid_point = point.shape == (3,) and bool(np.isfinite(point).all())
                finger_poses[body] = {'valid': valid_point, 'position': point.tolist() if valid_point else None}
        except Exception as error:
            finger_poses[body] = {'valid': False, 'error': str(error)}
    return finger_poses


def _panda_apple_capture_window(offset, evidence):
    """Check the open jaw in its measured closing direction before a top-down pinch."""
    poses = evidence.get('finger_world_poses', {})
    fingers = {path.rsplit('/', 1)[-1]: np.asarray(pose['position'], dtype=float)
               for path, pose in poses.items() if pose.get('valid')}
    if not {'panda_leftfinger', 'panda_rightfinger'}.issubset(fingers):
        # Legacy observations only carry a TCP pose.
        return np.linalg.norm(offset[:2]) <= .008 and -.008 <= offset[2] <= .015

    axis = fingers['panda_leftfinger'][:2] - fingers['panda_rightfinger'][:2]
    opening = float(np.linalg.norm(axis))
    if not .070 <= opening <= .085:
        return False
    axis /= opening
    along = abs(float(np.dot(offset[:2], axis)))
    across = abs(float(np.dot(offset[:2], [-axis[1], axis[0]])))
    # Finger origins are 58.4 mm below the hand; the pads extend another
    # 53.9 mm. The tips reach 12.3 mm below the 100 mm Lula TCP.
    evidence['jaw_geometry'] = dict(opening_m=opening, closing_axis_error_m=along,
                                    across_pad_error_m=across, tcp_height_m=float(offset[2]))
    return along <= .008 and across <= .012 and -.008 <= offset[2] <= .019


def _panda_contact_step(agent, state, info):
    """Allow the free finger up to 5 mm extra travel on an off-centre apple."""
    touched = info['grasp_evidence'].get('touching_fingers', [])
    fingers = ('panda_leftfinger', 'panda_rightfinger')
    if (state['contact_frames'] >= 2 and len(touched) == 1 and touched[0] in fingers
            and info['contact_distance_m'] <= .03):
        free = 1-fingers.index(touched[0])
        joints = np.asarray(agent.gripper.get_joint_positions(), dtype=float)
        targets = state.setdefault('pinch_targets', np.asarray(agent.gripper.joint_closed_positions,
                                                                dtype=float).copy())
        # Do not command more compression on the side already in contact.
        # Do not keep advancing a blocked joint if the drive is not tracking.
        if joints[free] <= targets[free]+.001:
            targets[free] = max(.020, targets[free]-.001)
    if 'pinch_targets' in state:
        info['pinch_targets_m'] = state['pinch_targets'].tolist()
        agent.command_finger_positions(state['pinch_targets'])
    else:
        agent.gripper.close()


def _basket_clearance(raytest, pos, path, support):
    # Intersect both actual collision surfaces along the same vertical line.
    dz = np.array([0., 0., .16])
    def belongs(hit, root):
        return any(hit.get(k, '') == root or hit.get(k, '').startswith(root+'/')
                   for k in ('rigidBody', 'collision'))
    up = raytest(pos-dz, pos, only_closest=False)
    down = raytest(pos, pos-dz, only_closest=False)
    fruit = [h for h in up if belongs(h, path) and h['normal'][2] < -.3]
    below = [h for h in down if not belongs(h, path)]
    if not fruit or not below:
        return dict(clearance_m=None, geometry_supported=False, fruit_hits=len(fruit), below_hits=len(below))
    bottom = min(h['position'][2] for h in fruit)
    nearest = min(below, key=lambda h: h['distance'])
    gap = float(bottom-nearest['position'][2])
    accepted = (belongs(nearest, support) and nearest['normal'][2] >= .65
                and -.003 <= gap <= .002)
    return dict(clearance_m=gap, surface=str(nearest['collision']),
                named_receiver=belongs(nearest, support), table=belongs(nearest, '/World/breakfast_table_skczfi_0'), surface_normal_z=float(nearest['normal'][2]),
                fruit_bottom_z_m=float(bottom), surface_z_m=float(nearest['position'][2]),
                geometry_supported=bool(accepted))


def _basket_wall_center(raytest, pos, support, bounds):
    # Probe from the measured fruit centre, requiring the inner face on both
    # sides of both axes. A basket alongside the fruit cannot surround it.
    lower, upper = bounds
    if np.any(pos < lower) or np.any(pos > upper):
        return None
    center = []
    for axis in (0, 1):
        walls = []
        for sign in (-1, 1):
            end = pos.copy()
            end[axis] = (upper[axis]+.01 if sign > 0 else lower[axis]-.01)
            hits = raytest(pos,end,only_closest=False)
            basket_hits = [h for h in hits if any(
                h.get(k,'') == support or h.get(k,'').startswith(support+'/')
                for k in ('rigidBody','collision'))]
            if not basket_hits:
                return None
            wall = min(basket_hits,key=lambda h:h['distance'])
            if sign*wall['normal'][axis] > -.3 or wall['distance'] < .025:
                return None
            walls.append(wall['position'][axis])
        center.append(float(np.mean(walls)))
    return center


def _basket_footprint(raytest, pos, path, support, inside):
    samples = [_basket_clearance(raytest, pos+np.array([dx,dy,0.]), path, support)
               for dx,dy in ((0,0),(.005,0),(-.005,0),(0,.005),(0,-.005))]
    def qualifies(sample):
        gap = sample['clearance_m']
        return (gap is not None and (sample['named_receiver'] or sample['table'])
                and -.003 <= gap <= .003 and sample['surface_normal_z'] >= .65)
    valid = [qualifies(s) for s in samples]
    continuous = valid[0] and any(valid[1:3]) and any(valid[3:5])
    heights = [s['surface_z_m'] for s,v in zip(samples,valid) if v]
    continuous = continuous and max(heights)-min(heights) <= .003
    # A nearby wrong support or an obstacle at another sampled point is a veto.
    obstruction = any(s['clearance_m'] is not None and s['clearance_m'] <= .003
                      and not v for s,v in zip(samples,valid))
    return dict(inside_basket=bool(inside), samples=samples, supported_points=sum(valid),
                footprint_supported=bool(continuous and not obstruction),
                geometry_supported=bool(inside and continuous and not obstruction))


def _shallow_basket_probe(raytest, pos, path, support, bounds, semantic_inside):
    evidence = _basket_footprint(raytest, pos, path, support, semantic_inside)
    lower, upper = bounds
    bottom = evidence['samples'][0].get('fruit_bottom_z_m')
    walls = None
    probe_z = None
    if bottom is not None:
        # A shallow receiver can surround the lower half of the apple while
        # its centre protrudes above the rim. Only probe their actual overlap.
        low = max(lower[2], bottom)+.002
        high = min(upper[2], pos[2])-.002
        if high >= low:
            probe = pos.copy()
            probe[2] = (low+high)*.5
            probe_z = float(probe[2])
            walls = _basket_wall_center(raytest, probe, support, bounds)
    inside = bool(semantic_inside or walls is not None)
    evidence.update(inside_basket=inside, geometry_supported=inside and evidence['footprint_supported'],
                    semantic_inside=semantic_inside, four_wall_center_m=walls, wall_probe_z_m=probe_z,
                    center_xy_m=((lower+upper)*.5)[:2].tolist(), rim_z_m=float(upper[2]))
    return evidence


def _basket_reference(state, p, ee, evidence):
    # Both waypoints and progress measurements stay in the receiver's world frame.
    center = np.asarray(evidence['center_xy_m'])
    offset = state.setdefault('tcp_offset', (ee-p).copy())
    lateral = float(np.linalg.norm(center-p[:2]))
    goal = np.empty(3)
    goal[:2] = center+offset[:2]
    mode = state.get('basket_mode','descend')
    near_surface = evidence.get('supported_points',0) > 0
    if mode == 'descend' and (lateral > .025 or (near_surface and not evidence['inside_basket'])):
        if state.get('retried'):
            return None, dict(reason='outside_receiver_after_realignment')
        mode = 'raise'
        state.update(retried=True, raise_xy=ee[:2].copy(),
                     safe_z=max(float(p[2]), evidence['rim_z_m']+.075))
    if mode == 'raise' and p[2] >= state['safe_z']-.008:
        mode = 'align'
    if mode == 'align' and lateral <= .008 and abs(p[2]-state['safe_z']) <= .012:
        mode = 'descend'
        state['descent_z'] = float(ee[2])
    if mode == 'raise':
        goal[:2] = state['raise_xy']
        goal[2] = state['safe_z']+offset[2]
        error = float(np.linalg.norm(goal-ee))
        action = 'raise_above_rim'
    elif mode == 'align':
        goal[2] = state['safe_z']+offset[2]
        error = float(np.linalg.norm(goal-ee))
        action = 'realign_above_center'
    else:
        z = state.setdefault('descent_z', float(ee[2]))
        if lateral <= .025 and abs(ee[2]-z) <= .018:
            z -= .003
        state['descent_z'] = z
        goal[2] = z
        error = float(p[2])
        action = 'lower_over_center'
    if mode != state.get('basket_mode') or error < state.get('best_error',float('inf'))-.002:
        state.update(best_error=error, ticks_without_progress=0)
    else:
        state['ticks_without_progress'] += 1
    state['basket_mode'] = mode
    detail = dict(placement_action=action, reference_m=goal.tolist(), measured_tcp_m=ee.tolist(),
                  ticks_without_progress=state['ticks_without_progress'])
    if state['ticks_without_progress'] >= 50 or (mode == 'raise' and
            np.linalg.norm(ee[:2]-state['raise_xy']) > .055):
        return None, dict(detail, reason='basket_trajectory_not_tracking')
    return goal, detail


def _limit_placement_joint_step(agent, action):
    indices = action.joint_indices
    current = np.asarray(agent.get_joint_positions(joint_indices=indices))
    target = np.asarray(action.joint_positions)
    if current.shape != target.shape or not np.isfinite(target-current).all():
        raise ValueError('Invalid placement arm joint command')
    delta = target-current
    scale = min(1., .08/max(float(np.max(np.abs(delta))), 1e-9))
    action.joint_positions = current+scale*delta
    return float(scale)


class T1SkillMixin:
    def _init_execution(self):
        self.execution_policy = ExecutionPolicy.from_environment()
        self._waypoint_progress = {}
        self._pick_states = {}
        self._last_grasp_evidence = {}
        # Keep the wrist-local estimate across standing / walking cache resets.
        self._visual_load_offsets = {}

    def begin_command(self, name):
        self._waypoint_progress = {k: v for k, v in self._waypoint_progress.items() if k[0] != name}
        self._pick_states.pop(name, None)
        self.agents_memory_dict[name].pop('placement', None)
        self.agents_memory_dict[name].pop('tray_withdrawal', None)
        self.agents_memory_dict[name].pop('container_place', None)
        self.agents_memory_dict[name].pop('takeoff_goal', None)
        self.agents_memory_dict[name].pop('flight_segment', None)
        self.agents_memory_dict[name]['prev_gripper_position'] = None
        if 'aliengo' in name:
            self.agents_memory_dict[name]['arm_base_pos'] = None
            self.agents_memory_dict[name]['arm_base_quat_first'] = None

    def end_command(self, name, success):
        state = self._pick_states.get(name)
        if not success and state and state.get('attached'):
            self._visual_load_offsets.pop(name, None)
            self.agents_dict[name].detach()
        # end_command must hold the CURRENT pose, never a cached pre-move pose.
        # Idle ticks still reuse this newly captured anchor until the next command.
        self._refresh_hold_anchor(name)
        self.hold_agent(name)
        self.begin_command(name)

    def _refresh_hold_anchor(self, name):
        if 'aliengo' in name:
            position, orientation = self.agents_dict[name].get_curr_position_orientation()
            self.agents_memory_dict[name]['stand_still_pos'] = np.asarray(position).copy()
            self.agents_memory_dict[name]['stand_still_quat_first'] = np.asarray(orientation).copy()
        elif 'quadrotor' in name:
            self.agents_memory_dict[name]['hover_state'] = None

    def hold_agent(self, name):
        agent = self.agents_dict[name]
        if 'aliengo' in name:
            self.aliengo_dog_stand_still(name)
        elif 'quadrotor' in name:
            self.quadrotor_hover(name)
        if 'quadrotor' not in name:
            from omni.isaac.core.utils.types import ArticulationAction
            positions = agent.get_joint_positions()
            agent.apply_action(ArticulationAction(joint_positions=positions,
                                                 joint_velocities=np.zeros_like(positions)))

    def progress_sample(self, name):
        agent = self.agents_dict[name]
        parts = []
        if 'quadrotor' not in name:
            parts.extend(agent.get_ee_position_orientation())
            parts.append(agent.gripper.get_joint_positions())
        if 'franka' not in name:
            parts.extend(agent.get_curr_position_orientation())
        return np.concatenate([np.asarray(p).reshape(-1) for p in parts])

    def _initialization_skill(self, name, function):
        """Initialization is separately bounded, not charged to dispatch budget."""
        import omnigibson as og
        for used in range(self.execution_policy.initialization_steps):
            done, success, info = function(name)
            og.sim.step()
            if done:
                if success:
                    return
                raise RuntimeError('Initialization skill failed: {} {}'.format(name, info))
        raise RuntimeError('initialization_budget exhausted: {} steps={}'.format(
            name, self.execution_policy.initialization_steps))

    def _t1_move_waypoints(self, name, positions, orientations, index, kind):
        positions, orientations = np.asarray(positions, dtype=float), np.asarray(orientations, dtype=float)
        info = {'waypoint_ind': index, 'phase': 'approach'}
        key = (name, kind)
        if (positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions)
                or orientations.shape != (len(positions), 4)
                or not np.isfinite(positions).all() or not np.isfinite(orientations).all()
                or np.any(np.linalg.norm(orientations, axis=1) < 1e-8)):
            return True, False, dict(info, reason='invalid_waypoints', errorFlag=4)
        expected = self._waypoint_progress.get(key, 0)
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index != expected:
            return True, False, dict(info, reason='invalid_waypoint_index', errorFlag=4)
        # Completion is valid only after this executor has advanced every waypoint.
        if index == len(positions):
            return True, True, info
        if index < 0 or index > len(positions):
            return True, False, dict(info, reason='invalid_waypoint_index', errorFlag=4)
        positions = positions.copy()
        agent = self.agents_dict[name]
        if kind == 'aliengo_arm':
            self.aliengo_dog_stand_still(name)
            memory = self.agents_memory_dict[name]
            memory['arm_base_pos'], memory['arm_base_quat_first'] = agent.get_arm_base_position_orientation()
            agent._ik_solver.get_kinematics_solver().set_robot_base_pose(
                memory['arm_base_pos'], memory['arm_base_quat_first'])
            if getattr(getattr(self, 'verifier', None), 'stage', None) == 'released_in_tray':
                # Clear the rim vertically before swinging home. Keep index zero
                # until the user-visible return waypoint itself has passed.
                if 'tray_withdrawal' not in memory:
                    p, q = agent.get_ee_position_orientation()
                    memory['tray_withdrawal'] = (np.array(p)+[0.,0.,TRAY_LIMITS['withdrawal_m']],
                                                np.array(q, copy=True))
                goal = memory['tray_withdrawal']
                if goal is not None:
                    agent.gripper.open()
                    done, ok, detail = self._aliengo_arm_move_to_pose(name, *goal)
                    if done and ok:
                        memory['tray_withdrawal'] = None
                    info.update(detail)
                    info.update(phase='withdraw_from_tray', withdrawal_target_m=goal[0].tolist())
                    return bool(done and not ok), False, info
        elif kind == 'aliengo_dog':
            agent.dog_active = True
            positions[:, 2] = agent.default_begin_to_move_height
        elif kind == 'quadrotor':
            if not agent.active:
                return True, False, dict(info, reason='not_airborne', errorFlag=7)
            from constants import quadrotor_defaults
            positions[:, 2] = quadrotor_defaults['hover_height']
        done, success, subinfo = getattr(self, '_'+kind+'_move_to_pose')(
            name, positions[index], orientations[index])
        info.update(subinfo)
        if done and success:
            index += 1
            self._waypoint_progress[key] = index
            info['waypoint_ind'] = index
            return index == len(positions), index == len(positions), info
        return done, False, info

    def _placement_observation(self, path, support):
        import omnigibson as og
        from omni.isaac.dynamic_control import _dynamic_control
        from physical_agent_pose import read_body_pose
        obj = og.sim.scene.object_registry('name', path.rsplit('/', 1)[-1])
        dc = _dynamic_control.acquire_dynamic_control_interface()
        pos, _ = read_body_pose(dc, dc.get_rigid_body(path+'/base_link'), _dynamic_control.INVALID_HANDLE)
        bodies = []
        for link in obj.links.values():
            for hit in link.contact_list():
                for body in (str(hit.body0), str(hit.body1)):
                    matches = body == support or body.startswith(support+'/')
                    if support.endswith('/basket'):
                        matches = matches or body == support+'_container_link'
                    if (matches and hit.position[2] < pos[2]-TRAY_LIMITS['support_below_m']
                            and abs(hit.normal[2]) >= TRAY_LIMITS['normal_z_min']):
                        bodies.append(body)
        evidence = dict(geometry_supported=False)
        if support == '/World/wicker_basket_dgkhyn_0':
            from omnigibson.utils.sampling_utils import raytest
            from omnigibson.object_states import Inside
            basket = og.sim.scene.object_registry('name', support.rsplit('/',1)[-1])
            lower, upper = np.asarray(basket.aabb)
            semantic_inside = bool(obj.states[Inside].get_value(basket))
            evidence = _shallow_basket_probe(raytest, pos, path, support, (lower,upper), semantic_inside)
        return pos, sorted(set(bodies)), evidence

    def _supported_place(self, name, positions, orientations, index, arm, support, visual_place=False):
        agent = self.agents_dict[name]
        memory = self.agents_memory_dict[name]
        state = memory.get('placement')
        if not support or not support.startswith('/World/'):
            return True, False, dict(reason='unknown_placement_support', waypoint_ind=index)
        if visual_place and (support != '/World/quadrotor_0/basket'
                             or ((state is None or state['phase'] != 'verify_release')
                                 and name not in self._visual_load_offsets)):
            return True, False, dict(reason='missing_visual_tray_reference', waypoint_ind=index)
        if state is None:
            if not agent.attached_prim_list:
                return True, False, dict(reason='no_object_to_place', waypoint_ind=index)
            state = dict(path=agent.attached_prim_list[0], phase='approach', frames=0)
            memory['placement'] = state
        if arm == 'aliengo_arm':
            self.aliengo_dog_stand_still(name)
        if state['phase'] == 'approach':
            done, ok, info = getattr(self, arm+'_move_with_waypoints')(name, positions, orientations, index)
            if done and ok:
                state['phase'] = 'lower'
                return False, False, info
            return done, ok, info
        p, bodies, evidence = self._placement_observation(state['path'], support)
        xy = np.asarray(positions).reshape(-1,3)[-1,:2]-p[:2]
        if 'center_xy_m' in evidence:
            xy = np.asarray(evidence['center_xy_m'])-p[:2]
        if support.endswith('/basket') and getattr(self, 'verifier', None):
            tray = self.verifier.live.basket()
            evidence.update(basket=tray)
            xy = np.asarray(tray['center_xy_m'])-p[:2]
            if not tray['inside']:
                bodies = []
        aligned = np.linalg.norm(xy) <= TRAY_LIMITS['alignment_m']
        supported = ((evidence['geometry_supported'] if 'inside_basket' in evidence else
                      (bool(bodies) or evidence['geometry_supported'])) and aligned)
        phase = state['phase']
        info = dict(phase=phase, waypoint_ind=index, support_path=support, support_contacts=bodies,
                    object_m=p.tolist(), xy_error_m=float(np.linalg.norm(xy)), support_evidence=evidence)
        if 'inside_basket' in evidence:
            info['placement_trace'] = state.setdefault('placement_trace', [])
        if phase == 'lower':
            if supported:
                state['frames'] += 1
                if state['frames'] == 1:
                    state.pop('reference', None)
                    self.hold_agent(name)
                if state['frames'] >= TRAY_LIMITS['support_frames']:
                    state.update(phase='open', release_site=p.copy())
                return False, False, info
            state['frames'] = 0
            wrist, attitude = agent.get_ee_position_orientation()
            ee = np.asarray(wrist)
            goal = state.setdefault('reference', ee.copy()).copy()
            start = state.setdefault('start_z', float(ee[2]))
            if visual_place:
                from t4_placement import carried_point
                # Keep the physical support veto independent of XY steering.
                estimated = carried_point(self._visual_load_offsets[name], ee, attitude)
                lateral = np.asarray(positions).reshape(-1, 3)[-1, :2] - estimated[:2]
                distance = float(np.linalg.norm(lateral))
                if np.linalg.norm(goal-ee) < .018:
                    goal[:2] = ee[:2]+lateral*min(1., .008/max(distance, 1e-9))
                    if distance <= .012:
                        goal[2] -= .004
                    state['reference'] = goal
                info.update(reference_m=goal.tolist(), measured_tcp_m=ee.tolist(),
                            steering='visual_fix_and_shared_waypoint')
            elif 'inside_basket' in evidence:
                goal, detail = _basket_reference(state, p, ee, evidence)
                info.update(detail)
                ticks = state.get('trajectory_ticks', 0)+1
                state['trajectory_ticks'] = ticks
                action = detail.get('placement_action', detail.get('reason'))
                if action != state.get('last_action') or ticks % 15 == 0:
                    info['placement_trace'].append(dict(step=ticks, action=action,
                        apple_m=p.tolist(), center_xy_m=evidence['center_xy_m'],
                        tcp_m=ee.tolist(), reference_m=detail.get('reference_m')))
                    state['last_action'] = action
                if goal is None:
                    return True, False, info
            else:
                if np.linalg.norm(goal-ee) < .018:
                    goal[:2] = ee[:2]+xy*min(1., .008/max(np.linalg.norm(xy), 1e-9))
                    if aligned:
                        goal[2] -= .004
                    state['reference'] = goal
                info.update(reference_m=goal.tolist(), measured_tcp_m=ee.tolist())
                anchor = state.get('progress_anchor')
                if anchor is None or np.linalg.norm(anchor-p) > .002:
                    state.update(progress_anchor=p.copy(), stationary_frames=0)
                else:
                    state['stationary_frames'] += 1
                    if state['stationary_frames'] >= 50:
                        return True, False, dict(info, reason='placement_no_verified_support')
            if start-goal[2] > .22 or (bodies and not aligned and 'inside_basket' not in evidence):
                return True, False, dict(info, reason='placement_support_misaligned_or_out_of_range')
            options = {'position_tolerance': .002} if arm == 'franka' else {}
            done, ok, detail = getattr(self, '_'+arm+'_move_to_pose')(
                name, goal, np.asarray(orientations).reshape(-1,4)[-1], **options)
            info.update(detail)
            return bool(done and not ok), False, info
        if not supported or np.linalg.norm(p-state['release_site']) > TRAY_LIMITS['release_drift_m']:
            return True, False, dict(info, reason='placement_support_lost')
        if phase == 'open':
            done, ok, _ = getattr(self, arm+'_open_gripper')(name)
            if done and ok:
                agent.detach()
                self._visual_load_offsets.pop(name, None)
                state.update(phase='verify_release', frames=0)
            return bool(done and not ok), False, info
        state['frames'] += 1
        info['release_verification_frames'] = state['frames']
        return state['frames'] >= TRAY_LIMITS['stable_frames'], state['frames'] >= TRAY_LIMITS['stable_frames'], info

    def _prepare_grasp_target(self, path):
        import omnigibson as og
        from pxr import PhysxSchema, UsdGeom
        import omni.usd
        # Existing motion controllers and the T1 engineering thresholds assume m.
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(omni.usd.get_context().get_stage()), 1.0):
            raise ValueError('T1 grasp thresholds require a meter-scale stage')
        obj = og.sim.scene.object_registry('name', path.rsplit('/', 1)[-1])
        if obj is None or obj.prim_path != path:
            raise ValueError('Unknown grasp target: '+str(path))
        # Contacts must be observable before any assistive attachment is created.
        for link in obj.links.values():
            schema = PhysxSchema.PhysxContactReportAPI
            api = schema(link.prim) if link.prim.HasAPI(schema) else schema.Apply(link.prim)
            if api.GetThresholdAttr().Get() != 0.:
                api.CreateThresholdAttr().Set(0.0)

    def _grasp_observation(self, name, path):
        import omnigibson as og
        obj = og.sim.scene.object_registry('name', path.rsplit('/', 1)[-1])
        if obj is None or obj.prim_path != path:
            raise ValueError('Unknown grasp target')
        agent = self.agents_dict[name]
        fingers = (['panda_leftfinger', 'panda_rightfinger'] if 'franka' in name
                   else list(agent.finger_link_names))
        touching = set()
        pairs, robot_pairs, reports = [], [], {}
        for link in obj.links.values():
            reports[str(getattr(link, 'prim_path', 'unknown'))] = getattr(link, 'contact_reporting_enabled', None)
            for contact in link.contact_list():
                if len(pairs) < 32:
                    pairs.append([str(contact.body0), str(contact.body1)])
                if (len(robot_pairs) < 32 and any(str(body).startswith(agent.prim_path+'/')
                                                  for body in (contact.body0, contact.body1))):
                    robot_pairs.append([str(contact.body0), str(contact.body1)])
                for body in (contact.body0, contact.body1):
                    if body.startswith(agent.prim_path+'/') and body.rsplit('/', 1)[-1] in fingers:
                        touching.add(body.rsplit('/', 1)[-1])
        # Use PhysX rigid-body pose, never the authored parent xform.
        from omni.isaac.dynamic_control import _dynamic_control
        dc = _dynamic_control.acquire_dynamic_control_interface()
        handle = dc.get_rigid_body(path+'/base_link')
        if handle == _dynamic_control.INVALID_HANDLE:
            raise ValueError('Target base_link is not a PhysX rigid body')
        position = np.asarray(dc.get_rigid_body_pose(handle).p, dtype=float)
        ee = np.asarray(agent.get_ee_position_orientation()[0], dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(ee).all():
            raise ValueError('Invalid grasp observation')
        finger_poses = _jaw_poses(agent, fingers)
        fk_position = None
        fk_error = None
        fk_observation_error = None
        if hasattr(agent, 'get_ee_fk_position_orientation'):
            try:
                fk = np.asarray(agent.get_ee_fk_position_orientation()[0], dtype=float)
                if fk.shape == (3,) and np.isfinite(fk).all():
                    fk_position = fk.tolist()
                    fk_error = float(np.linalg.norm(fk-ee))
            except Exception as error:
                fk_observation_error = str(error)
        self._last_grasp_evidence[name] = dict(
            target_body=path+'/base_link', target_position=position.tolist(),
            ee_world_position=ee.tolist(), ee_pose_source=getattr(agent, 'ee_pose_source', 'kinematic_fk_world'),
            ee_fk_world_position=fk_position, fk_vs_live_ee_error=fk_error,
            fk_observation_error=fk_observation_error,
            distance_to_ee=float(np.linalg.norm(position-ee)),
            required_fingers=fingers, touching_fingers=sorted(touching), contact_pairs=pairs,
            robot_contact_pairs=robot_pairs, contact_reporting=reports, finger_world_poses=finger_poses,
            gripper_joint_positions=np.asarray(agent.gripper.get_joint_positions()).tolist())
        return position, ee, len(touching) >= len(fingers)

    def _apple_approach_tick(self, name, path, positions, orientations, state):
        from apple_approach import AppleApproach, open_jaw_geometry

        agent = self.agents_dict[name]
        visual = state.get('visual_target')
        if visual:
            reference = np.asarray(positions[0], dtype=float)
            wrist, wrist_q = agent.get_ee_position_orientation()
            evidence = dict(gripper_joint_positions=np.asarray(agent.gripper.get_joint_positions()).tolist())
        else:
            reference, wrist, _ = self._grasp_observation(name, path)
            _, wrist_q = agent.get_ee_position_orientation()
            evidence = dict(self._last_grasp_evidence[name])
        approach = state.get('approach')
        if approach is None:
            try:
                offset, geometry = open_jaw_geometry(agent)
            except PoseUnavailable:
                raise
            except Exception as error:
                return True, False, dict(phase='calibrate', reason='finger_geometry_unavailable',
                                         detail=str(error), grasp_evidence=evidence)
            if visual:
                state['finger_touch'] = _finger_contact_reader(agent, agent.finger_link_names)
            approach = AppleApproach(positions[0], orientations[0], wrist, wrist_q, offset, geometry)
            state['approach'] = approach
        if visual and approach.phase == 'descend':
            evidence['touching_fingers'] = state['finger_touch']()
        base, base_q = agent.get_arm_base_position_orientation()
        agent._ik_solver.get_kinematics_solver().set_robot_base_pose(base, base_q)
        def unfold(goal, orientation):
            from z1_joint_approach import JointApproach
            try:
                self.aliengo_dog_stand_still(name)
                if approach.joint_plan is None:
                    approach.joint_plan = JointApproach(
                        agent, base, base_q, goal, orientation, approach.anchor[2],
                        approach.geometry['distal_centres_stator_m'])
                    approach.trace[-1]['joint_plan'] = approach.joint_plan.evidence
                return approach.joint_plan.step(base, base_q, wrist, wrist_q)
            except PoseUnavailable:
                raise
            except (ValueError, KeyError, OSError) as error:
                return True, False, dict(reason='joint_approach_failed', detail=str(error))

        return approach.tick(reference, wrist, wrist_q, evidence,
                             lambda p, q: self._aliengo_arm_move_to_pose(name, p, q), unfold)

    def _t1_pick(self, name, path, positions, orientations, index, kind, visual_target=False):
        try:
            return self._pick_tick(name, path, positions, orientations, index, kind, visual_target)
        except FingerContactError as error:
            state = self._pick_states.get(name, {})
            return True, False, dict(phase=state.get('phase', 'open'),
                                     waypoint_ind=state.get('index', index),
                                     reason='finger_contact_unavailable', detail=str(error))

    def _pick_tick(self, name, path, positions, orientations, index, kind, visual_target):
        state = self._pick_states.get(name)
        wrist_pick = visual_target and kind in ('aliengo_arm', 'franka')
        if state is None:
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index != 0:
                return True, False, {'reason': 'invalid_waypoint_index', 'waypoint_ind': index}
            if not path or not isinstance(path, str) or not path.startswith('/World/'):
                return True, False, {'reason': 'missing_grasp_target', 'waypoint_ind': index}
            segments = _lift_segments() if wrist_pick else 1
            self._prepare_grasp_target(path)
            self._visual_load_offsets.pop(name, None)
            state = {'phase': 'open', 'index': 0, 'attached': False, 'target': path,
                     'visual_target': visual_target, 'lift_segments': segments}
            self._pick_states[name] = state
            self.agents_memory_dict[name]['prev_gripper_position'] = None
        if state['target'] != path or state.get('visual_target', visual_target) != visual_target:
            return True, False, {'reason': 'grasp_target_changed', 'waypoint_ind': state['index']}
        phase = state['phase']
        info = {'phase': phase, 'waypoint_ind': state['index'], 'execution_mode': 'contact_gated_assisted'}
        if visual_target:
            info['visual_target_m'] = np.asarray(positions[0]).tolist()
        agent = self.agents_dict[name]
        if 'verified_contact' in state:
            info['verified_contact'] = state['verified_contact']
        prefix = 'franka' if kind == 'franka' else 'aliengo_arm'
        if 'basket_trace' in state:
            info['basket_trace'] = state['basket_trace']
        if phase == 'open':
            done, success, _ = getattr(self, prefix+'_open_gripper')(name)
            if done and not success:
                return True, False, dict(info, reason='gripper_open_failed')
            if done:
                state['phase'] = 'approach'
            return False, False, info
        if state.get('approach') is not None:
            info['approach_trace'] = state['approach'].trace
            info['approach_geometry'] = state['approach'].geometry
        if (phase == 'approach' and kind == 'aliengo_arm'
                and (visual_target or path == '/World/apple_agveuv_0')):
            from apple_approach import rotation
            # A single top-down visual fix uses the measured Z1 jaw offset.
            # Preserve the legacy waypoint branch for non-visual commands.
            if (np.shape(positions) == (1, 3) and np.isfinite(positions).all()
                    and np.shape(orientations) == (1, 4) and np.isfinite(orientations).all()
                    and np.linalg.norm(orientations[0]) > 1e-8
                    and rotation(orientations[0]).apply([1., 0., 0.])[2] < -.95):
                done, success, detail = self._apple_approach_tick(name, path, positions, orientations, state)
                info.update(detail)
                if (wrist_pick and detail.get('phase') == 'descend'
                        and 'commanded_wrist_m' in detail and not (done and not success)):
                    info['wrist_command'] = 'descend'
                if done and success:
                    # Cancel the pending descent target before actuating the jaw.
                    self.hold_agent(name)
                    state['approach'].trace.append(dict(phase='close', trigger=detail.get('transition','pose_reached'),
                        gripper_joint_positions=detail['grasp_evidence'].get('gripper_joint_positions'),
                        touching_fingers=detail['grasp_evidence'].get('touching_fingers', [])))
                    state.update(phase='close', index=1)
                    info['waypoint_ind'] = 1
                    self.agents_memory_dict[name]['prev_gripper_position'] = None
                return done and not success, False, info
        if (phase == 'approach' and kind == 'franka' and (visual_target or path == '/World/apple_agveuv_0')
                and np.shape(positions) == (1, 3) and np.shape(orientations) == (1, 4)
                and abs(orientations[0][1])**2 + abs(orientations[0][2])**2 > .99
                and np.isclose(np.linalg.norm(orientations[0]), 1.)):
            descending = state.get('above_basket', False)
            if visual_target:
                reference = np.asarray(positions[0], dtype=float)
                ee = np.asarray(agent.get_ee_position_orientation()[0], dtype=float)
                evidence = {}
                if descending:
                    fingers = ('panda_leftfinger', 'panda_rightfinger')
                    if 'finger_touch' not in state:
                        state['finger_touch'] = _finger_contact_reader(agent, fingers)
                    evidence['finger_world_poses'] = _jaw_poses(agent, fingers)
            else:
                reference, ee, _ = self._grasp_observation(name, path)
                evidence = self._last_grasp_evidence.get(name, {})
                info['live_apple_m'] = reference.tolist()
            goal = reference.copy()
            goal[2] += .009 if descending else .08
            done, ok, detail = self._franka_move_to_pose(name, goal, orientations[0], position_tolerance=.002)
            phase = 'basket_descend' if descending else 'basket_align'
            if visual_target and descending:
                info['wrist_command'] = 'descend'
            offset = ee-reference if descending else ee-goal
            distance = float(np.linalg.norm(ee-goal))
            trace = state.setdefault('basket_trace', [])
            info.update(detail, phase=phase, wrist_goal_m=goal.tolist(),
                        tcp_m=ee.tolist(), tcp_minus_goal_m=(ee-goal).tolist(),
                        tcp_minus_apple_m=(ee-reference).tolist(), wrist_error_m=distance,
                        grasp_evidence=evidence, basket_trace=trace)
            if done and not ok:
                return True, False, info
            inside = _panda_apple_capture_window(offset, evidence) if descending else distance <= .008
            state['arrival_frames'] = state.get('arrival_frames', 0)+1 if ok and inside else 0
            info['arrival_frames'] = state['arrival_frames']
            if state['arrival_frames'] >= 2:
                trace.append(dict(phase=phase, tcp_minus_goal_m=(ee-goal).tolist(),
                                  jaw_geometry=evidence.get('jaw_geometry'),
                                  next_phase='close' if descending else 'basket_descend'))
                state.pop('basket_best', None)
                state['basket_stall'] = 0
                state['arrival_frames'] = 0
                if state.get('above_basket'):
                    self.hold_agent(name)
                    state.update(phase='close', index=1)
                    self.agents_memory_dict[name]['prev_gripper_position'] = None
                    info['waypoint_ind'] = 1
                else:
                    state['above_basket'] = True
            elif distance < state.get('basket_best', float('inf'))-.001:
                state.update(basket_best=distance, basket_stall=0)
            else:
                state['basket_stall'] = state.get('basket_stall', 0)+1
                if state['basket_stall'] >= 60:
                    return True, False, dict(info, reason='basket_approach_stalled')
            return False, False, info
        if phase == 'approach':
            done, success, moved = self._t1_move_waypoints(
                name, positions, orientations, state['index'], kind)
            state['index'] = moved['waypoint_ind']
            info.update(moved)
            if done and not success:
                return True, False, info
            if done:
                state['phase'] = 'close'
                self.agents_memory_dict[name]['prev_gripper_position'] = None
            return False, False, info
        if visual_target and phase == 'lift':
            # Motion and waypoint advancement depend solely on the wrist.
            ee = np.asarray(agent.get_ee_position_orientation()[0], dtype=float)
            return self._pick_lift(name, kind, state, info, ee)

        # The controller closes against the RGB-D fix. It must independently
        # request a grasp using both anonymous touch bits before the simulator
        # is allowed to run its private wrong-body/empty-grasp interlock.
        if visual_target and phase in ('close','contact_check'):
            position = np.asarray(positions[0],dtype=float)
            ee = np.asarray(agent.get_ee_position_orientation()[0],dtype=float)
            fingers = (('panda_leftfinger','panda_rightfinger') if kind=='franka'
                       else tuple(agent.finger_link_names))
            if 'finger_touch' not in state:
                state['finger_touch'] = _finger_contact_reader(agent, fingers)
            touched = state['finger_touch']()
            contacts = len(fingers)==2 and set(touched)==set(fingers)
            info['grasp_evidence'] = dict(touching_fingers=touched,
                gripper_joint_positions=np.asarray(agent.gripper.get_joint_positions()).tolist())
            if kind=='franka' and phase=='close' and not state.get('closing_started'):
                info['grasp_evidence']['finger_world_poses'] = _jaw_poses(agent,fingers)
        else:
            position, ee, contacts = self._grasp_observation(name, path)
            info['grasp_evidence'] = dict(self._last_grasp_evidence.get(name, {}),
                target_position=np.asarray(position).tolist(), ee_world_position=np.asarray(ee).tolist(),
                ee_pose_source=getattr(agent, 'ee_pose_source', 'kinematic_fk_world'),
                distance_to_ee=float(np.linalg.norm(position-ee)), both_fingers_contact=bool(contacts))
        if phase == 'close':
            approach = state.get('approach')
            if 'basket_trace' in state and not state.get('closing_started'):
                estimate = np.asarray(positions[0]) if visual_target else position
                if not _panda_apple_capture_window(ee-estimate, info['grasp_evidence']):
                    return True, False, dict(info, reason='apple_outside_capture_window_before_close')
                state['closing_started'] = True
                state['open_joints'] = np.asarray(agent.gripper.get_joint_positions(), dtype=float).copy()
                state['basket_trace'].append(dict(phase='close_command', tcp_minus_apple_m=(ee-position).tolist(),
                                                  open_joints=state['open_joints'].tolist()))
            if approach is not None and not state.get('closing_started'):
                # A physics step separates the last descent sample and first close.
                reference = np.asarray(positions[0]) if visual_target else position
                if np.linalg.norm(reference - approach.anchor) > .025:
                    if visual_target:
                        return True, False, dict(info, reason='visual_pick_outside_close_window')
                    state.update(phase='approach', index=0)
                    return False, False, dict(info, phase='recheck_before_close', waypoint_ind=0)
                state['closing_started'] = True
            done, success, _ = getattr(self, prefix+'_close_gripper')(name)
            if wrist_pick:
                info['wrist_command'] = 'close'
            # Nearness alone and gripper convergence are NOT grasp evidence.
            if done and not success:
                return True, False, dict(info, reason='gripper_close_failed')
            if done:
                # Observe contacts after further physical steps rather than using
                # only the sample taken before this tick's close command.
                state.update(phase='contact_check', contact_frames=0, contact_streak=0)
            return False, False, info
        if phase == 'contact_check':
            state['contact_frames'] += 1
            gap = float(np.linalg.norm(position-ee))
            approach = state.get('approach')
            if approach is not None:
                from apple_approach import rotation
                centre = ee + rotation(agent.get_ee_position_orientation()[1]).apply(approach.offset)
                gap = float(np.linalg.norm(position-centre))
            info['contact_distance_m'] = gap
            valid = bool(contacts and gap <= (GRASP['aliengo_gap_m'] if approach is not None or getattr(self, 'verifier', None) else .12))
            if 'open_joints' in state:
                if visual_target:
                    # The free-finger drive may react to its own tactile bits,
                    # never to a target-specific contact label from evaluation.
                    jaw = dict(grasp_evidence=dict(touching_fingers=touched),
                               contact_distance_m=float(np.linalg.norm(ee - positions[0])))
                    _panda_contact_step(agent, state, jaw)
                    if 'pinch_targets_m' in jaw:
                        info['pinch_targets_m'] = jaw['pinch_targets_m']
                else:
                    _panda_contact_step(agent, state, info)
                actual = np.asarray(agent.gripper.get_joint_positions(),dtype=float)
                travel = state['open_joints'] - actual
                info['finger_travel_m'] = travel.tolist()
                # Near-contact reports can arrive with the 80 mm jaw still
                # essentially open. Require measurable inward travel as well.
                valid = bool(contacts and gap <= GRASP['panda_gap_m'] and np.sum(travel) >= GRASP['panda_travel_m'])
            else:
                getattr(self, prefix+'_close_gripper')(name)
                if wrist_pick:
                    info['wrist_command'] = 'close'
            if visual_target and valid:
                # A private physical denial stops this skill. It cannot trigger
                # repositioning, change a jaw command or supply a perception fix.
                physical, _, paired = self._grasp_observation(name, path)
                private_gap = float(np.linalg.norm(physical-(centre if approach is not None else ee)))
                limit = GRASP['panda_gap_m' if kind=='franka' else 'aliengo_gap_m']
                if not paired or not private_gap <= limit:
                    return True, False, dict(info, reason='empty_grasp_or_missing_contact')
                position = physical
                gap = private_gap
                info['contact_distance_m'] = gap
            state['contact_streak'] = state['contact_streak']+1 if valid else 0
            info.update(contact_verification_frames=state['contact_frames'],
                        contact_success_streak=state['contact_streak'])
            if state['contact_streak'] >= GRASP['contact_frames']:
                state['verified_contact'] = dict(both_fingers=bool(contacts), frames=state['contact_streak'],
                    gap_m=gap, finger_travel_m=float(sum(info.get('finger_travel_m', []))),
                    touching_fingers=info['grasp_evidence'].get('touching_fingers', []))
                info['verified_contact'] = state['verified_contact']
                if 'basket_trace' in state:
                    state['basket_trace'].append(dict(phase='contact_verified', gap_m=gap,
                        finger_travel_m=info['finger_travel_m'],
                        pinch_targets_m=info.get('pinch_targets_m'),
                        touching_fingers=info['grasp_evidence'].get('touching_fingers', [])))
                if approach is not None:
                    approach.trace.append(dict(phase='contact_verified', touching_fingers=info['grasp_evidence'].get('touching_fingers'),
                                               gripper_joint_positions=info['grasp_evidence'].get('gripper_joint_positions'),
                                               contact_distance_m=gap))
                state['start_object'] = position.copy()
                state['relative'] = position-ee
                wrist, state['orientation'] = agent.get_ee_position_orientation()
                if visual_target:
                    from t4_placement import offset_from_fix
                    self._visual_load_offsets[name] = offset_from_fix(
                        positions[0], wrist, state['orientation'])
                state['lift'] = (wrist if visual_target else ee)+np.array([0., 0., 0.06])
                donor = next((other for other_name, other in self.agents_dict.items()
                              if 'quadrotor' in other_name and path in other.attached_prim_list), None)
                if donor is not None:
                    donor.detach()
                # Never recreate a released donor constraint after a failed transfer.
                agent.set_attach_prim(path)
                state['attached'] = True
                state['phase'] = 'lift'
            elif state['contact_frames'] >= GRASP['contact_timeout_frames']:
                return True, False, dict(info, reason='empty_grasp_or_missing_contact')
            return False, False, info
        if phase == 'lift':
            if 'basket_trace' in state:
                info['lift_height'] = float(position[2]-state['start_object'][2])
            return self._pick_lift(name, kind, state, info, ee)
        if phase == 'verify':
            raised = position[2]-state['start_object'][2] >= GRASP['lift_min_m']
            stable = np.linalg.norm((position-ee)-state['relative']) <= GRASP['relative_drift_m']
            if not raised or not stable:
                return True, False, dict(info, reason='grasp_lift_verification_failed')
            state['stable'] += 1
            info.update(verification_frames=state['stable'], lift_height=float(position[2]-state['start_object'][2]))
            return state['stable'] >= GRASP['stable_frames'], state['stable'] >= GRASP['stable_frames'], info
        raise ValueError('Unknown pick phase: '+phase)

    def _pick_lift(self, name, kind, state, info, ee):
        goal, final, tolerance = _lift_waypoint(state, ee)
        done, success, liftinfo = getattr(self, '_'+kind+'_move_to_pose')(
            name, goal, state['orientation'])
        info.update(liftinfo)
        if done and not success:
            return True, False, dict(info, reason='lift_failed')
        if state.get('visual_target') and kind in ('aliengo_arm', 'franka'):
            info.update(wrist_command='lift', lift_segment=state.get('lift_segment', 1),
                        lift_segments=state.get('lift_segments', 1))
            if tolerance is not None:
                done = done and final and np.linalg.norm(ee - goal) <= tolerance
        # The generic 30 mm position tolerance can finish a 60 mm lift
        # before the apple has risen the 35 mm required for verification.
        if 'basket_trace' in state:
            done = done and np.linalg.norm(ee-state['lift']) <= .012
        if done:
            state['phase'], state['stable'] = 'verify', 0
            if state.get('visual_target') and kind in ('franka','aliengo_arm'):
                # End of the issued lift, before any private acceptance test.
                info['wrist_command'] = 'lift_end'
        return False, False, info
