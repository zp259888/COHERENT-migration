"""Measured top-down placement for the T1 tabletop container, in world metres."""
import numpy as np
from t3_config import POLICY

from t1_skills import _basket_wall_center


# Enter only after accurate alignment; retain it within the same column
# used by the floor measurement. Vertical clearance is checked every tick.
ALIGN_XY_M = .012
COLUMN_XY_M = .018
MAX_OPEN_GAP_M = POLICY['goal']['release_gap_m']
SETTLED_FRAMES = POLICY['goal']['release_frames']
RETREAT_STEP_M = .004
RETREAT_CLEARANCE_M = .09
RETREAT_TOLERANCE_M = .005
RETREAT_MAX_STEPS = 150
VERIFY_MAX_STEPS = 80


def _belongs(hit, path):
    return any(hit.get(k, '') == path or hit.get(k, '').startswith(path+'/')
               for k in ('rigidBody', 'collision'))


def measure(ray, fruit, basket, pos, bounds):
    low, high = bounds
    center = (low+high)*.5
    result = dict(center_xy=center[:2], rim=float(high[2]), bottom=None, floor=None,
                  gap=None, source=None, enclosed=False)
    # Measure the underside first, independently of the placement waypoint.
    offsets = ((0.,0.),(.005,0.),(-.005,0.),(0.,.005),(0.,-.005))
    samples = []
    for dx, dy in offsets:
        at = pos+np.array([dx,dy,0.])
        hits = ray(at-[0,0,.15], at, only_closest=False)
        fruit_hits = [h for h in hits if _belongs(h,fruit) and h['normal'][2]<-.25]
        if fruit_hits:
            samples.append((at,min(float(h['position'][2]) for h in fruit_hits)))
    if not samples:
        return result
    at, bottom = min(samples,key=lambda item:item[1])
    result['bottom'] = bottom
    # After release a rolling apple can leave the narrow approach column.
    # Outside that column require the four inner walls as well as the floor.
    if np.linalg.norm(pos[:2]-center[:2]) > .04:
        return result
    # Inspect the surface underneath that same part of the fruit. A tabletop
    # may form the physical floor only inside the collision walls of this basket.
    end = at.copy()
    end[2] = low[2]-.08
    if at[2] <= end[2]:
        return result
    below = [h for h in ray(at,end,only_closest=False) if not _belongs(h,fruit)]
    if not below:
        return result
    hit = min(below,key=lambda h:h['distance'])
    floor = float(hit['position'][2])
    if hit['normal'][2]<.8 or floor >= high[2]-.003 or floor < low[2]-.008:
        return result
    probe = at.copy()
    probe[2] = (max(floor,low[2])+high[2])*.5
    walls = _basket_wall_center(ray,probe,basket,bounds)
    if not _belongs(hit,basket) and not (_belongs(hit,'/World/breakfast_table_skczfi_0') and walls is not None):
        return result
    result.update(floor=floor,gap=bottom-floor,source=str(hit['collision']),enclosed=walls is not None)
    return result


def observe(path, support):
    import omnigibson as og
    from omni.isaac.dynamic_control import _dynamic_control
    from omnigibson.utils.sampling_utils import raytest
    from physical_agent_pose import read_body_pose
    dc = _dynamic_control.acquire_dynamic_control_interface()
    handle = dc.get_rigid_body(path+'/base_link')
    pos, _ = read_body_pose(dc,handle,_dynamic_control.INVALID_HANDLE)
    basket = og.sim.scene.object_registry('name',support.rsplit('/',1)[-1])
    obs = measure(raytest,path,support,pos,np.asarray(basket.aabb))
    obs['speed_m_s'] = float(np.linalg.norm(list(dc.get_rigid_body_linear_velocity(handle))))
    obs['spin_rad_s'] = float(np.linalg.norm(list(dc.get_rigid_body_angular_velocity(handle))))
    return pos, obs


def place_in_container(skill, name, support, positions, orientations, index, visual_place=False):
    agent = skill.agents_dict[name]
    memory = skill.agents_memory_dict[name]
    state = memory.get('container_place')
    if state is None:
        if visual_place and name not in skill._visual_load_offsets:
            return True, False, dict(reason='missing_visual_bin_reference')
        q = np.asarray(orientations, dtype=float)
        if index != 0 or np.shape(positions)!=(1,3) or q.shape!=(1,4) or not np.isfinite(q).all():
            return True, False, dict(reason='invalid_container_waypoint')
        if not agent.attached_prim_list:
            return True, False, dict(reason='no_object_to_place')
        state = dict(phase='above', path=agent.attached_prim_list[0], orientation=q[0].copy(),
                     stable=0, ticks=0, trace=[])
        memory['container_place'] = state
    p, obs = observe(state['path'],support)
    ee, orientation = agent.get_ee_position_orientation()
    ee = np.asarray(ee,dtype=float)
    center = np.asarray(obs['center_xy'])
    horizontal = float(np.linalg.norm(center-p[:2]))
    phase = state['phase']
    state['ticks'] += 1
    info = dict(phase=phase, waypoint_ind=index, object_m=p.tolist(), center_xy_m=center.tolist(),
                xy_error_m=horizontal, object_bottom_z_m=obs['bottom'], floor_z_m=obs['floor'],
                gap_m=obs['gap'], floor_source=obs['source'], placement_trace=state['trace'],
                open_command_count=state.get('open_commands',0), floor_enclosed=obs['enclosed'],
                tcp_m=ee.tolist(), speed_m_s=obs.get('speed_m_s'), spin_rad_s=obs.get('spin_rad_s'))
    if state['ticks']==1 or state['ticks']%20==0:
        state['trace'].append(dict(phase=phase, apple_m=p.tolist(), gap_m=obs['gap'],
                                   tcp_m=ee.tolist(), speed_m_s=info['speed_m_s'], spin_rad_s=info['spin_rad_s']))
    def advance(next_phase):
        state.update(phase=next_phase,ticks=0,stable=0)
        state.pop('best',None)
    def fail(reason):
        return True, False, dict(info,reason=reason)
    if phase in ('settle', 'clear_basket', 'verify_release'):
        if agent.attached_prim_list or getattr(agent,'_t1_carry_joint',False):
            return fail('release_constraint_present')
        if (horizontal > .04 or (horizontal > COLUMN_XY_M and not obs['enclosed'])
                or not obs['source'] or obs['gap'] is None or not -.003<=obs['gap']<=MAX_OPEN_GAP_M):
            return fail('released_object_left_floor')
        speed, spin = info['speed_m_s'], info['spin_rad_s']
        if speed is None or spin is None or not np.isfinite([speed,spin]).all():
            return fail('release_velocity_unavailable')
        if speed > .5:
            return fail('released_object_ejected')
        agent.gripper.open()
        if not agent.is_gripper_fully_opened():
            return fail('gripper_closed_after_release')
        still = speed < .05 and spin < .5
        if phase in ('clear_basket', 'verify_release'):
            origin = state['retreat_origin']
            if not np.isfinite(ee).all():
                return fail('invalid_retreat_pose')
            minimum_z = state['clear_z']-RETREAT_TOLERANCE_M
            margin = float(ee[2]-minimum_z)
            info.update(retreat_height_m=float(ee[2]-origin[2]),
                        required_retreat_m=float(minimum_z-origin[2]),
                        retreat_margin_m=margin, retreat_goal_z_m=float(state['clear_z']),
                        retreat_corrections=state['corrections'],
                        release_verification_frames=state['stable'])
            if np.linalg.norm(ee[:2]-origin[:2]) > .012:
                return fail('vertical_retreat_drift')
            if phase == 'verify_release':
                # The arm can settle slightly between steps. A low sample
                # invalidates the streak, not the entire placement. Never
                # reset the motion budget or change the release reference.
                state['verify_ticks'] += 1
                if margin >= 0:
                    state['stable'] = state['stable']+1 if still else 0
                    info['release_verification_frames'] = state['stable']
                    if state['stable'] >= SETTLED_FRAMES:
                        return True, True, info
                    if state['verify_ticks'] >= VERIFY_MAX_STEPS:
                        return fail('released_object_not_settled')
                    return False, False, info
                state['corrections'] += 1
                info.update(retreat_corrections=state['corrections'],release_verification_frames=0)
                state['trace'].append(dict(phase='retreat_correction', margin_m=margin,
                                           tcp_m=ee.tolist(), goal_z_m=float(state['clear_z'])))
                advance('clear_basket')
            elif margin >= 0 and state['reference_z'] >= state['clear_z']:
                # Leave the final 90 mm drive target active. Holding the first
                # measured 85 mm pose here used to cancel the last part of travel.
                advance('verify_release')
                return False, False, info
            state['motion_ticks'] += 1
            if state['motion_ticks'] >= RETREAT_MAX_STEPS:
                return fail('vertical_retreat_stalled')
            # Preserve the original release column, orientation and height.
            if state['reference_z']-ee[2] < .008:
                state['reference_z'] = min(state['clear_z'],state['reference_z']+RETREAT_STEP_M)
            goal = origin.copy()
            goal[2] = state['reference_z']
            info['tcp_goal_m'] = goal.tolist()
            done, ok, detail = skill._franka_move_to_pose(
                name, goal, state['retreat_orientation'], position_tolerance=.002)
            info.update(detail)
            if done and not ok:
                return fail('vertical_retreat_ik_failed')
            return False, False, info
        state['stable'] = state['stable']+1 if still else 0
        info['settled_frames'] = state['stable']
        if state['stable'] >= SETTLED_FRAMES:
            clear_z = (max(float(positions[0][2]), float(ee[2])+RETREAT_CLEARANCE_M)
                       if visual_place else max(obs['rim'], p[2], ee[2])+RETREAT_CLEARANCE_M)
            state.update(retreat_origin=ee.copy(), retreat_orientation=np.asarray(orientation).copy(),
                         corrections=0, motion_ticks=0, verify_ticks=0,
                         reference_z=float(ee[2]), clear_z=clear_z)
            advance('clear_basket')
        elif state['ticks'] >= VERIFY_MAX_STEPS:
            return fail('released_object_not_settled')
        return False, False, info
    if state['path'] not in agent.attached_prim_list:
        return fail('lost_object_before_release')
    if obs['bottom'] is None:
        return fail('object_underside_unavailable')
    gap = obs['gap']
    valid_height = gap is not None and 0.<=gap<=MAX_OPEN_GAP_M and bool(obs['source'])
    ready = horizontal<=ALIGN_XY_M and valid_height
    if phase == 'open':
        # Entry already required two aligned frames. Do not revoke alignment
        # for submillimetre drift across the entry threshold during finger travel.
        if horizontal>COLUMN_XY_M:
            return fail('left_container_column_before_release')
        if not valid_height:
            return fail('release_window_lost')
        before = agent.gripper.get_joint_positions().tolist()
        done, ok, _ = skill.franka_open_gripper(name)
        state['open_commands'] = state.get('open_commands',0)+1
        info['open_command_count'] = state['open_commands']
        if state['open_commands']==1 or (done and ok):
            state['trace'].append(dict(phase='open_command', count=state['open_commands'],
                gap_m=gap, xy_error_m=horizontal, joints_before=before, fully_open=bool(done and ok)))
        if done and ok:
            agent.detach()
            if visual_place:
                skill._visual_load_offsets.pop(name, None)
            advance('settle')
        elif done:
            return fail('gripper_open_failed')
        elif state['ticks'] >= 40:
            return fail('gripper_open_stalled')
        return bool(done and not ok), False, info
    # The actual fruit / container gap, motion and support remain private
    # safety interlocks. In visual runs they cannot supply a motor correction.
    if visual_place:
        from t4_placement import carried_point, bin_motion
        estimate = carried_point(skill._visual_load_offsets[name], ee, orientation)
        command = bin_motion(positions[0], estimate, phase == 'descend')
        alignment = float(np.linalg.norm(command[:2]))
        info['steering'] = 'visual_fix_and_map_waypoint'
    if phase == 'above':
        # Keep the carried item clear while translating over the opening.
        if visual_place:
            dz = command[2]
        else:
            alignment = horizontal
            height = state.setdefault('above_bottom',obs['rim']+.065)
            dz = height-obs['bottom']
        if alignment<=ALIGN_XY_M and abs(dz)<=.012:
            advance('descend')
            return False, False, info
        error = float(np.hypot(alignment,dz))
    else:
        if horizontal>COLUMN_XY_M:
            return fail('left_container_column')
        if gap is None:
            return fail('container_floor_unavailable')
        if ready:
            if state['stable']==0:
                skill.hold_agent(name)
            state['stable'] += 1
            if state['stable']>=2:
                advance('open')
            return False, False, info
        state['stable']=0
        if gap < -.003:
            return fail('container_floor_penetration')
        if visual_place and gap <= MAX_OPEN_GAP_M:
            return fail('visual_placement_release_interlock')
        if visual_place:
            previous = state.get('approach_z', float(ee[2]))
            state['approach_z'] = max(ee[2]-.004, min(ee[2], previous)+command[2])
            dz = state['approach_z']-ee[2]
        else:
            dz = .0025-gap
        error = float(ee[2]) if visual_place else abs(dz)
    if error < state.get('best',float('inf'))-.001:
        state.update(best=error,last_improvement=state['ticks'])
    if state['ticks']-state.get('last_improvement',0)>=60:
        return fail('container_pose_not_tracking')
    goal = ee.copy()
    goal[:2] += command[:2] if visual_place else center-p[:2]
    # Lower in small increments, with an absolute limit based on measured clearance.
    goal[2] += max(dz,-.012) if phase=='descend' else dz
    info['tcp_goal_m'] = goal.tolist()
    done, ok, detail = skill._franka_move_to_pose(name, goal,state['orientation'],position_tolerance=.002)
    info.update(detail)
    return bool(done and not ok), False, info
