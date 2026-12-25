"""Bounded Z1 wrist parallax with closed jaws and a stationary base.

Only the caller advances physics and captures fresh RGB-D. A settled pose
is permission to inspect the new frame, never a claim of grasp success.
"""
import os

import numpy as np

from t4_camera import (APERTURE, CAMERA_PREFIX, FOCAL, HEIGHT, MOUNTS, WIDTH,
                       WRIST_OFFSET, _mount_pose, _usd_quaternion)
from t4_franka_observe import (MAX_STEPS, STABLE_STEPS, ObserveMotion as _Motion,
                               _Blocked, _check, _rotation, _vec)
from t4_touch import finger_contact_reader
from z1_joint_approach import ArmModel


_FINGERS = ('gripperStator', 'gripperMover')
_MAX_SPEED = 2.5     # conservative inspection limit, rad/s
_JOINT_STEP = .012


def _hand_volume(local, pad=0.):
    """Z1 stator coordinates, metres. Include the jaw aperture in the sweep.

    Local +X runs to the pads (~137 mm), Z is the moving finger direction.
    The second box includes clearance past the fingertips for the grip.
    These are robot-relative bounds, independent of camera and scene.
    """
    x, y, z = local.T
    palm = ((abs(y) <= .044+pad) & (x >= -.065-pad) & (x <= .15+pad)
            & (z >= -.04-pad) & (z <= .078+pad))
    grip = ((abs(y) <= .054+pad) & (x >= .08-pad) & (x <= .202+pad)
            & (z >= -.035-pad) & (z <= .106+pad))
    return palm | grip


def _sweep(geometry, pos, attitude):
    """Return a depth-scaled stroke and visible-surface veto in the live frame.

    A forward-facing wrist cannot certify unseen space or whole-arm clearance.
    Restrict motion to a small continuation of the lift, without yaw or reach.
    """
    _check(isinstance(geometry, dict) and geometry.get('source') in
           ('DepthLinear', 'DistanceToImagePlane'), 'missing_observation_depth')
    name = 'aliengo_0'
    mount = {'original': MOUNTS[name], 'offset': WRIST_OFFSET}.get(
        os.environ.get('COHERENT_T4_WRIST_MOUNT', 'original'))
    _check(mount is not None and geometry.get('camera_id') == CAMERA_PREFIX + name,
           'invalid_observation_camera')
    _check(type(geometry.get('frame_id')) is int and geometry['frame_id'] >= 0,
           'invalid_observation_frame')
    try:
        depth = np.asarray(geometry['depth_m'])
        lens = _vec(geometry['position_m'], 3)
        camera = _rotation(geometry['usd_wxyz'])
        focal = float(geometry['focal_px'])
    except (TypeError, KeyError, ValueError, OverflowError):
        raise _Blocked('invalid_observation_calibration')
    eye, q = _mount_pose(name, pos, attitude.as_quat()[[3, 0, 1, 2]], mount)
    _check(np.linalg.norm(eye-lens) <= .004 and
           (camera.inv()*_rotation(_usd_quaternion(q))).magnitude() <= .02,
           'stale_observation_pose')
    _check(depth.shape == (HEIGHT, WIDTH) and depth.dtype.kind == 'f'
           and np.isclose(focal, WIDTH*FOCAL/APERTURE), 'invalid_observation_depth')
    valid = np.isfinite(depth) & (depth > .01) & (depth < 100.)
    _check(valid.mean() >= .65, 'sparse_observation_depth')
    y, x = np.nonzero(valid)
    rays = np.column_stack(((x-(WIDTH-1)/2.)/focal, ((HEIGHT-1)/2.-y)/focal, -np.ones(len(x))))
    world = lens + camera.apply(rays * depth[valid, None])
    local = attitude.inv().apply(world-pos)
    external = world[~_hand_volume(local)]
    _check(len(external) >= .10*depth.size, 'no_external_observation')
    reach = np.linalg.norm(external-pos, axis=1)
    stroke = float(np.clip(.10*np.median(reach), .033, .045))
    nearby = external[reach <= .34]

    def clear(point, pose):
        if not len(nearby):
            return True
        shifted = pose.inv().apply(nearby-point)
        return not (_hand_volume(shifted, .009).any()
                    or np.any(np.sum((shifted-mount[1])**2, axis=1) < .023**2))

    return stroke, clear


class ObserveMotion(_Motion):
    """Share tick accounting, terminal hold and error handling with Franka."""
    def __init__(self, skillset, name='aliengo_0', mode='inspect', geometry=None, context=None, clock=None):
        super().__init__(skillset, name, mode, geometry, context=context, clock=clock)

    def _measure(self, agent):
        if self.contact is None:
            self.contact = finger_contact_reader(agent, _FINGERS)
            self.model = ArmModel(agent.urdf_path)
            solver = agent._ik_solver
            _check(self.model.names == list(solver.get_kinematics_solver().get_joint_names()),
                   'arm_joint_order_mismatch')
            self.subset = solver.get_joints_subset()
        touching = set(self.contact())
        self.sample['contact_bits'] = [k in touching for k in _FINGERS]
        _check(touching == set(_FINGERS), 'lost_finger_contact')
        jaw = _vec(agent.gripper.get_joint_positions(), 1)[0]
        self.sample['jaw_rad'] = float(jaw)
        base, bq = agent.get_arm_base_position_orientation()
        base, frame = _vec(base, 3), _rotation(bq)
        if not self.steps:
            self.start_jaw = jaw
            self.base, self.frame = base, frame
        _check(-1.18 <= jaw <= -.02 and abs(jaw-self.start_jaw) <= .03, 'jaw_not_stable')
        _check(np.linalg.norm(self.base-base) <= .003 and
               (self.frame.inv()*frame).magnitude() <= .01, 'arm_base_moved')
        pos, quat = agent.get_ee_position_orientation()
        pos, attitude = _vec(pos, 3), _rotation(quat)
        joints = _vec(self.subset.get_joint_positions(), 6)
        # Use the same articulation subset for both signals when supported.
        read = getattr(self.subset,'get_joint_velocities',None)
        if callable(read):
            velocities = _vec(read(), 6)
            self.sample['velocity_source'] = 'arm_subset'
        else:
            ids = agent.joint_arm_indices
            names = getattr(agent,'dof_names',None)
            if names is not None:
                _check([names[i] for i in ids] == self.model.names, 'arm_joint_order_mismatch')
            velocities = _vec(np.asarray(agent.get_joint_velocities())[ids], 6)
            self.sample['velocity_source'] = 'arm_indices'
        self._readout(pos, attitude, joints, velocities, self.model.names)
        _check(np.max(np.abs(velocities)) <= _MAX_SPEED, 'observation_overspeed')
        low, high = self.model.bounds
        _check(np.all(joints >= low-.002) and np.all(joints <= high+.002),
               'observation_joint_limit')
        fk, orientation = self.model.pose(joints)
        _check(np.linalg.norm(pos-base-frame.apply(fk)) <= .006 and
               (attitude.inv()*frame*orientation).magnitude() <= .04,
               'arm_model_pose_mismatch')
        return pos, attitude, joints, velocities

    def _check_path(self, pos, attitude):
        displacement = pos-self.start
        elevation = np.dot(displacement, self.up)
        _check(-.004 <= elevation and np.linalg.norm(displacement) <= .055 and
               np.linalg.norm(displacement-self.up*elevation) <= .009 and
               (self.attitude.inv()*attitude).magnitude() <= .06,
               'outside_observation_corridor')
        _check(self.clear(pos, attitude), 'obstructed_observation_path')

    def _predict(self, joints):
        local, rot = self.model.pose(joints)
        end, attitude = self.base+self.frame.apply(local), self.frame*rot
        self._check_path(end, attitude)
        return end, attitude

    def _plan(self, pos, attitude, joints):
        self.start, self.attitude = pos, attitude
        self.up = self.frame.apply([0., 0., 1.])
        stroke, self.clear = _sweep(self.geometry, pos, attitude)
        from t4_inspection import inspection_moves
        candidates=inspection_moves(self.geometry,self.up,stroke,self.context)
        self.info['candidate_count']=len(candidates)
        self._check_path(pos, attitude)
        for i,shift in enumerate(candidates):
            self.goal=pos+shift
            self.info.update(start_m=pos.tolist(), goal_m=self.goal.tolist(),candidate_index=i)
            try:
                for fraction in np.linspace(0.,1.,13):
                    self._check_path(pos+fraction*shift,attitude)
                self._solve_inspection(attitude,joints)
                return
            except _Blocked as exc:
                if i+1==len(candidates) or str(exc) not in (
                        'observation_ik_unavailable','observation_ik_jump','observation_ik_residual',
                        'obstructed_observation_path','outside_observation_corridor'):
                    raise

    def _solve_inspection(self,attitude,joints):
        try:
            self.target = self.model.pregrasp(
                joints, self.frame.inv().apply(self.goal-self.base), self.frame.inv()*attitude)
        except ValueError:
            raise _Blocked('observation_ik_unavailable')
        size = float(np.max(np.abs(self.target-joints)))
        _check(size <= .4, 'observation_ik_jump')
        # Sample the actual joint interpolation before issuing any command.
        for sample in np.linspace(joints, self.target, 2+int(size/_JOINT_STEP)):
            end, rot = self._predict(sample)
        _check(np.linalg.norm(end-self.goal) <= .002 and
               (rot.inv()*attitude).magnitude() <= .02, 'observation_ik_residual')

    def _advance(self):
        _check(self.name == 'aliengo_0', 'invalid_observation_agent')
        _check(self.mode == 'inspect', 'invalid_observation_mode')
        agent = self.skillset.agents_dict[self.name]
        pos, attitude, joints, speeds = self._measure(agent)
        if not self.steps:
            self._plan(pos, attitude, joints)
        self._check_path(pos, attitude)
        error = float(np.linalg.norm(self.goal-pos))
        travel = float(np.linalg.norm(self.start-pos))
        self.info.update(travel_m=travel, remaining_m=error)
        arrived = self.min_travel <= travel <= .055 and error <= .006
        state = self._observe_arrival(joints,speeds,_MAX_SPEED,pos,attitude,arrived)
        if state is not None:
            return state
        delta = self.target-joints
        command = joints + delta*min(1., _JOINT_STEP/max(1.e-9, float(np.max(np.abs(delta)))))
        command = np.clip(command, *self.model.bounds)
        self._predict(command)
        self.skillset.aliengo_dog_stand_still(self.name)
        self.sent = True
        self.subset.apply_action(joint_positions=command)
        self.sample['command_rad'] = command.tolist()
        self.steps += 1
        return 'running', 'observation_inspect'
