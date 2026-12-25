"""Z1 pre-grasp motion using the installed URDF and the live Isaac arm subset."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from apple_approach import rotation


def _valid_pose(position, orientation):
    return (position.shape == (3,) and orientation.shape == (4,)
            and np.isfinite(position).all() and np.isfinite(orientation).all()
            and abs(np.linalg.norm(orientation)-1.) <= .02)


def _xyz(element, key):
    value = np.fromstring(element.get(key), sep=' ')
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('Invalid URDF vector ' + key)
    return value


class ArmModel:
    def __init__(self, urdf):
        children = {j.find('child').get('link'): j for j in ET.parse(urdf).getroot().findall('joint')}
        chain, link = [], 'gripperStator'
        while link != 'link00':
            j = children[link]
            if j in chain:
                raise ValueError('Cycle in Z1 chain')
            chain.insert(0, j)
            link = j.find('parent').get('link')
        if ([j.get('type') for j in chain] != ['revolute']*6 + ['fixed']
                or any(np.any(_xyz(j.find('origin'), 'rpy')) for j in chain)):
            raise ValueError('Unsupported Z1 chain')
        self.names = [j.get('name') for j in chain[:-1]]
        self.offsets = [_xyz(j.find('origin'), 'xyz') for j in chain]
        self.axes = [_xyz(j.find('axis'), 'xyz') for j in chain[:-1]]
        self.bounds = np.array([[float(j.find('limit').get(k)) for j in chain[:-1]]
                                for k in ('lower', 'upper')])
        if not np.all(self.bounds[0] < self.bounds[1]):
            raise ValueError('Invalid Z1 joint limits')

    def pose(self, joints):
        pos, attitude = np.zeros(3), Rotation.identity()
        for delta, axis, angle in zip(self.offsets, self.axes, joints):
            pos += attitude.apply(delta)
            attitude = attitude * Rotation.from_rotvec(axis * angle)
        return pos + attitude.apply(self.offsets[-1]), attitude

    def pregrasp(self, start, target, attitude):
        def residual(q):
            point, rot = self.pose(q)
            return np.r_[point-target, .25*(attitude.inv()*rot).as_rotvec()]

        # A folded arm can lie on a joint limit. The second seed is inside the
        # installed limits; both solutions must meet the same FK tolerances.
        for seed in (np.clip(start, *self.bounds), self.bounds.mean(axis=0)):
            sol = least_squares(residual, seed, bounds=self.bounds, max_nfev=120,
                                ftol=1e-11, gtol=1e-11, xtol=1e-11)
            err = residual(sol.x)
            if np.linalg.norm(err[:3]) < .001 and np.linalg.norm(err[3:]) < .25*.01:
                return sol.x
        raise ValueError('No verified pre-grasp IK solution from either seed')


class JointApproach:
    """Preflight the sweep, then send one arm-only joint waypoint per physics tick."""
    def __init__(self, agent, base, base_q, goal, goal_q, target_z, markers):
        self.model = ArmModel(agent.urdf_path)
        solver = agent._ik_solver
        if self.model.names != list(solver.get_kinematics_solver().get_joint_names()):
            raise ValueError('URDF and Isaac arm joint order differ')
        self.subset = solver.get_joints_subset()
        start = self.read_joints()
        self.base = np.array(base, dtype=float)
        self.frame = rotation(base_q)
        local_goal = self.frame.inv().apply(goal-self.base)
        finish = self.model.pregrasp(start, local_goal, self.frame.inv()*rotation(goal_q))
        # One common fraction for all six axes preserves the planned joint path.
        count = max(1, int(np.ceil(np.max(np.abs(finish-start))/np.deg2rad(2.))))
        self.path = np.linspace(np.clip(start, *self.model.bounds), finish, count+1)
        self.index = 1
        self.endpoint_sent = False
        self.markers = np.vstack(([0., 0., 0.], markers))
        heights = []
        for q in self.path:
            point, rot = self.model.pose(q)
            marker_world = self.base + self.frame.apply(point + rot.apply(self.markers))
            heights.append(float(marker_world[:, 2].min()))
        self.floor = min(heights[0], target_z + .035) - .002
        if min(heights) < self.floor:
            raise ValueError('Pre-grasp sweep drops below the finger clearance bound')
        self.evidence = dict(waypoints=count, start_rad=start.tolist(), goal_rad=finish.tolist(),
                             min_marker_height_m=min(heights), clearance_floor_m=float(self.floor))

    def read_joints(self):
        q = np.asarray(self.subset.get_joint_positions(), dtype=float)
        lo, hi = self.model.bounds
        if (q.shape != (6,) or not np.isfinite(q).all()
                or np.any(q < lo-.002) or np.any(q > hi+.002)):
            raise ValueError('Invalid live Z1 joint positions')
        return q

    def step(self, base, base_q, wrist, wrist_q):
        info = dict(joint_plan=self.evidence, joint_waypoint=self.index)
        base, base_q, wrist, wrist_q = [np.asarray(x, dtype=float)
                                       for x in (base, base_q, wrist, wrist_q)]
        if not _valid_pose(base, base_q):
            return True, False, dict(info, reason='arm_base_pose_unavailable')
        if not _valid_pose(wrist, wrist_q):
            return True, False, dict(info, reason='wrist_pose_unavailable')
        q = self.read_joints()
        local, local_rot = self.model.pose(q)
        frame = rotation(base_q)
        fk = base + frame.apply(local)
        info.update(measured_wrist_m=wrist.tolist(), fk_wrist_m=fk.tolist(),
                    current_rad=q.tolist(), fk_error_m=float(np.linalg.norm(fk-wrist)),
                    fk_error_rad=float(((frame*local_rot).inv()*rotation(wrist_q)).magnitude()))
        if (np.linalg.norm(base-self.base) > .005 or (frame.inv()*self.frame).magnitude() > .02):
            return True, False, dict(info, reason='arm_base_moved')
        # Independent last line of defense for a caller bypassing the DC
        # reader. The URDF link-length sum bounds even a fully extended arm.
        if (np.linalg.norm(wrist) <= 1.e-8 and
                np.linalg.norm(base-wrist) > sum(np.linalg.norm(v) for v in self.model.offsets) + .015):
            return True, False, dict(info, reason='wrist_pose_unavailable')
        if info['fk_error_m'] > .015 or info['fk_error_rad'] > .10:
            return True, False, dict(info, reason='arm_model_pose_mismatch')
        if np.min((wrist+rotation(wrist_q).apply(self.markers))[:, 2]) < self.floor-.005:
            return True, False, dict(info, reason='finger_clearance_lost')
        if np.max(np.abs(q-self.path[self.index])) < .009 and self.index < len(self.path)-1:
            self.index += 1
        command = self.path[self.index]
        info.update(joint_waypoint=self.index, commanded_rad=command.tolist())
        self.subset.apply_action(joint_positions=command)
        self.endpoint_sent = self.index == len(self.path)-1
        # AppleApproach checks the measured physical wrist before descending.
        return False, False, info
