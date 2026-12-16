"""Live measurement boundary. No writes to apple transforms or simulation ticks."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

import apple_constraint
from apple_constraint import APPLE
from t3_config import POLICY
from t3_goal import goal_evidence, rigid_sample

DOG, UAV, ARM = 'aliengo_0', 'quadrotor_0', 'franka_0'
LINKS = {DOG: '/World/aliengo_0/gripperStator', UAV: '/World/quadrotor_0/basket',
         ARM: '/World/franka_0/panda_hand'}
TRAY = LINKS[UAV]
TARGET = '/World/'+POLICY['goal']['basket']


def vector(x, n=3):
    value = np.asarray(x, dtype=float)
    if value.shape != (n,) or not np.isfinite(value).all():
        raise ValueError('Invalid measured vector')
    return value


def rotation(q):
    q = vector(q, 4)
    if abs(np.linalg.norm(q)-1.) > .02:
        raise ValueError('Invalid measured orientation')
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def basket_frame(apple, position, quaternion, floor, rim, scale):
    """USD mesh extents are unscaled. PhysX position and local offset are metres."""
    config = POLICY['basket']
    scale = vector(scale)
    position = vector(position)
    rot = rotation(quaternion)
    local = rot.inv().apply(vector(apple)-position)
    low, high = vector(floor[0])*scale, vector(floor[1])*scale
    lower = low + [config['margin_m'], config['margin_m'], config['floor_clearance_m']]
    upper = high - [config['margin_m'], config['margin_m'], 0.]
    upper[2] = float(rim)*scale[2]+config['above_rim_m']
    if np.any(scale <= 0) or not np.isfinite(upper).all() or np.any(lower >= upper):
        raise ValueError('Basket usable region unavailable')
    center = position + rot.apply((low+high)*.5)
    return dict(frame=TRAY, position_m=position.tolist(), orientation_wxyz=list(quaternion),
                center_xy_m=center[:2].tolist(), apple_local_m=local.tolist(),
                lower_m=lower.tolist(), upper_m=upper.tolist(),
                inside=bool(np.all((local >= lower) & (local <= upper))))


class Live:
    def __init__(self, skill):
        self.skill = skill
        self.agents = skill.agents_dict
        self.geometry = None

    @staticmethod
    def pose(path):
        from omni.isaac.dynamic_control import _dynamic_control as api
        from physical_agent_pose import read_body_pose
        dc = api.acquire_dynamic_control_interface()
        return read_body_pose(dc, dc.get_rigid_body(path), api.INVALID_HANDLE)

    def apple(self):
        return self.pose(APPLE+'/base_link')[0]

    def basket(self):
        if self.geometry is None:
            import omnigibson as og
            from pxr import UsdGeom, Usd
            stage = og.sim.stage
            if abs(UsdGeom.GetStageMetersPerUnit(stage)-1.) > 1.e-6:
                raise ValueError('Merom requires a metre stage')
            def extent(path):
                return stage.GetPrimAtPath(TRAY+path).GetAttribute('extent').Get()
            floor = extent('/collisions/shopping_basket_nedrsh_base_link_0')
            rim = extent('/visuals')[1][2]
            transform = UsdGeom.Xformable(stage.GetPrimAtPath(TRAY))
            matrix = transform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            scale = np.linalg.norm(np.array(matrix)[:3, :3], axis=1)
            basket_frame(self.apple(), *self.pose(TRAY), floor, rim, scale)
            self.geometry = floor, rim, scale
        return basket_frame(self.apple(), *self.pose(TRAY), *self.geometry)

    def binding_diagnostics(self):
        import omnigibson as og
        position = self.sample()
        obj = og.sim.scene.object_registry('name', APPLE.rsplit('/', 1)[-1])
        contacts = sorted({str(body) for link in obj.links.values() for hit in link.contact_list()
                           for body in (hit.body0, hit.body1) if not str(body).startswith(APPLE+'/')})
        return dict(apple_position_m=position['position_m'], contacts=contacts,
                    velocity_m_s=position['linear_velocity_m_s'],
                    spin_rad_s=position['angular_velocity_rad_s'])

    def support(self):
        return self.skill._placement_observation(APPLE, TRAY)[1]

    def owner(self):
        registered = [name for name, a in self.agents.items() if APPLE in a.attached_prim_list]
        flagged = [name for name, a in self.agents.items() if getattr(a, '_t1_carry_joint', False)]
        joint = apple_constraint.joint_owner()
        if not registered and not flagged and joint is None:
            return None
        if (len(registered) != 1 or registered != flagged or
                joint is None or LINKS.get(registered[0]) != joint):
            return 'inconsistent'
        return registered[0]

    def invalidate(self):
        apple_constraint.invalidate(self.agents)

    def offset(self, name):
        p, q = self.pose(LINKS[name])
        return rotation(q).inv().apply(self.apple()-p)

    def reach(self, name, target):
        agent = self.agents[name]
        base, quat = agent.get_arm_base_position_orientation()
        rotation(quat)
        vector(agent.get_ee_position_orientation()[0])
        joints = np.asarray(agent.gripper.get_joint_positions(), dtype=float)
        if not joints.size or not np.isfinite(joints).all():
            raise ValueError('Gripper state unavailable')
        return float(np.linalg.norm(vector(base)-vector(target)))

    def target(self):
        import omnigibson as og
        basket = og.sim.scene.object_registry('name', POLICY['goal']['basket'])
        lower, upper = map(vector, basket.aabb)
        if np.any(lower >= upper):
            raise ValueError('Target basket bounds unavailable')
        return (lower+upper)*.5

    def sample(self):
        sample = rigid_sample(APPLE+'/base_link')
        if not sample['valid']:
            raise ValueError(sample['error'])
        return sample

    def goal(self, samples):
        import omnigibson as og
        env = SimpleNamespace(agents=self.agents.values(), scene=og.sim.scene)
        return goal_evidence(env, list(samples))
