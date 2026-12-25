"""Observe both robots in the existing health window. Never step the simulator here."""
from copy import deepcopy

# Keep this module importable by the host without Isaac or SciPy.
from t4_touch import warm_finger_contacts, finger_contact_reader

_LINKS = {
    'aliengo_0': ('link00', 'gripperStator', ('gripperStator', 'gripperMover')),
    'franka_0': ('panda_link0', 'panda_hand', ('panda_leftfinger', 'panda_rightfinger')),
}


class ArmHealthError(RuntimeError):
    pass


def _forward(agent, base, base_q):
    import numpy as np
    from apple_approach import rotation
    solver = agent._ik_solver
    kinematics = solver.get_kinematics_solver()
    if agent.name == 'aliengo_0':
        # Same URDF, order, and measured joints as the unfold_align guard.
        from z1_joint_approach import ArmModel
        model = ArmModel(agent.urdf_path)
        joints = np.asarray(solver.get_joints_subset().get_joint_positions(), dtype=float)
        if (model.names != list(kinematics.get_joint_names()) or
                joints.shape != (6,) or not np.isfinite(joints).all()):
            raise ArmHealthError('invalid_z1_joints')
        local, attitude = model.pose(joints)
        frame = rotation(base_q)
        return base + frame.apply(local), frame * attitude
    # The measured Franka TCP includes the hand-to-right_gripper transform.
    kinematics.set_robot_base_pose(base, base_q)
    point, orientation = agent.get_ee_fk_position_orientation()
    return point, rotation(orientation)


def _refresh(agent, links):
    """Never dereference a potentially expired articulation handle for a pose."""
    from omni.isaac.dynamic_control import _dynamic_control as api
    dc = api.acquire_dynamic_control_interface()
    changes = {}
    for link in dict.fromkeys(links):
        path = agent.prim_path + '/' + link
        handle = dc.get_rigid_body(path)
        if handle is None or handle == api.INVALID_HANDLE:
            raise ArmHealthError('link_handle_unavailable: ' + path)
        cached = getattr(agent, '_links', {}).get(link)
        comparison = dict(path=path, path_handle=int(handle))
        if isinstance(cached, dict) and 'handle' in cached:
            comparison['cache_changed'] = cached['handle'] != handle
            cached['handle'] = handle
        # Only compare IDs. An unequal tree ID may already have expired.
        tree = getattr(agent, '_handle', None)
        if tree is not None and tree != api.INVALID_HANDLE:
            try:
                other = dc.find_articulation_body(tree, link)
                comparison.update(tree_handle=int(other), same_handle=other == handle)
            except (TypeError, ValueError, RuntimeError, AttributeError):
                comparison['tree_lookup_failed'] = True
        changes[link] = comparison
    return changes


class ArmHealth:
    def __init__(self, agents, checkpoint):
        self.agents = {a.name: a for a in agents if a.name in _LINKS}
        self.checkpoint = checkpoint
        self.data = dict(verified=False, samples=[], touch=[])
        self.readers = {}

    def save(self):
        self.data['runtime'] = {name: deepcopy(getattr(agent, 'arm_pose_diagnostics', {}))
                                for name, agent in self.agents.items()}
        self.checkpoint(self.data)

    def _sample(self, name, phase, step):
        import numpy as np
        from apple_approach import rotation
        base_link, wrist_link, fingers = _LINKS[name]
        agent = self.agents[name]
        robot = '/World/' + name
        row = dict(agent=name, phase=phase, step=step, valid=False,
                   wrist_path=robot+'/'+wrist_link, base_path=robot+'/'+base_link)
        self.data['samples'].append(row)
        if agent.prim_path != robot:
            raise ArmHealthError('invalid_robot_mount')
        if phase != 'before_touch':
            self.readers[name]()  # Check the binding, do not use contact as evidence.
        base, base_q = agent.get_arm_base_position_orientation()
        wrist, wrist_q = agent.get_ee_position_orientation()
        record = agent.arm_pose_diagnostics[wrist_link]
        reference = agent.arm_pose_diagnostics[base_link]
        if (not record['valid'] or not reference['valid'] or
                record['path'] != row['wrist_path'] or reference['path'] != row['base_path']):
            raise ArmHealthError('unverified_robot_link')
        row.update(source=record['source'], retries=record['retries'],
                   base_retries=reference['retries'], measured_m=np.asarray(wrist).tolist(),
                   handles=_refresh(agent, (base_link, wrist_link) + fingers))
        point, attitude = _forward(agent, base, base_q)
        distance = float(np.linalg.norm(point-wrist))
        angle = float((attitude.inv()*rotation(wrist_q)).magnitude())
        if not np.isfinite([distance, angle]).all():
            raise ArmHealthError('invalid_arm_fk')
        row.update(fk_m=np.asarray(point).tolist(), position_error_m=distance, angle_error_rad=angle)
        if distance > .015 or angle > .10:
            raise ArmHealthError('arm_model_pose_mismatch')
        row['valid'] = True

    def _check(self, phase, step):
        name = None
        try:
            for name, (_, _, fingers) in _LINKS.items():
                if phase == 'warm':
                    agent = self.agents[name]
                    self.data['touch'].append(warm_finger_contacts(agent))
                    self.readers[name] = finger_contact_reader(agent, fingers)
                else:
                    self._sample(name, phase, step)
        except Exception as exc:
            self.data.update(verified=False, failed_phase=phase, failed_agent=name,
                             error=str(exc) or type(exc).__name__)
            raise ArmHealthError(self.data['error']) from exc
        finally:
            self.save()

    def start(self):
        self._check('before_touch', 0)
        self._check('warm', 0)
        self._check('after_touch', 0)

    def after_step(self, step):
        if step == 1:
            self._check('after_step', step)
        if step == 120:
            if len(self.data['samples']) != 6 or self.data['samples'][-1]['phase'] != 'after_step':
                raise ArmHealthError('incomplete_arm_health')
            self._check('ready', step)
            self.data['verified'] = True
            self.save()
