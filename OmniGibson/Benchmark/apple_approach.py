"""Guarded, top-down Aliengo apple approach (metres, wxyz, Isaac Python 3.7)."""
import itertools

import numpy as np
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])


def limited_position(current, goal, limit):
    delta = goal - current
    return current + delta * min(1., limit / max(np.linalg.norm(delta), 1e-12))


def limited_orientation(current, goal):
    start = rotation(current)
    delta = (start.inv() * rotation(goal)).as_rotvec()
    increment = delta * min(1., .10 / max(np.linalg.norm(delta), 1e-12))
    return (start * Rotation.from_rotvec(increment)).as_quat()[[3, 0, 1, 2]]


def distal_center(points):
    # +X in the stator frame points down in the task's top-down pose.
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid finger collision geometry')
    depth = np.ptp(points[:, 0])
    if depth <= .001:
        raise ValueError('Degenerate finger collision geometry')
    band = points[points[:, 0] >= points[:, 0].max() - .15 * depth]
    return (band.min(axis=0) + band.max(axis=0)) / 2


def open_jaw_geometry(agent):
    """Estimate the open pinch centre from distal collision surfaces, once per pick."""
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    stator, stator_q = agent.get_ee_position_orientation()
    to_stator = rotation(stator_q).inv()
    tips, paths = [], []
    for name in agent.finger_link_names:
        body = stage.GetPrimAtPath(agent.prim_path + '/' + name)
        if not body.IsValid():
            raise ValueError('Missing finger body: ' + name)
        body_tf = np.asarray(cache.GetLocalToWorldTransform(body), dtype=float)
        scales = np.linalg.norm(body_tf[:3, :3], axis=1)
        live, live_q = agent._physics_link_pose(name)
        clouds = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            if prim.IsA(UsdGeom.Mesh):
                xyz = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            elif prim.IsA(UsdGeom.Boundable):
                extent = UsdGeom.Boundable(prim).GetExtentAttr().Get()
                if extent is None:
                    continue
                xyz = np.array(list(itertools.product(*zip(*extent))), dtype=float)
            else:
                continue
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
                continue
            # Gf matrices use row vectors. USD supplies only the fixed shape
            # transform inside this link; world poses come from live PhysX.
            rel = np.asarray(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(body_tf)
            local = (xyz @ rel[:3, :3] + rel[3, :3]) * scales
            clouds.append(local)
            paths.append(str(prim.GetPath()))
        if not clouds:
            raise ValueError('No enabled collision surface for ' + name)
        local_tip = distal_center(np.concatenate(clouds))
        tips.append(to_stator.apply(rotation(live_q).apply(local_tip) + live - stator))
    if len(tips) != 2:
        raise ValueError('Expected two finger collision surfaces')
    # The moving jaw rotates toward +X as it closes. Choose insertion depth
    # at the fixed pad, with lateral centring between the open pads.
    centre = np.mean(tips, axis=0)
    centre[0] = tips[0][0] - .01
    return centre, dict(distal_centres_stator_m=np.asarray(tips).tolist(),
                                       collision_shapes=paths)


class AppleApproach:
    """One retreat and reacquisition, all ticks charged to the enclosing runner."""
    def __init__(self, target, goal_q, wrist, wrist_q, offset, geometry):
        self.anchor = np.array(target, dtype=float)
        self.goal_q = np.array(goal_q, dtype=float)
        self.offset = np.asarray(offset, dtype=float)
        self.geometry = geometry
        self.attempt = 1
        self.trace = []
        self.tick_count = 0
        self.previous = None
        self.settled = 0
        self.raise_from(wrist, wrist_q)

    def raise_from(self, wrist, wrist_q):
        final = self.anchor - rotation(self.goal_q).apply(self.offset)
        self.high = np.array(wrist, dtype=float)
        self.high[2] = max(self.high[2], final[2] + .08)
        self.raise_q = np.array(wrist_q, dtype=float)
        self.phase = 'unfold_align'
        self.joint_plan = None

    def tick(self, position, wrist, wrist_q, evidence, command, unfold):
        self.tick_count += 1
        phase = self.phase
        drift = float(np.linalg.norm(position - self.anchor))
        info = dict(approach_version='v7', phase=phase, attempt=self.attempt, target_drift_m=drift,
                    reference_target_m=self.anchor.tolist(), grasp_evidence=evidence,
                    tcp_offset_stator_m=self.offset.tolist(), geometry=self.geometry,
                    tcp_world_m=(wrist + rotation(wrist_q).apply(self.offset)).tolist(),
                    approach_trace=self.trace)
        if not self.trace or self.trace[-1]['phase'] != phase:
            self.trace.append(dict(phase=phase, approach_tick=self.tick_count, apple=position.tolist(), wrist=wrist.tolist()))
        robot_pairs = evidence.get('robot_contact_pairs', [])
        if robot_pairs and 'first_robot_contact' not in self.geometry:
            self.geometry['first_robot_contact'] = dict(phase=phase, approach_tick=self.tick_count,
                                                       pairs=robot_pairs, apple=position.tolist())
        touching = evidence.get('touching_fingers', [])
        if touching and 'first_finger_contact' not in self.geometry:
            self.geometry['first_finger_contact'] = dict(phase=phase, pairs=evidence.get('contact_pairs'),
                                                        apple=position.tolist(), wrist=wrist.tolist())
        if phase not in ('retreat', 'settle') and drift > .025:
            self.trace.append(dict(phase='target_displaced', approach_tick=self.tick_count, apple=position.tolist(),
                                   drift_m=drift, contact_pairs=evidence.get('contact_pairs', [])))
            if self.attempt == 2:
                return True, False, dict(info, reason='target_displaced_again')
            self.attempt = 2
            self.high = wrist.copy()
            self.high[2] += .06
            self.raise_q = np.array(wrist_q)
            self.phase = phase = 'retreat'
            info['phase'], info['attempt'] = phase, self.attempt
        if phase == 'descend' and touching:
            tcp_gap = float(np.linalg.norm(np.asarray(info['tcp_world_m']) - position))
            info.update(contact_tcp_gap_m=tcp_gap)
            if tcp_gap > .055:
                return True, False, dict(info, reason='early_finger_contact_outside_grasp_region')
            return True, True, dict(info, transition='contact_triggered_close')
        if phase == 'settle':
            # Require a compact window; slow rolling cannot accumulate unbounded drift.
            if self.previous is None or np.linalg.norm(position - self.previous) > .002:
                self.previous, self.settled = position.copy(), 1
            else:
                self.settled += 1
            info['stable_frames'] = self.settled
            if self.settled >= 5:
                self.anchor = position.copy()
                self.raise_from(wrist, wrist_q)
            return False, False, info
        if phase == 'retreat':
            goal, orientation = self.high, self.raise_q
        else:
            goal = self.anchor - rotation(self.goal_q).apply(self.offset)
            orientation = self.goal_q
            if phase == 'unfold_align':
                goal[2] = self.high[2]
        pos_error = float(np.linalg.norm(wrist - goal))
        angle = float(np.linalg.norm((rotation(wrist_q).inv() * rotation(orientation)).as_rotvec()))
        info.update(wrist_goal_m=goal.tolist(), wrist_error_m=pos_error, angle_error_rad=angle)
        sent_endpoint = (phase != 'unfold_align' or self.joint_plan is None
                         or self.joint_plan.endpoint_sent)
        if pos_error <= .008 and angle <= .10 and sent_endpoint:
            if phase == 'descend':
                return True, True, info
            self.phase = {'unfold_align': 'descend', 'retreat': 'settle'}[phase]
        elif phase == 'unfold_align':
            done, ok, detail = unfold(goal, orientation)
            info.update(detail)
            if done and not ok:
                return True, False, info
        else:
            step = .008 if phase == 'descend' else .02
            cmd_pos = limited_position(wrist, goal, step)
            cmd_q = limited_orientation(wrist_q, orientation)
            info.update(commanded_wrist_m=cmd_pos.tolist(), commanded_wxyz=cmd_q.tolist())
            done, ok, detail = command(cmd_pos, cmd_q)
            if done and not ok:
                return True, False, dict(info, **detail)
        return False, False, info
