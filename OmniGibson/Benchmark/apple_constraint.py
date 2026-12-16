"""Single physical holder for the benchmark apple. Frames use live rigid poses."""
import numpy as np
from scipy.spatial.transform import Rotation

APPLE = '/World/apple_agveuv_0'
JOINT = '/World/T1AppleCarryJoint'


TRAY = '/World/quadrotor_0/basket'


def effective_scale(stage, path):
    """World metres per authored axis, excluding pose. Reject skew and reflection."""
    from pxr import Usd, UsdGeom
    if abs(float(UsdGeom.GetStageMetersPerUnit(stage))-1.) > 1.e-6:
        raise ValueError('Apple constraint requires metre stage')
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    basis = np.asarray(xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)[:3,:3]
    lengths = np.linalg.norm(basis, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < 1.e-8):
        raise ValueError('Invalid joint scale')
    axes = basis/lengths[:, None]
    if np.linalg.det(axes) <= 0. or not np.allclose(axes @ axes.T, np.eye(3), atol=1.e-5):
        raise ValueError('Unsupported mirrored or sheared joint frame')
    return lengths


def tray_frames(p, r, c, s, child_scale):
    """Coincident anchors at tray origin. No translation or rotation on scaled tray.

    p,r and c,s come from current rigid bodies. Only the local anchor authored
    on the apple needs conversion from metres to unscaled USD coordinates.
    """
    scale = np.asarray(child_scale, dtype=float)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0.):
        raise ValueError('Invalid apple frame scale')
    local = s.inv().apply(p-c)/scale
    orient = (s.inv()*r).as_quat()
    if not np.isfinite(local).all():
        raise ValueError('Invalid tray joint anchor')
    return (np.zeros(3), np.array([0.,0.,0.,1.])), (local, orient)


def bind(parent):
    from omni.isaac.dynamic_control import _dynamic_control as dc_api
    import omnigibson as og
    from pxr import Gf, Sdf, UsdPhysics
    from physical_agent_pose import read_body_pose

    stage = og.sim.stage
    if stage.GetPrimAtPath(JOINT).IsValid():
        raise ValueError('Apple already has a physical holder')
    child = APPLE+'/base_link'
    dc = dc_api.acquire_dynamic_control_interface()
    def pose(path):
        p, q = read_body_pose(dc, dc.get_rigid_body(path), dc_api.INVALID_HANDLE)
        return p, Rotation.from_quat(q[[1,2,3,0]])
    p, r = pose(parent)
    c, s = pose(child)
    diagnostic = None
    if parent == TRAY:
        scale = effective_scale(stage, child)
        (p0, q0), (p1, q1) = tray_frames(p, r, c, s, scale)
        diagnostic = dict(mode='basket_origin', apple_scale=scale.tolist(),
                          tray_anchor=p0.tolist(), apple_anchor=p1.tolist(),
                          apple_anchor_xyzw=q1.tolist(), relative_m=r.inv().apply(c-p).tolist())
    else:
        # The previously verified arm grips retain their original frames.
        p0, q0 = r.inv().apply(c-p), (r.inv()*s).as_quat()
        p1, q1 = np.zeros(3), np.array([0.,0.,0.,1.])
    def quat(q):
        return Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3])))
    joint = UsdPhysics.FixedJoint.Define(stage, JOINT)
    try:
        if parent == TRAY:
            enabled = joint.CreateJointEnabledAttr(False)
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(parent)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(child)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, p0)))
        joint.CreateLocalRot0Attr(quat(q0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*map(float, p1)))
        joint.CreateLocalRot1Attr(quat(q1))
        if parent == TRAY and not enabled.Set(True):
            raise RuntimeError('Could not activate completed tray joint')
        return diagnostic
    except Exception:
        stage.RemovePrim(JOINT)
        raise


def joint_owner():
    """Read actual USD relationships, never infer ownership from a Python flag."""
    import omnigibson as og
    prim = og.sim.stage.GetPrimAtPath(JOINT)
    if not prim.IsValid():
        return None
    enabled = prim.GetAttribute("physics:jointEnabled")
    if enabled and enabled.Get() is False:
        return "disabled"
    parent, child = ([str(t) for t in prim.GetRelationship("physics:body"+str(i)).GetTargets()]
                     for i in (0, 1))
    if child != [APPLE+"/base_link"] or len(parent) != 1 or prim.GetTypeName() != "PhysicsFixedJoint":
        return "malformed"
    return parent[0]


def unbind(parent=None):
    import omnigibson as og
    owner = joint_owner()
    if owner is None:
        return
    if parent is not None and parent != owner:
        raise ValueError("Refusing to detach another holder")
    if not og.sim.stage.RemovePrim(JOINT):
        raise RuntimeError("Could not remove apple carry joint")


def invalidate(agents):
    """Release on slip, corrupt registration or an explicitly injected drop."""
    unbind()
    for agent in agents.values():
        if APPLE in agent.attached_prim_list or getattr(agent, "_t1_carry_joint", False):
            agent.attached_prim_path = None
            agent.attached_prim_list = []
            agent._t1_carry_joint = False


def basket_contacts(agent, obj):
    supports = {agent.prim_path+'/basket', agent.prim_path+'/basket_container_link'}
    return sorted({str(body) for link in obj.links.values() for hit in link.contact_list()
                   for body in (hit.body0, hit.body1) if str(body) in supports})
