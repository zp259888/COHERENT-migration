"""Single physical holder for the benchmark apple. Frames use live rigid poses."""
import numpy as np
from scipy.spatial.transform import Rotation

APPLE = '/World/apple_agveuv_0'
JOINT = '/World/T1AppleCarryJoint'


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
    offset = r.inv().apply(c-p)
    orient = (r.inv()*s).as_quat()
    joint = UsdPhysics.FixedJoint.Define(stage, JOINT)
    try:
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(parent)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(child)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, offset)))
        joint.CreateLocalRot0Attr(Gf.Quatf(float(orient[3]), Gf.Vec3f(*map(float, orient[:3]))))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.))
    except Exception:
        stage.RemovePrim(JOINT)
        raise


def unbind():
    import omnigibson as og
    if not og.sim.stage.RemovePrim(JOINT):
        raise RuntimeError('Could not remove apple carry joint')


def basket_contacts(agent, obj):
    supports = {agent.prim_path+'/basket', agent.prim_path+'/basket_container_link'}
    return sorted({str(body) for link in obj.links.values() for hit in link.contact_list()
                   for body in (hit.body0, hit.body1) if str(body) in supports})
