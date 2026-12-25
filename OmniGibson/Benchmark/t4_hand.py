"""Panda wrist calibration and self-occlusion tests, using robot measurements only.

All transforms are metric.  hand_wxyz is the world pose of panda_hand, not
the Lula right_gripper frame, which has an extra half-turn about local Z.
No object, collision engine, semantic image or task/room data is queried.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from scipy.spatial.transform import Rotation

from t4_contract import FRANKA_AIM, FRANKA_MOUNTS, LEGACY_WRIST, LEGACY_AIM, VERSION, V28, V27, V26, V25, V24, PREVIOUS


_LEGACY = ContextVar('t4_replay_wrist_v23_v24', default=False)


@contextmanager
def replay_mount(version):
    """Use the exact optical calibration from a historical run, in this context only.

    Only offline tools enter this scope. A camera frame cannot request a profile.
    Always restore the current profile on exit, including after bad evidence.
    """
    legacy = version in (PREVIOUS,V24)
    if not legacy and version not in (VERSION,V28,V27,V26,V25):
        raise ValueError('unknown_wrist_calibration')
    token = _LEGACY.set(legacy)
    try:
        yield
    finally:
        _LEGACY.reset(token)


def _vector(seq, length):
    v = np.asarray(seq)
    if (v.shape != (length,) or v.dtype.kind not in 'iuf' or not np.isfinite(v).all()
            or any(isinstance(element, (bool, np.bool_)) for element in seq)):
        raise ValueError('invalid_hand_measurement')
    return v.astype(float)


def orientation(wxyz):
    q = _vector(wxyz, 4)
    if abs(np.linalg.norm(q)-1.) > .001:
        raise ValueError('invalid_hand_quaternion')
    return Rotation.from_quat(q[[1,2,3,0]])


def _jaws(values):
    jaw = _vector(values, 2)
    if not np.all((jaw >= -.002) & (jaw <= .042)):
        raise ValueError('invalid_jaw_measurement')
    return jaw


def hand_readings(agent, hand, wxyz):
    """Synchronous private kinematics. Keep the FK origin separate from the lens mount."""
    from t4_source_geometry import arm_chain
    wrist, attitude = _vector(hand, 3), orientation(wxyz)
    base, base_q = agent.get_arm_base_position_orientation()
    positions = _vector(agent.get_joint_positions(), 9)
    tcp, tcp_q = agent.get_ee_position_orientation()
    tcp = _vector(tcp, 3)
    chain = arm_chain(base, base_q, positions[:7], tcp)
    expected = attitude * Rotation.from_euler('z', np.pi)
    if (np.linalg.norm(wrist + attitude.apply([0.,0.,.100])-tcp) > .003
            or np.linalg.norm(wrist-chain[-2]) > .015
            or (expected.inv()*orientation(tcp_q)).magnitude() > .03):
        raise ValueError('inconsistent_franka_wrist_mount')
    return dict(hand_m=wrist.tolist(), hand_wxyz=_vector(wxyz, 4).tolist(),
                jaw_m=_jaws(positions[7:]).tolist(), tcp_m=tcp.tolist(),
                arm_chain_m=chain)


def hand_frame(geometry):
    wrist = _vector(geometry['hand_m'], 3)
    rotation = orientation(geometry['hand_wxyz'])
    tcp = _vector(geometry['tcp_m'], 3)
    if np.linalg.norm(tcp-wrist-rotation.apply([0.,0.,.100])) > .003:
        raise ValueError('invalid_hand_offset')
    return wrist, rotation, _jaws(geometry['jaw_m'])


def check_mount(geometry):
    """Recompute world extrinsics from this measurement, never a cached camera pose."""
    wrist, attitude, _ = hand_frame(geometry)
    offset, aim = ((LEGACY_WRIST, LEGACY_AIM) if _LEGACY.get() else
                   (FRANKA_MOUNTS['wrist'], FRANKA_AIM))
    lens = np.asarray(offset)
    forward = aim - lens
    forward /= np.linalg.norm(forward)
    left = np.cross([1., 0., 0.], forward)
    left /= np.linalg.norm(left)
    usd = np.column_stack((-left, np.cross(forward,left), -forward))
    cam = orientation(geometry['usd_wxyz'])
    if (np.linalg.norm(_vector(geometry['position_m'], 3)-wrist-attitude.apply(lens)) > 1.e-5
            or (cam.inv()*attitude*Rotation.from_matrix(usd)).magnitude() > 1.e-5):
        raise ValueError('wrist_extrinsics_mismatch')


def hand_volume(local, jaw, margin=.003):
    """Hand and pad envelopes in panda_hand coordinates, leaving the grasp aperture free.

    Isaac 2022.2 franka_description collision meshes. Palm extents about
    +/-32 mm X, +/-104 mm Y, [-26,66] mm Z. Two finger origins share
    Z=58.4 mm. Each pad projects *outward* in Y from its measured opening.
    This is a conservative surface veto, not an object segmentation source.
    """
    x, y, z = local.T
    px, py = np.abs(x), np.abs(y)
    palm = ((px <= .032+margin) & (py <= .104+margin)
            & (z >= -.026-margin) & (z <= .066+margin))
    flange = ((px**2 + y**2 <= (.060+margin)**2)
              & (z >= -.122-margin) & (z <= margin))
    depth = z - .0584
    outward = py - np.where(y >= 0, jaw[0], jaw[1])
    pads = ((px <= .011+margin) & (depth >= -margin) & (depth <= .054+margin)
            & (outward >= -margin) & (outward <= np.where(depth < .036, .027, .017)+margin))
    return palm | flange | pads


def self_mask(geometry, points):
    """Flag measured world points near robot material; no bridging the two fingertips."""
    world = np.asarray(points, dtype=float)
    if world.ndim == 0 or world.shape[-1] != 3:
        raise ValueError('invalid_point_cloud')
    if 'hand_m' not in geometry:  # legacy recordings and non-Panda arms
        return np.zeros(world.shape[:-1], dtype=bool)
    pos, rotation, jaw = hand_frame(geometry)
    xyz = world.reshape(-1,3)
    if not xyz.size:
        return np.zeros(world.shape[:-1], dtype=bool)
    local = rotation.inv().apply(xyz-pos)
    covered = hand_volume(local, jaw)
    if 'arm_chain_m' in geometry:
        chain = np.asarray(geometry['arm_chain_m'], dtype=float)
        if chain.shape != (10,3) or not np.isfinite(chain).all():
            raise ValueError('invalid_arm_chain')
        # The final two virtual segments terminate at the TCP. A capsule
        # there would mark everything held between the fingers as robot.
        for start, end in zip(chain[:7], chain[1:8]):
            delta = end-start
            if np.dot(delta,delta) < 1.e-10:
                continue
            diff = xyz-start
            u = np.clip(np.sum(diff*delta, axis=1)/np.dot(delta,delta), 0., 1.)
            covered |= np.sum((diff-u[:,None]*delta)**2, axis=1) < .085**2
    return covered.reshape(world.shape[:-1])
