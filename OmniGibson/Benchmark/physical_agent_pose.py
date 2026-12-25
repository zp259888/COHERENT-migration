"""PhysX world poses, with no authored-USD fallback; Python 3.7+."""
import numpy as np


_ARM_LINKS = {
    '/World/aliengo_0': ('link00', 'gripperStator', 'gripperMover'),
    '/World/franka_0': ('panda_link0', 'panda_hand'),
}


class PoseUnavailable(ValueError):
    """No current measurement is usable. No pose may be substituted."""

    def __init__(self, reason, diagnostic):
        super().__init__(reason)
        self.reason = reason
        self.diagnostic = diagnostic


def read_body_pose(dc, handle, invalid_handle):
    if handle is None or handle == invalid_handle:
        raise ValueError('Live PhysX body handle unavailable')
    pose = dc.get_rigid_body_pose(handle)
    position, xyzw = np.asarray(pose.p, dtype=float), np.asarray(pose.r, dtype=float)
    if (position.shape != (3,) or xyzw.shape != (4,) or not np.isfinite(position).all()
            or not np.isfinite(xyzw).all() or abs(np.linalg.norm(xyzw)-1.) > .02):
        raise ValueError('Invalid live PhysX pose')
    return position.copy(), xyzw[[3, 0, 1, 2]].copy()


def read_robot_link(dc, robot_path, link_name, invalid_handle, *, anchor=None, reach_m=None,
                    reason='wrist_pose_unavailable', diagnostics=None):
    """Read a robot link by path with at most one immediate re-resolution.

    Isaac may return a finite identity transform for an expired body handle.
    The world origin is legitimate when reachable. A robot-relative bound
    screens the suspicious origin reading without relying on the scene.
    The anchor is a position or a lazy proprioceptive position reader.
    """
    if not isinstance(link_name, str) or link_name not in _ARM_LINKS.get(robot_path, ()):
        raise ValueError('Expected a robot link name')
    if anchor is not None and (reach_m is None or not np.isfinite(reach_m) or reach_m <= 0):
        raise ValueError('Invalid link reach limit')
    path = robot_path.rstrip('/') + '/' + link_name
    previous = (diagnostics or {}).get(link_name, {})
    record = dict(path=path, source='PhysX_dynamic_control/get_rigid_body', valid=False,
                  reads=previous.get('reads', 0)+1, attempts=[], retries=0,
                  total_retries=previous.get('total_retries', 0))
    if 'last_issue' in previous:
        record['last_issue'] = previous['last_issue']
    if diagnostics is not None:
        diagnostics[link_name] = record
    for attempt in range(2):
        if attempt:
            record['retries'] += 1
            record['total_retries'] += 1
        sample = dict(valid=False)
        record['attempts'].append(sample)
        issue = 'body_lookup_failed'
        try:
            handle = dc.get_rigid_body(path)
            if handle is None or handle == invalid_handle:
                raise ValueError('Invalid link handle')
            issue = 'invalid_body_pose'
            position, wxyz = read_body_pose(dc, handle, invalid_handle)
            sample.update(position_m=position.tolist(), orientation_wxyz=wxyz.tolist())
            if anchor is not None and np.linalg.norm(position) <= 1.e-8:
                issue = 'invalid_robot_anchor'
                origin = np.asarray(anchor() if callable(anchor) else anchor, dtype=float)
                if origin.shape != (3,) or not np.isfinite(origin).all():
                    raise ValueError('Invalid link reference')
                sample['anchor_distance_m'] = float(np.linalg.norm(position-origin))
                if sample['anchor_distance_m'] > reach_m:
                    issue = 'unreachable_origin'
                    raise ValueError('Origin outside link reach')
        except PoseUnavailable:
            # A dependent link already used up its own bounded read.
            sample['reason'] = 'invalid_robot_anchor'
            raise
        except (AttributeError, IndexError, KeyError, OverflowError, RuntimeError, TypeError, ValueError):
            sample['reason'] = issue
            record['last_issue'] = dict(sample, read=record['reads'])
            continue
        sample['valid'] = True
        record.update(sample)
        return position, wxyz
    record['reason'] = reason
    raise PoseUnavailable(reason, record)


def write_root_pose(dc, articulation, root, position, wxyz, transform, invalid_handle):
    if root is None or root == invalid_handle or articulation is None or articulation == invalid_handle:
        raise ValueError('Live PhysX articulation/root unavailable')
    position, wxyz = np.asarray(position, dtype=float), np.asarray(wxyz, dtype=float)
    if (position.shape != (3,) or wxyz.shape != (4,) or not np.isfinite(position).all()
            or not np.isfinite(wxyz).all() or abs(np.linalg.norm(wxyz)-1.) > .02):
        raise ValueError('Invalid commanded world pose')
    wxyz = wxyz/np.linalg.norm(wxyz)
    dc.wake_up_articulation(articulation)
    result = dc.set_rigid_body_pose(root, transform(position.tolist(), wxyz[[1, 2, 3, 0]].tolist()))
    if result is not None and not bool(result):
        raise RuntimeError('PhysX rejected articulation-root pose command')
    dc.set_rigid_body_linear_velocity(root, np.zeros(3))
    dc.set_rigid_body_angular_velocity(root, np.zeros(3))
