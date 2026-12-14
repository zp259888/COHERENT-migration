"""PhysX world poses, with no authored-USD fallback; Python 3.7+."""
import numpy as np


def read_body_pose(dc, handle, invalid_handle):
    if handle is None or handle == invalid_handle:
        raise ValueError('Live PhysX body handle unavailable')
    pose = dc.get_rigid_body_pose(handle)
    position, xyzw = np.asarray(pose.p, dtype=float), np.asarray(pose.r, dtype=float)
    if (position.shape != (3,) or xyzw.shape != (4,) or not np.isfinite(position).all()
            or not np.isfinite(xyzw).all() or abs(np.linalg.norm(xyzw)-1.) > .02):
        raise ValueError('Invalid live PhysX pose')
    return position.copy(), xyzw[[3, 0, 1, 2]].copy()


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
