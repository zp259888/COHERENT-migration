"""Rank small wrist translations by parallax and source visibility.

The latest wrist depth and a fitted support plane supply references.
This is a ranking heuristic only. It cannot issue an action, declare that
a volume is free, or substitute for measured post-motion evidence.
"""
import numpy as np


def flow_capability():
    """Probe LK in-process. An installed cv2 wheel may lack its video module."""
    try:
        import cv2 as cv
    except (ImportError, OSError, AttributeError):
        return dict(available=False,reason='flow_unavailable')
    try:
        patch=np.zeros((48,48),np.uint8)
        patch[14:32,14:32]=200
        corners=cv.goodFeaturesToTrack(patch,8,.01,3)
        if corners is not None:
            dest,ok,_=cv.calcOpticalFlowPyrLK(patch,np.roll(patch,2,axis=1),corners,None)
            if (dest is not None and ok.all() and
                    np.max(np.abs(dest-corners-[2.,0.]))<.2):
                return dict(available=True,opencv=str(cv.__version__),reason='lk_verified')
    except (cv.error,TypeError,ValueError,AttributeError):
        pass
    return dict(available=False,reason='lk_check_failed')


def _project(view, points, delta):
    q = view.rot.inv().apply(points - (view.eye + delta))
    xy = view.extent*.5 + q[:, :2]*view.scale / np.maximum(.01, -q[:, 2:])
    visible = (-q[:, 2] > .01) & (xy >= 6).all(axis=1) & (xy <= view.extent-6).all(axis=1)
    return xy, visible


def _footprint(fix):
    """Probe the original support at a scale inferred before closure.

    The disk samples a region of interest, not a contour or object model.
    Both localizers express the observed support level in the Z-up frame.
    """
    center = np.asarray(fix['center_m'], dtype=float)
    width = float(fix['span_m'])
    level = float(fix['support_m'])
    if (center.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite([width, level]).all() or width <= 0):
        raise ValueError('invalid_visual_fix')
    x, y = np.mgrid[-10:11, -10:11]
    disk = x*x + y*y <= 100
    offsets = np.column_stack((x[disk], y[disk])) * (width/20.)
    return np.column_stack((offsets + center[:2], np.full(len(offsets), level)))


def _coverage(view, area, delta, level):
    # At this short baseline, even a few pixels can change which candidate
    # exposes the source. Use native resolution for the footprint itself.
    xy,visible = _project(view,area,delta)
    uv = np.clip(np.rint(xy),0,view.extent).astype(int)
    world,_,ok = view.sample(uv)
    return np.mean(visible & ok & (np.abs(world[:,2]-level)<.006))


def _candidates(view, up, straight):
    """All transverse components stay within the same 4 mm proposal bound."""
    along=view.rot.apply([1.,0.,0.])
    along-=up*np.dot(up,along)
    if np.linalg.norm(along)<.1:
        along=np.cross(up,view.rot.apply([0.,1.,0.]))
    along/=np.linalg.norm(along)
    across=np.cross(up,along)
    return [straight+.004*side for side in (along,-along,across,-across)]


def _texture_moves(view,level,straight,candidates):
    """Old calibration-only callers supply a level without a target extent."""
    uv,world,_,ok,_=view.grid(5,low=(2,2),high=view.extent-2)
    x,y=uv.T
    gray=view.rgb.astype(np.float32).mean(axis=2)
    contrast=np.abs(gray[y,x-2]-gray[y,x+2])+np.abs(gray[y-2,x]-gray[y+2,x])
    keep=ok & (np.abs(world[:,2]-level)<.006) & (contrast>=8.)
    if keep.sum()<24:
        return [straight]
    def score(delta):
        xy,visible=_project(view,world[keep],delta)
        shift=np.linalg.norm(xy-uv[keep],axis=1)
        return np.mean(np.where(visible,np.minimum(shift,32.),0.))
    best=max(candidates,key=score)
    return [best,straight] if score(best)>score(straight)+1. else [straight]


def _rank(view,fix,straight,candidates):
    """Rank predicted visibility; no predicted pixel becomes an observation."""
    from t4_support import support_plane, support_grid
    plane=support_plane(view,fix)
    width=fix['span_m']
    height=fix.get('height_m',2.*(fix['center_m'][2]-fix['support_m']))
    if not np.isfinite(height) or height<=0 or not view.rgb.any():
        return [straight]
    core,ring=support_grid(plane,width)
    # A retained target is nearly stationary in the camera frame. Score
    # candidate rays against *measured* foreground occlusion, including pads.
    # Also preserve visibility of the original target region if left behind.
    target=core+np.array([0.,0.,.5*height])
    samples=np.concatenate((core,ring,target))
    count=len(core)

    def visibility(delta):
        xy,visible=_project(view,samples,delta)
        uv=np.rint(np.clip(xy,0,view.extent)).astype(int)
        world,_,valid=view.sample(uv)
        clear=visible & valid & (np.abs((world-plane[0]).dot(plane[1]))<=plane[2])
        return clear[:count],clear[count:-count],visible[-count:],xy[count:-count]

    old,ref,_,pixels=visibility(np.zeros(3))
    if ref.sum()<48:
        return [straight]
    # Scale perspective gain by the apparent diameter of the support patch.
    diameter=max(8.,view.f*width/np.linalg.norm(plane[0]-view.eye))

    def score(delta):
        current,ring_visible,target_visible,uv=visibility(delta)
        common=ref & ring_visible
        parallax=np.linalg.norm(pixels[common]-uv[common],axis=1)/diameter
        # Count disappearing references against the view. Unknown depth,
        # points outside the sensor and projected fingertips add no coverage.
        context=(common.sum()+np.minimum(parallax,1.).sum())/ref.sum()
        coverage=current.mean()
        gain=(current & ~old).mean()
        return coverage, target_visible.mean(), 2.*coverage+gain+.5*context

    coverage,retention,reference=score(straight)
    ranked=[]
    for delta in candidates:
        area,target_view,value=score(delta)
        if area>=coverage and target_view>=retention and value>reference+.015:
            ranked.append((value,delta))
    ranked.sort(key=lambda entry:-entry[0])
    return [d for _,d in ranked[:2]]+[straight]


def inspection_moves(geometry, up, stroke, context=None):
    """Rank only bounded proposals. Physical checks stay with each arm."""
    up=np.asarray(up,dtype=float)
    straight=up*stroke
    if context is not None:
        from t4_tracking import _Image
        try:
            rgb,fix=context
            view=_Image(geometry,rgb)
            candidates=_candidates(view,up,straight)
            if isinstance(fix,dict):
                return _rank(view,fix,straight,candidates)
            return _texture_moves(view,fix,straight,candidates)
        except (ArithmeticError,IndexError,ValueError,TypeError,KeyError,np.linalg.LinAlgError):
            pass
    return [straight]
