"""Optical checks on the visible K3 surface and its surrounding support.

The camera moves with the gripper. A retained feature should stay close to
its camera ray, while a feature left on the support should follow a static
world projection. Neither unchanged pixels nor changed background alone
establishes retention. This module never queries a scene or an object ID.
"""
import numpy as np

from t4_localization import _vector
from t4_tracking import _Image, _surface
from t4_relative_audit import MAX_FEATURES, verdict, valid_motion


def _project(view, points):
    local=view.rot.inv().apply(points-view.eye)
    z=-local[:,2]
    uv=view.extent*.5+local[:,:2]*view.scale/np.maximum(.01,z[:,None])
    return uv,(z>.01) & (uv>=0).all(axis=1) & (uv<=view.extent).all(axis=1)


def _norm(x):
    return np.linalg.norm(x,axis=1)


def _median(a):
    return round(float(np.median(a)),4) if len(a) else 0.


def _features(cv, base, gray, fix):
    center=_vector(fix['center_m'],3)
    color=_vector(fix['chroma'],3)
    size,height,floor=[fix[k] for k in ('span_m','height_m','support_m')]
    if (not all(type(x) in (int,float) and np.isfinite(x) for x in (size,height,floor))
            or min(size,height)<=0 or abs(center[2]-floor-height*.5)>.001
            or np.any(color<0) or np.any(color>1)):
        raise ValueError('invalid_input')
    level,(surface,_)=_surface(base,center,size,height,floor,color,True)
    # Recover a conservative dense mask from the same sampled patch used by
    # the geometric track. Exclude edges near the wrist, fingers and shadows.
    stride=max(1,int(base.extent.max()/260))
    uv,points,_,valid,_=base.grid(stride)
    near=_norm(points[:,:2]-center[:2]) < 4*size
    support=valid & near & (np.abs(points[:,2]-level) < .004)
    target=np.rint(_project(base,surface)[0]).astype(int)
    masks=[]
    for pixels in (target,uv[support]):
        mask=np.zeros(gray.shape,np.uint8)
        mask[pixels[:,1],pixels[:,0]]=255
        mask=cv.dilate(mask,np.ones((2*stride+1,)*2,np.uint8))
        masks.append(cv.erode(mask,np.ones((2*stride+9,)*2,np.uint8)))
    tracks=[]
    for i,mask in enumerate(masks):
        corners=cv.goodFeaturesToTrack(gray,MAX_FEATURES,.005,4.,mask=mask,blockSize=5)
        if corners is None:
            raise ValueError('missing_reference' if i else 'weak_texture')
        xy=corners.reshape(-1,2)
        p,c,ok=base.sample(np.rint(xy).astype(int))
        if i:
            ok &= np.abs(p[:,2]-level) < .004
        else:
            ok &= (p[:,2]>level+.004) & (_norm(c-color)<.15)
        tracks.append((xy[ok],p[ok],c[ok]))
    if len(tracks[0][0])<6:
        raise ValueError('weak_texture')
    if len(tracks[1][0])<8:
        raise ValueError('missing_reference')
    return tracks


def _flow(cv, first, last, src, seed=None):
    # For large parallax, also try the static projection as an initial guess.
    # Test its full forward/backward photometric and metric residuals. A
    # projected point alone supplies no evidence and never becomes a track.
    cfg=dict(winSize=(15,15),maxLevel=3,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,30,.01))
    flags=0 if seed is None else cv.OPTFLOW_USE_INITIAL_FLOW
    dst,found,err=cv.calcOpticalFlowPyrLK(first,last,src,seed,flags=flags,**cfg)
    reverse=None if seed is None else src.copy()
    back,returned,err2=cv.calcOpticalFlowPyrLK(last,first,dst,reverse,flags=flags,**cfg)
    good=((found[:,0]==1) & (returned[:,0]==1) & (err[:,0]<18) & (err2[:,0]<18)
          & (_norm(back-src)<1.) & np.isfinite(dst).all(axis=1))
    return dst,good


def _measure(cv, base, view, first, last, tracks, step):
    (xy,p,c),(bgxy,bgp,bgc)=tracks
    src=np.concatenate((xy,bgxy))
    world=np.concatenate((p,bgp))
    chroma=np.concatenate((c,bgc))
    expected,in_view=_project(view,world)
    static_seed=np.ascontiguousarray(np.clip(expected,0,view.extent),dtype=np.float32)
    static_seed[~in_view]=src[~in_view]
    moving=view.eye+view.rot.apply(base.rot.inv().apply(world-base.eye))
    separation=_norm(expected-src)
    n=len(xy)
    baseline=float(np.linalg.norm(view.eye-base.eye))
    row=dict(step=step,targets=n,background=len(bgxy),baseline_m=round(baseline,6),
             parallax_px=_median(separation[:n][in_view[:n]]))
    # Each feature has one vote. Competing valid correspondences mean the
    # association is ambiguous, as with repeated patterns or two lookalikes.
    follows=np.zeros(n,bool)
    still=np.zeros(n,bool)
    reference=np.zeros(len(bgxy),bool)
    tracked=np.zeros(n,bool)
    movement=np.zeros(len(src))
    reference_err=np.zeros(len(bgxy))
    for seed in (None,static_seed):
        dst,ok=_flow(cv,first,last,src,seed)
        ok &= (dst>=0).all(axis=1) & (dst<=view.extent).all(axis=1)
        pos=np.rint(np.clip(np.where(ok[:,None],dst,0),0,view.extent)).astype(int)
        measured,observed,valid=view.sample(pos)
        ok &= valid & (_norm(observed-chroma)<.135) & in_view & (separation>=4.)
        disp=_norm(dst-src)
        residual=_norm(dst-expected)
        static=ok & (residual<=2.5) & (_norm(measured-world)<.006)
        held=ok & (disp<=2.5) & (_norm(measured-moving)<.006)
        follows |= held[:n]
        still |= static[:n]
        tracked |= ok[:n]
        reference |= static[n:]
        keep=np.concatenate((static[:n]|held[:n],static[n:]))
        movement[keep]=disp[keep]
        reference_err[static[n:]]=residual[n:][static[n:]]
    row.update(held=int((follows & ~still).sum()),stationary=int((still & ~follows).sum()),
               tracked=int(tracked.sum()),reference=int(reference.sum()),
               target_px=_median(movement[:n][follows ^ still]),
               reference_px=_median(movement[n:][reference]),
               reference_error_px=_median(reference_err[reference]))
    return row


def measure_motion(frames, fix):
    """Replay K3→K4, K3→K5 and optionally K3→AFTER, with one common anchor."""
    steps=[]
    def unknown(reason):
        return dict(state='unknown',reason=reason,steps=steps,measurements=[])
    try:
        steps=[f['step'] for f in frames]
        ids=[f['geometry']['frame_id'] for f in frames]
        if len(frames) not in (3,4) or any(
                any(type(x) is not int or x<0 for x in order)
                or any(a>=b for a,b in zip(order,order[1:])) for order in (steps,ids)):
            return unknown('invalid_input')
        views=[_Image(f['geometry'],f['rgb']) for f in frames]
        base=views[0]
        if (fix['source']!=base.g['source'] or any(
                v.depth.shape!=base.depth.shape or v.hand!=base.hand or
                any(v.g[k]!=base.g[k] for k in ('source','camera_id','focal_px')) for v in views)
                or any(k in f and f[k]!=f['geometry'][k]
                       for f in frames for k in ('camera_id','frame_id'))):
            return unknown('invalid_input')
        if any(np.array_equal(v.rgb,old.rgb) for i,v in enumerate(views) for old in views[:i]):
            return unknown('stale_observation')
    except (AttributeError,KeyError,ValueError,TypeError,IndexError,ArithmeticError):
        return unknown('invalid_input')
    try:
        import cv2 as cv
        if not all(hasattr(cv,k) for k in ('calcOpticalFlowPyrLK','goodFeaturesToTrack')):
            return unknown('flow_unavailable')
    except (ImportError,OSError,AttributeError):
        return unknown('flow_unavailable')
    try:
        gray=[cv.cvtColor(v.rgb,cv.COLOR_RGB2GRAY) for v in views]
        tracks=_features(cv,base,gray[0],fix)
        # Detect on unmodified luminance. Track local contrast to suppress
        # low-frequency exposure and shadows cast by a moving wrist.
        band=[cv.addWeighted(im,2.,cv.GaussianBlur(im,(0,0),2.),-2.,128.) for im in gray]
        rows=[_measure(cv,base,v,band[0],band[i],tracks,steps[i])
              for i,v in enumerate(views[1:],1)]
        state,reason=verdict(rows)
        out=dict(state=state,reason=reason,steps=steps,measurements=rows)
        return out if valid_motion(out,steps) else unknown('invalid_input')
    except cv.error:
        return unknown('flow_unavailable')
    except (AttributeError,KeyError,ValueError,TypeError,IndexError,ArithmeticError) as exc:
        if str(exc) in ('weak_texture','missing_reference'):
            return unknown(str(exc))
        if str(exc) in ('missing_support','weak_object_patch','no_initial_surface','ambiguous_surfaces'):
            return unknown('missing_anchor')
        return unknown('invalid_input')
