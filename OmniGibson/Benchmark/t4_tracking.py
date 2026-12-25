"""Support-relative, same-patch RGB-D tracking from a moving wrist camera.

The anchor is the visible component at closure, associated to the last
successful image localization. Later observations compare the *same* rays
under moving and stationary hypotheses. Only observed surfaces contribute
measurements. A nearer occluder never counts as free space or as a match.
Inputs are limited to paired RGB-D, camera calibration, proprioception,
the visual fix and the sample clocks. No simulator or scene model imports.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from t4_handover import motion_verdict
from t4_localization import _vector
from t4_object_geometry import _chroma, _support, _spread
from t4_tracking_audit import valid_track


class _Image:
    def __init__(self, geometry, image):
        if not isinstance(geometry, dict):
            raise ValueError('invalid_rgbd')
        g = self.g = geometry
        self.rgb, self.depth = np.asarray(image), np.asarray(g.get('depth_m'))
        self.f = g.get('focal_px')
        if (self.depth.ndim != 2 or self.depth.dtype.kind != 'f'
                or not 48 <= min(self.depth.shape) <= max(self.depth.shape) <= 4096
                or self.rgb.shape != self.depth.shape+(3,) or self.rgb.dtype != np.uint8
                or type(self.f) not in (float,int) or not 1 < self.f < 10000
                or g.get('source') not in ('DepthLinear','DistanceToImagePlane')
                or type(g.get('camera_id')) is not str or not g['camera_id']):
            raise ValueError('invalid_rgbd')
        self.eye = _vector(g.get('position_m'),3)
        q = _vector(g.get('usd_wxyz'),4)
        if abs(np.linalg.norm(q)-1.) > .001:
            raise ValueError('invalid_rgbd')
        self.rot = Rotation.from_quat(q[[1,2,3,0]])
        self.extent = np.array(self.depth.shape[::-1])-1
        self.scale = np.array([self.f,-self.f])
        self.hand = 'hand_m' in g or g['camera_id'].endswith('franka_0')
        if self.hand:
            from t4_hand import check_mount
            if 'arm_chain_m' not in g:
                raise ValueError('invalid_rgbd')
            check_mount(g)

    def rays(self, uv):
        slopes=(uv-self.extent*.5)/self.scale
        return np.column_stack((slopes, -np.ones(len(slopes))))

    def sample(self, uv):
        x,y = uv.T
        d = self.depth[y,x]
        valid = np.isfinite(d) & (d > .01)
        pts = self.eye+self.rot.apply(self.rays(uv)*np.where(valid,d,0.)[:,None])
        if self.hand:
            from t4_hand import self_mask
            valid &= ~self_mask(self.g,pts)
        return pts,_chroma(self.rgb[y,x].astype(float)),valid

    def grid(self, step, low=(0,0), high=None):
        if high is None:
            high=self.extent
        y,x=np.mgrid[low[1]:high[1]+1:step,low[0]:high[0]+1:step]
        uv=np.column_stack((x.ravel(),y.ravel()))
        pts,c,valid=self.sample(uv)
        return uv,pts,c,valid,x.shape


def _component(mask, shape, at):
    lab,_=ndimage.label(mask.reshape(shape), np.ones((3,3)))
    labels=lab.ravel()
    if not labels[at]:
        raise ValueError('missing_seed_surface')
    return labels==labels[at]


def localize(geometry, rgb, xy):
    """Estimate the grasp centre from a pixel seed on a compact item.

    Recover the local support and connected silhouette instead of prescribing
    object size, colour, boundary box or shape. Assumes a visible Z-up support.
    """
    v=_Image(geometry,rgb)
    pixel=_vector(xy,2)*v.extent
    if np.any(pixel < 4) or np.any(v.extent-pixel < 4):
        raise ValueError('invalid_seed')
    x,y=np.rint(pixel).astype(int)
    patch=v.depth[y-2:y+3,x-2:x+3]
    samples=patch[np.isfinite(patch)&(patch>.01)]
    if len(samples)<16 or np.ptp(np.percentile(samples,[15,85]))>.015:
        raise ValueError('missing_seed')
    z=float(np.median(samples))
    tip=v.eye+v.rot.apply(v.rays(pixel[None,:])[0]*z)
    # A bounded image window around the observed seed, scaled by range.
    reach=int(np.ceil(min(.35*v.f,.24*v.f/z)))
    low,high=np.maximum([x-reach,y-reach],0),np.minimum([x+reach,y+reach],v.extent)
    step=max(1,int(reach/160))
    uv,points,color,valid,shape=v.grid(step,low,high)
    distance=np.linalg.norm(uv-pixel,axis=1)
    seeds=valid & (distance <= 3*step)
    if seeds.sum()<5:
        raise ValueError('missing_seed')
    base_color=np.median(color[seeds],axis=0)
    ring=valid & (distance>.18*reach) & (distance<reach)
    floor=_support(points[ring],tip[2])
    near=np.linalg.norm(points-tip,axis=1)<min(.25,.42*z)
    possible=valid & near & (points[:,2]>floor+.004) & (np.linalg.norm(color-base_color,axis=1)<.165)
    ids=np.flatnonzero(possible & seeds)
    if not len(ids):
        raise ValueError('missing_seed_surface')
    comp=_component(possible,shape,ids[np.argmin(distance[ids])])
    if comp.sum()<36 or _spread(points[comp])<.003:
        raise ValueError('weak_object_surface')
    pixels=uv[comp]
    bounds=np.percentile(pixels,[1,99],axis=0)
    size=bounds[1]-bounds[0]
    if (np.any(size<9) or np.any(bounds[0]<=low+step) or np.any(bounds[1]>=high-step)
            or np.any(np.abs(bounds.mean(axis=0)-pixel)>.37*size)
            or comp.sum()<.26*np.prod(size/step)):
        raise ValueError('incomplete_silhouette')
    surface=points[comp]
    height=float(np.percentile(surface[:,2],99)-floor)
    width=float(np.ptp(np.percentile(surface[:,:2],[1,99],axis=0),axis=0).max())
    if (not .006<height<1.8*np.linalg.norm(size)*z/v.f or width<.008
            or not .10<height/width<5.):
        raise ValueError('inconsistent_extent')
    # Perspective projection is approximately symmetric in angle about
    # a compact object's centroid. Average the limiting ray angles rather
    # than unprojecting the nearest surface as the desired tool centre.
    angles=np.arctan((bounds-v.extent*.5)/v.scale)
    ray=v.rot.apply(np.r_[np.tan(angles.mean(axis=0)),-1.])
    if ray[2]>=-.10:
        raise ValueError('support_edge_on')
    center=v.eye+ray*((floor+height*.5-v.eye[2])/ray[2])
    if np.linalg.norm(center[:2]-np.median(surface[:,:2],axis=0))>.80*width:
        raise ValueError('inconsistent_extent')
    # Reject an isolated colour patch on a larger solid or a seed behind
    # a foreground obstruction. The support must border this component.
    rim=ndimage.binary_dilation(comp.reshape(shape), iterations=max(2,int(size.min()/step*.15))).ravel()
    rim &= ~comp & valid
    if (rim.sum()<20 or (np.abs(points[rim,2]-floor)<.005).mean()<.40):
        raise ValueError('unconfirmed_support')
    return dict(center_m=center.tolist(),pixel_xy=pixel.tolist(),surface_depth_m=z,
                source=geometry['source'],height_m=height,span_m=width,support_m=floor,
                chroma=np.median(color[comp],axis=0).tolist(),
                object_box=(bounds/v.extent).ravel().tolist())


def _surface(frame, center, width, height, support, color, closure):
    """Require a measured support patch. Only closure creates a reference."""
    stride=max(1,int(frame.extent.max()/260))
    uv,p,c,ok,shape=frame.grid(stride)
    distance=np.linalg.norm(p[:,:2]-center[:2],axis=1)
    floor=p[ok & (np.abs(p[:,2]-support)<.006) & (distance<3.5*width)]
    if len(floor)<24 or _spread(floor)<.004:
        raise ValueError('missing_support')
    level=float(np.median(floor[:,2]))
    if not closure:
        return level,None
    # Trim attached, nearer robot material that extends beyond the
    # localized object region. The Panda uses the encoder mask as well.
    above=ok & (p[:,2]>support+.004)
    similar=np.linalg.norm(c-color,axis=1)<.15
    depth=frame.depth[uv[:,1],uv[:,0]].reshape(shape)
    finite=np.where(np.isfinite(depth),depth,0.)
    jump=ndimage.maximum_filter(finite,3)-ndimage.minimum_filter(finite,3)
    interior=jump.ravel()<np.clip(.27*width,.005,.018)
    lab,n=ndimage.label((above & similar & interior).reshape(shape),np.ones((3,3)))
    labels=lab.ravel()
    # An extended component may belong to a finger or to adjacent objects.
    # Treat non-separated components conservatively, irrespective of colour.
    outside=(distance>1.10*width) | (p[:,2]>support+1.45*height)
    blocked=np.bincount(labels[outside],minlength=n+1)>0
    blocked[0]=True
    near=(~blocked[labels]) & (distance<.70*width) & (p[:,2]<support+1.2*height)
    counts=np.bincount(labels[near],minlength=n+1)
    best=int(np.argmax(counts))
    if not best or counts[best]<24:
        raise ValueError('no_initial_surface')
    if counts.sum()-counts[best]>.50*counts[best]:
        raise ValueError('ambiguous_surfaces')
    use=np.flatnonzero(near & (labels==best))
    if (_spread(p[use])<.075*min(width,height)
            or np.percentile(p[use,2],95)<support+.40*height):
        raise ValueError('weak_object_patch')
    use=use[::max(1,int(np.ceil(len(use)/3000)))]
    return level,(p[use],c[use])


def _reproject(view, predicted, colors, tolerance):
    """Same surface, same membership, two projections. Lost points cannot vote."""
    local=view.rot.inv().apply(predicted-view.eye)
    z=-local[:,2]
    uv=view.extent*.5+local[:,:2]*view.scale/np.maximum(.01,z[:,None])
    ok=(z>.01) & (uv>=0).all(axis=1) & (uv<=view.extent).all(axis=1)
    pos=np.rint(np.clip(uv,0,view.extent)).astype(int)
    cloud,observed,valid=view.sample(pos)
    ok &= valid
    residual=view.depth[pos[:,1],pos[:,0]]-z
    match=ok & (np.abs(residual)<=tolerance) & (np.linalg.norm(observed-colors,axis=1)<.155)
    # Categories share the original K3 denominator. Invalid pixels and
    # self-masked rays are neither matches nor free-space contradictions.
    return dict(match=match, share=float(match.mean()),
                free=float((ok & (residual>tolerance)).mean()),
                hidden=float((ok & (residual< -tolerance)).mean()),
                observed=cloud, delta=cloud-predicted, pixels=pos)

def _measure(frames, fix, rows):
    center=_vector(fix['center_m'],3)
    color=_vector(fix['chroma'],3)
    width,height,support=fix['span_m'],fix['height_m'],fix['support_m']
    if (not all(type(v) in (int,float) and np.isfinite(v) for v in (width,height,support))
            or width<=0 or height<=0 or abs(center[2]-support-.5*height)>.001
            or np.any(color<0) or np.any(color>1)):
        raise ValueError('invalid_input')
    if not isinstance(frames,(list,tuple)) or len(frames) not in (3,4):
        raise ValueError('invalid_sequence')
    for series in ([f['step'] for f in frames],[f['geometry']['frame_id'] for f in frames]):
        if any(type(k) is not int or k<0 for k in series) or any(a>=b for a,b in zip(series,series[1:])):
            raise ValueError('invalid_sequence')
    previous=None
    g0=frames[0]['geometry']
    if fix.get('source')!=g0['source']:
        raise ValueError('inconsistent_camera')
    tolerance=float(np.clip(.085*min(width,height),.003,.007))
    for i,frame in enumerate(frames):
        g=frame['geometry']
        if (any(g[k]!=g0[k] for k in ('source','camera_id','focal_px'))
                or ('hand_m' in g)!=('hand_m' in g0)
                or any(k in frame and frame[k]!=g[k] for k in ('camera_id','frame_id'))
                or np.shape(g['depth_m'])!=np.shape(g0['depth_m'])):
            raise ValueError('inconsistent_camera')
        view=_Image(g,frame['rgb'])
        if (previous is not None and np.array_equal(view.depth,previous.depth)
                and np.array_equal(view.rgb,previous.rgb)
                and (i<3 or np.linalg.norm(view.eye-previous.eye)>.002)):
            raise ValueError('stale_observation')
        previous=view
        level,anchor=_surface(view,center,width,height,support,color,not i)
        if not i:
            if view.hand and np.linalg.norm(g['tcp_m']-center)>max(.025,.70*width):
                raise ValueError('inconsistent_pose')
            first_level=level
            base,colors=anchor
            local=view.rot.inv().apply(base-view.eye)
            origin=view.rot.inv().apply(center-view.eye)
            point=expect=center
            rms=free=hidden=0.
            count=len(base)
            held=still=1.
        else:
            if abs(level-first_level)>.006:
                raise ValueError('missing_support')
            expect=view.eye+view.rot.apply(origin)
            moving=_reproject(view,view.eye+view.rot.apply(local),colors,tolerance)
            fixed=_reproject(view,base,colors,tolerance)
            held,still,free,hidden=moving['share'],fixed['share'],fixed['free'],fixed['hidden']
            if max(held,still)<.50:
                raise ValueError('missing_surface')
            if abs(held-still)<.15:
                raise ValueError('ambiguous_surfaces')
            best=moving if held>still else fixed
            mask=best['match']
            count=int(mask.sum())
            if (count<24 or len(np.unique(best['pixels'][mask],axis=0))<24
                    or _spread(best['observed'][mask])<.40*_spread(base)):
                raise ValueError('weak_object_patch')
            # Estimate the residual displacement from actual observations.
            error=best['delta'][mask]
            rms=float(np.sqrt(np.mean(np.sum(error*error,axis=1))))
            if rms>.015:
                raise ValueError('weak_object_patch')
            point=(expect if held>still else center)+np.median(error,axis=0)
        rows.append(dict(step=frame['step'],samples=count,table_z_m=round(level,6),
                         rise_m=round(float(point[2]-center[2]),6),
                         wrist_rise_m=round(float(expect[2]-center[2]),6),
                         drift_m=round(float(np.linalg.norm(point-expect)),6),
                         static_error_m=round(float(np.linalg.norm(point-center)),6),
                         rms_m=round(rms,6),held_fraction=round(held,6),
                         static_fraction=round(still,6),free_fraction=round(free,6),
                         occluded_fraction=round(hidden,6)))
    return motion_verdict(rows)


def evaluate(frames, fix):
    """Return a replayable motion record for K3, K4, K5 and optional AFTER."""
    rows=[]
    skipped=None
    try:
        try:
            state,reason=_measure(frames,fix,rows)
        except ValueError as gap:
            if (str(gap) not in ('missing_surface','missing_support')
                    or len(rows)!=2 or len(frames)!=4):
                raise
            # Only an active, measurably different terminal view may fill
            # a missing K5. No ambiguous, dropped or static result is deleted.
            from t4_hand_review import moved_view
            if not moved_view(frames[2],frames[3]):
                raise
            recovered=[]
            state,reason=_measure([frames[0],frames[1],frames[3]],fix,recovered)
            if state not in ('succeeded','failed'):
                raise
            delta=np.subtract(frames[2]['geometry']['position_m'],frames[3]['geometry']['position_m'])
            skipped=dict(step=frames[2]['step'],reason=str(gap),
                         camera_travel_m=float(np.linalg.norm(delta)))
            rows=recovered
    except (ValueError, TypeError, KeyError, AttributeError, IndexError,
            ArithmeticError, np.linalg.LinAlgError) as exc:
        state='unknown'
        reason=str(exc)
        if reason not in ('invalid_rgbd','invalid_sequence','inconsistent_camera','missing_support',
                          'missing_surface','no_initial_surface','ambiguous_surfaces',
                          'weak_object_patch','stale_observation','inconsistent_pose'):
            reason='invalid_input'
    record=dict(state=state,reason=reason,measurements=rows)
    if skipped is not None:
        record['skipped']=skipped
    if state!='unknown' and not valid_track(record,[f['step'] for f in frames]):
        return dict(state='unknown',reason='invalid_input',measurements=[])
    return record

