"""Wrist RGB-D geometry for top grasps on observed horizontal supports.

Input is camera calibration, self telemetry, and the visual seed. We estimate
a visible footprint and height from the local support and foreground. No
object model, image colour prior, map pose or fixed target size is used.
During a lift a measured patch, not a predicted centre, must reappear near
the fingers and move relative to the observed support.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import ndimage
from scipy.spatial import cKDTree

from t4_localization import _vector


def box_pixels(box, extent):
    values = _vector(box, 4)
    lo, hi = values[:2]*extent, values[2:]*extent
    if np.any(values < 0) or np.any(values > 1) or np.any(hi-lo < 10):
        raise ValueError('invalid_box')
    return lo, hi


def _chroma(rgb):
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1.)


class View:
    def __init__(self, g, rgb):
        self.g = g
        self.eye = _vector(g['position_m'], 3)
        q = _vector(g['usd_wxyz'], 4)
        self.rot = Rotation.from_quat(q[[1,2,3,0]])
        self.depth, self.rgb = np.asarray(g['depth_m']), np.asarray(rgb)
        self.f = g['focal_px']
        if (g['source'] not in ('DepthLinear','DistanceToImagePlane')
                or abs(np.linalg.norm(q)-1.) > .001
                or type(self.f) not in (float,int) or not 1 < self.f < 10000
                or self.depth.ndim != 2 or self.depth.dtype.kind != 'f'
                or not 48 <= min(self.depth.shape) <= max(self.depth.shape) <= 4096
                or self.rgb.shape != self.depth.shape+(3,) or self.rgb.dtype != np.uint8):
            raise ValueError('invalid_rgbd')
        from t4_hand import check_mount
        if 'arm_chain_m' not in g or not g.get('camera_id'):
            raise ValueError('invalid_rgbd')
        check_mount(g)
        self.extent = np.array(self.depth.shape[::-1])-1
        self.principal = self.extent/2.
        self.scale = np.array([self.f,-self.f])
        self.tcp = _vector(g['tcp_m'],3)
        self.near = max(.015, .30*np.linalg.norm(self.tcp-self.eye))

    def project(self, world):
        p = self.rot.inv().apply(world-self.eye)
        if -p[2] <= self.near:
            raise ValueError('behind_camera')
        return self.principal + self.scale*p[:2]/(-p[2])

    def ray(self, pixel):
        return self.rot.apply(np.r_[(pixel-self.principal)/self.scale,-1.])

    def cloud(self, x, y):
        from t4_hand import self_mask
        z = self.depth[y,x]
        valid = np.isfinite(z) & (z > .01)
        rays = np.column_stack(((np.column_stack((x,y))-self.principal)/self.scale,-np.ones(len(z))))
        pts = self.eye + self.rot.apply(rays*np.where(valid,z,0.)[:,None])
        arm = np.zeros(len(z),dtype=bool)
        if np.any(valid):
            arm[valid] = self_mask(self.g, pts[valid])
        return z,pts,arm,valid

    def pixel_depth(self, pixel):
        x,y = np.rint(pixel).astype(int)
        if min(x,y,*(self.extent-[x,y])) < 3:
            raise ValueError('missing_seed')
        z = self.depth[y-2:y+3,x-2:x+3]
        v = z[np.isfinite(z) & (z > self.near)]
        if len(v)<16:
            raise ValueError('missing_seed')
        return float(np.median(v))

    def sample(self, low, high, resolution=280):
        stride = max(1,int(np.max(high-low)/resolution))
        x,y = np.meshgrid(*(np.arange(int(np.ceil(l)),int(h)+1,stride) for l,h in zip(low,high)))
        x,y = x.ravel(),y.ravel()
        z,pts,arm,valid = self.cloud(x,y)
        valid &= ~arm & (z > self.near)
        return pts, _chroma(self.rgb[y,x].astype(float)), np.column_stack((x,y)), valid, stride


def _support(points, top):
    """Robust local horizontal patch below the visual seed, in metric Z-up coordinates."""
    heights = points[:,2]
    heights = heights[heights < top-.006]
    if len(heights) < 30:
        raise ValueError('no_support')
    # A sliding window avoids bias from bin alignment or world origin.
    heights.sort()
    ends = np.searchsorted(heights, heights+.006, side='right')
    i = np.argmax(ends-np.arange(len(heights)))
    if ends[i]-i < max(24, .12*len(heights)):
        raise ValueError('no_support')
    floor = float(np.median(heights[i:ends[i]]))
    selected = points[np.abs(points[:,2]-floor) < .004,:2]
    if (len(selected) < 24 or
            np.linalg.svd(selected-selected.mean(0),compute_uv=False)[-1] < .006*np.sqrt(len(selected))):
        raise ValueError('weak_support')
    return floor


def localize(geometry, rgb, output):
    """Fit the visible component around the image seed against its own local floor."""
    view = View(geometry,rgb)
    lo,hi = box_pixels(output['object_box'],view.extent)
    lsrc,hsrc = box_pixels(output['source_box'],view.extent)
    pixel = _vector(output['object_xy'],2)*view.extent
    if (np.any(pixel <= np.maximum(lo,lsrc)) or np.any(pixel >= np.minimum(hi,hsrc))
            or np.any(lo <= 0) or np.any(hi >= view.extent)):
        raise ValueError('invalid_or_clipped_seed')
    depth = view.pixel_depth(pixel)
    tip = view.eye + depth*view.ray(pixel)
    width = hi-lo
    low,high = np.maximum(lsrc,lo-.7*width), np.minimum(hsrc,hi+.7*width)
    pts,col,uv,valid,stride = view.sample(low,high)
    rel = (uv-(lo+hi)/2.)/width
    ring = valid & (np.max(np.abs(rel),axis=1)>.52)
    floor = _support(pts[ring],tip[2])
    inner = np.linalg.norm((uv-pixel)/width,axis=1)
    seeds = valid & (inner < .10)
    if np.sum(seeds)<4:
        raise ValueError('no_color_sample')
    seed = np.median(col[seeds],axis=0)
    visible = (valid & (np.max(np.abs(rel),axis=1)<=.58)
               & (pts[:,2]>floor+.004) & (np.linalg.norm(col-seed,axis=1)<.165))
    # The selected support must belong to a single connected patch that
    # intersects the named pixel. Reject a tiny dot on an unrelated object.
    cols = int((int(high[0])-int(np.ceil(low[0])))//stride+1)
    labels,_ = ndimage.label(visible.reshape(-1,cols), np.ones((3,3)))
    labels = labels.ravel()
    idx = labels[np.argmin(inner)]
    if not idx:
        raise ValueError('missing_seed_surface')
    selected = labels == idx
    surface = pts[selected]
    if (len(surface) < max(28, .12*np.prod(width/stride))
            or np.any(np.ptp(uv[selected],axis=0)<.40*width)):
        raise ValueError('weak_object_surface')
    top = float(np.percentile(surface[:,2],99.))
    height = top-floor
    diameter = np.linalg.norm(width)*depth/view.f
    if not .006 < height < 1.8*diameter:
        raise ValueError('inconsistent_height')
    # Project a robust silhouette midpoint to half the observed object height.
    # At an oblique angle a partial silhouette can shift this estimate. The
    # seed, support, box and measured 3-D patch must all agree.
    bounds = np.percentile(uv[selected],[1.,99.],axis=0)
    midpoint = bounds.mean(axis=0)
    if np.max(np.abs((midpoint-pixel)/width)) > .30:
        raise ValueError('off_center_seed')
    ray = view.ray(midpoint)
    if ray[2] >= -.10:
        raise ValueError('support_edge_on')
    center_z = floor+.5*height
    center = view.eye + ray*((center_z-view.eye[2])/ray[2])
    span = float(np.max(np.ptp(np.percentile(surface[:,:2],[1.,99.],axis=0),axis=0)))
    if (span < .005 or np.linalg.norm(center-tip)>diameter or
            np.any(np.abs(center[:2]-np.median(surface[:,:2],axis=0))>.70*span)):
        raise ValueError('inconsistent_extent')
    return dict(center_m=center.tolist(), pixel_xy=pixel.tolist(), surface_depth_m=depth,
                source=geometry['source'], height_m=height, span_m=span, support_m=floor,
                chroma=np.median(col[selected],axis=0).tolist(), object_box=list(output['object_box']))



def _spread(points):
    return np.linalg.svd(points-points.mean(0),compute_uv=False)[1]/np.sqrt(len(points))


def _fit(samples, predicted, tolerance):
    """Match a broad 2-D patch. Pure point intersections and tiny fragments fail."""
    if len(samples)<24:
        return None
    distances, idx = cKDTree(samples).query(predicted)
    keep = distances < tolerance
    if keep.sum() < max(24,.48*len(predicted)) or len(np.unique(idx[keep])) < 24:
        return None
    measured = samples[idx[keep]]
    if _spread(measured) < .45*_spread(predicted):
        return None
    residual = measured-predicted[keep]
    return (float(np.median(distances)), np.median(residual,axis=0),
            int(keep.sum()), float(np.sqrt(np.mean(np.square(distances[keep])))))


def _measure(frames, fix, rows):
    from t4_handover import motion_verdict
    if not isinstance(frames,(list,tuple)) or len(frames) not in (3,4):
        raise ValueError('invalid_sequence')
    center = _vector(fix['center_m'],3)
    chroma = _vector(fix['chroma'],3)
    width, height, support = fix['span_m'],fix['height_m'],fix['support_m']
    if (not all(type(v) in (int,float) and np.isfinite(v) for v in (width,height,support))
            or width<=0 or height<=0 or abs(center[2]-support-.5*height)>.001
            or np.any(chroma<0) or np.any(chroma>1)):
        raise ValueError('invalid_input')
    steps=[frame['step'] for frame in frames]
    stamps=[frame['geometry']['frame_id'] for frame in frames]
    for serial in (steps,stamps):
        if (not all(type(i) is int and i>=0 for i in serial)
                or any(a>=b for a,b in zip(serial,serial[1:]))):
            raise ValueError('invalid_sequence')
    g0=frames[0]['geometry']
    tol = min(.012,max(.005,.15*max(width,height)))
    previous = None
    first_floor = None
    for i,frame in enumerate(frames):
        g=frame['geometry']
        if (not g.get('camera_id') or any(g[k]!=g0[k] for k in ('source','camera_id','focal_px'))
                or any(k in frame and frame[k]!=g[k] for k in ('camera_id','frame_id'))
                or np.shape(g['depth_m'])!=np.shape(g0['depth_m'])):
            raise ValueError('inconsistent_camera')
        view=View(g,frame['rgb'])
        if (previous is not None and np.array_equal(previous.depth,view.depth)
                and np.array_equal(previous.rgb,view.rgb)):
            # Equal observations during extra stability samples are legitimate.
            if i<3 or np.linalg.norm(view.eye-previous.eye)>.002:
                raise ValueError('stale_observation')
        previous=view
        pts,col,uv,valid,stride=view.sample(np.zeros(2),view.extent)
        planar=np.linalg.norm(pts[:,:2]-center[:2],axis=1)
        floor=pts[valid & (np.abs(pts[:,2]-support)<.006) & (planar<3.5*width)]
        if len(floor)<24 or _spread(floor)<.004:
            raise ValueError('missing_support')
        observed_floor=float(np.median(floor[:,2]))
        if first_floor is None:
            first_floor = observed_floor
        elif abs(observed_floor-first_floor)>.006:
            raise ValueError('missing_support')
        # Actual non-robot surface data near the previous object's chromaticity.
        target = valid & (np.linalg.norm(col-chroma,axis=1)<.18) & (pts[:,2]>support+.004)
        if not i:
            start=view
            if np.linalg.norm(view.tcp-center)>max(.025,.7*width):
                raise ValueError('inconsistent_pose')
            near = target & (planar < .65*width) & (pts[:,2] < support+1.2*height)
            base=pts[near]
            if (len(base)<24 or _spread(base)<.075*min(width,height)
                    or np.percentile(base[:,2],95)<support+.40*height):
                raise ValueError('no_initial_surface')
            # Downsample only for nearest-neighbour matching, uniformly in pixel order.
            base=base[::max(1,len(base)//3000)]
            local=view.rot.inv().apply(base-view.eye)
            origin=view.rot.inv().apply(center-view.eye)
            point, expect, count, rms=center,center,len(base),0.
        else:
            # A measured camera-to-TCP transform must stay rigid across the lift.
            if np.linalg.norm(view.rot.inv().apply(view.tcp-view.eye)
                    -start.rot.inv().apply(start.tcp-start.eye))>.004:
                raise ValueError('inconsistent_pose')
            expect = view.eye + view.rot.apply(origin)
            moving = _fit(pts[target], view.eye+view.rot.apply(local),tol)
            still = _fit(pts[target],base,tol)
            if not moving and not still:
                raise ValueError('missing_surface')
            if moving and still and np.linalg.norm(expect-center)>2*tol:
                # A tall flat side can overlap both predictions. Only prefer
                # one if it accounts for substantially more of the patch.
                if moving[2] > 1.35*still[2]:
                    still=None
                elif still[2] > 1.35*moving[2]:
                    moving=None
                else:
                    raise ValueError('ambiguous_surfaces')
            if moving and (not still or moving[0] < still[0]):
                _,offset,count,rms = moving
                point=expect+offset
            else:
                _,offset,count,rms = still
                point=center+offset
        rows.append(dict(step=steps[i], samples=count, table_z_m=round(observed_floor,6),
                         rise_m=round(float(point[2]-center[2]),6),
                         wrist_rise_m=round(float(expect[2]-center[2]),6),
                         drift_m=round(float(np.linalg.norm(point-expect)),6),
                         static_error_m=round(float(np.linalg.norm(point-center)),6),
                         rms_m=round(rms,6)))
    return motion_verdict(rows)


def evaluate(frames, localization):
    """Closure, mid-lift, lift end and optional final reinspection with the same wrist."""
    rows=[]
    skipped=None
    try:
        try:
            state,reason=_measure(frames,localization,rows)
        except ValueError as gap:
            # A new observation may replace one *unmeasurable* lift end.
            # Never discard a static/drop measurement or an ambiguous fit.
            # Keep the chronological baseline and independently re-fit all
            # three surfaces, including the true end of the stability window.
            if (str(gap) not in ('missing_support','missing_surface')
                    or len(frames)!=4 or len(rows)!=2):
                raise
            from t4_hand_review import moved_view
            if not moved_view(frames[2],frames[3]):
                raise
            travel = np.linalg.norm(np.subtract(frames[3]['geometry']['position_m'],
                                                frames[2]['geometry']['position_m']))
            recovered=[]
            state,reason=_measure([frames[0], frames[1], frames[3]], localization, recovered)
            # Preserve explicit evidence of a drop or a remaining target.
            if state not in ('succeeded','failed'):
                raise
            skipped=dict(step=frames[2]['step'], reason=str(gap), camera_travel_m=float(travel))
            rows=recovered
    except (ValueError,KeyError,TypeError,IndexError,AttributeError,OverflowError,
            FloatingPointError,np.linalg.LinAlgError) as exc:
        reason=str(exc)
        if reason not in ('invalid_rgbd','invalid_sequence','inconsistent_camera','missing_support',
                          'missing_surface','no_initial_surface','ambiguous_surfaces',
                          'stale_observation','inconsistent_pose'):
            reason='invalid_input'
        state='unknown'
    record=dict(state=state,reason=reason,measurements=rows)
    if skipped is not None:
        record['skipped']=skipped
    return record
