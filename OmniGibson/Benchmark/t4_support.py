"""Reappearance of an original support patch, measured from wrist RGB-D alone.

A positive observation is local evidence of newly visible support. It cannot
identify the retained object, grant transport, or prove an air gap. The
reference frame is the calibrated robot frame. A moving support needs an
independent visual registration; a flat, unmarked plane is underconstrained.
The validator is also used on standard-library-only audit hosts.
"""
import math

_FRACTIONS = ('before_fraction', 'after_fraction', 'revealed_fraction',
              'valid_fraction', 'reference_fraction', 'static_fraction')
_METRICS = _FRACTIONS + ('normal_delta_deg', 'offset_m', 'texture_correlation')
_UNAVAILABLE = ('missing_frame', 'invalid_input', 'stale_observation',
                'inconsistent_camera', 'missing_plane', 'insufficient_baseline')
_CORE_SIZE = sum(x*x+y*y <= 400 for x in range(-20,21) for y in range(-20,21))


def unavailable(steps, reason='missing_frame'):
    return dict(state='unknown', reason=reason, steps=list(steps), samples=0,
                **{key: 0. for key in _METRICS})


def _decision(m):
    if m['normal_delta_deg'] > 4. or m['offset_m'] > .004:
        return 'unknown', 'plane_moved'
    if m['reference_fraction'] < .5 or m['texture_correlation'] < .65:
        return 'unknown', 'unregistered_support'
    if m['static_fraction'] > .20:
        return 'unknown', 'static_patch'
    if m['valid_fraction'] < .60 or m['samples'] < 24:
        return 'unknown', 'insufficient_coverage'
    if (m['revealed_fraction'] < .20 or
            m['after_fraction']-m['before_fraction'] < .15):
        return 'unknown', 'no_clear_change'
    return 'exposed', 'support_revealed'


def valid_support(record, steps):
    try:
        if (type(record) is not dict or set(record) != set(_METRICS+('state','reason','steps','samples'))
                or type(record['steps']) is not list or not isinstance(steps,(tuple,list))
                or len(steps)!=2 or record['steps']!=list(steps)
                or any(x is not None and (type(x) is not int or x<0) for x in list(steps)+record['steps'])
                or type(record['samples']) is not int or not 0<=record['samples']<=_CORE_SIZE
                or any(type(record[k]) not in (int,float) or not math.isfinite(record[k]) for k in _METRICS)
                or not all(0<=record[k]<=1 for k in _FRACTIONS)
                or not -1<=record['texture_correlation']<=1
                or not 0<=record['normal_delta_deg']<=180 or record['offset_m']<0
                or record['samples']>round(_CORE_SIZE*record['revealed_fraction'])
                or record['revealed_fraction']>min(record['after_fraction'],record['valid_fraction'])
                or record['revealed_fraction']+record['before_fraction']>1.000001):
            return False
        if None in steps:
            return record == unavailable(steps)
        if steps[1]<=steps[0]:
            return False
        if record['reason'] in _UNAVAILABLE:
            return record == unavailable(steps,record['reason'])
        return (record['state'],record['reason']) == _decision(record)
    except (TypeError, KeyError, ArithmeticError, ValueError):
        return False


def matches_support(actual, recomputed):
    if not isinstance(actual,dict) or not valid_support(actual,actual.get('steps')):
        return False
    if not valid_support(recomputed,actual['steps']):
        return False
    return (all(actual[k]==recomputed[k] for k in ('state','reason'))
            and abs(actual['samples']-recomputed['samples'])<=1
            and all(abs(actual[k]-recomputed[k])<=(1.e-5 if k=='offset_m' else .002)
                    for k in _METRICS))


def support_plane(view, fix):
    """Fit z = ax + by + c to a robust, scale-relative neighborhood.

    As with wrist localization, assume a Z-up world. A local plane is only
    accepted near the visual fix, with inliers spanning two dimensions.
    The slope and intercept are fitted independently in every exposure.
    """
    import numpy as np
    center=np.asarray(fix['center_m'],dtype=float)
    level=float(fix['support_m'])
    width=float(fix['span_m'])
    if (center.shape!=(3,) or not np.isfinite(center).all() or
            not np.isfinite([width,level]).all() or width<=0):
        raise ValueError('invalid_input')
    origin=np.array([center[0],center[1],level])
    tol=float(np.clip(.075*width,.002,.006))
    _,world,_,ok,_=view.grid(max(1,int(view.extent.max()/180)))
    delta=world-origin
    radius=np.linalg.norm(delta[:,:2],axis=1)/width
    mask=ok & (radius>=.68) & (radius<=1.85) & (np.abs(delta[:,2])<=.60*width)
    points=delta[mask]
    if len(points)<48:
        raise ValueError('missing_plane')
    # Use deterministic trimmed fits. Restrict cost on high resolution rigs.
    points=points[::max(1,int(math.ceil(len(points)/4096.)))]
    x,y,z=points.T
    design=np.column_stack((x,y,np.ones(len(x))))
    coef=np.zeros(3)
    for limit in (.55*width,.18*width,2*tol,tol):
        residual=np.abs(z-design.dot(coef))
        keep=residual<=max(tol,min(limit,np.percentile(residual,70)))
        if keep.mean()<.42 or keep.sum()<32:
            raise ValueError('missing_plane')
        coef,_,rank,_=np.linalg.lstsq(design[keep],z[keep],rcond=None)
        if rank!=3:
            raise ValueError('missing_plane')
    support=points[np.abs(z-design.dot(coef))<=tol]
    if (len(support)<.48*len(points) or abs(coef[2])>tol or
            np.linalg.norm(coef[:2])>.58 or
            np.linalg.eigvalsh(np.cov(support[:,:2].T))[0]<(.17*width)**2):
        raise ValueError('missing_plane')
    normal=np.array([-coef[0],-coef[1],1.])
    normal/=np.linalg.norm(normal)
    origin[2]+=coef[2]
    return origin,normal,tol


def support_grid(plane,width):
    """Return the central disk and outer registration ring on the fitted plane."""
    import numpy as np
    center,n,_=plane
    x=np.cross([0.,1.,0.],n)
    x/=np.linalg.norm(x)
    y=np.cross(n,x)
    b,a=np.mgrid[-30:31,-30:31]
    r2=a*a+b*b
    delta=(a[:,:,None]*x+b[:,:,None]*y)*width/20.
    return (center+.35*delta[r2<=20**2], center+delta[(r2>=12**2)&(r2<30**2)])


def _on_rays(view,points,plane):
    """Project the same metric locations and read their actual nearest surface."""
    import numpy as np
    from t4_inspection import _project
    xy,visible=_project(view,points,np.zeros(3))
    uv=np.rint(np.clip(xy,0,view.extent)).astype(int)
    cloud,colors,valid=view.sample(uv)
    valid &= visible
    signed=(cloud-plane[0]).dot(plane[1])
    surface=valid & (np.abs(signed)<=plane[2])
    return uv,valid,cloud,colors,signed,surface


def _registration(v0,v1,ring,plane):
    """Check co-visible, calibrated support against its original appearance.

    A same-height patch alone cannot rule out a different or moving carrier.
    No motion field, search for a best shift, or simulator pose is used.
    """
    import numpy as np
    a,*_,s0=_on_rays(v0,ring,plane)
    b,*_,s1=_on_rays(v1,ring,plane)
    common=s0&s1
    share=float(common.sum()/max(1,s0.sum()))
    if (common.mean()<.14 or min(len(np.unique(uv[common],axis=0)) for uv in (a,b))<48):
        return share,0.
    def light(view,uv):
        gray=view.rgb[uv[common,1],uv[common,0]].mean(axis=1)
        # Trim sparse highlights. A uniform support has no lateral reference.
        return np.clip(gray,*np.percentile(gray,[5,95]))
    first,last=light(v0,a),light(v1,b)
    if min(first.std(),last.std())<4.:
        return share,0.
    return share,float(np.clip(np.corrcoef(first,last)[0,1],-1.,1.))


def assess(anchor,end,fix):
    """Evaluate K3 and one latest frame, never consult subsequent observations."""
    steps=[f.get('step') if isinstance(f,dict) else None for f in (anchor,end)]
    if None in steps:
        return unavailable(steps)
    try:
        import numpy as np
        from t4_tracking import _Image, _reproject
        first,last=anchor['geometry'],end['geometry']
        if (steps[1]<=steps[0] or last['frame_id']<=first['frame_id'] or
                (np.array_equal(anchor['rgb'],end['rgb']) and
                 np.array_equal(first['depth_m'],last['depth_m']))):
            return unavailable(steps,'stale_observation')
        if (any(first[k]!=last[k] for k in ('camera_id','focal_px','source')) or
                np.shape(first['depth_m'])!=np.shape(last['depth_m']) or
                fix['source']!=first['source']):
            return unavailable(steps,'inconsistent_camera')
        v0,v1=_Image(first,anchor['rgb']),_Image(last,end['rgb'])
        width,height=float(fix['span_m']),float(fix['height_m'])
        if not np.isfinite([width,height]).all() or min(width,height)<=0:
            raise ValueError('invalid_input')
        if np.linalg.norm(v0.eye-v1.eye)<max(.006,.10*width):
            return unavailable(steps,'insufficient_baseline')
        plane=support_plane(v0,fix)
        destination=support_plane(v1,fix)
        core,ring=support_grid(plane,width)
        match,corr=_registration(v0,v1,ring,plane)
        uv0,ok0,cloud,colors,z0,before=_on_rays(v0,core,plane)
        uv1,ok1,_,_,_,after=_on_rays(v1,core,plane)
        # Only a ray previously blocked by the tracked object can be newly
        # exposed. Invalid depth, a far hole or a closer obstacle earns zero.
        target=(ok0 & (z0>1.5*plane[2]) & (z0<1.3*height)
                & (np.linalg.norm(colors-fix['chroma'],axis=1)<.16)
                & (np.linalg.norm((cloud-plane[0])-z0[:,None]*plane[1],axis=1)<.70*width))
        revealed=target & after
        stationary=0.
        if target.any():
            stationary=_reproject(v1,cloud[target],colors[target],plane[2])['share']
        def six(x):
            return round(float(x),6)
        sample_count=min(len(np.unique(uv[revealed],axis=0)) for uv in (uv0,uv1))
        m=dict(steps=steps,samples=sample_count,
               before_fraction=six(before.mean()),after_fraction=six(after.mean()),
               revealed_fraction=six(revealed.mean()),valid_fraction=six((ok0&ok1).mean()),
               reference_fraction=six(match),static_fraction=six(stationary),
               normal_delta_deg=six(np.degrees(np.arccos(np.clip(plane[1].dot(destination[1]),-1.,1.)))),
               offset_m=six(abs(plane[0][2]-destination[0][2])),
               texture_correlation=six(corr))
        state,reason=_decision(m)
        m.update(state=state,reason=reason)
        if valid_support(m,steps):
            return m
    except ImportError:
        return unavailable(steps,'invalid_input')
    except (ArithmeticError, KeyError, TypeError, ValueError, IndexError, AttributeError, RuntimeError,
            np.linalg.LinAlgError) as exc:
        if str(exc)=='missing_plane':
            return unavailable(steps,'missing_plane')
    return unavailable(steps,'invalid_input')
