"""Short-lived wrist observations for choosing a search direction.

The grid represents sampled external *surfaces*, not a map of free space.
Source and target cues are points on visible surfaces, never grasp centres.
Only the current image and paired depth can authorize a new pick.
"""
import math

_CELL_M = .050
_NX, _NY = 16, 12
_POSE = ('position_m','usd_wxyz','tcp_m','frame_id','camera_id')


def _vector(v, n):
    return (isinstance(v, (list,tuple)) and len(v)==n and
            all(type(x) in (float,int) and math.isfinite(x) for x in v))


def _pose_ok(s):
    return (type(s.get('camera_id')) is str and bool(s['camera_id']) and
            type(s.get('frame_id')) is int and s['frame_id'] >= 0 and
            _vector(s.get('position_m'),3) and _vector(s.get('tcp_m'),3) and
            _vector(s.get('usd_wxyz'),4) and abs(sum(x*x for x in s['usd_wxyz'])-1.) <= .003)


def valid_summary(s, geometry):
    """Host validation requires only the standard library and a sensor stamp."""
    if type(s) is not dict or not isinstance(geometry,dict):
        return False
    fields = set(_POSE) | {'source_m','target_m','coverage','self_fraction','valid_fraction'}
    try:
        if (set(s) != fields or not _pose_ok(s) or
                any(s[k]!=geometry.get(k) for k in _POSE)):
            return False
        if not all(type(s[k]) in (float,int) and 0. <= s[k] <= 1.
                   for k in ('self_fraction','valid_fraction')):
            return False
        if s['self_fraction'] > s['valid_fraction']:
            return False
        cells = s['coverage']
        if not (type(cells) is list and len(cells) <= _NX*_NY and
                all(type(c) is list and len(c)==3 and all(type(x) is int for x in c)
                    for c in cells) and len(set(tuple(c) for c in cells))==len(cells)
                and cells==sorted(cells)):
            return False
        # Only the reachable neighbourhood of this wrist is stored.
        if any(sum(((x+.5)*_CELL_M-p)**2 for x,p in zip(cell,s['tcp_m']))>1.30**2
               for cell in cells):
            return False
        for key in ('source_m','target_m'):
            point = s[key]
            if point is not None and (not _vector(point,3) or
                    sum((a-b)**2 for a,b in zip(point,s['tcp_m'])) > 1.251**2):
                return False
        if s['valid_fraction']==0. and (cells or s['source_m'] or s['target_m']):
            return False
        return s['target_m'] is None or s['source_m'] is not None
    except (TypeError,ValueError,OverflowError):
        return False


def novel_view(memory, summary):
    """Check the whole search history for pose revisits or a stale frame.

    Independent checks of RGB-D change and consecutive step bounds are
    applied by the caller. A fresh pose alone is never a positive sighting.
    """
    try:
        return all(prev['camera_id']==summary['camera_id'] and
                   prev['frame_id']<summary['frame_id'] and all(
                       sum((a-b)**2 for a,b in zip(prev[key],summary[key]))>=distance**2
                       for key,distance in (('position_m',.040),('tcp_m',.050)))
                   for prev in memory)
    except (KeyError,TypeError,ValueError,OverflowError):
        return False


def _samples(view, low, high, nx, ny):
    import numpy as np
    x,y = np.meshgrid(np.linspace(low[0],high[0],nx).round().astype(int),
                      np.linspace(low[1],high[1],ny).round().astype(int))
    z,world,arm,valid = view.cloud(x.ravel(), y.ravel())
    valid &= z < 100.
    keep = valid & ~arm & (z > view.near) & (np.linalg.norm(world-view.tcp,axis=1) <= 1.25)
    return world[keep],float(valid.mean()),float((valid & arm).mean())


def _cue(points):
    import numpy as np
    # Return the actual depth sample nearest to the median. Never synthesize
    # a 3-D point inside a void between two unrelated surface patches.
    errors = np.linalg.norm(points-np.median(points,axis=0),axis=1)
    return points[np.argmin(errors)].round(5).tolist()


def _cues(view, out):
    import numpy as np
    from t4_object_geometry import box_pixels
    from t4_source import validate_source, source_state
    if not out or not validate_source(out) or out['source_container']!='source' or not out['source_box']:
        return None,None
    low,high = box_pixels(out['source_box'],view.extent)
    inset = .1*(high-low)
    region,_,_ = _samples(view,low+inset,high-inset,13,13)
    if len(region)<40:
        return None,None
    src = _cue(region)
    if source_state(out)!='succeeded':
        return src,None
    seed = np.rint(view.extent*out['object_xy'])
    if np.any(seed<3) or np.any(seed>view.extent-3):
        return src,None
    patch,_,_ = _samples(view,seed-2,seed+2,5,5)
    if len(patch)<18 or np.max(np.linalg.norm(patch-np.median(patch,axis=0),axis=1))>.025:
        return src,None
    return src,_cue(patch)


def summarize(geometry, rgb, output):
    """Measure one view. Malformed semantic results may contribute coverage
    only. Missing depth, invalid arm calibration or an inconsistent frame
    leave no usable scene evidence. Invalid clocks and poses are rejected.
    """
    import numpy as np
    from t4_object_geometry import View
    if not isinstance(geometry,dict) or not _pose_ok(geometry):
        raise ValueError('invalid_view_pose')
    record = {k:(list(geometry[k]) if k in _POSE[:3] else geometry[k]) for k in _POSE}
    record.update(coverage=[], self_fraction=0., valid_fraction=0., source_m=None,target_m=None)
    try:
        view = View(geometry,rgb)
        chain = np.asarray(geometry['arm_chain_m'],dtype=float)
        if chain.shape!=(10,3) or not np.isfinite(chain).all():
            return record
        points,valid,arm = _samples(view, .025*view.extent,.975*view.extent,_NX,_NY)
        cells = np.unique(np.floor(points/_CELL_M).astype(int),axis=0)
        record.update(coverage=cells.tolist(), valid_fraction=round(valid,6),
                      self_fraction=round(arm,6))
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError):
        return record
    try:
        record['source_m'],record['target_m'] = _cues(view,output)
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError):
        pass
    return record


def search_candidates(memory, geometry, up, side, stroke):
    """Rank safe-sized translations by new coverage, parallax and likely
    visibility of recent external cues. The caller checks depth, IK and
    the swept path before any candidate is issued. No world query or RGB
    oracle. A small pitch can expose the region above or below the
    current field of view. Every direction retains a no-turn fallback.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    from t4_hand import hand_frame, hand_volume, orientation
    if (not isinstance(memory,(tuple,list)) or not memory or
            not valid_summary(memory[-1],geometry) or
            not all(valid_summary(m,m) and novel_view(memory[:i],m) for i,m in enumerate(memory))):
        raise ValueError('inconsistent_view_history')
    current = memory[-1]
    if current['valid_fraction']<.55 or not current['coverage']:
        raise ValueError('insufficient_view_coverage')
    hand,rot,jaw = hand_frame(geometry)
    lens = np.asarray(current['position_m'])
    cam = orientation(current['usd_wxyz'])
    forward = cam.apply([0.,0.,-1.])
    h,w = geometry['depth_m'].shape
    focal = float(geometry['focal_px'])
    # The base vertical and instantaneous jaw opening define a local basis.
    transverse = np.cross(up,side)
    if len(memory)==1:
        dirs = [.85*up + sign*.52*side for sign in (1.,-1.)] + [up]
        dirs += [.85*up + sign*.52*transverse for sign in (1.,-1.)]
    else:
        # After backing off, explore width, not a staircase of ever higher
        # retreats. Stay at the same height or rise slightly; never descend.
        dirs = []
        for theta in np.arange(8)*np.pi/4.:
            lateral = side*math.cos(theta)+transverse*math.sin(theta)
            dirs.append(.98*lateral+.18*up)
        dirs += [side,-side,transverse,-transverse]
    eyes = np.array([m['position_m'] for m in memory])
    tcps = np.array([m['tcp_m'] for m in memory])
    seen = {tuple(c) for m in memory for c in m['coverage']}
    footprint = (np.array(current['coverage'])+.5)*_CELL_M
    # Recent points guide visibility only. If unavailable, sample new
    # patches in the wrist neighbourhood using the measured footprint.
    cues = [m['target_m'] or m['source_m'] for m in memory[-2:]
            if m['target_m'] or m['source_m']]

    tcp = tcps[-1]
    first = orientation(memory[0]['usd_wxyz'])
    axis = cam.apply([1.,0.,0.])

    def visibility(p,goal,turn):
        # Transform the potential scene point into the *current* rigid
        # hand frame, avoiding any dependence on a named object pose.
        stationary = tcp + turn.inv().apply(np.subtract(p,goal))
        v = cam.inv().apply(stationary-lens)
        if -v[2] <= .01:
            return 0.
        radius = np.max(np.abs(v[:2]*focal/v[2])/[.5*w,.5*h])
        if radius>=1.:
            return 0.
        ray = np.linspace(lens,stationary,61)
        if hand_volume(rot.inv().apply(ray-hand),jaw).any():
            return 0.
        return float(1.-.65*radius)

    choices, tilted = [], []
    previous = [orientation(m['usd_wxyz']) for m in memory]
    pitches = (0.,) if len(memory)==1 else (0.,math.radians(4.),math.radians(-4.))
    for direction in dirs:
        delta = direction*stroke
        goal = tcps[-1]+delta
        offset = goal-tcps[0]
        elevation = offset.dot(up)
        if np.linalg.norm(offset)>.205 or not -.002 <= elevation <= .17:
            continue
        for angle in pitches:
            turn = Rotation.from_rotvec(axis*angle)
            eye = goal + turn.apply(lens-tcp)
            nearest = min(np.linalg.norm(eyes-eye,axis=1).min(),
                          np.linalg.norm(tcps-goal,axis=1).min())
            view = turn*cam
            if (nearest < .070 or np.linalg.norm(eye-lens)>.138 or
                    (first.inv()*view).magnitude()>.100):
                continue
            shifted = np.floor((goal+turn.apply(footprint-tcp))/_CELL_M).astype(int)
            gain = sum(tuple(cell) not in seen for cell in shifted)/len(footprint)
            parallax = min(1.,float(np.linalg.norm(np.cross(eye-lens,forward))/stroke))
            cue = sum(visibility(p,goal,turn) for p in cues)/max(1,len(cues))
            fresh = min(1.,min((v.inv()*view).magnitude() for v in previous)/.07)
            score = .50*gain + .27*parallax + .23*min(1.,nearest/stroke) + .90*cue + .16*fresh
            options = tilted if angle else choices
            options.append((delta,dict(score=round(float(score),6),pitch_rad=angle,
                         predicted_new_fraction=round(gain,6),cue_visibility=round(cue,6),
                         prior_separation_m=round(float(nearest),6),
                         origin_distance_m=round(float(np.linalg.norm(offset)),6))))
    # Keep scoring cheap and bound the number of swept trajectories.
    key = lambda c:-c[1]['score']
    return sorted(choices+sorted(tilted,key=key)[:4],key=key)

