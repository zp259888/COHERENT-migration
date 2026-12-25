"""Bounded K3-anchored wrist tracking for both manipulators.

Only images, depth, calibration, gripper readings and an issued command clock
are used here. The runner owns physics and decides whether a motion is safe.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from feedback_protocol import plain
from t4_contract import digest, require, readings
from t4_fusion import resolve, round_gate
from t4_hand_review import moved_view
from t4_temporal import different, _location


PRIMARY = ['k3','k4','k5']


def _region(anchor,fix):
    """Project the *visual* fix once at closure. Held surfaces stay near this ray."""
    g = anchor['geometry']
    h,w = anchor['rgb'].shape[:2]
    q = Rotation.from_quat(np.roll(g['usd_wxyz'],-1))
    x,y,z = q.inv().apply(np.subtract(fix['center_m'],g['position_m']))
    require(z < -.01,'Unprojectable wrist target')
    scale = float(g['focal_px'])/-z
    u,v = (w-1)*.5+x*scale,(h-1)*.5-y*scale
    radius = float(np.clip(scale*max(fix['height_m'],fix['span_m'])*.72,8.,min(w,h)*.43))
    y,x = np.ogrid[0:h:3,0:w:3]
    rr = ((x-u)**2+(y-v)**2)/radius**2
    return rr <= 1., (rr>1.) & (rr<=9.)


def _quality(f,anchor,end,masks,fix):
    """Measure independently visible data before testing motion hypotheses."""
    roi,context = masks
    depth = f['geometry']['depth_m'][::3,::3]
    good = np.isfinite(depth)&(depth>.01)&(depth<100.)
    raw = f['rgb'][::3,::3].astype(float)
    rgb = raw/np.maximum(1.,raw.sum(axis=2,keepdims=True))
    consistent = np.linalg.norm(rgb-fix['chroma'],axis=2)<.18
    def fraction(area,condition):
        return np.count_nonzero(area & condition)/max(1,np.count_nonzero(area))
    def delta(g):
        z = g['geometry']['depth_m'][::3,::3]
        both = good & np.isfinite(z) & (z>.01) & (z<100.)
        diff = np.abs(np.where(both,depth,0.)-np.where(both,z,0.))
        return fraction(context,both & (diff>.004))
    return dict(valid=round(fraction(roi,good),5),
                visible=round(fraction(roi,good & consistent),5),
                context_change=round(min(delta(anchor),delta(end)),5))


def select(window,end,fix):
    history,_ = window.select(None)
    anchor = window.k3
    if anchor is None or end is None or not different(anchor,end):
        return history,{}
    start = _location(anchor)
    direction = _location(end)-start
    length = float(np.linalg.norm(direction))
    if not np.isfinite(length) or length<.010:
        return history,{}
    masks = _region(anchor,fix)
    options = []
    for f in window.rising:
        if not anchor['step']<f['step']<end['step']:
            continue
        p = float((_location(f)-start).dot(direction)/length**2)
        if not (.10<=p<=.90 and different(anchor,f) and different(f,end)):
            continue
        quality = _quality(f,anchor,end,masks,fix)
        if quality['valid']<.25:
            continue
        # Prefer wide temporal baselines with usable local depth, a visible
        # foreground patch and independent change in the surrounding support.
        score = (.55*(1.-2.*abs(p-.5))+.15*quality['valid']+
                 .15*min(1.,quality['visible']*4.)+.15*quality['context_change'])
        options.append((score,p,f,dict(quality,fraction=round(p,6))))
    if not options:
        return history,{}
    options.sort(key=lambda item:-item[0])
    _,p,mid,metrics=options[0]
    history.update(k4=mid,k5=end)
    quality={'k4':metrics}
    # An optional independent witness can veto the primary trajectory. It
    # never replaces its middle or creates a synthetic second VLM request.
    for _,s,f,other in options[1:]:
        if (abs(s-p)>=.17 and .19<=s<=.81 and abs(s-p)*length>=.006
                and different(mid,f)):
            history['k4b']=f
            quality['k4b']=other
            break
    # Preserve the rest of the bounded lift stream locally, including quiet
    # and partially occluded frames. They are never sent as extra VLM calls.
    chosen = {f['step'] for f in history.values()}
    extra = [f for f in window.rising if anchor['step']<f['step']<end['step']
             and f['step'] not in chosen]
    history.update(('kl{:02d}'.format(i),f) for i,f in enumerate(extra))
    return history,quality


def primary_roles(frames):
    """Select real context across closure without changing the motion anchors."""
    for key in ('k2', 'k1'):
        before = frames.get(key)
        if (before and before['step'] < frames['k3']['step'] and
                all(different(before, frames[k]) for k in ('k3', 'k5'))):
            return [key, 'k3', 'k5']
    return list(PRIMARY)


def supplemental_roles(frames,fix):
    end = frames.get('after')
    if not moved_view(frames['k5'], end):
        return []
    base = [frames[k] for k in PRIMARY]
    if not all(different(f,end) for f in base):
        return []
    masks = _region(base[0],fix)
    q = _quality(end,base[-1],base[-1],masks,fix)
    if q['valid']<.25 or q['context_change']<.01:
        return []
    # VLM can see preclosure context. The geometric reference stays K3.
    for key in ('k2','k1'):
        if key in frames and all(different(frames[key],f) for f in base+[end]):
            return [key,'k4','after']
    return ['k3','k4','after']


def measure(frames,fix,note):
    from t4_tracking import evaluate
    from t4_tracking_audit import valid_track
    try:
        result = plain(evaluate(frames,fix))
        require(valid_track(result,[f['step'] for f in frames]),'Unverifiable track')
        digest(result)
        return result
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,np.linalg.LinAlgError) as exc:
        note('geometry',exc)
        return dict(state='unknown',reason='invalid_geometry')


def relative(frames,fix,note):
    """Bind optical flow to the same chronological RGB-D samples as the track."""
    steps=[f['step'] for f in frames]
    try:
        from t4_relative_audit import valid_motion
        from t4_relative_motion import measure_motion
        record=plain(measure_motion(frames,fix))
        require(valid_motion(record,steps),'Invalid relative motion measurement')
        digest(record)
        return record
    except Exception as exc:
        note('relative_motion',exc)
        # Never turn an unavailable sensor computation into positive evidence.
        return dict(state='unknown',reason='flow_unavailable',steps=steps,measurements=[])


def stable_view(frames):
    """Check two independent sensor intervals on the existing camera.

    Quiet pixels only establish image quality. They never clear a motor fault.
    """
    from t4_acceptance import steady
    if len(frames)!=3 or any(f is None for f in frames):
        return False
    rows=[dict(step=f['step'],position_m=f['geometry']['position_m'],
               usd_wxyz=f['geometry']['usd_wxyz']) for f in frames]
    if not steady(rows,frames[-1]['step']):
        return False
    last=frames[-1]
    ids=[f['geometry']['frame_id'] for f in frames]
    if not ids[0]<ids[1]<ids[2]:
        return False
    for old in frames[:-1]:
        a,b=old['geometry'],last['geometry']
        if a['camera_id']!=b['camera_id'] or a['frame_id']>=b['frame_id']:
            return False
        u,v=(g['depth_m'][::4,::4] for g in (a,b))
        valid=np.isfinite(u)&np.isfinite(v)&(u>.01)&(v>.01)&(u<100.)&(v<100.)
        if valid.mean()<.3 or np.mean(np.abs(u[valid]-v[valid])>.006)>.12:
            return False
        x,y=(f['rgb'][::4,::4].astype(np.int16) for f in (old,last))
        if np.mean(np.abs(x-y).max(axis=2)>24)>.12:
            return False
    return True


class WristCycle:
    """One command, one initial decision, at most one measured change of view."""
    def __init__(self):
        self.first = self.lift_frame = self.endpoint = self.aux = None
        self.inspect = self.ready = False
        self.quality = {}
        self.poses = []
        self.inspection_samples=[]
        self.diagnostic=None
        self.capture_only=False
        self.skip = 'insufficient_motion'

    def close_lift(self,e,frame):
        self.lift_frame=frame
        g=frame['geometry']
        self.lift=(readings(e.active['agent'],g['jaw_m']) if 'jaw_m' in g else e._gripper())

    def sample_hold(self,e,step):
        # Keep the actual hold window separate from the rising trajectory.
        self.endpoint=e._acquire('hold',step,'planner',True)
        e.wrist.samples+=1
        if self.endpoint is None:
            e.wrist.missing+=1
            self.poses=[]
            return
        g=self.endpoint['geometry']
        self.poses=(self.poses+[dict(step=step,position_m=list(g['position_m']),
                                     usd_wxyz=list(g['usd_wxyz']))])[-3:]

    def inspect_sample(self,e,step,update):
        """Keep the last two quiet pre-terminal frames and any safe still.

        On an unresolved velocity discrepancy the last exposure MUST precede
        failure cleanup. Its result is for diagnostics only.
        """
        if step<=self.endpoint['step'] or not self.inspect:
            return
        if update.get('status')=='blocked':
            if (update.get('reason')=='observation_velocity_disagreement'
                    and update.get('capture_candidate') is True
                    and update.get('pose_stable_steps',0)>=3):
                self.capture_only=True
                self.diagnostic=e._acquire('diagnostic',step,'planner',True)
            return
        if update.get('pose_stable_steps',0)<1:
            self.inspection_samples=[]
            return
        frame=e._acquire('settle',step,'planner',True)
        e.wrist.samples+=1
        if frame is None:
            e.wrist.missing+=1
            self.inspection_samples=[]
        else:
            self.inspection_samples=(self.inspection_samples+[frame])[-2:]

    def _ask(self,e,end,ref):
        from t4_vlm import validate_temporal_output
        try:
            result=e._observe(sequence=([e.accepted_rgb,self.base[0]['rgb'],end['rgb']],
                                        [self.pre,self.refs['k3'],ref]))
            require(validate_temporal_output(result,visible=True),'Invalid wrist answer')
            return result
        except Exception as exc:
            e._note('model',exc)
            return dict(visual='unknown',scope='skill_outcome',reason='model_error')

    def preview(self,e,step):
        """Called exactly at completion, never at lift_end or by a hold timer."""
        from t4_acceptance import steady
        from t4_decision import plan
        from t4_support import assess
        from t4_evidence import encode_rgb
        import hashlib
        if self.lift_frame is None or e.source_step is None:
            return
        if not self.endpoint or not steady(self.poses,step):
            self.skip='unstable_endpoint'
            return
        self.pre=e.prechecks[-1]['image']
        self.fix=e.prechecks[-1]['localization']
        try:
            self.frames,self.quality=select(e.wrist,self.lift_frame,self.fix)
        except (KeyError,TypeError,ValueError,ArithmeticError) as exc:
            e._note('selection',exc)
            return
        if 'k5' not in self.frames:
            return
        self.base=[self.frames[k] for k in PRIMARY]
        self.before=dict(step=self.pre['sim_step'],rgb=e.accepted_rgb)
        if not all(different(a,b) for a,b in ((self.before,self.base[0]),
                (self.before,self.endpoint),(self.base[0],self.endpoint))):
            self.skip='indistinct_frames'
            return
        self.refs,self.stamps=e._save_history(self.frames)
        self.initial=measure(self.base,self.fix,e._note)
        if 'k4b' in self.frames:
            self.aux=measure([self.base[0],self.frames['k4b'],self.lift_frame],self.fix,e._note)
        self.trace={role:measure([self.base[0],frame,self.lift_frame],self.fix,e._note)
                    for role,frame in self.frames.items() if role.startswith('kl')}
        self.stable=measure(self.base+[self.endpoint],self.fix,e._note)
        self.support=assess(self.base[0],self.endpoint,self.fix)
        self.encoder=e._gripper()
        self.poses[-1]['encoder']=self.encoder
        # The exposure is saved as AFTER on success or K6 if motion is requested.
        ref=dict(sha256=hashlib.sha256(encode_rgb(self.endpoint['rgb'])).hexdigest())
        self.first=self._ask(e,self.endpoint,ref)
        self.inspect=plan(e.active,self.lift,self.encoder,self.first,self.initial,
                          self.stable,self.aux,self.trace,self.support)['requested']
        if self.inspect:
            refs,stamps=e._save_history({'k6':self.endpoint})
            self.refs.update(refs)
            self.stamps.update(stamps)

    def _new_view(self,end):
        if not moved_view(self.endpoint,end) or not all(
                different(f,end) for f in (self.before,self.base[0],self.endpoint)):
            return False
        q=_quality(end,self.endpoint,self.endpoint,_region(self.base[0],self.fix),self.fix)
        return q['valid']>=.25 and q['context_change']>=.01

    def finish(self,e,stop):
        packet,window=e.active,e.wrist
        records,trials=[],[]
        if self.first is None:
            history,_=window.select(None)
            self.refs,self.stamps=e._save_history(history)
            why='no_pick_step' if e.source_step is None else self.skip
            records.append((dict(visual='unknown',scope='skill_outcome',reason=why),
                            dict(state='unknown',reason=why),[]))
        else:
            end=(dict(step=stop,rgb=e.images[1],geometry=e.geometry)
                 if e.images[1] is not None and stop>self.base[-1]['step'] else None)
            terminal=(self.stable if not self.inspect else
                      measure(self.base+[end],self.fix,e._note) if end else
                      dict(state='unknown',reason='missing_terminal_sample'))
            pair=[self.pre['role'],'k3']
            trials.append(pair+['k6' if self.inspect else 'after'])
            records.append((self.first,self.initial,trials[0]))
            if self.inspect:
                from t4_support import assess
                terminal_support=assess(self.base[0],end,self.fix)
                allowed=self.ready or (self.capture_only and self.diagnostic is not None)
                quiet=False
                if allowed and end and len(self.inspection_samples)==2:
                    saved=dict(zip(('ks1','ks2'),self.inspection_samples))
                    refs,stamps=e._save_history(saved)
                    self.refs.update(refs)
                    self.stamps.update(stamps)
                    quiet=stable_view(self.inspection_samples+[end])
                if quiet and self._new_view(end):
                    trials.append(pair+['after'])
                    records.append((self._ask(e,end,packet['images'][1]),terminal,trials[1]))
        packet['sequence']=dict(frames=self.refs,trials=trials)
        e.private['wrist']=dict(stamps=self.stamps,samples=window.samples,missing=window.missing,
                                lift_encoder=self.lift if trials else None,selection=self.quality if trials else {},
                                hold_poses=plain(self.poses))
        attempts=[]
        for i,(out,geo,roles) in enumerate(records):
            # Preserve the raw model answer and independently record agreement at
            # the endpoint actually shown in this round (never just K5).
            track=self.stable if i==0 and roles else geo
            encoder=self.encoder if i==0 and roles else None
            gate=round_gate(packet,encoder,out,track,i==0 and bool(roles))
            attempts.append(dict(visual=out['visual'],scope=out['scope'],reason=out['reason'],
                output=out,roles=roles,geometry=geo,image_count=len(roles),
                input_sha256=digest(dict(packet,selected=roles)),**gate))
        if trials:
            attempts[0].update(lift_trace=self.trace,settled_encoder=self.encoder,
                               support=self.support,capture_only=self.capture_only)
            if self.inspect:
                attempts[0]['settled_geometry']=self.stable
                attempts[0]['image_stable']=quiet
                attempts[-1]['terminal_support']=terminal_support
            if self.aux is not None:
                attempts[0]['witness_geometry']=self.aux
            if len(records)==1:
                attempts[0]['terminal_geometry']=terminal
        self.fusion=resolve(packet,getattr(self,'lift',None),attempts)
        # No optical measurement exists when either decision above is made.
        if trials:
            attempts[0]['flow']=relative(self.base,self.fix,e._note)
            attempts[-1]['terminal_flow']=(relative(self.base+[end],self.fix,e._note) if end else
                                           dict(state='unknown',reason='missing_terminal_sample'))
        return attempts
