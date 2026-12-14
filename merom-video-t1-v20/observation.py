"""只读观察：刚体验收与视频，不改抓取/碰撞/释放控制。"""
import json
import math
import time
from pathlib import Path
import numpy as np


def rigid_sample(path):
    """读取真实PhysX刚体；失败显式记录，绝不回退到父Xform。"""
    row = {'path': path, 'source': 'PhysX_dynamic_control'}
    try:
        from omni.isaac.dynamic_control import _dynamic_control
        from pxr import UsdGeom
        import omni.usd
        units = float(UsdGeom.GetStageMetersPerUnit(omni.usd.get_context().get_stage()))
        dc = _dynamic_control.acquire_dynamic_control_interface()
        handle = dc.get_rigid_body(path)
        if handle == _dynamic_control.INVALID_HANDLE:
            raise RuntimeError('No live rigid body handle')
        p = dc.get_rigid_body_pose(handle)
        row.update(position_m=(np.array(list(p.p))*units).tolist(),
                   quaternion_xyzw=list(p.r),
                   linear_velocity_m_s=(np.array(list(dc.get_rigid_body_linear_velocity(handle)))*units).tolist(),
                   angular_velocity_rad_s=list(dc.get_rigid_body_angular_velocity(handle)))
        values = sum([row[k] for k in ('position_m','quaternion_xyzw','linear_velocity_m_s','angular_velocity_rad_s')], [])
        if not np.isfinite(values).all(): raise ValueError('Nonfinite live rigid state')
        row['valid'] = True
    except Exception as exc:
        # 丢弃非有限数值，避免把无效状态写成不可解析的JSON。
        row = {'path': path, 'source':'PhysX_dynamic_control', 'valid':False, 'error':repr(exc)}
    return row


def stability(samples):
    thresholds = {'window_samples':20, 'position_diameter_m':0.03,
                  'max_linear_speed_m_s':0.05, 'max_angular_speed_rad_s':0.5}
    result = {'stable':False, 'thresholds':thresholds,
              'definition':'20 valid live-body samples; pairwise displacement AND linear/angular speed below thresholds'}
    if len(samples)!=20 or not all(s.get('valid') for s in samples):
        result['reason']='insufficient_or_invalid_rigid_samples'; return result
    p=np.array([s['position_m'] for s in samples])
    diameter=float(np.linalg.norm(p[:,None,:]-p[None,:,:],axis=2).max())
    speed=float(np.linalg.norm([s['linear_velocity_m_s'] for s in samples],axis=1).max())
    spin=float(np.linalg.norm([s['angular_velocity_rad_s'] for s in samples],axis=1).max())
    result.update(position_diameter_m=diameter,max_linear_speed_m_s=speed,max_angular_speed_rad_s=spin,
                  stable=bool(diameter<0.03 and speed<0.05 and spin<0.5))
    return result


def basket_camera(bounds):
    """Frame the shallow basket from the side opposite the arm and drone."""
    from scipy.spatial.transform import Rotation
    bounds=np.asarray(bounds,dtype=float)
    if bounds.shape!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0]):
        raise ValueError('Invalid basket bounds')
    target=bounds.mean(axis=0)
    target[2]=bounds[1,2]+.065
    eye=target+np.array([.32,.43,.46])
    z=(eye-target)/np.linalg.norm(eye-target)
    x=np.cross([0.,0.,1.],z)
    x/=np.linalg.norm(x)
    y=np.cross(z,x)
    return eye, Rotation.from_matrix(np.column_stack([x,y,z])).as_quat(), target


class Recorder:
    """两个独立、帧号对齐的视频：场景相机与当前机器人实际RGB传感器。"""
    def __init__(self, og, env, out, emit, view='top'):
        import cv2
        self.og,self.env,self.out,self.emit,self.view=og,env,Path(out),emit,view
        self.cv2=cv2;self.frames=0;self.steps=0;self.closed=False;self.error=None
        self.label='health';self.agent=None;self.fps=12.5;self.stride=2;self.limit=12000
        self.basket_view=None
        self.last_basket_frame=None
        self.started=time.monotonic();self.writers={};self.selected={}
        self.agents={a.name:a for a in env.agents}
        self.meta={'status':'starting','fps':self.fps,'stride_action_steps':2,
                   'action_dt_seconds':0.04,'third_person_view':view,'resolution':[960,540],
                   'timing':'sample every 0.08 simulated seconds; loading time excluded',
                   'frame_limit':self.limit,'streams':{},'camera_visibility_verified':False}
        for kind in ('third_person','first_person'):
            row={'valid_frames':0,'missing_frames':0,'file':None}
            self.meta['streams'][kind]=row
            for ext,codec in [('mp4','mp4v'),('avi','MJPG')]:
                filename=kind+'.'+ext
                w=cv2.VideoWriter(str(self.out/filename),cv2.VideoWriter_fourcc(*codec),self.fps,(960,540))
                if w.isOpened():
                    self.writers[kind]=w;row.update(file=filename,codec=codec);break
                w.release()
            if kind not in self.writers:row['error']='No usable mp4v/MJPG encoder'
        self.index=(self.out/'video-index.jsonl').open('w',encoding='utf-8')
        self.meta['status']='recording';self.save()

    def save(self):
        self.meta.update(frames=self.frames,error=self.error)
        temp=self.out/'video.json.tmp';temp.write_text(json.dumps(self.meta,indent=2),encoding='utf-8')
        temp.replace(self.out/'video.json')

    def focus(self,label,agent=None):
        self.label=label;self.agent=agent
        # Keep one fixed framing from placement through home and final samples.
        # Resolve this only once so the view does not follow a moving fruit.
        if agent=='franka_0' and label.endswith(': franka_place'):
            try:
                basket=self.og.sim.scene.object_registry('name','wicker_basket_dgkhyn_0')
                self.basket_view=basket_camera(basket.aabb)
                self.meta['basket_view_start_frame']=self.frames
            except Exception as exc:
                self.meta['basket_view_error']=repr(exc)
                self.basket_view=None

    def third_rgb(self):
        import omni.usd
        from pxr import UsdGeom,Usd,Gf
        from scipy.spatial.transform import Rotation
        stage=omni.usd.get_context().get_stage()
        if self.basket_view is not None:
            eye,quat,center=self.basket_view
            focal=18.0
            shot='basket_closeup'
        else:
            path='/World/'+self.agent if self.agent else '/World/wicker_basket_dgkhyn_0'
            prim=stage.GetPrimAtPath(path)
            if self.agent and hasattr(self.agents[self.agent], 'base_pose_source'):
                center=np.array(self.agents[self.agent].get_curr_position_orientation()[0],dtype=float)
            else:
                center=np.array(list(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()))
            center[2]=0.7
            if self.view=='top':eye=np.array([center[0],center[1],2.4]);quat=np.array([0.,0.,0.,1.])
            else:
                eye=center+np.array([0.,-2.2,1.6]);z=(eye-center)/np.linalg.norm(eye-center)
                x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
                quat=Rotation.from_matrix(np.column_stack([x,y,z])).as_quat()
            focal=12.0
            shot=self.view
        camera=self.og.sim.viewer_camera;camera.set_position_orientation(eye,quat)
        cam=UsdGeom.Camera(stage.GetPrimAtPath(camera.prim_path))
        cam.GetFocalLengthAttr().Set(focal);cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05,100.0))
        self.og.sim.render()
        obs=camera.get_obs();obs=obs[0] if isinstance(obs,tuple) else obs
        return obs['rgb'],{'source':'scene_camera','position':eye.tolist(),'shot':shot,
                           'target_m':center.tolist(),'focal_length':focal}

    def first_rgb(self):
        # 不把场景相机冒充第一视角；缺相机时写明确缺失画面并记录原因。
        agent=self.agent or ('franka_0' if 'goal' in self.label else 'aliengo_0')
        sensors=getattr(self.agents[agent],'_sensors',{})
        names=[self.selected[agent]] if agent in self.selected else sorted(sensors)
        errors=[]
        for name in names:
            try:
                sensor=sensors[name]
                modalities=getattr(sensor,'modalities',None)
                if modalities is not None and 'rgb' not in modalities:continue
                obs=sensor.get_obs();obs=obs[0] if isinstance(obs,tuple) else obs
                if not isinstance(obs,dict) or 'rgb' not in obs:continue
                self.selected[agent]=name
                return obs['rgb'],{'source':'robot_RGB_sensor','agent':agent,'sensor':name,
                                   'prim_path':str(getattr(sensor,'prim_path','unknown'))}
            except Exception as exc:errors.append(name+': '+repr(exc))
        raise RuntimeError('No readable RGB for '+agent+'; sensors='+repr(list(sensors))+'; '+str(errors))

    def capture(self):
        if self.closed or self.error:return
        if self.frames>=self.limit:self.meta['truncated']=True;return
        sample=rigid_sample('/World/apple_agveuv_0/base_link')
        record={'frame':self.frames,'video_seconds':self.frames/self.fps,'action_step':self.steps,
                'wall_seconds':round(time.monotonic()-self.started,3),'label':self.label,
                'apple_rigid':sample,'views':{}}
        for kind,getter in [('third_person',self.third_rgb),('first_person',self.first_rgb)]:
            row=self.meta['streams'][kind]
            if kind not in self.writers:continue
            try:
                rgb,source=getter();rgb=np.asarray(rgb)
                if rgb.ndim!=3 or rgb.shape[2]<3 or not np.isfinite(rgb).all():raise RuntimeError('Invalid RGB')
                if np.issubdtype(rgb.dtype,np.floating):rgb=(np.clip(rgb,0,1)*255).astype(np.uint8)
                frame=self.cv2.cvtColor(rgb[...,:3].astype(np.uint8),self.cv2.COLOR_RGB2BGR)
                frame=self.cv2.resize(frame,(960,540));row['valid_frames']+=1
                record['views'][kind]=dict(source,valid=True)
                row['last_source']=source
            except Exception as exc:
                frame=np.zeros((540,960,3),dtype=np.uint8);row['missing_frames']+=1
                row['last_error']=repr(exc);record['views'][kind]={'valid':False,'error':repr(exc)}
                self.cv2.putText(frame,kind+' CAMERA UNAVAILABLE',(30,240),self.cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
                if row['missing_frames']==1:self.emit('VIDEO_VIEW_ERROR',message=kind+': '+repr(exc))
            self.cv2.rectangle(frame,(0,0),(960,77),(0,0,0),-1)
            lines=[kind+' | frame '+str(self.frames)+' | '+self.label]
            lines.append('source: '+str(record['views'][kind].get('sensor',record['views'][kind].get('source','unavailable'))))
            closeup=record['views'][kind].get('shot')=='basket_closeup'
            if closeup and sample['valid']:
                distance=np.linalg.norm(np.asarray(sample['position_m'])[:2]-self.basket_view[2][:2])
                record['apple_basket_xy_m']=float(distance)
                lines[-1]='scene camera | basket close-up | apple to center (XY) {:.1f} mm'.format(1000*distance)
            lines.append('apple rigid: '+str(np.round(sample['position_m'],3).tolist())+' speed={:.2f} m/s'.format(np.linalg.norm(sample['linear_velocity_m_s'])) if sample['valid'] else 'apple rigid state unavailable')
            for j,line in enumerate(lines):self.cv2.putText(frame,line,(8,20+24*j),self.cv2.FONT_HERSHEY_SIMPLEX,0.46,(255,255,255),1)
            self.writers[kind].write(frame)
            if closeup:
                self.last_basket_frame=frame.copy()
                self.meta['basket_last_frame']=self.frames
            if self.frames==0:self.cv2.imwrite(str(self.out/(kind+'-first.jpg')),frame)
            if self.frames%25==0:self.cv2.imwrite(str(self.out/(kind+'-latest.jpg')),frame)
        self.index.write(json.dumps(record)+'\n');self.frames+=1
        if self.frames%125==0:self.index.flush();self.save()

    def install(self):
        self.original_step=self.og.sim.step
        def recorded_step(*args,**kwargs):
            value=self.original_step(*args,**kwargs);self.steps+=1
            if self.steps%self.stride==0:
                try:self.capture()
                except Exception as exc:
                    self.error=repr(exc);self.save();self.emit('VIDEO_ERROR',message=self.error)
            return value
        self.og.sim.step=recorded_step;self.capture()

    def close(self):
        if self.closed:return
        self.closed=True
        if hasattr(self,'original_step'):self.og.sim.step=self.original_step
        if self.last_basket_frame is not None:
            try:
                if self.cv2.imwrite(str(self.out/'basket-last.jpg'),self.last_basket_frame):
                    self.meta['basket_last_file']='basket-last.jpg'
            except Exception as exc:
                self.meta['basket_save_error']=repr(exc)
        for kind,w in self.writers.items():
            w.release();row=self.meta['streams'][kind]
            cap=self.cv2.VideoCapture(str(self.out/row['file']));ok,_=cap.read();cap.release()
            row['first_frame_decodable']=bool(ok)
            row['status']='saved' if ok and row['valid_frames']>0 and row['missing_frames']==0 else 'partial_or_failed'
        self.index.close();self.meta['robot_sensor_selection']=self.selected
        good=all(r.get('status')=='saved' for r in self.meta['streams'].values())
        self.meta['status']='saved' if good and not self.error else 'partial_or_failed'
        self.save();self.emit('VIDEOS_SAVED' if good else 'VIDEO_PARTIAL',message=str([r['file'] for r in self.meta['streams'].values()]))


