"""Offline transfer check. No scene assets, credentials, video or network.

Generate independent RGB-D data in multiple coordinate frames and replace the
network with an image-only box detector for these synthetic colours. The
detector and the scoring truth below are NEVER imported by the runtime.
"""
from pathlib import Path
import sys
import json

import numpy as np

BASE = Path(__file__).resolve().parents[1]/'OmniGibson'/'Benchmark'
sys.path[:0] = [str(BASE), str(BASE/'tests')]
from test_t4_object_geometry import make_frame
from t4_contract import require
from t4_hand import check_mount
from t4_hand_review import moved_view
from t4_handover import inspect_frame
from t4_tracking import evaluate
from t4_tracking_audit import valid_track


def synthetic_observation(rgb, color):
    # The synthetic support is a textured plane. The mock sees pixels only.
    y,x = np.where(np.all(rgb==color,axis=-1))
    h,w = np.array(rgb.shape[:2])-1.
    left,right = float(x.min()/w),float(x.max()/w)
    top,bottom = float(y.min()/h),float(y.max()/h)
    u,v = .5*(left+right),.5*(top+bottom)
    return dict(scope='precondition', visual='succeeded', reason='synthetic visible surface',
                source_container='source', visibility='clear', target='unique',
                source_box=[max(.01,u-.2),max(.01,v-.24),min(.99,u+.2),min(.99,v+.24)],
                object_box=[left,top,right,bottom],object_xy=[u,v])


def run_case(position,shape,color,size,yaw,tilt,offset):
    kw = dict(position=position,shape=shape,color=color,size=size,yaw=yaw)
    pre = make_frame(pre=True,tilt=tilt,view_offset=offset,**kw)
    image,cal = pre['rgb'],pre['geometry']
    output = synthetic_observation(image,color)
    precheck = inspect_frame(cal,image,output)
    require(precheck['state']=='succeeded',str(precheck))
    fix = precheck['localization']
    delta = float(np.linalg.norm(np.subtract(fix['center_m'],position)))
    require(delta < .008, 'Unexpected error on synthetic target')
    require(inspect_frame(cal,image,dict(output,source_container='other'))['state']=='unknown',
            'An object in the wrong source was accepted')
    blocked = dict(cal,depth_m=np.full_like(cal['depth_m'],.02))
    require(inspect_frame(blocked,image,output)['need_motion'], 'No search requested for obstruction')
    held = [make_frame(travel=z,seq=i+2,**kw) for i,z in enumerate((0.,.03,.06,.095))]
    for frame in held:
        check_mount(frame['geometry'])
    require(moved_view(held[2],held[3]), 'Inspection lacks fresh visual evidence')
    require(not moved_view(held[2],dict(held[2],step=6)), 'Static inspection accepted')
    fixed = [held[0]] + [make_frame(travel=z,held=False,seq=i+3,**kw)
                         for i,z in enumerate((.03,.06))]
    def verify(frames, positive):
        report = evaluate(frames,fix)
        require(valid_track(report,[f['step'] for f in frames]), 'Invalid motion evidence')
        require((report['state']=='succeeded') == positive, str(report))
        return report['state']
    return dict(shape=shape, yaw_deg=yaw, tilt_deg=tilt, point_xy=output['object_xy'],
                center_error_mm=round(delta*1000.,3), lift=verify(held[:3],True),
                inspection=verify(held,True), left_behind=verify(fixed,False))


def main():
    cases = [
        ((4.,-2.,.56),'round',(188,95,34),.035,0.,15.,(.085,-.06)),
        ((-2.,.6,1.1),'box',(48,170,92),.030,38.,30.,(-.06,.04)),
        ((.35,5.2,.92),'round',(50,104,196),.028,-83.,65.,(-.052,.063)),
        ((-5.1,-1.,1.42),'box',(178,37,136),.032,92.,48.,(.078,.01)),
    ]
    results = [run_case(*case) for case in cases]
    print(json.dumps(dict(verified=True, mode='synthetic_rgbd_only', cases=results),indent=2))


if __name__=='__main__':
    main()
