"""Exercise the T4 health schedule and early stop. All pixels and Kit callbacks here are simulated."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'OmniGibson'/'Benchmark'
sys.path.insert(0, str(ROOT))
import t4_camera as camera
import observation
from t3_observation import Live
from t4_contract import SKILLS, CAMERA_PREFIX, require
import validate


def incident(folder):
    """Verify a v2 run without retaining any original log contents or paths."""
    import gzip
    logs = {name:(folder/name).read_bytes() for name in
            ('result.json','video.json','events.jsonl','native.log.gz','console.log')}
    result,video = (json.loads(logs[n+'.json']) for n in ('result','video'))
    events = list(map(json.loads, logs['events.jsonl'].splitlines()))
    require(result['status']=='process_failed' and result['video']==video and
            video['status']=='recording' and b'Segmentation fault' in logs['console.log'],
            'V2 process failure missing')
    marker = next(e for e in events if e['event']=='VIDEO_VIEW_ERROR')
    require('product.swhFrameNumber updates (0)' in marker['message'] and
            events[-1]['message']=='initial' and events[-1]['issues']==0, 'Unexpected incident')
    raw = gzip.decompress(logs['native.log.gz']).decode('utf8',errors='replace')
    stack = raw.rsplit('Current thread ',1)[-1]
    sites = ['simulation_context.py", line 481 in render','t4_camera.py", line 298 in _read',
             't4_camera.py", line 282 in _capture','observation.py", line 117 in first_rgb',
             'observation.py", line 188 in recorded_step','validate.py", line 503 in main']
    require('Fatal Python error: Segmentation fault' in raw and
            [stack.index(s) for s in sites]==sorted(stack.index(s) for s in sites),
            'Unexpected fault stack')
    return dict(sha256={name:sha256(data).hexdigest() for name,data in logs.items()},
                initial_error=marker['message'], phase=events[-1]['phase'],
                last_snapshot=events[-1]['message'], last_time=events[-1]['t'],
                python_stack=sites, action_dt=video['action_dt_seconds'],
                stride=video['stride_action_steps'])


class Viewport:
    def __init__(self, sim):
        self.sim = sim
        self.path = None
        self.frame_info = {}
        self.buffer = np.zeros((480,640,4), np.uint8)
        self.buffer[50:170,80:160,0] = 180
        self.buffer[:,:,3] = 255
        self.size = None
        self.attached = None

    def set_active_camera(self,path):
        require(path in self.sim.lenses, 'Unregistered USD camera')
        self.path = path
        self.buffer[:,::8,1] = 100 + 40*len(self.sim.windows)

    def get_active_camera(self):
        return self.path

    def set_texture_resolution(self,size):
        self.size = size

    def get_texture_resolution(self):
        return self.size

    def update(self):
        if self.sim.case=='frozen' or (self.sim.case=='late_freeze' and self.sim.steps>=2):
            return
        if self.sim.case=='lag' and self.sim.serial % 2:
            return
        self.frame_info.update(frame_number=np.uint64(2*self.sim.serial))
        self.buffer[0:16,:,2] = self.sim.serial % 255


class Simulator:
    """Stand in for Kit and USD below the real viewport adapter."""
    def __init__(self, data, case):
        self.serial, self.current_time, self.current_time_step_index, self.steps = 1000,0.,0,0
        self.dt, self.case = data['action_dt_seconds'], case
        self.lenses, self.windows = {}, []
        self.stage = NS(GetPrimAtPath=lambda p:NS(IsValid=lambda:p in self.lenses))
        self.rgb_reads = 0

    def define(self, stage, path):
        from unittest.mock import Mock
        require(stage is self.stage and path not in self.lenses,'Wrong USD stage or camera name')
        self.lenses[path] = Mock()
        return self.lenses[path]

    def window(self):
        api = Viewport(self)
        self.windows.append(api)
        return NS(viewport_api=api)

    def attach(self, api, kind):
        require(api in self.windows and api.path in self.lenses and kind=='rgb','Wrong viewport')
        api.attached = self.serial
        return api

    def rgb(self, viewport):
        require(viewport in self.windows and self.serial-viewport.attached>=5,
                'Not ready for RGB')
        self.rgb_reads += 1
        return viewport.buffer

    def runtime(self):
        utility = NS(create_viewport_window=self.window)
        sd = NS(SensorType=NS(Rgb='rgb'))
        synthetic = NS(sensors=NS(create_or_retrieve_sensor=self.attach,get_rgb=self.rgb),
                       _syntheticdata=sd)
        omni = NS(kit=NS(viewport=NS(utility=utility)),syntheticdata=synthetic)
        geom = NS(Camera=NS(Define=self.define), XformOp=NS(PrecisionDouble=1),
                  GetStageMetersPerUnit=lambda stage:1.)
        vec = lambda *a:a
        pxr = NS(UsdGeom=geom,Gf=NS(Vec2f=vec,Vec3d=vec,Quatd=vec))
        return {'pxr':pxr,'omni':omni,'omni.kit':omni.kit,'omni.kit.viewport':omni.kit.viewport,
                'omni.kit.viewport.utility':utility,'omni.syntheticdata':synthetic,
                'omni.syntheticdata._syntheticdata':sd,
                'omni.isaac.sensor':None,'omni.replicator.core':None}

    def render(self):
        self.serial += 1
        for api in self.windows:
            api.update()

    def step(self):
        self.steps += 1
        self.current_time_step_index += 16
        self.current_time = self.steps*self.dt
        self.render()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def mock_health(data, case, folder):
    sim = Simulator(data,case)
    env = NS(agents=[NS(name=name) for name in SKILLS])
    og = NS(sim=sim)
    folder.mkdir(exist_ok=True)
    robot = camera.RobotCamera(og,env,checkpoint=lambda v:validate.save('camera-diagnostics.json',v))
    rec = observation.Recorder(og,env,folder,lambda *args,**kw:None)
    rec.robot_camera = robot
    scene = np.zeros((480,640,3), np.uint8)
    scene[100:300] = 140
    rec.third_rgb = lambda:(scene,dict(source='synthetic_overview'))
    with patch.dict(sys.modules, sim.runtime()), \
         patch.object(Live,'pose',return_value=(np.zeros(3),[1.,0.,0.,0.])), \
         patch.object(observation,'rigid_sample',return_value=dict(valid=False)), \
         patch.object(validate,'OUT',folder), patch.object(validate,'PHASE','health'):
        try:
            rec.install()
            for _ in range(data['steps'][-1]):
                sim.step()
            probe = validate.probe_cameras(robot)
            save(folder/'result.json',dict(status='health_passed' if probe['verified'] else 'camera_unverified',
                 health='passed',phase='health',camera_probe=probe,cooperation='not_requested',
                 mock_cpu_only=True,exit_code=0 if probe['verified'] else 1))
        except camera.CameraUnavailable as exc:
            validate.camera_stopped(exc)
        finally:
            rec.close()
    require(sim.current_time_step_index==16*sim.steps, 'Changed physics schedule')
    return sim


def experiment(data, case, folder):
    import cv2
    sim = mock_health(data,case,folder)
    before = json.loads((folder/'result.json').read_bytes())
    proc = subprocess.run([sys.executable,'-B',str(HERE/'finalize.py'),'--mode','health',
                           '--output',str(folder),'--exit-code',str(before['exit_code'])],capture_output=True)
    result = json.loads((folder/'result.json').read_bytes())
    require(result.get('exit_code') == proc.returncode, proc.stderr.decode(errors='replace')[:500])
    rows = list(map(json.loads,(folder/'video-index.jsonl').read_bytes().splitlines()))
    require([r['action_step'] for r in rows] == data['steps'][:len(rows)], 'Changed video schedule')
    streams = result['video']['streams']
    require(streams['third_person']['valid_frames']==len(rows), 'Lost overview frames')
    stream = streams['first_person']
    cap = cv2.VideoCapture(str(folder/stream['file']))
    decoded = 0
    try:
        while cap.read()[0]:
            decoded += 1
    finally:
        cap.release()
    require(decoded==len(rows)==stream['valid_frames']+stream['missing_frames'], 'Video decoding failed')
    return dict(status=result['status'],captured=stream['valid_frames'],missing=stream['missing_frames'],
                decoded=decoded,steps=sim.steps,physics_ticks=sim.current_time_step_index,
                sensors=len(sim.windows),rgb_reads=sim.rgb_reads,
                probes=result.get('camera_probe',{}).get('cameras',{}),
                diagnostics=json.loads((folder/'camera-diagnostics.json').read_bytes()),
                host=result.get('camera_health'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--logs',type=Path,help='Original v2 crash folder')
    args = parser.parse_args()
    data = json.loads((HERE/'t4_health_fixture.json').read_bytes())
    failure = json.loads((HERE/'t4_v2_incident.json').read_bytes())
    if args.logs:
        require(incident(args.logs)==failure,'V2 logs differ from the source')
    require(failure['action_dt']==data['action_dt_seconds'] and failure['stride']==2,'Timing mismatch')
    args.output.mkdir(parents=True,exist_ok=True)
    require(not any(args.output.iterdir()),'Use an empty output directory')
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for case,steps,good,missing in [('per_render',120,61,0),('lag',120,61,0),
                                       ('frozen',0,0,1),('late_freeze',2,1,1)]:
            row = results[case] = experiment(data,case,Path(tmp)/case)
            ok = not missing
            require(row['host']['verified'] is ok and
                    row['status']==('health_passed' if ok else 'camera_unverified') and
                    (row['steps'],row['captured'],row['missing'])==(steps,good,missing)
                    and row['rgb_reads']==good+(6 if ok else 0)
                    and len(row['probes'])==(3 if ok else 0), 'Unexpected verdict: '+case)
            print(case,row['status'],row['captured'],'/',row['decoded'],row['steps'],'steps')
    save(args.output/'summary.json',dict(gpu=False,input='v1 schedule + v2 crash timing, simulated SDK and RGB',
                                         source_sha256=failure['sha256'],cases=results))


if __name__ == '__main__':
    main()
