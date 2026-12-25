"""Acceptance must not trust a decodable placeholder or a one-off good probe."""
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

from t4_camera_trials import HERE, mock_health, save
from t4_health import audit_health


class HealthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.data = json.loads((HERE/'t4_health_fixture.json').read_bytes())
        mock_health(cls.data, 'per_render', cls.root)
        cls.probe = (cls.root/'camera-probe.json').read_bytes()
        cls.diag = (cls.root/'camera-diagnostics.json').read_bytes()
        cls.index = (cls.root/'video-index.jsonl').read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.result = json.loads((self.root/'result.json').read_bytes())
        self.result['video'] = json.loads((self.root/'video.json').read_bytes())
        for name, data in [('camera-probe.json', self.probe), ('video-index.jsonl', self.index),
                           ('camera-diagnostics.json', self.diag)]:
            (self.root/name).write_bytes(data)

    def test_both_probe_and_video(self):
        report = audit_health(self.root, self.result)
        self.assertTrue(report['verified'], report)
        self.assertEqual(report['valid_frames'], len(self.data['steps']))
        self.assertEqual(set(report['frame_sources']),set(self.data['errors']))

    def test_no_success_from_video_with_placeholders(self):
        stream = self.result['video']['streams']['first_person']
        stream.update(valid_frames=0,missing_frames=61,first_frame_decodable=True)
        self.assertFalse(audit_health(self.root,self.result)['verified'])

    def test_vlm_health_also_requires_both_pick_depth_sources(self):
        self.result['perception'] = 'vlm'
        probe = self.result['camera_probe']
        for name in ('aliengo_0', 'franka_0'):
            self.assertFalse(audit_health(self.root, self.result)['verified'])
            probe['cameras'][name]['depth_source'] = 'DepthLinear'
            save(self.root/'camera-probe.json', probe)
        self.assertTrue(audit_health(self.root, self.result)['verified'])

    def test_flow_diagnostic_can_be_missing_or_broken(self):
        from unittest.mock import patch
        from validate import _diagnose_flow
        with patch.dict(sys.modules, cv2=None):
            self.assertFalse(_diagnose_flow()['available'])
        with patch('t4_inspection.flow_capability', side_effect=RuntimeError('backend failed')):
            self.assertEqual(_diagnose_flow(), dict(available=False, reason='flow_probe_error',
                                                    error_type='RuntimeError'))

    def test_v29_health_binds_mount_to_profile_without_requiring_a_loaded_uav(self):
        from t4_contract import FRANKA_AIM, FRANKA_MOUNTS, CAMERA_PREFIX
        self.result['perception'] = 'vlm'
        probe = self.result['camera_probe']
        for name in ('aliengo_0','franka_0'):
            probe['cameras'][name]['depth_source'] = 'DepthLinear'
        row = probe['cameras']['franka_0']
        row.update(visibility_frame_id=row['frame_ids'][0], source_visibility=dict(
            assessment='obstructed', foreground_fraction=1., arm_fraction=.8, valid_fraction=1.))
        save(self.root/'camera-probe.json', probe)
        diagnostics = json.loads(self.diag)
        for name, link in (('aliengo_0','gripperStator'), ('quadrotor_0','basket')):
            diagnostics[name].update(camera=CAMERA_PREFIX+name,mount_link='/World/'+name+'/'+link)
        diagnostics['franka_0'].update(camera=CAMERA_PREFIX+'franka_0',
            mount_link='/World/franka_0/panda_hand', offset_m=list(FRANKA_MOUNTS['wrist']),
            aim_m=list(FRANKA_AIM))
        save(self.root/'camera-diagnostics.json', diagnostics)
        with tempfile.TemporaryDirectory() as temp:
            import shutil
            root = Path(temp)/'health'
            shutil.copytree(self.root, root)
            for name in ('wrist', 'original'):
                save(root/'manifest.json', dict(validation_version='video-t4-v3-vlm2.9',
                                                franka_mount=name))
                self.assertEqual(audit_health(root, self.result)['verified'], name == 'wrist')
            self.result['optical_flow'] = dict(available=False,reason='flow_unavailable')
            for release in ('2.8', '2.9'):
                for version in (None, 'video-t4-v3-vlm2.6', 'video-t4-v3-vlm2.7',
                                'video-t4-v3-vlm2.8', 'video-t4-v3-vlm2.9'):
                    save(root/'manifest.json', dict(t4_release='T4-VLM-v'+release,
                                                    validation_version=version, franka_mount='wrist',
                                                    optical_flow=self.result['optical_flow']))
                    self.assertEqual(audit_health(root,self.result)['verified'],
                                     version == 'video-t4-v3-vlm'+release)
            diagnostics['additional_camera'] = diagnostics['franka_0']
            save(root/'camera-diagnostics.json', diagnostics)
            self.assertFalse(audit_health(root,self.result)['verified'])

    def test_bind_camera_to_exact_generation(self):
        from t4_contract import LEGACY_WRIST, LEGACY_AIM, CAMERA_PREFIX
        from t4_health import check_franka_mount
        legacy = dict(camera=CAMERA_PREFIX+'franka_0', mount_link='/World/franka_0/panda_hand',
                      offset_m=list(LEGACY_WRIST),aim_m=list(LEGACY_AIM))
        config=dict(validation_version='video-t4-v3-vlm2.4',franka_mount='wrist')
        self.assertEqual(check_franka_mount(legacy,config),'wrist')
        config['validation_version']='video-t4-v3-vlm2.9'
        with self.assertRaisesRegex(ValueError,'mount mismatch'):
            check_franka_mount(legacy,config)

    def test_one_probe_wrong(self):
        p = self.result['camera_probe']
        p['cameras']['quadrotor_0']['frame_ids'] = [12,12]
        save(self.root/'camera-probe.json',p)
        self.assertFalse(audit_health(self.root,self.result)['verified'])

    def test_old_probe_frame(self):
        p = self.result['camera_probe']
        p['cameras']['aliengo_0']['frame_ids'][0] = 1
        save(self.root/'camera-probe.json',p)
        with self.assertRaisesRegex(ValueError, 'reused'):
            audit_health(self.root,self.result)

    def test_bad_frame_in_middle(self):
        for field, value in [('frame_id', 1), ('valid', False), ('sensor', '/World/SceneCamera'),
                             ('frame_source','other')]:
            rows = list(map(json.loads,self.index.splitlines()))
            rows[33]['views']['first_person'][field] = value
            (self.root/'video-index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'sample 33'):
                audit_health(self.root,self.result)

    def test_unrelated_image_fails(self):
        path = self.root/'probe-franka_0.png'
        original = path.read_bytes()
        try:
            path.write_bytes(b'invalid')
            self.assertFalse(audit_health(self.root,self.result)['verified'])
        finally:
            path.write_bytes(original)

    def test_hard_exit_recovers_phase_without_fabricating_frames(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            save(folder/'result.json',{'status':'running','mode':'health'})
            save(folder/'video.json',dict(status='recording',frames=1,
                streams={'first_person':dict(valid_frames=1,file='first_person.mp4')}))
            (folder/'events.jsonl').write_text(
                '{"event":"snapshot","phase":"health","message":"initial"}\n{"broken":')
            proc = subprocess.run([sys.executable,'-B',str(HERE/'finalize.py'),'--mode','health',
                                   '--output',str(folder),'--exit-code','1'],capture_output=True)
            report = json.loads((folder/'result.json').read_bytes())
            self.assertEqual(proc.returncode,1)
            self.assertEqual((report['status'],report['phase'],report['last_event']),
                             ('process_failed','health','snapshot'))
            self.assertEqual(report['video']['status'],'interrupted')
            self.assertEqual(report['video']['streams']['first_person']['status'],'not_finalized')
            self.assertEqual(report['video']['streams']['first_person']['valid_frames'],1)

    def test_freeze_prevents_second_render_request(self):
        for case,stop,frames in [('frozen',0,1), ('late_freeze',2,2)]:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                sim = mock_health(self.data,case,folder)
                result = json.loads((folder/'result.json').read_bytes())
                video = json.loads((folder/'video.json').read_bytes())
                diag = json.loads((folder/'camera-diagnostics.json').read_bytes())['aliengo_0']
                self.assertEqual(sim.steps,stop)
                self.assertEqual(result['status'],'camera_unverified')
                self.assertFalse(result['camera_health']['verified'])
                self.assertEqual(video['frames'],frames)
                self.assertEqual(video['streams']['first_person']['missing_frames'],1)
                self.assertEqual(diag['last_failure']['stage'],'wait_viewport')
                self.assertFalse((folder/'camera-probe.json').exists())


if __name__ == '__main__':
    unittest.main()
