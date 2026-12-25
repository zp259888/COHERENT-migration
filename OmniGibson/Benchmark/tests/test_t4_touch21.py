"""Exercise contact registration order without Isaac or scene state."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physical_agent_pose import PoseUnavailable
from t4_touch import (FingerContactError, configure_finger_contacts, finger_contact_reader,
                      invalidate_finger_contacts, warm_finger_contacts)
from test_t1_execution import Harness


DOG = 'aliengo_0'
ARM = 'franka_0'
FINGERS = {DOG: ('gripperStator', 'gripperMover'), ARM: ('panda_leftfinger', 'panda_rightfinger')}


class TouchTests(TestCase):
    def setUp(self):
        self.agents = {name: NS(name=name, prim_path='/World/'+name) for name in FINGERS}
        self.dog = self.agents[DOG]
        self.stage = Mock(spec=['GetPrimAtPath'])
        self.prims = {}
        self.schema = Mock()
        self.schema.side_effect = lambda prim: prim.report
        self.schema.Apply.side_effect = self.apply
        for name, agent in self.agents.items():
            for finger in FINGERS[name]:
                prim = Mock(spec=['IsValid', 'HasAPI', 'report'])
                prim.IsValid.return_value = True
                prim.HasAPI.return_value = False
                prim.report.GetThresholdAttr.return_value.Get.return_value = 1.
                self.prims[agent.prim_path+'/'+finger] = prim
        self.stage.GetPrimAtPath.side_effect = self.prims.__getitem__
        self.sensor = Mock(spec=['get_rigid_body_raw_data'])
        self.sensor.get_rigid_body_raw_data.return_value = []
        self.acquire = Mock(return_value=self.sensor)
        usd = NS(get_context=lambda: NS(get_stage=lambda: self.stage))
        modules = {'omni': NS(usd=usd), 'omni.usd': usd, 'omni.isaac': NS(),
                   'omni.isaac.sensor': NS(_sensor=NS(acquire_contact_sensor_interface=self.acquire)),
                   'pxr': NS(PhysxSchema=NS(PhysxContactReportAPI=self.schema))}
        shim = patch.dict(sys.modules, modules)
        shim.start()
        self.addCleanup(shim.stop)

    def apply(self, prim):
        prim.HasAPI.return_value = True
        return prim.report

    def test_both_arms_configure_before_contact_read_and_never_write_during_pick(self):
        for name, agent in self.agents.items():
            config = configure_finger_contacts(agent)
            self.assertFalse(config['warmed'])
            self.assertEqual(config['paths'], [agent.prim_path+'/'+f for f in FINGERS[name]])
            for path in config['paths']:
                self.prims[path].report.CreateThresholdAttr.return_value.Set.assert_called_once_with(0.)
            with self.assertRaisesRegex(FingerContactError, 'not_ready'):
                finger_contact_reader(agent, FINGERS[name])
        self.acquire.assert_not_called()
        self.assertEqual(self.schema.Apply.call_count, 4)
        for agent in self.agents.values():
            report = warm_finger_contacts(agent)
            self.assertTrue(report['warmed'])
            json.dumps(report)
        self.assertEqual(self.sensor.get_rigid_body_raw_data.call_count, 4)
        self.stage.GetPrimAtPath.side_effect = AssertionError('USD query during a pick')
        self.acquire.side_effect = AssertionError('sensor acquisition during a pick')
        self.sensor.get_rigid_body_raw_data.side_effect = [[], [object()], [object()], []]*2
        for name, agent in self.agents.items():
            read = finger_contact_reader(agent, FINGERS[name])
            self.assertEqual(read(), [FINGERS[name][1]])
            self.assertEqual(read(), [FINGERS[name][0]])
        self.assertEqual(self.schema.Apply.call_count, 4)

    def test_preconfigured_fingers_are_not_rewritten(self):
        for prim in self.prims.values():
            prim.HasAPI.return_value = True
            prim.report.GetThresholdAttr.return_value.Get.return_value = 0.
        configure_finger_contacts(self.dog)
        warm_finger_contacts(self.dog)
        self.schema.Apply.assert_not_called()
        for prim in self.prims.values():
            prim.report.CreateThresholdAttr.assert_not_called()

    def test_stale_reader_after_reset_and_failed_rewarm(self):
        configure_finger_contacts(self.dog)
        warm_finger_contacts(self.dog)
        read = finger_contact_reader(self.dog, FINGERS[DOG])
        invalidate_finger_contacts(self.dog)
        with self.assertRaisesRegex(FingerContactError, 'stale'):
            read()
        warm_finger_contacts(self.dog)
        with self.assertRaisesRegex(FingerContactError, 'stale'):
            read()
        renewed = finger_contact_reader(self.dog, FINGERS[DOG])
        self.assertEqual(renewed(), [])
        self.sensor.get_rigid_body_raw_data.side_effect = [[], None]
        with self.assertRaisesRegex(FingerContactError, 'read_failed'):
            warm_finger_contacts(self.dog)
        with self.assertRaisesRegex(FingerContactError, 'stale'):
            renewed()
        with self.assertRaisesRegex(FingerContactError, 'not_ready'):
            finger_contact_reader(self.dog, FINGERS[DOG])

    def test_read_failure_invalidates_binding_without_reinitializing(self):
        configure_finger_contacts(self.dog)
        warm_finger_contacts(self.dog)
        read = finger_contact_reader(self.dog, FINGERS[DOG])
        self.sensor.get_rigid_body_raw_data.side_effect = RuntimeError('offline')
        with self.assertRaisesRegex(FingerContactError, 'read_failed'):
            read()
        with self.assertRaisesRegex(FingerContactError, 'stale'):
            read()
        self.acquire.assert_called_once()

    def test_wrong_robot_wrong_path_and_missing_report_are_rejected(self):
        with self.assertRaisesRegex(FingerContactError, 'unknown_finger_mount'):
            configure_finger_contacts(NS(name=DOG, prim_path='/World/franka_0'))
        with self.assertRaisesRegex(FingerContactError, 'not_configured'):
            warm_finger_contacts(self.dog)
        configure_finger_contacts(self.dog)
        warm_finger_contacts(self.dog)
        with self.assertRaisesRegex(FingerContactError, 'not_ready'):
            finger_contact_reader(self.dog, FINGERS[ARM])
        self.prims['/World/aliengo_0/gripperMover'].HasAPI.return_value = False
        with self.assertRaisesRegex(FingerContactError, 'report_unavailable'):
            warm_finger_contacts(self.dog)

    def _starting_pick(self):
        skill = Harness(name=DOG)
        skill.agent.name, skill.agent.prim_path = DOG, '/World/'+DOG
        skill.agent.finger_link_names = FINGERS[DOG]
        path = '/World/apple_agveuv_0'
        skill._pick_states[DOG] = dict(phase='approach', target=path, visual_target=True, index=0)
        a = np.sqrt(.5)
        return skill, lambda: skill.aliengo_arm_pick(
            DOG, path, np.array([[.23, .1, .3]]), np.array([[a, 0., a, 0.]]), 0, visual_target=True)

    def test_missing_preflight_stops_approach_before_motion(self):
        skill, pick = self._starting_pick()
        with patch('apple_approach.open_jaw_geometry', return_value=(np.zeros(3), {})):
            done, ok, info = pick()
        self.assertTrue(done and not ok)
        self.assertEqual(info['reason'], 'finger_contact_unavailable')
        self.assertEqual(skill.agent.control_count, 0)
        self.acquire.assert_not_called()

    def test_wrist_failure_keeps_its_specific_diagnostic(self):
        skill, pick = self._starting_pick()
        failure = PoseUnavailable('wrist_pose_unavailable', {'attempts': 2})
        with patch('apple_approach.open_jaw_geometry', side_effect=failure), \
                self.assertRaises(PoseUnavailable) as caught:
            pick()
        self.assertIs(caught.exception, failure)
        self.assertEqual(skill.agent.control_count, 0)
