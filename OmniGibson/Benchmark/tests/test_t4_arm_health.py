"""No Isaac dependency. Exercise both timing boundaries and actuator vetoes."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_t1_apple_approach import Z1Plant
from test_t1_execution import ExecutionRunner, Harness, move
from physical_agent_pose import PoseUnavailable
import t4_arm_health as health
from t4_touch import FingerContactError


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.dog = Z1Plant()
        self.dog.name = 'aliengo_0'
        self.arm = NS(name='franka_0', _ik_solver=Mock())
        hand = (np.array([2., 2., .3]), np.array([1., 0., 0., 0.]))
        self.arm.get_arm_base_position_orientation = lambda: (np.array([1.6, 2., 0.]), hand[1])
        self.arm.get_ee_position_orientation = lambda: hand
        self.arm.get_ee_fk_position_orientation = lambda: hand
        self.agents = [self.dog, self.arm, NS(name='quadrotor_0')]
        self.handle = 9
        self.calls = []
        for agent in self.agents[:2]:
            agent.prim_path = '/World/' + agent.name
            agent._handle = 6
            base, wrist, fingers = health._LINKS[agent.name]
            agent._links = {link: dict(handle=9) for link in fingers}
            agent.arm_pose_diagnostics = {link: dict(path=agent.prim_path+'/'+link, valid=True,
                source='PhysX_dynamic_control/get_rigid_body', retries=0) for link in (base, wrist)}
        dc = NS(get_rigid_body=lambda path: self.handle, find_articulation_body=lambda tree, link: 9)
        api = NS(INVALID_HANDLE=0, acquire_dynamic_control_interface=lambda: dc)
        def warm(agent):
            self.calls.append(agent.name)
            self.handle = 13
            return dict(agent=agent.name, warmed=True, configured=True, generation=1,
                        paths=[agent.prim_path+'/'+f for f in health._LINKS[agent.name][2]])
        for ctx in (patch.dict(sys.modules, {'omni.isaac.dynamic_control': NS(_dynamic_control=api)}),
                    patch.object(health, 'warm_finger_contacts', side_effect=warm),
                    patch.object(health, 'finger_contact_reader', return_value=lambda: [])):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.probe = health.ArmHealth(self.agents, self.save)

    def save(self, data):
        self.report = json.loads(json.dumps(data, allow_nan=False))

    def test_refresh_both_arms_without_extra_control(self):
        self.probe.start()
        self.assertFalse(self.report['verified'])
        self.assertEqual(self.calls, ['aliengo_0', 'franka_0'])
        for step in range(1, 121):
            self.probe.after_step(step)
        self.assertTrue(self.report['verified'])
        samples = self.report['samples']
        self.assertEqual([r['phase'] for r in samples[::2]],
                         ['before_touch', 'after_touch', 'after_step', 'ready'])
        self.assertFalse(samples[2]['handles']['gripperStator']['same_handle'])
        self.assertEqual(self.dog._links['gripperStator']['handle'], 13)
        self.assertEqual(self.arm._links['panda_leftfinger']['handle'], 13)
        self.assertEqual(self.dog.commands, [])
        self.assertNotIn('quadrotor_0', self.report['runtime'])

    def test_disappearing_body_after_physics(self):
        self.probe.start()
        self.handle = 0
        with self.assertRaisesRegex(health.ArmHealthError, 'link_handle_unavailable'):
            self.probe.after_step(1)
        self.assertEqual(self.report['failed_phase'], 'after_step')
        self.assertFalse(self.report['verified'])

    def test_real_fk_mismatch_before_preload(self):
        self.dog.position[0] += .0151
        with self.assertRaisesRegex(health.ArmHealthError, 'arm_model_pose_mismatch'):
            self.probe.start()
        self.assertEqual(self.calls, [])
        self.assertFalse(self.report['verified'])

    def test_no_finger_binding(self):
        with patch.object(health, 'warm_finger_contacts', side_effect=FingerContactError('missing')):
            with self.assertRaisesRegex(health.ArmHealthError, 'missing'):
                self.probe.start()
        self.assertEqual(self.report['failed_phase'], 'warm')
        self.assertFalse(self.report['verified'])

    def test_new_measurement_required_after_last_physics_tick(self):
        self.probe.start()
        self.probe.after_step(1)
        self.arm.get_ee_position_orientation = Mock(side_effect=PoseUnavailable('wrist_pose_unavailable', {}))
        with self.assertRaisesRegex(health.ArmHealthError, 'wrist_pose_unavailable'):
            self.probe.after_step(120)
        self.assertEqual(self.report['failed_agent'], 'franka_0')
        self.assertFalse(self.report['verified'])

    def test_dispatch_preserves_pose_failure(self):
        skill = Harness()
        diagnostic = dict(valid=False, retries=1, path='/World/franka_0/panda_hand')
        skill.franka_move_with_waypoints = Mock(side_effect=PoseUnavailable('wrist_pose_unavailable', diagnostic))
        result = ExecutionRunner(skill, skill.agent.step).run(move())['franka_0']
        self.assertFalse(result['success'])
        self.assertEqual(result['reason'], 'wrist_pose_unavailable')
        self.assertEqual(result['info']['pose_diagnostic'], diagnostic)
        self.assertEqual(skill.agent.control_count, 0)
