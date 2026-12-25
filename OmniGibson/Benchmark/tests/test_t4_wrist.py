"""Control-side boundaries. No GPU, keys, simulator, or remote service."""
import unittest
from unittest.mock import patch

import numpy as np

from test_t1_execution import Harness
from t4_placement import offset_from_fix, carried_point, bin_motion
from t4_temporal import WristHistory, different
from t4_contract import fuse_wrist, PICKS


def frame(step, level, travel):
    image = np.full((64, 64, 3), level, np.uint8)
    image[:10] = 0
    return dict(step=step, rgb=image, geometry=dict(position_m=[0., 0., travel]))


class HistoryTests(unittest.TestCase):
    def test_hold_cannot_displace_all_of_the_useful_lift(self):
        history = WristHistory()
        history.tick(1, None, lambda: self.fail('unneeded navigation render'))
        history.tick(2, 'descend', lambda: frame(2, 25, -.03))
        history.tick(3, 'close', lambda: frame(3, 50, 0.))
        for step in range(4, 72):
            i = min(4, step-3)
            history.tick(step, 'lift' if step < 8 else None, lambda: frame(step, 50+30*i, i*.015))
        samples, plans = history.select(frame(71, 170, .06))
        self.assertLessEqual(len(history.rising), 40)
        self.assertTrue(3 < samples['k4']['step'] < 7)
        self.assertEqual(plans[0], ['k3', 'k4', 'after'])
        self.assertEqual(plans[1][0], 'k2')
        with self.assertRaises(ValueError):
            history.tick(71, 'lift', lambda: None)

    def test_no_shortcut_from_motion_or_noise(self):
        self.assertFalse(different(frame(4, 11, 0.), frame(5, 12, .03)))
        history = WristHistory()
        history.tick(10, 'close', lambda: frame(10, 46, 0.))
        history.tick(11, 'lift', lambda: None)
        history.tick(12, 'lift', lambda: frame(12, 110, .06))
        self.assertEqual(history.select(frame(12, 120, .06))[1], [])
        self.assertEqual(history.missing, 1)

    def test_no_retry_on_near_duplicate_input(self):
        history = WristHistory()
        history.tick(2, 'descend', lambda: frame(2, 49, 0.))
        history.tick(3, 'close', lambda: frame(3, 50, 0.))
        history.tick(4, 'lift', lambda: frame(4, 100, .029))
        history.tick(5, 'lift', lambda: frame(5, 101, .030))
        self.assertEqual(history.select(frame(6, 155, .06))[1], [['k3', 'k4', 'after']])

    def test_two_visual_votes_do_not_replace_missing_encoder(self):
        packet = dict(agent='aliengo_0', skill=PICKS[0], feedback=dict(after=None))
        self.assertEqual(fuse_wrist(packet, 'succeeded', 'succeeded')['state'], 'unknown')
        packet['feedback']['after'] = dict(positions=[-1.56])
        self.assertEqual(fuse_wrist(packet, 'failed', 'failed')['state'], 'failed')
        self.assertTrue(fuse_wrist(packet, 'failed', 'succeeded')['conflict'])


class PlacementTests(unittest.TestCase):
    def test_payload_prior_rotates_with_the_wrist_and_never_defaults(self):
        offset = offset_from_fix([1.1, .3, 0.], [1., .3, .05], [1.,0.,0.,0.])
        inferred = carried_point(offset, [0., 0., .05], [0., 0., 0., 1.])
        np.testing.assert_allclose(inferred, [-.1,0.,0.], atol=1.e-10)
        with self.assertRaises(ValueError):
            carried_point(None, [0.,0.,0.], [1.,0.,0.,0.])
        with self.assertRaises(ValueError):
            bin_motion([0.,0.,1.], inferred, True)

    def test_tray_interlock_does_not_steer_and_release_can_finish(self):
        name, target = 'aliengo_0', '/World/quadrotor_0/basket'
        h = Harness(name=name)
        h.agent.set_attach_prim('/World/apple')
        h.aliengo_dog_stand_still = lambda name: None
        h._visual_load_offsets[name] = np.zeros(3)
        h.reset_aliengo_cache(name)
        h.begin_command(name)
        memory = h.agents_memory_dict[name]
        memory['placement'] = dict(phase='lower', frames=0, path='/World/apple')
        point = np.array([-.01, 0., 0.])
        support = []
        h._placement_observation = lambda *args: (point, support, dict(geometry_supported=False))
        def tick():
            return h.aliengo_arm_place(name, [[0.,0.,.3]], [[1.,0.,0.,0.]], 0, target,
                                       visual_place=True)
        with patch.object(h, '_aliengo_arm_move_to_pose', return_value=(False, False, {})) as move:
            tick()
            a = move.call_args[0][1].copy()
            point[0] = .01
            memory['placement'].pop('reference')
            tick()
            np.testing.assert_allclose(a, move.call_args[0][1])
        support.append(target)
        with patch.object(h, 'aliengo_arm_open_gripper', return_value=(True, True, {})):
            for _ in range(12):
                done, ok, info = tick()
                if done:
                    break
            self.assertTrue(done and ok, info)
            self.assertEqual(h.agent.detach_count, 1)
            self.assertNotIn(name, h._visual_load_offsets)

    def test_bin_targets_are_independent_of_private_apple_and_basket_poses(self):
        h = Harness()
        h.agent.set_attach_prim('/World/apple')
        memory = h.agents_memory_dict['franka_0']
        def tick():
            return h.franka_place('franka_0', [[.04,0.,1.]], [[0.,0.,1.,0.]], 0,
                                  '/World/wicker_basket_dgkhyn_0', visual_place=True)
        self.assertEqual(tick()[2]['reason'], 'missing_visual_bin_reference')
        h._visual_load_offsets['franka_0'] = np.zeros(3)
        obs = dict(center_xy=[0.,0.], rim=.9, floor=.89, bottom=.965,
                   gap=.075, source='basket', enclosed=True)
        private = np.array([0., 0., 1.])
        with patch('container_place.observe', return_value=(private, obs)), patch.object(
                h, '_franka_move_to_pose', return_value=(False, False, {})) as move:
            tick()
            first = move.call_args[0][1].copy()
            private[0] += .05
            obs.update(center_xy=[.01, .05], bottom=.935, rim=.99)
            tick()
            np.testing.assert_allclose(first, move.call_args[0][1])
            memory['container_place']['phase'] = 'descend'
            obs.update(gap=-.001, center_xy=private[:2])
            h.agent.position = np.array([.04,0.,.9])
            self.assertEqual(tick()[2]['reason'], 'visual_placement_release_interlock')
            self.assertEqual(h.agent.detach_count, 0)
