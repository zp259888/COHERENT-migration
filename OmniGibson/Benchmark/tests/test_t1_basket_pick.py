"""Replay measured Franka endpoints through the pick and execution state machines."""
import unittest

import numpy as np

from test_t1_execution import Agent, ExecutionRunner, Harness, pick


APPLE = '/World/apple_agveuv_0'
LIVE = np.array([-.65109998, 7.39109325, .98610151])
RESIDUAL = np.array([-.64415501, 7.38988336, .99853619]) - LIVE


MEASURED_TCP = np.array([-.637202024,7.433929965,1.026046226])
MEASURED_APPLE = np.array([-.631893575,7.4235072,1.008235097])
FINGERS = dict(panda_leftfinger=[-.59552902,7.43440866,1.06635594],
               panda_rightfinger=[-.67587149,7.43276596,1.06888032])


def run_pick(residual=RESIDUAL, contacts=True, timeout=False, lose_target=False,
             measured=False, stuck=False, follows=True, offset_pinch=False):
    agent = Agent()
    agent.position = np.array([-.87928834, 7.55503079, .99480748])
    agent.object_position = LIVE.copy()
    agent.object_follows = follows
    if measured:
        agent.gripper.joint_closed_positions = np.array([.025,.025])
        agent.pinch = np.array([.025,.025])
        agent.command_finger_positions = lambda q: setattr(agent,'pinch',q.copy())
        agent.gripper.get_joint_positions = lambda: agent.pinch+(.04-agent.pinch)*agent.gripper.position
    donor = Agent()
    donor.set_attach_prim(APPLE)
    h = Harness(agent)
    h.agents_dict['quadrotor_0'] = donor
    h.agents_memory_dict['quadrotor_0'] = {}
    command = pick(path=APPLE)
    args = command['franka_0'][1]
    args.update(waypoint_pos=[LIVE.tolist()], waypoint_ori=[[0.,0.,1.,0.]])
    def observe(name, path):
        both = contacts and (stuck or agent.gripper.position < .6) and np.linalg.norm(agent.position-agent.object_position)<.025
        if measured:
            if offset_pinch:
                both = both and agent.gripper.get_joint_positions()[1] <= .0231
            h._last_grasp_evidence[name] = dict(
                finger_world_poses={key:dict(valid=True,position=(LIVE+value-MEASURED_APPLE).tolist())
                                    for key,value in FINGERS.items()},
                touching_fingers=list(FINGERS) if both else ['panda_leftfinger'],
                robot_contact_pairs=[['/World/franka_0/panda_hand', path+'/base_link']])
        return agent.object_position.copy(), agent.position.copy(), both
    h._grasp_observation = observe
    def step():
        state = h._pick_states['franka_0']
        if timeout and state.get('above_basket') and state.get('basket_stall', 0) >= 1:
            raise TimeoutError('harness_command_wall_seconds')
        agent.step()
        if stuck:
            agent.gripper.position = 1.
        if state.get('above_basket') and state['phase'] in ('approach', 'close', 'contact_check'):
            agent.position = LIVE+residual
        if lose_target and state['phase'] == 'close':
            agent.object_position[0] += .02
    result = ExecutionRunner(h, step).run(command)['franka_0']
    return result, agent, donor


class BasketPickTests(unittest.TestCase):
    def test_logged_palm_and_one_finger_report_allow_attempt_but_not_transfer(self):
        for contacts, stuck in ((True,False),(False,False),(True,True)):
            with self.subTest(contacts=contacts,stuck=stuck):
                result,agent,donor=run_pick(MEASURED_TCP-MEASURED_APPLE, measured=True,
                                           contacts=contacts,stuck=stuck)
                trace=result['info']['basket_trace']
                self.assertEqual(trace[2]['phase'],'close_command')
                self.assertAlmostEqual(trace[1]['jaw_geometry']['closing_axis_error_m'],.005094,places=5)
                if contacts and not stuck:
                    self.assertTrue(result['success'],result)
                    self.assertEqual(trace[-1]['phase'],'contact_verified')
                    self.assertFalse(donor.attached_prim_list)
                else:
                    self.assertEqual(result['info']['reason'],'empty_grasp_or_missing_contact')
                    self.assertEqual(agent.attach_count,0)
                    self.assertIn(APPLE,donor.attached_prim_list)
                    self.assertGreaterEqual(agent.pinch[1],.020)
                    self.assertAlmostEqual(agent.pinch[0],.025)

    def test_only_free_finger_advances_when_left_already_touches(self):
        result,agent,donor=run_pick(MEASURED_TCP-MEASURED_APPLE,measured=True,offset_pinch=True)
        self.assertTrue(result['success'],result)
        np.testing.assert_allclose(agent.pinch,[.025,.023])
        self.assertFalse(donor.attached_prim_list)
        self.assertEqual(agent.attach_count,1)

    def test_measured_jaw_cannot_admit_bad_alignment(self):
        for offset in ([.010,0.,.012],[0.,.015,.012],[0.,0.,.023]):
            result,agent,donor=run_pick(np.array(offset),measured=True)
            self.assertEqual(result['info']['reason'],'basket_approach_stalled')
            self.assertEqual(agent.attach_count,0)
            self.assertIn(APPLE,donor.attached_prim_list)

    def test_no_follow_after_transfer_fails_lift(self):
        result,_,_=run_pick(follows=False)
        self.assertEqual(result['info']['reason'],'grasp_lift_verification_failed')

    def test_observed_endpoint_can_close_then_verify(self):
        self.assertGreater(np.linalg.norm(RESIDUAL), .008)
        result, agent, donor = run_pick()
        self.assertTrue(result['success'], result)
        self.assertEqual(result['info']['verification_frames'], 5)
        self.assertEqual([s['phase'] for s in result['info']['basket_trace']],
                         ['basket_align','basket_descend','close_command','contact_verified'])
        self.assertEqual(agent.attach_count, 1)
        self.assertFalse(donor.attached_prim_list)

    def test_nearby_without_contact_cannot_take_ownership(self):
        result, agent, donor = run_pick(contacts=False)
        self.assertEqual(result['info']['reason'], 'empty_grasp_or_missing_contact')
        self.assertFalse(agent.attached_prim_list)
        self.assertIn(APPLE, donor.attached_prim_list)

    def test_bad_lateral_or_vertical_alignment_stops_with_pose_evidence(self):
        for offset in ([.013,0,0], [0,0,.023], [0,0,-.012]):
            with self.subTest(offset=offset):
                result, agent, donor = run_pick(residual=np.array(offset))
                self.assertEqual(result['info']['reason'], 'basket_approach_stalled')
                np.testing.assert_allclose(result['info']['tcp_minus_apple_m'], offset, atol=1e-7)
                np.testing.assert_allclose(result['info']['wrist_goal_m'], LIVE+[0,0,.009])
                self.assertEqual(agent.attach_count, 0)
                self.assertIn(APPLE, donor.attached_prim_list)

    def test_shift_before_close_leaves_apple_in_basket(self):
        result, agent, donor = run_pick(lose_target=True)
        self.assertEqual(result['info']['reason'], 'apple_outside_capture_window_before_close')
        self.assertEqual(agent.attach_count, 0)
        self.assertIn(APPLE, donor.attached_prim_list)

    def test_wall_timeout_preserves_last_phase_and_measurements(self):
        result, agent, donor = run_pick(residual=np.array([.02,0.,0.]), timeout=True)
        self.assertEqual(result['info']['reason'], 'command_wall_timeout')
        self.assertEqual(result['info']['phase'], 'basket_descend')
        np.testing.assert_allclose(result['info']['tcp_minus_goal_m'], [.02,0.,-.009], atol=1e-7)
        self.assertIn(APPLE, donor.attached_prim_list)
