import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_t1_execution import Harness
import container_place


class RewrittenPlaceTests(unittest.TestCase):
    def setUp(self):
        self.h = Harness()
        self.h.agent.set_attach_prim('/World/apple_agveuv_0')
        self.support = '/World/wicker_basket_dgkhyn_0'
        self.p = np.array([0.,0.,1.])
        self.obs = dict(center_xy=np.zeros(2), rim=.9, floor=.89, bottom=.965,
                        gap=.075, source='basket', enclosed=True, speed_m_s=0.,spin_rad_s=0.)
        self.read = patch.object(container_place,'observe',return_value=(self.p,self.obs))
        self.read.start()
        self.addCleanup(self.read.stop)

    def tick(self):
        return self.h.franka_place('franka_0',[[0.,0.,1.]],[[0.,0.,1.,0.]],0,self.support)

    def test_native_sparse_ik_action_reaches_robot_unchanged(self):
        action = SimpleNamespace(joint_positions=np.array([.3,None],dtype=object),joint_indices=None)
        self.h.agent.compute_inverse_kinematics=lambda **kwargs:(action,True)
        sent=[]
        self.h.agent.apply_action=sent.append
        self.p[0]=.2
        self.assertFalse(self.tick()[0])
        self.assertIs(sent[0],action)
        self.assertIsNone(sent[0].joint_positions[-1])

    def test_open_boundaries_require_fresh_measurement(self):
        self.tick()
        for gap in [.00501,-.00001]:
            self.obs['gap']=gap
            self.assertEqual(self.tick()[2]['phase'],'descend')
            self.assertEqual(self.h.agents_memory_dict['franka_0']['container_place']['phase'],'descend')
        self.obs['gap']=.005
        self.tick()
        self.obs['gap']=0.
        self.tick()
        self.obs['gap']=.006
        self.assertEqual(self.tick()[2]['reason'],'release_window_lost')
        self.assertEqual(self.h.agent.detach_count,0)

    def test_unknown_bottom_and_lateral_drift_do_not_open(self):
        self.tick()
        self.obs['gap']=None
        self.assertEqual(self.tick()[2]['reason'],'container_floor_unavailable')
        self.obs['gap']=.002
        self.p[0]=.04
        self.assertEqual(self.tick()[2]['reason'],'left_container_column')
        self.assertEqual(self.h.agent.detach_count,0)

    def test_logged_release_frame_sends_command_and_waits_for_measured_open(self):
        self.tick()  # above to descend
        self.p[0]=.0119
        self.obs['gap']=.003547191619873047
        self.tick()
        self.tick()  # two aligned confirmations
        self.obs['center_xy']=np.array([-.5528395801782608,7.78185100139141])
        self.p[:]=[-.5634704232215881,7.775688171386719,.8432139158248901]
        self.h.agent.gripper.position=0.
        done,ok,info=self.tick()
        self.assertFalse(done)
        self.assertAlmostEqual(info['xy_error_m'],.012288014383072029)
        self.assertEqual(info['open_command_count'],1)
        self.assertEqual(self.h.agent.gripper.target,1.)
        self.assertEqual(self.h.agent.detach_count,0)
        self.h.agent.gripper.position=1.
        self.h.agent.position=np.array([-.559,7.775,.857])
        self.tick()
        self.assertEqual(self.h.agent.detach_count,1)
        self.obs['speed_m_s']=.108
        for _ in range(6):
            done,ok,info=self.tick()
            self.assertFalse(done)
            self.assertEqual(info['phase'],'settle')
            self.assertIsNone(self.h.agent.target)
        self.obs['speed_m_s']=.012
        goals=[]
        for _ in range(70):
            done,ok,info=self.tick()
            if 'tcp_goal_m' in info:
                goals.append(info['tcp_goal_m'])
                self.assertEqual(self.h.agent.gripper.target,1.)
            if done: break
            self.h.agent.step()
        self.assertTrue(done and ok)
        self.assertGreaterEqual(info['retreat_height_m'],.085)
        self.assertGreater(len(goals),20)
        np.testing.assert_allclose(np.array(goals)[:,:2],np.tile([-.559,7.775],(len(goals),1)))
        self.assertTrue(np.all(np.diff(np.array(goals)[:,2]) <= .004001))
        self.assertEqual(info['release_verification_frames'],5)
        self.assertEqual(info['open_command_count'],2)

    def release(self):
        self.h.agent.position=np.array([0.,0.,1.])
        self.h.agent.gripper.position=1.
        self.tick()
        self.obs['gap']=.002
        for _ in range(3): self.assertFalse(self.tick()[0])
        self.assertEqual(self.h.agent.detach_count,1)

    def test_apple_ejected_during_vertical_exit_is_a_failure(self):
        self.release()
        for _ in range(5): self.assertFalse(self.tick()[0])
        self.obs['speed_m_s']=4.05
        done,ok,info=self.tick()
        self.assertTrue(done and not ok)
        self.assertEqual(info['phase'],'clear_basket')
        self.assertEqual(info['reason'],'released_object_ejected')

    def test_post_release_roll_requires_surrounding_walls(self):
        self.release()
        self.p[0]=.021
        self.assertFalse(self.tick()[0])
        self.obs['enclosed']=False
        self.assertEqual(self.tick()[2]['reason'],'released_object_left_floor')

    def test_missing_speed_and_perpetual_spin_cannot_pass(self):
        self.release()
        self.obs['spin_rad_s']=.51
        for _ in range(79): self.assertFalse(self.tick()[0])
        self.assertEqual(self.tick()[2]['reason'],'released_object_not_settled')
        self.obs['speed_m_s']=None
        self.assertEqual(self.tick()[2]['reason'],'release_velocity_unavailable')

    def test_frozen_retreat_cannot_pass(self):
        self.release()
        for _ in range(155):
            done,ok,info=self.tick()
            if done: break
        self.assertTrue(done and not ok)
        self.assertEqual(info['reason'],'vertical_retreat_stalled')

    def enter_logged_verification(self):
        self.release()
        self.obs.update(center_xy=np.array([-.5528395802,7.7818510014]),
                        gap=0.,bottom=.8094195127,floor=.8094195127,rim=.837824)
        self.p[:]=[-.5659072995,7.7793135643,.8388530016]
        # Reconstruct the actual release reference from the logged TCP height
        # and retreat_height_m. The first clear_basket sample is a step later.
        start_z=.9326179506378602-.08494954818463485
        self.h.agent.position=np.array([-.577720159,7.776791681,start_z])
        for _ in range(5): self.assertFalse(self.tick()[0])
        count=len(self.h.holds)
        for _ in range(35):
            done,ok,info=self.tick()
            self.assertFalse(done)
            self.h.agent.step()
            if info.get('tcp_goal_m',[0,0,0])[2] >= start_z+.090-1e-8: break
        self.h.agent.position[:]=[-.5758950055,7.7776871399,.9328763212280988]
        self.assertEqual(self.tick()[2]['phase'],'clear_basket')
        self.assertEqual(len(self.h.holds),count)
        self.assertEqual(self.h.agents_memory_dict['franka_0']['container_place']['phase'],'verify_release')
        return start_z

    def test_v18_last_sample_below_85mm_corrects_then_requires_five_new_frames(self):
        start_z=self.enter_logged_verification()
        for i in range(4):
            self.assertEqual(self.tick()[2]['release_verification_frames'],i+1)
        self.h.agent.position[:]=[-.5763722553,7.7774890872,.9326179506378602]
        done,ok,info=self.tick()
        self.assertFalse(done or ok)
        self.assertAlmostEqual(info['retreat_margin_m']*1000,-.050451815365,places=7)
        self.assertEqual(info['release_verification_frames'],0)
        self.assertEqual(info['retreat_corrections'],1)
        self.assertAlmostEqual(self.h.agent.target[0][2],start_z+.09)
        self.assertEqual(self.h.agent.gripper.target,1.)
        self.h.agent.step()
        self.assertFalse(self.tick()[0])
        for i in range(1,6):
            done,ok,info=self.tick()
            self.assertEqual(info['release_verification_frames'],i)
            self.assertEqual((done,ok),(i==5,i==5))
        self.assertEqual(self.h.agent.detach_count,1)
        self.assertAlmostEqual(info['required_retreat_m'],.085)
        self.assertAlmostEqual(info['retreat_height_m'],.09)

    def test_clearance_does_not_override_a_displaced_apple(self):
        self.enter_logged_verification()
        self.h.agent.position[2]=.9326179506378602
        self.p[0]+=.09
        done,ok,info=self.tick()
        self.assertTrue(done and not ok)
        self.assertEqual(info['reason'],'released_object_left_floor')

    def test_drift_in_verification_blocks_horizontal_return(self):
        self.enter_logged_verification()
        self.h.agent.position[0]+=.015
        self.assertEqual(self.tick()[2]['reason'],'vertical_retreat_drift')

    def test_continual_droop_does_not_reset_motion_budget(self):
        start=self.enter_logged_verification()
        for i in range(310):
            self.h.agent.position[2]=start+(.0849 if i%2==0 else .086)
            done,ok,info=self.tick()
            if done:break
        self.assertTrue(done and not ok)
        self.assertEqual(info['reason'],'vertical_retreat_stalled')
        self.assertGreater(info['retreat_corrections'],1)

    def test_hysteresis_only_applies_after_entry_and_inside_column(self):
        self.tick()
        self.obs['gap']=.00355
        self.p[0]=.012288
        for _ in range(3):
            self.assertEqual(self.tick()[2]['phase'],'descend')
        self.p[0]=.011
        self.tick()
        self.tick()
        self.p[0]=.0181
        _,ok,info=self.tick()
        self.assertFalse(ok)
        self.assertEqual(info['reason'],'left_container_column_before_release')
        self.assertEqual(info['open_command_count'],0)
        self.assertEqual(self.h.agent.detach_count,0)
