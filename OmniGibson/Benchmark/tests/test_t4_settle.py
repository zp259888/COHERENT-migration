"""Offline stop-and-measure regression. No Isaac, VLM, or object metadata."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from t4_settle import MotionBlocked, SampleClock, SettleWindow, STABLE_STEPS
from t4_franka_observe import ObserveMotion as PandaMotion
from t4_dog_observe import ObserveMotion as DogMotion
from test_t4_dog_observe import plant, geometry, run
from test_t4_franka_observe import Arm


class MeasurementTests(unittest.TestCase):
    def test_simulation_time_and_discontinuities(self):
        sim = NS(current_time=100.)
        with patch.dict(sys.modules, omnigibson=NS(sim=sim)):
            clock = SampleClock()
            self.assertEqual(clock.source,'simulation_time')
            self.assertIsNone(clock.sample(0)[1])
            sim.current_time += .040
            self.assertAlmostEqual(clock.sample(1)[1],.04)
            sim.current_time += .015
            self.assertAlmostEqual(clock.sample(2)[1],.015)
            for value in (sim.current_time, 100., 101., float('nan')):
                sim.current_time = value
                with self.assertRaisesRegex(MotionBlocked,'observation_clock_discontinuity'):
                    clock.sample(3)

    def test_measured_time_controls_joint_jump_and_differentiation(self):
        for dt,blocked in ((.015,True),(.040,False)):
            h=plant()
            times=iter([30.,30.+dt])
            motion=DogMotion(h,geometry=geometry(h.agent),clock=lambda: next(times))
            self.assertEqual(motion.tick()['status'],'running')
            # Use the wrist roll axis so the position branch cannot mask
            # the comparison. The encoder delta is 0.04 rad in both trials.
            h.agent.q[-1] += .04
            h.agent.update_pose()
            result=motion.tick()
            self.assertEqual(result['reason']=='observation_joint_jump',blocked,result)
            self.assertAlmostEqual(motion.trace[-1]['difference_rad_s'][-1],.04/dt)

    def test_delayed_clock_cannot_certify_an_observation(self):
        h=plant()
        motion=DogMotion(h,geometry=geometry(h.agent),clock=lambda: 3.)
        motion.tick()
        result=motion.tick()
        self.assertEqual(result['reason'],'observation_clock_discontinuity')
        self.assertFalse(result['capture_candidate'])
        self.assertEqual(h.holds,[h.agent.name])

    def test_cumulative_creep_and_attitude_wobble_never_qualify(self):
        for cause in ('joints','tcp','angle'):
            window=SettleWindow()
            for i in range(30):
                record={}
                window.begin(i,record)
                q=np.array([.0017*i if cause=='joints' else 0.])
                tcp=np.array([.0005*i if cause=='tcp' else 0.,0.,0.])
                rot=Rotation.from_rotvec([.011*(i%2) if cause=='angle' else 0.,0.,0.])
                reason=window.update(q,np.zeros_like(q),2.5,tcp,rot,True,True,record)
                self.assertNotEqual(window.phase,'ready')
                if reason:
                    break
            self.assertEqual(reason,'observation_settle_timeout')
            self.assertFalse(window.capture_candidate)


class WristTests(unittest.TestCase):
    @staticmethod
    def panda(held=True):
        arm=Arm()
        if held:
            arm.fingers[:]=[.034,.032]
            arm.sensor.get_rigid_body_raw_data.return_value=[object()]
        system=NS(agents_dict={arm.name:arm},hold_agent=Mock())
        motion=PandaMotion(system,mode='inspect' if held else 'search',geometry=arm.frame())
        return motion,arm

    def test_no_more_ik_commands_after_hold(self):
        h=plant()
        a=h.agent
        del a.object_position, a.attached_prim_list
        motion=DogMotion(h,geometry=geometry(a))
        result=run(motion,a)
        self.assertEqual(result['status'],'ready')
        rows=motion.trace
        self.assertEqual(len(rows),result['steps']+1)
        self.assertEqual([row['step'] for row in rows],list(range(len(rows))))
        self.assertEqual([r['motion_phase'] for r in rows].count('hold'),1)
        self.assertEqual(len(a.commands),sum(r['motion_phase']=='move' for r in rows))
        self.assertEqual(rows[-1]['pose_stable_steps'],STABLE_STEPS)
        self.assertTrue(all(x['command_rad'] is None for x in rows[-STABLE_STEPS:]))
        self.assertEqual(rows[-1]['contact_bits'],[True,True])
        self.assertEqual(rows[-1]['names'],a.model.names)
        self.assertTrue(all(len(x['measured_rad_s'])==6 for x in rows))
        self.assertEqual(rows[-1]['test'],'quiet')
        json.dumps(rows,allow_nan=False)
        self.assertEqual(result,motion.tick())
        self.assertEqual(len(rows),result['steps']+1)

    def test_fc9uowot_static_encoder_conflict_never_releases_transport(self):
        for sensed in (.081,.501985788):
            h=plant()
            h.agent.velocities[12]=sensed
            motion=DogMotion(h,geometry=geometry(h.agent))
            result=run(motion,h.agent)
            self.assertEqual(result['reason'],'observation_velocity_disagreement')
            self.assertEqual(result['status'],'blocked')
            self.assertEqual(result['stable_steps'],0)
            self.assertLess(result['steps'],80)
            self.assertGreaterEqual(result['pose_stable_steps'],6)
            self.assertTrue(result['capture_candidate'])
            self.assertTrue(all(r['contact_bits']==[True,True] for r in motion.trace))
            self.assertGreaterEqual(motion.trace[-1]['hold_seconds'],.47999)
            self.assertTrue(all(r['difference_rad_s']==[0.]*6 for r in motion.trace[-6:]))

    def test_held_franka_velocity_bias_and_open_search(self):
        for held in (True,False):
            motion,arm=self.panda(held)
            for _ in range(81):
                arm.velocity[1]=-.39
                result=motion.tick()
                if result['status']!='running':
                    break
                arm.step()
            self.assertEqual(result['reason'],'observation_velocity_disagreement')
            self.assertEqual(result['capture_candidate'],held)
            self.assertEqual(result['stable_steps'],0)
            self.assertEqual(motion.trace[-1]['contact_bits'],[held,held])
            self.assertEqual(len(motion.trace[-1]['joints_rad']),7)

    def test_signed_oscillation_does_not_become_a_capture_candidate(self):
        h=plant()
        motion=DogMotion(h,geometry=geometry(h.agent))
        for n in range(81):
            h.agent.velocities[14]=(-1.)**n*.4
            result=motion.tick()
            if result['status']!='running':
                break
            h.agent.step()
        self.assertEqual(result['reason'],'observation_settle_timeout')
        self.assertFalse(result['capture_candidate'])
        self.assertEqual(result['stable_steps'],0)

    def test_post_braking_transient_can_recover_but_needs_three_new_ticks(self):
        h=plant()
        h.agent.velocities[13]=-.50
        motion=DogMotion(h,geometry=geometry(h.agent))
        for _ in range(80):
            result=motion.tick()
            self.assertEqual(result['status'],'running')
            h.agent.step()
            if result['pose_stable_steps']==4:
                break
        self.assertEqual(result['stable_steps'],0)
        h.agent.velocities[:]=0.
        for n in range(1,STABLE_STEPS+1):
            result=motion.tick()
            self.assertEqual(result['stable_steps'],n)
            if n<STABLE_STEPS:
                self.assertEqual(result['status'],'running')
                h.agent.step()
        self.assertEqual(result['status'],'ready')

    def test_hold_never_exempts_contact_or_hard_speed_limit(self):
        for cause in ('lost_finger_contact','observation_overspeed'):
            h=plant()
            motion=DogMotion(h,geometry=geometry(h.agent))
            for _ in range(80):
                result=motion.tick()
                h.agent.step()
                if result['motion_phase']=='hold':
                    break
            if cause=='lost_finger_contact':
                h.agent.touch.clear()
            else:
                h.agent.velocities[15]=3.
            result=motion.tick()
            self.assertEqual((result['status'],result['reason']),('blocked',cause))
            self.assertFalse(result['capture_candidate'])
            self.assertIsNone(motion.trace[-1]['command_rad'])


if __name__=='__main__':
    unittest.main()
