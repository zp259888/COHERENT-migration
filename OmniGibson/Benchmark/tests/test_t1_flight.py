"""Direct-runner regression for the loaded task's takeoff, cruise and landing."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as R
from test_t1_execution import Agent, Harness, NS, ExecutionRunner, ExecutionPolicy


def euler(q):
    return R.from_quat(np.asarray(q)[[1,2,3,0]]).as_euler('xyz')


def quat(e):
    return R.from_euler('xyz', e).as_quat()[[3,0,1,2]]


class FlightTests(unittest.TestCase):
    def setUp(self):
        self.name = 'quadrotor_0'
        self.h = Harness(name=self.name)
        self.a = self.h.agent
        self.a.base_position = np.array([1.7917664, 7.0032868, .0852538])
        self.a.active = False
        self.h._default_quadrotor_delta_pos = .02
        self.h._default_quadrotor_delta_turn = np.deg2rad(6.)
        self.ref = []
        self.samples = []
        self.a.set_flight_target = lambda p,q: self.ref.append((p.copy(),q.copy()))
        self.disturbance = np.array([-.009, .011, -.005])
        def physics():
            p,q = self.ref[-1]
            self.a.set_curr_position_orientation(p+self.disturbance,q)
            self.samples.append(self.a.base_position.copy())
        self.runner = ExecutionRunner(self.h, physics, ExecutionPolicy(stall_steps=20))
        self.ns = patch.dict(NS, get_xyz_euler_from_quaternion=euler,get_quaternion_from_euler=quat)
        self.ns.start()
        self.addCleanup(self.ns.stop)

    def run_skill(self, fn, **kw):
        return self.runner.run({self.name:[fn,kw]})[self.name]

    def test_three_phases_under_repeatable_root_disturbance(self):
        origin = self.a.base_position.copy()
        res = self.run_skill('quadrotor_takeoff')
        self.assertTrue(res['success'],res)
        np.testing.assert_allclose([p[:2]-origin[:2] for p,q in self.ref],0,atol=1e-8)
        self.assertEqual(res['info']['stable_frames'],3)
        self.assertAlmostEqual(res['info']['max_xy_tracking_error_m'], np.linalg.norm(self.disturbance[:2]))
        self.ref.clear()
        kw = dict(waypoint_pos=[[.8,7.6913,0]],waypoint_ori=[[0,0,0,1]],waypoint_ind=0)
        res=self.run_skill('quadrotor_move_with_waypoints',**kw)
        self.assertTrue(res['success'],res)
        self.assertLess(max(abs(p[2]-1.5) for p,q in self.ref),.006)
        np.testing.assert_allclose(res['info']['measured_z_range_m'],1.5,atol=.011)
        kw['waypoint_pos']=[[-.65,7.42,.83]]
        res=self.run_skill('quadrotor_land',**kw)
        self.assertTrue(res['success'],res)
        self.assertFalse(self.a.active)
        self.assertLess(np.linalg.norm(self.a.base_position-kw['waypoint_pos'][0]),.02)

    def test_frozen_root_cannot_finish_takeoff(self):
        self.disturbance[:] = 0.
        frozen = self.a.base_position.copy()
        self.a.set_curr_position_orientation=lambda p,q:None
        res=self.run_skill('quadrotor_takeoff')
        self.assertFalse(res['success'])
        self.assertEqual(res['info']['reason'],'no_progress')
        np.testing.assert_array_equal(self.a.base_position,frozen)
