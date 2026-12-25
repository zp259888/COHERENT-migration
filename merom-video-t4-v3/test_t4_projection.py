"""Pinhole checks against the T3 v2 nominal run. No image or visibility claims.

The 32 mm T3 tray margin is a spherical proxy, not an apple mesh measurement.
Projection does not account for gripper occlusion, lighting or renderer latency.
"""
import gzip
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'OmniGibson'/'Benchmark'))
import t4_camera as camera
from t3_config import POLICY


def intrinsics():
    """Read the values actually sent to the USD lens and viewport."""
    lens, stage = Mock(), Mock()
    stage.GetPrimAtPath.return_value.IsValid.return_value = False
    pxr = NS(Gf=NS(Vec2f=lambda x, y: (x, y)),
             UsdGeom=NS(Camera=NS(Define=lambda s,p: lens), XformOp=Mock(),
                        GetStageMetersPerUnit=lambda s: 1.))
    with patch.dict(sys.modules, {'pxr': pxr}):
        camera._new_camera(NS(stage=stage), 'aliengo_0')
    size = np.array([camera.WIDTH, camera.HEIGHT])
    aperture = np.array([lens.GetHorizontalApertureAttr().Set.call_args[0][0],
                         lens.GetVerticalApertureAttr().Set.call_args[0][0]])
    focal = lens.GetFocalLengthAttr().Set.call_args[0][0] * size / aperture
    return size, focal, lens.GetClippingRangeAttr().Set.call_args[0][0]


def rotation(wxyz):
    return Rotation.from_quat(np.asarray(wxyz)[[1, 2, 3, 0]])


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(str(HERE/'t4_t3_history.json.gz')) as stream:
            run = json.load(stream)['normal']
        cls.items = {}
        for row in map(json.loads, run['feedback'].splitlines()):
            msg = row['message']
            if msg['type'] == 'result':
                item = next(iter(msg['results'].values()))
                cls.items[item['skill']] = (item['info'], run['motion'][msg['command_id']])
        cls.size, cls.focal, cls.clip = intrinsics()
        cls.radius = POLICY['basket']['margin_m']

    def project(self, agent, mount, point, apple=True, expect_clipping=False):
        eye, q = camera._mount_pose(agent, np.asarray(mount['position']), mount['orientation_wxyz'])
        depth, left, up = rotation(q).inv().apply(np.subtract(point, eye))
        offset = np.array([-left, -up])
        r = self.radius if apple else 0.
        self.assertGreater(depth-r, self.clip[0])
        self.assertLess(depth+r, self.clip[1])
        # Project the two tangent rays on each axis. f*r/depth alone would
        # underestimate the projected extent near the image edge.
        tangent = r*np.sqrt(depth**2 + offset**2 - r**2)
        slopes = (offset*depth + np.array([-tangent, tangent]))/(depth**2-r**2)
        lower, upper = self.size/2 + self.focal*slopes
        margin = min(lower.min(), (self.size-upper).min())
        if expect_clipping:
            self.assertLess(margin, 0., (agent, lower, upper))
        else:
            self.assertGreater(margin, 0., (agent, lower, upper))
        if apple:
            self.assertGreater((upper-lower).min(), 20., 'Apple proxy too small')
        return self.size/2 + self.focal*offset/depth, margin

    def test_aliengo_pick_and_load(self):
        info, (before, after) = self.items['aliengo_arm_pick']
        # Closest available measurement to the initial pose is approach tick 1.
        initial = info['approach_trace'][0]['apple']
        _, margin = self.project('aliengo_0', before, initial)
        self.assertGreater(margin, 15.)
        self.project('aliengo_0', after, info['grasp_evidence']['target_position'])
        placed, (_, end) = self.items['aliengo_arm_place']
        self.project('aliengo_0', end, placed['object_m'])
        # Reproduce the original 30 mm optical-axis target clipping the apple.
        link, eye, _, up = camera.MOUNTS['aliengo_0']
        with patch.dict(camera.MOUNTS, {'aliengo_0': (link, eye, (.14, 0., .03), up)}):
            self.project('aliengo_0', before, initial, expect_clipping=True)

    def test_uav_payload_and_tray_rim_at_four_recorded_poses(self):
        centres = []
        for fn in ('quadrotor_set_attached_prim_path', 'quadrotor_takeoff',
                   'quadrotor_move_with_waypoints', 'quadrotor_land'):
            tray = self.items[fn][0]['verification']['basket']
            mount = dict(position=tray['position_m'], orientation_wxyz=tray['orientation_wxyz'])
            def world(point):
                return rotation(mount['orientation_wxyz']).apply(point) + mount['position']
            centre, _ = self.project('quadrotor_0', mount, world(tray['apple_local_m']))
            centres.append(centre)
            # Invert T3 basket_frame's erosion to recover the measured floor
            # footprint at rim height. This is a proxy for the usable opening.
            low = np.array(tray['lower_m'][:2]) - self.radius
            high = np.array(tray['upper_m'][:2]) + self.radius
            z = tray['upper_m'][2] - POLICY['basket']['above_rim_m']
            for x, y in product(*zip(low, high)):
                self.project('quadrotor_0', mount, world([x, y, z]), apple=False)
        shifts = np.linalg.norm(np.diff(centres, axis=0), axis=1)
        self.assertLess(shifts.max(), .055*min(self.size))

    def test_franka_receiver_and_final_placement(self):
        # The lens is rigidly attached to panda_hand. Recorded motion gives
        # the Lula TCP with a half-turn about Z, 100 mm from the hand origin.
        # A fixed base would place this wrist camera on the table.
        self.assertEqual(camera.MOUNTS['franka_0'][0], 'panda_hand')
        for fn in ('franka_pick','franka_place'):
            info,(_,tcp) = self.items[fn]
            self.assertTrue(tcp['valid'])
            self.assertIn('Lula right_gripper',tcp['source'])
            q = rotation(tcp['orientation_wxyz'])*Rotation.from_euler('z',np.pi)
            hand = dict(position=tcp['position']-q.apply([0.,0.,.10]),
                        orientation_wxyz=q.as_quat()[[3,0,1,2]])
            point = info['grasp_evidence']['target_position'] if fn=='franka_pick' else info['object_m']
            _,margin = self.project('franka_0',hand,point)
            self.assertGreater(margin,15.)


if __name__ == '__main__':
    unittest.main()
