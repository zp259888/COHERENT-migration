"""Run the repository publisher's nine actions without ROS, Isaac or a scene."""
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'OmniGibson' / 'Benchmark'
PUBLISHER = ROOT / 'ros2_hademo_ws/src/hademo_nodes/hademo_nodes/action_publisher.py'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from t4_route import APPLE, ARM, COFFEE, DOG, UAV, visual_translate
from validate import load_translator


class Robot:
    def __init__(self, position, quaternion=(1., 0., 0., 0.)):
        self.position, self.quaternion = position, quaternion

    def get_curr_position_orientation(self):
        return self.position, self.quaternion

    def get_arm_base_position_orientation(self):
        # Mock the Aliengo arm origin, facing the table (+X) or the UAV (-X).
        dx = .2 if self.quaternion[0] else -.2
        return np.add(self.position, [dx, 0., .06]), self.quaternion


class VisualRouteTests(unittest.TestCase):
    def setUp(self):
        defaults = runpy.run_path(str(ROOT / 'tasks/defaults_Merom_1_int_Task1.py'))
        # No scene, object poses, birthpose, or other task metadata available.
        fields = ('agent_name_list', 'nearbypose', 'landpose', 'putpose')
        task = SimpleNamespace(**{k: defaults[k] for k in fields})
        tasks = SimpleNamespace(defaults_Merom_1_int_Task1=task)
        with patch.dict(sys.modules, tasks=tasks):
            self.translator, self.plan = load_translator(
                lambda: self.fail('queried world state'), PUBLISHER)
        self.agents = {
            DOG: Robot([1.77, 7.82, .4]),
            UAV: Robot([1.774554, 7., .045], [.70710678, 0., 0., .70710678]),
            ARM: Robot([-1.15, 7.553, .78]),
        }

    def expand(self, action):
        with redirect_stdout(io.StringIO()):
            return visual_translate(self.translator, action, self.agents)

    def test_full_itinerary_matches_t3_except_for_deferred_localization(self):
        self.assertEqual(len(self.plan), 9)
        commands = []
        for action in self.plan:
            for batch in self.expand(action):
                (actor, (skill, args)), = [(k, v) for k, v in batch.items() if v]
                commands.append((actor, skill, args))
                if skill == 'aliengo_dog_move_with_waypoints':
                    x, y, _ = args['waypoint_pos'][0]
                    self.agents[DOG] = Robot([x, y, .4], args['waypoint_ori'][0])
        self.assertEqual(len(commands), 22)
        self.assertFalse(hasattr(self.translator, 'worldstate'))

        # Read the independent reference journal only after generating the route.
        history = json.loads(gzip.decompress((HERE/'t4_t3_history.json.gz').read_bytes()))
        messages = [json.loads(line)['message'] for line in history['normal']['feedback'].splitlines()]
        ends = [m['results'] for m in messages if m['type'] == 'result']
        self.assertEqual(len(commands), len(ends))
        for (actor, skill, args), end in zip(commands, ends):
            with self.subTest(skill=skill):
                self.assertEqual(list(end), [actor])
                self.assertEqual(skill, end[actor]['skill'])
                target = end[actor]['target']
                if 'waypoint_ori' in target:
                    self.assertEqual(args['waypoint_ind'], 0)
                    np.testing.assert_allclose(args['waypoint_ori'], target['waypoint_ori'], atol=1e-6)
                if skill in ('aliengo_arm_pick', 'franka_pick'):
                    self.assertNotIn('waypoint_pos', args)
                elif 'waypoint_pos' in target:
                    np.testing.assert_allclose(args['waypoint_pos'], target['waypoint_pos'], atol=1e-6)
                for key in ('attached_prim_path', 'support_path'):
                    self.assertEqual(args.get(key), target.get(key))

    def test_observation_station_does_not_depend_on_nearest_pose_or_cached_scene(self):
        self.agents = {DOG: Robot([2.95, 8.24, .4])}
        self.translator.worldstate = {APPLE: object()}
        move = self.expand(self.plan[0])[-1][DOG][1]
        self.assertEqual(move['waypoint_pos'], [self.translator.task.nearbypose[COFFEE][0][:3]])
        for batch in self.expand(self.plan[1]):
            if batch[DOG][0] == 'aliengo_arm_pick':
                self.assertNotIn('waypoint_pos', batch[DOG][1])

    def test_loading_uses_updated_shared_robot_pose_and_rejects_bad_localization(self):
        self.agents[UAV].position = [1.8, 7.1, .05]
        load = self.expand(self.plan[3])[1][DOG][1]
        np.testing.assert_allclose(load['waypoint_pos'], [[1.8, 7.1, .35]])
        self.agents[UAV].position[0] = np.nan
        with self.assertRaisesRegex(ValueError, 'localization'):
            self.expand(self.plan[3])

    def test_no_fallback_for_an_unmapped_object_or_action(self):
        for action in ([DOG, 'movetowards', 'orange_nlygru_0'], [ARM, 'grab', APPLE]):
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                self.expand(action)


if __name__ == '__main__':
    unittest.main()
