"""Image-driven proxy tests. Synthetic RGB is not a physical validation."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t4_model import FLIGHT, load_predictor, predict


def view(seed, dx=0, radius=13, extra=False):
    # Textured scene with an off-white area and a red candidate in a fixed
    # camera. The RGB generator receives no symbolic command or result.
    gray = np.random.RandomState(seed).randint(50, 175, (160, 224, 1))
    rgb = np.repeat(gray, 3, axis=2).astype(np.uint8)
    rgb[10:33, 120:137] = [242, 231, 229]
    y, x = np.ogrid[:160, :224]
    if radius:
        rgb[(x-(112+dx))**2+(y-80)**2 <= radius**2] = [181, 38, 46]
    if extra:
        rgb[(x-54)**2+(y-40)**2 <= 10**2] = [140, 60, 40]
    return rgb


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.packet = dict(agent='quadrotor_0', skill='quadrotor_takeoff')
        self.before = view(1)

    def test_same_command_different_visual_outcomes(self):
        for skill in FLIGHT:
            packet = dict(self.packet, skill=skill)
            for dx, expected in ((5, 'succeeded'), (56, 'failed'), (21, 'unknown')):
                with self.subTest(skill=skill, shift=dx):
                    result = predict(packet, [self.before, view(2, dx=dx)])
                    self.assertEqual(result['scope'], 'payload_retention')
                    self.assertEqual(result['visual'], expected)

    def test_feedback_and_result_fields_cannot_answer_for_the_pixels(self):
        frames = [self.before, view(2, dx=56)]
        original = [frame.copy() for frame in frames]
        for value in ['succeeded', 'failed', 'unknown']:
            poisoned = dict(self.packet, status=value, feedback={'truth': value})
            self.assertEqual(predict(poisoned, frames)['visual'], 'failed')
        for frame, snapshot in zip(frames, original):
            np.testing.assert_array_equal(frame, snapshot)

    def test_ambiguity_and_disappearance_do_not_prove_a_drop(self):
        blocked = view(2)
        blocked[80:100] = 0
        square = view(2, radius=0)
        square[68:93, 100:125] = [190, 30, 30]
        for frame in [blocked, square, view(2, extra=True), view(2, radius=0),
                      view(2, radius=21), view(2, dx=100), view(2)[:, :, ::-1]]:
            self.assertEqual(predict(self.packet, [self.before, frame])['visual'], 'unknown')
        for pre in (view(2, dx=60), view(2, extra=True), view(2, radius=0)):
            self.assertEqual(predict(self.packet, [pre, view(3)])['visual'], 'unknown')

    def test_scene_must_change_independently_of_payload_and_lighting(self):
        for frame in (view(1), view(1, dx=56), view(1)+10):
            r = predict(self.packet, [self.before, frame])
            self.assertEqual(r['reason'], 'insufficient_scene_change')
            self.assertEqual(r['visual'], 'unknown')

    def test_reobserve_can_resolve_occlusion_but_cannot_erase_contradiction(self):
        occluded, visible, displaced = view(2, radius=0), view(3), view(4, dx=56)
        for post, new, expected in ((occluded, visible, 'succeeded'),
                                    (occluded, displaced, 'failed'), (visible, occluded, 'unknown'),
                                    (visible, displaced, 'unknown'), (displaced, visible, 'unknown')):
            result = predict(self.packet, [self.before, post, new])
            self.assertEqual(result['visual'], expected)

    def test_no_cross_skill_or_wrong_agent_guess(self):
        for packet in ({}, dict(self.packet, agent='franka_0'),
                       dict(self.packet, skill='quadrotor_set_attached_prim_path')):
            result = predict(packet, [self.before, view(2)])
            self.assertEqual(result, dict(visual='unknown', reason='unsupported_view'))

    def test_bad_or_missing_images(self):
        for frames in ([], [self.before], [None, None], [self.before, None],
                       [self.before, view(2).astype(float)], [self.before, view(2)[:, :200]],
                       [self.before, view(2)[:, :, 0]], [self.before, np.zeros_like(self.before)]):
            self.assertEqual(predict(self.packet, frames)['visual'], 'unknown')

    def test_explicit_predictor_resolution(self):
        self.assertIs(load_predictor(), predict)
        self.assertIs(load_predictor('t4_model:predict'), predict)
        for spec in ('local.py', 'x/y:fn', 'https://invalid.example', 'module.foo:func()'):
            with self.assertRaises(ValueError):
                load_predictor(spec)
        with self.assertRaises(TypeError):
            load_predictor('t4_model:FLIGHT')

    def test_wrist_approach_needs_motion_and_scale(self):
        packet = dict(agent='aliengo_0', skill='aliengo_arm_pick')
        before = view(1, dx=-62, radius=14)
        for dx, radius, expected in [(0, 20, 'succeeded'), (-66, 10, 'failed'),
                                     (0, 14, 'unknown'), (0, 0, 'unknown')]:
            decision = predict(packet, [before, view(2, dx=dx, radius=radius)])
            self.assertEqual(decision['visual'], expected)


if __name__ == '__main__':
    unittest.main()
