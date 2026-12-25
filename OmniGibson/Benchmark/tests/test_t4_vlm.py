"""T4 client contract. All requests use an ephemeral loopback HTTP server."""
import base64
from contextlib import redirect_stdout, redirect_stderr
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t4_contract import FLIGHT, GOAL, PICKS, PLACES
from t4_evidence import encode_rgb
from t4_vlm import (VLM, VLMError, preflight, preflight_temporal, _sample,
                    validate_temporal_output, preflight_source, _source_sample, motion_complement,
                    valid_confirmation, confirmed, source_protocol_error, source_error_code,
                    temporal_contradiction, explicit_counterevidence, observed_failure)
from t4_source import source_state, validate_source
from t4_task import task_from_env


PICK = dict(agent='aliengo_0', skill=PICKS[0])
ARM = dict(agent='franka_0', skill=PICKS[1])
SOURCE = dict(visual='succeeded', reason='来源区域内可见目标',
              source_container='source', visibility='clear', target='unique',
              source_box=[.49, .22, .91, .78], object_box=[.60, .40, .80, .60],
              object_xy=[.70, .50])
OTHER = dict(visual='failed', reason='只看见另一容器。',
             source_container='other', visibility='unknown', target='uncertain',
             source_box=None)
LEFT = dict(SOURCE, object_xy=[.30,.5], source_box=[.09,.22,.51,.78],
            object_box=[.20,.40,.40,.60])
ABSENT = dict(OTHER, visual='unknown')
EMPTY = dict(OTHER, source_container='source', target='empty', source_box=SOURCE['source_box'],
             visibility='clear', reason='来源清晰且没有目标')
COVERED = dict(ABSENT, source_container='source', source_box=LEFT['source_box'],
               visibility='occluded', reason='承载区域被遮挡')
MATCH = dict(visual='succeeded', source_match='yes', target_inside='yes',
             identity_cue='outline', identity_fit='match',
             visibility='clear',reason='PRIVATE_RESPONSE')
REJECT = dict(MATCH,visual='failed',source_match='no',target_inside='unknown',identity_fit='mismatch')
OUTSIDE = dict(MATCH,visual='failed',target_inside='no')
SUITE = [dict(SOURCE, reason='PRIVATE_RESPONSE'), ABSENT, LEFT, ABSENT, EMPTY, COVERED,
         MATCH, REJECT, REJECT, OUTSIDE]
RGB = [_sample(.2, .3), _sample(.8, .7)]
OK = dict(visual='succeeded', reason='苹果在夹爪内')
KEY = 'private-key-0123'
TRIPLE = RGB + [_sample(.42, .45)]
HELD = dict(between_fingers='yes', target_identity='yes', support_view='unknown',
            slipping='no', occlusion='partial')
OLD_HELD = dict(between_fingers='yes', follows_gripper='yes', separates_from_table='unknown',
            slipping='no', occlusion='partial')


def reply(answer, finish='stop'):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    choice = dict(message=dict(role='assistant', content=text), finish_reason=finish)
    return json.dumps(dict(choices=[choice])).encode()


class Gateway(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.calls.append((self.path, self.headers.get('Authorization'), request))
        self.send_response(self.server.code)
        if self.server.code == 307:
            self.send_header('Location', '/redirected')
        self.end_headers()
        body = self.server.body
        self.wfile.write(body.pop(0) if isinstance(body, list) else body)


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(('127.0.0.1', 0), Gateway)
        cls.thread = threading.Thread(target=cls.server.serve_forever, args=(.03,), daemon=True)
        cls.thread.start()
        cls.url = 'http://127.0.0.1:{}/v1'.format(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.logs = Path(temp.name)
        env = patch.dict(os.environ, {'COHERENT_VLM_URL': self.url, 'no_proxy': '*',
                                      'COHERENT_T4_PREFLIGHT_DIR': temp.name}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.server.body, self.server.code, self.server.calls = reply(OK), 200, []
        self.client = VLM.from_env()

    def test_rgb_whitelist_and_order_across_reobservation(self):
        packet = dict(PICK, command_id='PRIVATE', info={'validation': 'PRIVATE'},
                      feedback={'after': 'PRIVATE'}, truth='PRIVATE', images=['PRIVATE'])
        images = RGB + [_sample(.4, .4)]
        self.assertEqual(self.client(packet, images), dict(OK, scope='skill_outcome'))
        self.client(PICK, images)
        first, second = self.server.calls
        self.assertEqual(first, second)
        path, auth, payload = first
        self.assertEqual(path, '/v1/chat/completions')
        self.assertIsNone(auth)
        self.assertNotIn('PRIVATE', json.dumps(payload))
        self.assertEqual(payload['model'], 'qwen4-35b-a3b')
        content = payload['messages'][1]['content']
        self.assertEqual(content[0]['type'], 'text')
        self.assertEqual(len(content), 4)
        for rgb, photo in zip(images, content[1:]):
            prefix, data = photo['image_url']['url'].split(',')
            self.assertEqual(prefix, 'data:image/png;base64')
            self.assertEqual(base64.b64decode(data), encode_rgb(rgb))

    def test_configuration_and_key_file(self):
        with tempfile.TemporaryDirectory() as temp:
            keyfile = Path(temp)/'key'
            keyfile.write_text(KEY + '\n')
            os.environ.update(COHERENT_VLM_URL=self.url + '/chat/completions/',
                              COHERENT_VLM_MODEL='org/my-model', COHERENT_VLM_TIMEOUT='7.5',
                              COHERENT_VLM_KEY_FILE=str(keyfile))
            client = VLM.from_env()
            self.assertEqual(client._timeout, 7.5)
            self.assertEqual(client.model_id, 'org/my-model')
            answer = dict(OK, apple_xy=[.2, .3])
            self.server.body = reply(answer)
            self.assertEqual(client.inspect(PICK, RGB[:1]), dict(answer, scope='precondition'))
            path, auth, payload = self.server.calls[0]
            self.assertEqual(path, '/v1/chat/completions')
            self.assertEqual(auth, 'Bearer ' + KEY)
            self.assertNotIn(KEY, json.dumps(payload))
            os.environ['COHERENT_VLM_API_KEY'] = KEY
            with self.assertRaisesRegex(VLMError, 'ambiguous_key'):
                VLM.from_env()

    def test_temporal_wrist_only_three_ordered_raw_frames(self):
        self.server.body = reply(dict(OK, observations=HELD))
        out = self.client.inspect_temporal(PICK, TRIPLE)
        self.assertEqual(out, dict(OK, scope='skill_outcome', observations=HELD))
        self.assertTrue(validate_temporal_output(out))
        (call,) = self.server.calls
        payload = call[-1]
        self.assertEqual(set(payload), {'model', 'messages', 'temperature', 'stream'})
        system, user = payload['messages']
        self.assertEqual((system['role'], user['role']), ('system', 'user'))
        parts = user['content']
        self.assertEqual(len(parts), 4)
        self.assertIn('target_identity', parts[0]['text'])
        self.assertIn('support_view', parts[0]['text'])
        self.assertNotIn('follows_gripper',parts[0]['text'])
        self.assertNotIn('separates_from_table',parts[0]['text'])
        self.assertNotIn('首张是执行前', parts[0]['text'])
        for rgb, photo in zip(TRIPLE, parts[1:]):
            data = base64.b64encode(encode_rgb(rgb)).decode('ascii')
            self.assertEqual(photo, dict(type='image_url',
                             image_url=dict(url='data:image/png;base64,' + data)))

    def test_temporal_rejects_foreign_packet_missing_or_repeated_rgb_before_http(self):
        for packet in (dict(PICK, truth='PRIVATE'), dict(PICK, agent='franka_0'),
                       dict(PICK, skill=PLACES[0]), dict(PICK, feedback={'joint': 0})):
            with self.assertRaisesRegex(VLMError, 'invalid_temporal_packet'):
                self.client.inspect_temporal(packet, TRIPLE)
        for images in (None, [], RGB, TRIPLE + RGB, RGB + [None], RGB + [RGB[0].copy()],
                       RGB + [RGB[0].astype('float32')], RGB + [RGB[0][:, :-1]]):
            with self.assertRaises(VLMError):
                self.client.inspect_temporal(PICK, images)
        self.assertFalse(self.server.calls)

    def test_temporal_occlusion_conflicts_and_explicit_failures(self):
        empty = dict(HELD, between_fingers='no', support_view='same_site')
        dropped = dict(empty, slipping='yes', support_view='unknown')
        for raw, obs, expected in [
                ('succeeded', dict(HELD, occlusion='severe'), 'unknown'),
                ('succeeded', dict(HELD, slipping='yes'), 'unknown'),
                ('succeeded', dict(HELD, target_identity='unknown'), 'unknown'),
                ('succeeded', dict(HELD, support_view='same_site'), 'unknown'),
                ('succeeded', dict(HELD, between_fingers='unknown'), 'unknown'),
                ('failed', HELD, 'unknown'), ('failed', dict(empty, occlusion='unknown'), 'unknown'),
                ('unknown', HELD, 'unknown'), ('unknown', empty, 'unknown'),
                ('failed', empty, 'failed'), ('failed', dropped, 'failed')]:
            with self.subTest(raw=raw, obs=obs):
                answer = dict(OK, visual=raw, observations=obs)
                self.server.body = reply(answer)
                out = self.client.inspect_temporal(PICK, TRIPLE)
                normalized = dict(answer, scope='skill_outcome', visual=expected)
                if raw != expected:
                    normalized['reported_visual'] = raw
                self.assertEqual(out, normalized)
                self.assertTrue(validate_temporal_output(out))
                if raw != expected:
                    self.assertFalse(validate_temporal_output(dict(out, visual=raw)))

    def test_temporal_schema_and_audit_reject_extras_bad_enums_and_duplicates(self):
        valid = dict(OK, observations=HELD)
        bad_obs = [None, [], {}, OLD_HELD, dict(HELD,support_view='yes'), dict(HELD, occlusion='yes'), dict(HELD, slipping=False),
                   dict(HELD, apple_xy=[.3, .4]), dict(HELD, between_fingers=['yes'])]
        for answer in [OK, dict(valid, scope='skill_outcome'), dict(valid, reason=''),
                       dict(valid, extra='PRIVATE')] + [dict(OK, observations=x) for x in bad_obs]:
            self.server.body = reply(answer)
            with self.assertRaises(VLMError):
                self.client.inspect_temporal(PICK, TRIPLE)
            self.assertFalse(validate_temporal_output(dict(answer, scope='payload_retention')))
            if 'scope' not in answer:
                self.assertFalse(validate_temporal_output(dict(answer, scope='skill_outcome'),visible=True))
        duplicate = json.dumps(valid).replace('"slipping":', '"slipping":"yes","slipping":')
        self.server.body = reply(duplicate)
        with self.assertRaisesRegex(VLMError, 'duplicate_field'):
            self.client.inspect_temporal(PICK, TRIPLE)
        self.assertFalse(validate_temporal_output(None))
        self.assertFalse(validate_temporal_output(valid))

    def test_no_credentials_in_errors_or_redirects(self):
        os.environ['COHERENT_VLM_API_KEY'] = KEY
        client = VLM.from_env()
        for code in (401, 429, 500, 307, 200):
            self.server.code = code
            self.server.body = reply(dict(OK, reason=KEY))
            with self.assertRaises(VLMError) as error:
                client(PICK, RGB)
            self.assertNotIn(KEY, repr(error.exception))
            if code != 200:
                self.assertEqual(str(error.exception), 'http_{}'.format(code))
        self.assertEqual(len(self.server.calls), 5)

    def test_visual_scopes(self):
        for skill in FLIGHT:
            packet = dict(agent='quadrotor_0', skill=skill)
            self.assertEqual(self.client.inspect(packet, RGB[:1])['scope'], 'precondition')
            self.assertEqual(self.client(packet, RGB)['scope'], 'payload_retention')
        for skill in PLACES + PICKS + (GOAL,):
            agent = 'franka_0' if skill.startswith('franka') else 'aliengo_0'
            self.assertEqual(self.client(dict(agent=agent, skill=skill), RGB)['scope'], 'skill_outcome')
        self.assertEqual(len(self.server.calls), 11)
        for status in ('failed', 'unknown'):
            self.server.body = reply(dict(OK, visual=status))
            self.assertEqual(self.client.inspect(PICK, RGB)['visual'], status)

    def test_no_network_for_unsupported_views_or_missing_pixels(self):
        for packet in (dict(PICK, agent='franka_0'), dict(PICK, skill='aliengo_arm_open_gripper')):
            self.assertEqual(self.client(packet, RGB)['visual'], 'unknown')
        for images in ([], RGB[:1], [RGB[0], None], [RGB[0], np.zeros_like(RGB[1])]):
            with self.assertRaises(VLMError):
                self.client(PICK, images)
        self.assertFalse(self.server.calls)

    def test_invalid_model_output_never_certifies_success(self):
        for malformed in [reply(OK, 'length'), b'not JSON', b'{}', reply(dict(OK, visual=True)),
                          reply(dict(OK, reason='')), reply(dict(OK, scope='payload_retention')),
                          reply(dict(OK, extra='ignored?')), reply(dict(OK, visual='done')),
                          reply('{"visual":"failed","visual":"succeeded","reason":"duplicate"}')]:
            self.server.body = malformed
            with self.assertRaises(VLMError):
                self.client(PICK, RGB)
        for answer in [OK] + [dict(OK, apple_xy=xy) for xy in (
                [False, 0], [float('nan'), .2], [], [.1, .5, .8], [1.01, .3], ['0.2', .9])]:
            self.server.body = reply(answer)
            with self.assertRaises(VLMError):
                self.client.inspect(PICK, RGB)

    def test_preflight_requires_last_frame_localization(self):
        with patch('secrets.choice', side_effect=[.24, .68]*2):
            self.server.body = reply(dict(OK, apple_xy=[.25, .70]))
            self.assertEqual(preflight(self.client)['preflight'], 'passed')
            self.server.body = reply(dict(OK, apple_xy=[.76, .32]))
            with self.assertRaisesRegex(VLMError, 'localization'):
                preflight(self.client)
        parts = self.server.calls[0][-1]['messages'][1]['content']
        self.assertNotEqual(parts[1], parts[2])
        self.assertEqual(len(self.server.calls), 2)

    def test_franka_current_rgb_only_and_raw_negative_preserved(self):
        self.server.body = reply(OTHER)
        packet = dict(ARM, truth='PRIVATE', uav='PRIVATE', task_step='PRIVATE')
        with self.assertRaisesRegex(VLMError, 'invalid_image_count'):
            self.client.inspect(packet, RGB)
        self.assertFalse(self.server.calls)
        out = self.client.inspect(packet, RGB[:1])
        self.assertEqual(out, dict(OTHER, scope='precondition'))
        self.assertEqual(source_state(out), 'unknown')
        (call,) = self.server.calls
        self.assertNotIn('PRIVATE', json.dumps(call[2]))
        prompt, image = call[2]['messages'][1]['content']
        for name in ('source_container', 'visibility', 'source_box', 'other', 'object_xy', 'object_box'):
            self.assertIn(name, prompt['text'])
        for name in ('apple_xy', 'wicker_only', 'uav_tray', '白色', '藤编篮'):
            self.assertNotIn(name, prompt['text'])
        self.assertEqual(base64.b64decode(image['image_url']['url'].split(',')[1]), encode_rgb(RGB[0]))

    def test_source_semantics_never_infer_presence_or_absence(self):
        empty = dict(OTHER, source_container='source', source_box=SOURCE['source_box'],
                     visibility='clear', target='empty')
        for raw, state in [(SOURCE, 'succeeded'), (empty, 'failed'),
                           (dict(empty, visual='unknown'), 'unknown'),
                           (dict(empty, source_box=None), 'unknown'),
                           (dict(empty, visibility='partial'), 'unknown'),
                           (dict(empty, source_container='uncertain'), 'unknown'),
                           (dict(empty, target='unique'), 'unknown'),
                           (dict(SOURCE, target='empty'), 'unknown'),
                           (dict(SOURCE, object_xy=[.21, .5]), 'unknown'),
                           (dict(SOURCE, object_xy=[.57, .5]), 'unknown'),
                           (dict(SOURCE, object_xy=[.6, .5]), 'unknown'),
                           (dict(SOURCE, source_container='other'), 'unknown'),
                           (dict(SOURCE, visibility='occluded'), 'unknown'),
                           (dict(SOURCE, source_box=None), 'unknown'),
                           (dict(OTHER, source_container='not_visible'), 'unknown')]:
            with self.subTest(raw=raw):
                self.server.body = reply(raw)
                out = self.client.inspect(ARM, RGB[:1])
                self.assertTrue(validate_source(out))
                self.assertEqual(source_state(out), state)
                self.assertEqual(out, dict(raw, scope='precondition'))

    def test_source_rejects_legacy_malformed_or_extraneous_fields(self):
        cases = [OK, dict(OK, apple_xy=[.4, .6]), dict(OTHER, object_xy=[.4, .5]),
                 dict(SOURCE, extra='PRIVATE'), dict(SOURCE, visibility='partial?'),
                 dict(SOURCE, target=True), dict(SOURCE, reason=''), dict(SOURCE, object_xy=[True,.5]),
                 dict(SOURCE, source_container=['source']), dict(SOURCE, object_box=None),
                 dict(SOURCE, source_container='uav_tray'), dict(SOURCE, apple_xy=[.7,.5]),
                 {k:v for k,v in SOURCE.items() if k != 'object_box'}]
        for name in ('source_box', 'object_box'):
            cases += [dict(SOURCE, **{name:box}) for box in (
                [], [.9,.1,.1,.9], [0.,0.,.5,False], [0,-.01,.5,.5],
                [0.,0.,.5,float('nan')], [0.,0.,.7,1.1])]
        for raw in cases:
            self.server.body = reply(raw)
            with self.assertRaises(VLMError):
                self.client.inspect(ARM, RGB[:1])
            out = dict(raw, scope='precondition')
            self.assertFalse(validate_source(out))
            self.assertEqual(source_state(out), 'unknown')
        self.server.body = reply(dict(SOURCE, scope='precondition'))
        with self.assertRaisesRegex(VLMError, 'invalid_source_fields'):
            self.client.inspect(ARM, RGB[:1])
        duplicate = json.dumps(SOURCE).replace('"target":', '"target":"empty","target":')
        self.server.body = reply(duplicate)
        with self.assertRaisesRegex(VLMError, 'duplicate_field'):
            self.client.inspect(ARM, RGB[:1])
        self.assertFalse(validate_source(None))
        self.assertFalse(validate_source(dict(SOURCE, scope='skill_outcome')))

    def test_source_cli_six_locators_and_four_independent_confirmation_checks(self):
        self.server.body = [reply(a) for a in SUITE]
        cli = str(Path(__file__).resolve().parents[1]/'t4_vlm.py')
        with patch('secrets.choice', return_value=False), patch.object(
                sys, 'argv', [cli, 'preflight-source']), redirect_stdout(io.StringIO()) as log:
            runpy.run_path(cli, run_name='__main__')
        report = json.loads(log.getvalue())
        self.assertEqual(report['preflight_source'], 'passed')
        self.assertEqual((report['synthetic_images'],report['requests']),(14,10))
        self.assertEqual(report['confirmation_checks'],4)
        self.assertNotIn('PRIVATE_RESPONSE', log.getvalue())
        parts = [c[-1]['messages'][1]['content'] for c in self.server.calls]
        self.assertEqual(len(parts),10)
        self.assertTrue(all(pair[0] == parts[0][0] for pair in parts[:6]))
        self.assertTrue(all(pair[0] == parts[6][0] for pair in parts[6:]))
        self.assertEqual(parts[8][1],parts[9][1])
        self.assertNotEqual(parts[8][2],parts[9][2])
        a,b = parts[:2]
        for content, present in [(a, True), (b, False)]:
            self.assertEqual(len(content), 2)
            self.assertEqual(base64.b64decode(content[1]['image_url']['url'].split(',')[1]),
                             encode_rgb(_source_sample(present, False)))
        self.assertNotEqual(a[1], b[1])
        root, = self.logs.iterdir()
        record=json.loads((root/'report.json').read_bytes())
        self.assertEqual(record['status'],'passed')
        self.assertNotIn('PRIVATE_RESPONSE',str(record))
        self.assertEqual(len(record['checks']),10)
        self.assertEqual(record['version'],'2.9')
        self.assertEqual((record['passed_checks'],record['failed_checks']),(10,0))
        self.assertEqual([row['mirror'] for row in record['checks']],
                         [False,False,True,True,False,True,False,True,False,False])
        for part,row in zip(parts[:6],record['checks'][:6]):
            self.assertEqual(row['status'],'passed')
            self.assertEqual(row['expected_visual'],row['answer']['visual'])
            self.assertNotIn('expected_visual',part[0]['text'])
            self.assertEqual(len(part),2)
            self.assertEqual(base64.b64decode(part[1]['image_url']['url'].split(',')[1]),
                             (root/row['images'][0]['path']).read_bytes())
        for part,row in zip(parts[6:],record['checks'][6:]):
            self.assertEqual(len(part),3)
            self.assertEqual(len(row['images']),2)
            self.assertEqual(row['expected_confirmation'],row['answer']['visual']=='succeeded')
            self.assertEqual(row['expected_identity'],row['answer']['identity_fit'])
            self.assertEqual(row['expected_inside'],row['answer']['target_inside'])
            self.assertEqual(row['answer']['identity_cue'],'outline')
            self.assertNotIn('expected_identity',part[0]['text'])
            self.assertNotIn('expected_inside',part[0]['text'])
            self.assertNotIn('expected_confirmation',part[0]['text'])
            for n in (1,2):
                self.assertEqual(base64.b64decode(part[n]['image_url']['url'].split(',')[1]),
                                 (root/row['images'][n-1]['path']).read_bytes())

    def test_source_preflight_verifies_position_box_and_wrong_source(self):
        for step,wrong,code in [
                (0,LEFT,'localization_mismatch'),
                (0,dict(SOURCE,source_box=[0,0,1,1]),'localization_mismatch'),
                (0,dict(SOURCE,object_box=[0,0,1,1]),'localization_mismatch'),
                (1,SOURCE,'wrong_source_confusion'),
                (2,SOURCE,'localization_mismatch'),
                (3,OTHER,'wrong_source_confusion'),
                (4,COVERED,'empty_source_unconfirmed'),
                (5,EMPTY,'occluded_source_confusion'),
                (6,REJECT,'confirmation_unconfirmed'),
                (7,MATCH,'wrong_source_confirmation'),
                (8,MATCH,'wrong_source_confirmation'),
                (9,MATCH,'outside_target_confusion'),
                (9,REJECT,'outside_target_confusion')]:
            self.server.body = [reply(a) for a in SUITE[:step]+[wrong]+SUITE[step+1:]]
            with self.assertRaisesRegex(VLMError,code):
                preflight_source(self.client)
            self.assertEqual(self.server.body,[])
        self.server.body = [reply(a) for a in SUITE]
        self.assertEqual(preflight_source(self.client)['preflight_source'],'passed')

    def test_confirmation_identity_mismatch_blocks_even_visible_target_inside(self):
        # All other fields report success. One independently unproven
        # identity must still block a grasp without rewriting that reply.
        for field, values in [('identity_cue',('none','unknown')),
                              ('identity_fit',('mismatch','ambiguous'))]:
            for value in values:
                with self.subTest(field=field, value=value):
                    raw = dict(MATCH,**{field:value})
                    self.server.body = reply(raw)
                    out = self.client.confirm_source(ARM, RGB)
                    self.assertEqual(out,dict(raw,scope='source_confirmation'))
                    self.assertTrue(valid_confirmation(out))
                    self.assertFalse(confirmed(out))
        for field in ('identity_cue','identity_fit'):
            self.server.body = reply(dict(MATCH,**{field:'PRIVATE_RESPONSE'}))
            with self.assertRaisesRegex(VLMError,'invalid_confirmation_fields_invalid_'+field) as err:
                self.client.confirm_source(ARM, RGB)
            self.assertTrue(source_protocol_error(str(err.exception)))

    def test_legacy_confirmation_only_in_versioned_replay(self):
        raw = {k:v for k,v in MATCH.items() if not k.startswith('identity_')}
        legacy = dict(raw,scope='source_confirmation')
        self.assertTrue(valid_confirmation(legacy,legacy=True))
        self.assertTrue(confirmed(legacy,legacy=True))
        self.assertFalse(confirmed(dict(legacy,target_inside='no'),legacy=True))
        self.assertFalse(valid_confirmation(legacy))
        self.assertFalse(confirmed(legacy))
        self.assertFalse(valid_confirmation(dict(MATCH,scope='source_confirmation'),legacy=True))
        self.server.body = reply(raw)
        with self.assertRaisesRegex(VLMError,'invalid_confirmation_fields_missing_identity_cue'):
            self.client.confirm_source(ARM, RGB)

    def test_negation_or_unresolved_alternative_does_not_assert_a_failed_grasp(self):
        obs = dict(OLD_HELD,follows_gripper='unknown')
        for reason in ('目标位于两指间，未见随动，无法确认抓取成功或夹空失败。',
                       '无法判断是空抓还是夹取成功。', '抓握稳定，未见夹空。',
                       '末帧未见明显空夹。', 'No sign of an empty gripper.'):
            out = dict(visual='unknown',observations=obs,scope='skill_outcome',reason=reason)
            self.assertTrue(temporal_contradiction(reason,legacy=True))
            self.assertFalse(temporal_contradiction(reason))
            self.assertFalse(explicit_counterevidence(reason))
            self.assertFalse(motion_complement(out,legacy=True))
            self.assertTrue(motion_complement(out))
            self.assertFalse(motion_complement(dict(out,observations=dict(obs,follows_gripper='no'))))

    def test_uncertainty_in_one_clause_does_not_erase_other_evidence(self):
        for reason in ('无法确认抓取成功或夹空失败，但目标已滑脱。','无法排除滑脱。','无法排除空抓。',
                       '看不到目标。','目标依然静止在支撑面。','未见夹空，但不是同一目标。',
                       '夹空。','目标已掉落。','empty gripper','wrong object',
                       'No sign of an empty gripper, but the object slipped.'):
            with self.subTest(reason=reason):
                self.assertTrue(temporal_contradiction(reason))
                self.assertTrue(explicit_counterevidence(reason))
                self.server.body=reply(dict(OK,observations=HELD,reason=reason))
                out=self.client.inspect_temporal(ARM,TRIPLE)
                self.assertEqual(out['visual'],'succeeded')  # Preserve structured reply.
                self.assertTrue(validate_temporal_output(out))
                from t4_review_policy import review_plan
                from test_t4_fusion26 import trajectory
                from t4_contract import readings
                track=trajectory()
                track['measurements'].pop()
                plan=review_plan(ARM,readings(ARM['agent'],[.028,.028]),
                                 dict(out, observations=OLD_HELD),track)
                self.assertTrue(plan['prose_alert'])
                self.assertTrue(plan['requested'])  # May only seek fresh evidence.
        for reason in ('目标未随动。','未随夹爪运动。','not following','未离开'):
            self.assertFalse(explicit_counterevidence(reason))
            self.assertTrue(temporal_contradiction(reason))

    def test_observed_failure_distinct_from_missing_or_ambiguous_observation(self):
        for reason in ('无法确认抓取成功或夹空失败。','未见明显空夹。','未随动。','目标不可见。',
                       '看不到目标。','无法确认夹持。','物体身份不明。','无法排除滑脱。',
                       '无法确认是否夹空。','无法排除目标已滑落。','未脱离夹爪。','可能夹空。'):
            with self.subTest(reason=reason):
                self.assertFalse(observed_failure(reason))
        for reason in ('目标已滑脱。','目标仍然留在原处。','空抓。','目标已换。','错认了，并非同一物体。',
                       '未见夹空，但末帧目标已滑落。','wrong item','not held','the object slipped.'):
            with self.subTest(reason=reason):
                self.assertTrue(observed_failure(reason))
                self.assertTrue(explicit_counterevidence(reason))

    def test_complement_requires_positive_identity_and_an_actual_motion_unknown(self):
        obs = dict(OLD_HELD, follows_gripper='unknown')
        fixture = dict(visual='unknown', observations=obs, scope='skill_outcome',
                       reason='末帧目标位于两指间且未滑脱，但无法确认其随夹爪移动或脱离支撑。')
        self.assertTrue(motion_complement(fixture))
        for field,value in [('occlusion','severe'),('between_fingers','unknown'),
                            ('slipping','yes'),('slipping','unknown'),('follows_gripper','no'),
                            ('follows_gripper','yes'),('separates_from_table','no')]:
            self.assertFalse(motion_complement(dict(fixture,observations=dict(obs,**{field:value}))))
        for reason in ('物体已滑落。','不是同一目标。','目标仍在原处。','empty gripper','wrong object',
                       '无法回答此问题。','看不到目标。','I cannot assist.','无法排除滑脱。'):
            self.assertFalse(motion_complement(dict(fixture,reason=reason)))
        obs=dict(HELD,target_identity='unknown')
        for raw in ('failed','succeeded'):
            self.server.body=reply(dict(OK,visual=raw,observations=obs))
            answer=self.client.inspect_temporal(ARM,TRIPLE)
            self.assertEqual(answer['reported_visual'],raw)
            self.assertFalse(motion_complement(answer))
        self.server.body=reply(dict(OK,observations=HELD,reason='目标已滑脱'))
        out=self.client.inspect_temporal(PICK,TRIPLE)
        # v2.7 retains structured output. Prose is reviewed in the sensor gate.
        self.assertEqual(out['visual'],'succeeded')
        self.assertTrue(temporal_contradiction(out['reason']))
        self.assertTrue(validate_temporal_output(out))
        self.assertFalse(motion_complement(out))
        self.server.body=reply(dict(OK,observations=obs,reported_visual='failed'))
        with self.assertRaisesRegex(VLMError,'unexpected_fields'):
            self.client.inspect_temporal(PICK,TRIPLE)

    def _failed_cli(self, error):
        before=set(self.logs.iterdir())
        cli=str(Path(__file__).resolve().parents[1]/'t4_vlm.py')
        with patch.object(sys,'argv',[cli,'preflight-source']), redirect_stdout(io.StringIO()) as output, \
             redirect_stderr(io.StringIO()) as stderr, self.assertRaisesRegex(SystemExit,error):
            runpy.run_path(cli,run_name='__main__')
        root, = set(self.logs.iterdir()) - before
        self.assertIn('OUTPUT_DIRECTORY=',stderr.getvalue())
        self.assertFalse(output.getvalue())
        data=json.loads((root/'report.json').read_bytes())
        self.assertEqual((data['status'],data['error']),('failed',error))
        for value in (KEY,'PRIVATE_RESPONSE','Bearer','Authorization'):
            self.assertNotIn(value, str(data)+stderr.getvalue())
        self.assertTrue(data['started_utc'].endswith('Z'))
        self.assertTrue(data['ended_utc'].endswith('Z'))
        self.assertFalse((root/'report.tmp').exists())
        return root,data

    def test_authentication_error_saves_one_attempt_and_no_untrusted_strings(self):
        os.environ['COHERENT_VLM_API_KEY']=KEY
        self.server.code=401
        self.server.body=reply(KEY)
        root,data=self._failed_cli('http_401')
        self.assertEqual(data['credential_source'],'environment')
        self.assertEqual(data['stage'],'authentication')
        self.assertEqual(data['host'],'127.0.0.1')
        case, = data['checks']
        self.assertNotIn('answer',case)
        self.assertEqual(case['case'],'positive')
        self.assertEqual(len(self.server.calls),1)
        self.assertEqual((root/case['images'][0]['path']).read_bytes(),encode_rgb(_source_sample(True,False)))

    def test_bad_credential_source_never_calls_gateway(self):
        os.environ.update(COHERENT_VLM_KEY_FILE='PRIVATE_RESPONSE',COHERENT_VLM_API_KEY=KEY)
        _,data=self._failed_cli('ambiguous_key_source')
        self.assertEqual(data['credential_source'],'ambiguous')
        self.assertEqual(data['stage'],'credential_configuration')
        self.assertFalse(data['checks'])
        self.assertFalse(self.server.calls)

    def test_protocol_versus_semantics_and_localization_are_distinguishable(self):
        keyfile=self.logs/'PRIVATE_RESPONSE'
        keyfile.write_text(KEY)
        os.environ['COHERENT_VLM_KEY_FILE']=str(keyfile)
        for answer,code,stage in [(OK,'invalid_source_fields_missing_source_container','protocol'),
                                   (ABSENT,'sample_source_unconfirmed','semantics'),
                                   (LEFT,'sample_source_localization_mismatch','localization')]:
            self.server.body=reply(dict(answer,reason='PRIVATE_RESPONSE'))
            _,data=self._failed_cli(code)
            self.assertEqual(data['stage'],stage)
            self.assertEqual(data['credential_source'],'file')
            self.assertEqual('answer' in data['checks'][0],stage!='protocol')

    def test_credential_in_server_response_never_saved(self):
        os.environ['COHERENT_VLM_API_KEY']=KEY
        self.server.body=reply(dict(SOURCE,reason=KEY))
        _,data=self._failed_cli('credential_in_response')
        self.assertEqual(data['stage'],'protocol')
        self.assertNotIn('answer',data['checks'][0])

    def test_temporal_preflight_cli_protocol_only_and_no_echo(self):
        os.environ['COHERENT_VLM_API_KEY'] = KEY
        obs = {k: 'unknown' for k in HELD}
        self.server.body = reply(dict(visual='unknown', observations=obs, reason='PRIVATE_TEXT'))
        cli = str(Path(__file__).resolve().parents[1]/'t4_vlm.py')
        with patch.object(sys, 'argv', [cli, 'preflight-temporal']), redirect_stdout(io.StringIO()) as log:
            runpy.run_path(cli, run_name='__main__')
        self.assertEqual(json.loads(log.getvalue()), dict(model='qwen4-35b-a3b',
            preflight_temporal='passed', synthetic_images=6, wrists=['aliengo_0','franka_0'],
            check='protocol_only'))
        self.assertEqual(len(self.server.calls), 2)
        for call, target in zip(self.server.calls, ('苹果', '蓝色方块')):
            self.assertEqual(call[1], 'Bearer ' + KEY)
            parts = call[-1]['messages'][1]['content']
            self.assertIn(target, parts[0]['text'])
            self.assertEqual(len(parts), 4)
            self.assertEqual(len({p['image_url']['url'] for p in parts[1:]}), 3)

    def test_temporal_preflight_rejects_legacy_schema(self):
        self.server.body = reply(OK)
        with self.assertRaisesRegex(VLMError, 'invalid_temporal_fields'):
            preflight_temporal(self.client)
        with patch.object(self.client, 'inspect_temporal', return_value=OK):
            with self.assertRaisesRegex(VLMError, 'invalid_temporal_output'):
                preflight_temporal(self.client)

    def test_role_names_are_static_and_private_metadata_never_enters_roles(self):
        os.environ.update(COHERENT_T4_PICK_SUPPORT='置物台', COHERENT_T4_TARGET='陶瓷杯',
                          COHERENT_T4_SOURCE='置物架', COHERENT_T4_DESTINATION='木盒',
                          COHERENT_T4_HIDDEN='PRIVATE')
        self.assertEqual(task_from_env(), dict(target='陶瓷杯', source='置物架',
                                               destination='木盒', pick_support='置物台'))
        client = VLM.from_env()
        os.environ['COHERENT_T4_TARGET'] = 'PRIVATE'
        self.server.body = reply(SOURCE)
        client.inspect(dict(ARM, info='PRIVATE', source='PRIVATE', object_box='PRIVATE'), RGB[:1])
        self.server.body = reply(dict(OK, observations=HELD))
        for packet in (ARM, PICK):
            result = client.inspect_temporal(packet, TRIPLE)
            self.assertTrue(validate_temporal_output(result))
            self.assertEqual(result['visual'], 'succeeded')
        self.server.body = reply(OK)
        client(dict(agent='franka_0', skill=PLACES[1]), RGB)
        for call, support in zip(self.server.calls, ('置物架','置物架','置物台','木盒')):
            messages = call[2]['messages']
            body = messages[0]['content'] + messages[1]['content'][0]['text']
            self.assertIn('陶瓷杯', body)
            self.assertIn(support, body)
            for text in ('苹果','无人机','桌面','藤编篮','franka','aliengo','PRIVATE'):
                self.assertNotIn(text, body)
        before, holding = self.server.calls[:2]
        self.assertNotIn('木盒', before[-1]['messages'][1]['content'][0]['text'])
        self.assertNotIn('木盒', holding[-1]['messages'][1]['content'][0]['text'])

    def test_roles_reject_paths_coordinates_structured_values_or_credentials(self):
        os.environ['COHERENT_VLM_API_KEY'] = 'PrivateKey'
        for text in ('/World/apple', '0.40,7.12,0.15', 'Q3', 'x' * 61, 'a\nb',
                     'PrivateKey', '  ', '{"truth":true}', 'https://example.org'):
            with patch.dict(os.environ, COHERENT_T4_SOURCE=text):
                with self.assertRaisesRegex(VLMError, '^invalid_task_label$'):
                    VLM.from_env()
        self.assertFalse(self.server.calls)

    def test_franka_temporal_uses_wrist_rgb_only_and_refuses_hidden_outcome(self):
        for packet in (dict(ARM, command_id='PRIVATE'), dict(ARM, agent='aliengo_0'),
                       dict(ARM, truth='PRIVATE'), dict(ARM, task='PRIVATE')):
            with self.assertRaisesRegex(VLMError, 'invalid_temporal_packet'):
                self.client.inspect_temporal(packet, TRIPLE)
        self.assertFalse(self.server.calls)
        self.server.body = reply(dict(OK, observations=dict(HELD, occlusion='severe')))
        answer = self.client.inspect_temporal(ARM, TRIPLE)
        self.assertEqual(answer['visual'], 'unknown')
        self.assertTrue(validate_temporal_output(answer))
        (call,) = self.server.calls
        parts = call[-1]['messages'][1]['content']
        self.assertEqual(len(parts), 4)
        self.assertIn('来源变空', parts[0]['text'])
        for rgb, photo in zip(TRIPLE, parts[1:]):
            self.assertEqual(base64.b64decode(photo['image_url']['url'].split(',')[1]), encode_rgb(rgb))

    def test_legacy_is_offline_only(self):
        from t4_source_v22 import validate_source as legacy
        old = dict(visual='succeeded', source_container='uav_tray', source_box=[.1,.1,.9,.9],
                   visibility='clear', apple='unique', apple_xy=[.5,.5], reason='identified')
        self.assertTrue(legacy(dict(old, scope='precondition')))
        self.assertFalse(legacy(dict(SOURCE, scope='precondition')))
        self.assertFalse(validate_source(dict(old, scope='precondition')))
        self.server.body = reply(old)
        with self.assertRaisesRegex(VLMError, 'invalid_source_fields'):
            self.client.inspect(ARM, RGB[:1])

    def test_source_preflight_uses_its_own_fixture_never_changes_runtime_labels(self):
        os.environ.update(COHERENT_T4_TARGET='杯子', COHERENT_T4_SOURCE='书架')
        model = VLM.from_env()
        self.server.body = [reply(a) for a in SUITE + [OTHER]]
        with patch('secrets.choice', return_value=False):
            self.assertEqual(preflight_source(model)['wrong_source'], 'unknown')
        model.inspect(ARM, RGB[:1])
        for call, target in zip(self.server.calls, ['蓝色方块']*10+['杯子']):
            self.assertIn(target, call[2]['messages'][1]['content'][0]['text'])

    def test_collect_failures_but_invalid_fields_never_marked_passed(self):
        suite = list(SUITE)
        suite[1] = SOURCE
        suite[3] = dict(ABSENT,visibility='PRIVATE_RESPONSE')
        suite[6] = dict(MATCH,target_inside='unknown')
        self.server.body = [reply(a) for a in suite]
        _,data = self._failed_cli('sample_wrong_source_confusion')
        self.assertEqual(len(data['checks']),10)
        self.assertEqual((data['passed_checks'],data['failed_checks']),(7,3))
        self.assertEqual([c['error'] for c in data['checks'] if c['status']=='failed'],
                         ['sample_wrong_source_confusion','invalid_source_fields_invalid_visibility',
                          'sample_confirmation_unconfirmed'])
        self.assertEqual(data['checks'][-1]['status'],'passed')

    def test_source_fields_format_normalization_no_synthetic_evidence(self):
        wire = dict(ABSENT,visual='   UNKNOWN  ',target='Uncertain',object_xy=None,
                    object_box=None,source_container='OTHER')
        self.server.body = reply('```json\n'+json.dumps(wire)+'\n```')
        self.assertEqual(self.client.inspect(ARM,RGB[:1]),dict(ABSENT,scope='precondition'))
        for raw,suffix in [(dict(SOURCE,object_xy=None),'invalid_object_xy'),
                           (dict(SOURCE,object_box=[.3,.4,.3,.6]),'invalid_object_box'),
                           (dict(SOURCE,target=None),'invalid_target'),
                           (dict(SOURCE,visibility=False),'invalid_visibility'),
                           (dict(ABSENT,object_xy=[.1,.2]),'unexpected'),
                           (dict(SOURCE,PRIVATE_RESPONSE='bad'),'unexpected'),
                           (dict(SOURCE,scope='precondition'),'scope'),
                           ('text\n'+json.dumps(SOURCE),'json')]:
            self.server.body = reply(raw)
            with self.assertRaises(VLMError) as err:
                self.client.inspect(ARM,RGB[:1])
            code = source_error_code(err.exception)
            self.assertEqual(code,'invalid_source_fields_'+suffix)
            self.assertTrue(source_protocol_error(code))
        self.assertEqual(source_error_code(VLMError('invalid_source_fields_PRIVATE_RESPONSE')),
                         'model_error')
        self.assertEqual(source_error_code(ValueError(KEY)),'model_error')
        self.assertFalse(source_protocol_error('credential_in_response'))
        self.assertFalse(source_protocol_error('http_401'))
        self.assertTrue(source_protocol_error('invalid_source_fields'))
        self.assertTrue(source_protocol_error('invalid_confirmation_fields'))

    def test_correction_same_frame_no_prior_or_secret_metadata(self):
        self.server.body = [reply(dict(SOURCE,target='PRIVATE_RESPONSE')),reply(SOURCE)]
        with self.assertRaisesRegex(VLMError,'invalid_target'):
            self.client.inspect(ARM,RGB[:1])
        self.assertEqual(self.client.inspect_again(ARM,RGB[:1]),dict(SOURCE,scope='precondition'))
        self.assertNotIn('PRIVATE_RESPONSE',str(self.server.calls))
        a,b = [c[-1]['messages'][-1]['content'] for c in self.server.calls]
        self.assertEqual(a[1:],b[1:])
        self.assertNotEqual(a[0],b[0])
        with self.assertRaisesRegex(VLMError,'invalid_source_packet'):
            self.client.inspect_again(dict(ARM,truth='PRIVATE'),RGB[:1])
        with self.assertRaisesRegex(VLMError,'invalid_image_count'):
            self.client.inspect_again(ARM,RGB)

    def test_confirmation_uses_full_and_crop_no_other_task_fields(self):
        os.environ.update(COHERENT_T4_TARGET='杯子',COHERENT_T4_SOURCE='托盘')
        model = VLM.from_env()
        pair = [RGB[0], RGB[0][15:213,20:162]]
        for packet,images,error in [
                (ARM,pair[:1],'invalid_image_count'),
                (ARM,[RGB[0],RGB[0]],'duplicate_confirmation_image'),
                (ARM,[RGB[0],RGB[0][:3]],'invalid_rgb'),
                (PICK,pair,'invalid_source_packet'),
                (dict(ARM,truth='PRIVATE'),pair,'invalid_source_packet')]:
            with self.assertRaisesRegex(VLMError,error):
                model.confirm_source(packet,images)
        self.assertFalse(self.server.calls)
        self.server.body = reply(MATCH)
        result = model.confirm_source(ARM,pair)
        self.assertEqual(result,dict(MATCH,scope='source_confirmation'))
        self.assertTrue(valid_confirmation(result))
        self.assertTrue(confirmed(result))
        self.assertFalse(valid_confirmation(dict(result,source_box=[0.,0.,1.,1.])))
        self.assertFalse(confirmed(dict(result,scope='precondition')))
        self.assertFalse(confirmed(dict(result,source_match='no')))
        self.assertFalse(confirmed(dict(result,visibility='partial')))
        self.assertFalse(confirmed(dict(result,target_inside='unknown')))
        self.assertFalse(confirmed(dict(result,visual='failed')))
        self.assertFalse(confirmed(None))
        first = self.server.calls[0][2]['messages'][1]['content']
        self.assertIn('杯子',first[0]['text'])
        self.assertIn('托盘',first[0]['text'])
        self.assertNotIn('苹果',first[0]['text'])
        self.assertNotIn('PRIVATE',str(first))
        for i,image in enumerate(pair):
            self.assertEqual(base64.b64decode(first[1+i]['image_url']['url'].split(',')[1]),
                             encode_rgb(image))
        self.server.body = reply(dict(MATCH,source_match='INVALID'))
        with self.assertRaisesRegex(VLMError,'invalid_confirmation_fields_invalid_source_match'):
            model.confirm_source(ARM,pair)
        self.server.body = reply(REJECT)
        self.assertFalse(confirmed(model.confirm_again(ARM,pair)))
        corrected = self.server.calls[-1][2]['messages'][1]['content']
        self.assertNotEqual(first[0],corrected[0])
        self.assertEqual(first[1:],corrected[1:])

    def test_temporal_preflight_requires_both_wrist_protocols(self):
        self.server.body = [reply(dict(OK, observations=HELD)), reply(OK)]
        with self.assertRaisesRegex(VLMError, 'invalid_temporal_fields'):
            preflight_temporal(self.client)
        self.assertEqual(len(self.server.calls), 2)

    def test_invalid_config_and_timeout(self):
        for params in [dict(timeout=t) for t in ('nan', 0, -1, 'inf')] + [
                dict(url='file:///tmp/file'), dict(url='http://remote.example'),
                dict(url='https://user:pw@example.org'), dict(key='bad\nkey')]:
            with self.assertRaises(VLMError):
                VLM(**params)
        with patch.object(self.client._http, 'open', side_effect=TimeoutError(KEY)):
            with self.assertRaisesRegex(VLMError, '^request_failed$'):
                self.client(PICK, RGB)


if __name__ == '__main__':
    unittest.main()
