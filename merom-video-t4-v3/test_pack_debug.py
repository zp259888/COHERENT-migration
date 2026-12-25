"""Standard-library tests for the offline v2.9 exporter."""
from contextlib import redirect_stderr
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from pack_debug import pack


PNG = b'\x89PNG\r\n\x1a\nsample'
SECRET = b'private-value-43210'


class ExportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        self.out, self.probe = self.home/'run', self.home/'probe'
        self.out.mkdir()
        self.probe.mkdir()
        for ctx in (patch.object(Path,'home',return_value=self.home),
                    patch.dict(os.environ,COHERENT_VLM_API_KEY=SECRET.decode(),COHERENT_VLM_KEY_FILE=''),
                    redirect_stderr(io.StringIO())):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__,None,None,None)
        self.write('manifest.json',b'{"t4_release":"T4-VLM-v2.9","mode":"all"}')
        self.sample = '01-positive-1.png'
        (self.probe/self.sample).write_bytes(PNG)
        self.report = dict(version='2.9',mode='preflight-source',source_images='synthetic_only',
                           checks=[dict(images=[dict(path=self.sample,sha256=hashlib.sha256(PNG).hexdigest())])])
        (self.probe/'report.json').write_text(json.dumps(self.report))

    def write(self,name,data):
        p = self.out/name
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(data)

    def test_explicit_run_preflight_audit_and_media(self):
        files = {'planner/rgb/0005-k5.png':PNG,'planner/rgb/0005-pre_retry.png':PNG,
                 'planner/rgb/0005-ks1.png':PNG,'sensor/0005-ks2.npy':b'\x93NUMPYdata',
                 'planner/rgb/0005-k6.png':PNG,'sensor/0005-k6.npy':b'\x93NUMPYdata',
                 'sensor/0005-k5.npy':b'\x93NUMPYdata','first_person.mp4':b'0000ftypdata',
                 'third_person.avi':b'RIFF1234AVI ','evaluation/truth.jsonl':b'{}',
                 'evaluation/review.html':b'review','arm-pose-diagnostics.json':b'{}'}
        for name,data in files.items():
            self.write(name,data)
        for name in ('private.key','.env','unrelated.log','sensor/secret.npy','planner/rgb/personal.png'):
            self.write(name,SECRET)
        (self.probe/'02-positive-1.png').write_bytes(SECRET)
        with zipfile.ZipFile(pack(self.out,self.probe)) as z:
            self.assertEqual(set(z.namelist()),set(files)|{'manifest.json','preflight-source/report.json',
                                                           'preflight-source/'+self.sample})
            for name,data in files.items():
                self.assertEqual(z.read(name),data)

    def test_independent_preflight(self):
        with zipfile.ZipFile(pack(self.probe)) as z:
            self.assertEqual(set(z.namelist()),{'preflight-source/report.json',
                                                'preflight-source/'+self.sample})

    def test_reject_stale_preflight_or_run(self):
        (self.probe/'report.json').write_text(json.dumps(dict(self.report,version='2.8')))
        with self.assertRaises(ValueError):
            pack(self.out,self.probe)
        self.write('manifest.json',b'{"t4_release":"T4-VLM-v2.8","mode":"all"}')
        with self.assertRaises(ValueError):
            pack(self.out)

    def test_logs_and_keys(self):
        self.write('console.log',b'Authorization: Bearer raw')
        self.write('native.log.gz',gzip.compress(SECRET))
        self.write('events.jsonl',b'{"api_key":"hidden"}')
        self.write('result.json',b'{}')
        for source in ('env','file'):
            if source == 'file':
                key = self.home/'key'
                key.write_bytes(SECRET+b'\n')
                os.environ.update(COHERENT_VLM_KEY_FILE=str(key),COHERENT_VLM_API_KEY='')
            with zipfile.ZipFile(pack(self.out)) as z:
                self.assertEqual(set(z.namelist()),{'manifest.json','result.json'})

    def test_probe_mismatch_or_escape_removes_incomplete_zip(self):
        (self.probe/self.sample).write_bytes(PNG+b'changed')
        with self.assertRaises(ValueError):
            pack(self.out,self.probe)
        self.report['checks'][0]['images'][0]['path'] = '../'+self.sample
        (self.probe/'report.json').write_text(json.dumps(self.report))
        with self.assertRaises(ValueError):
            pack(self.out,self.probe)
        self.assertFalse(list(self.home.glob('*.zip')))

    def test_credential_across_media_chunks(self):
        self.write('first_person.mp4',b'0000ftyp'+b'x'*(1024*1024-10)+SECRET)
        with self.assertRaises(ValueError):
            pack(self.out)
        self.assertFalse(list(self.home.glob('*.zip')))

    def test_links(self):
        self.write('elsewhere',SECRET)
        try:
            os.link(str(self.out/'elsewhere'),str(self.out/'console.log'))
        except OSError:
            self.skipTest('Hard links not supported on this filesystem')
        with self.assertRaises(ValueError):
            pack(self.out)

    def test_directory_symlink(self):
        try:
            (self.out/'planner').symlink_to(self.probe,target_is_directory=True)
        except OSError:
            self.skipTest('Symlinks not available')
        with self.assertRaises(ValueError):
            pack(self.out)


if __name__ == '__main__':
    unittest.main()
