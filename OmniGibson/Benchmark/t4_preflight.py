"""CLI-only preflight journal. Synthetic images and validated finite fields only.

A snapshot is atomically replaced before each network call, after decoding,
and on exit. Never persist a request, raw reply, headers, free-form rationale,
credential path, endpoint path or exception text.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.parse import urlsplit


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')


def _failure_stage(code, current):
    if code in ('http_401','http_403'):
        return 'authentication' if code == 'http_401' else 'authorization'
    if code in ('invalid_key','ambiguous_key_source','empty_key_file','unreadable_key_file'):
        return 'credential_configuration'
    if code.startswith('http_') or code == 'request_failed':
        return 'transport'
    if code in ('sample_source_localization_mismatch','sample_localization_mismatch'):
        return 'localization'
    if code.startswith('sample_'):
        return 'semantics'
    if code.startswith('diagnostic_'):
        return 'diagnostics'
    if code.startswith(('invalid_source_fields','invalid_confirmation_fields')) or code in (
            'invalid_response','invalid_observation','unexpected_fields','duplicate_field'):
        return 'protocol'
    return 'configuration' if current is None else 'protocol'


class PreflightLog:
    def __init__(self, action):
        parent = Path(os.environ.get('COHERENT_T4_PREFLIGHT_DIR') or
                      Path.home()/'t4-preflight-logs')
        parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        prefix = 't4-v29-{}-{}-'.format(action, datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
        self.root = Path(tempfile.mkdtemp(prefix=prefix,dir=str(parent))).resolve()
        source = ('none','environment','file','ambiguous')[
            bool(os.getenv('COHERENT_VLM_API_KEY')) + 2*bool(os.getenv('COHERENT_VLM_KEY_FILE'))]
        self.data = dict(version='2.9', mode=action, location='host', started_utc=_utc(),
                         credential_source=source, status='running', stage='configuration',
                         checks=[], source_images='synthetic_only')
        self.current = None
        self.save()

    def configured(self, model):
        host = urlsplit(model._url).hostname
        if (not host or (model._key and model._key.lower() in host)
                or not re.fullmatch(r'[a-z0-9.:-]{1,253}',host)):
            host = 'redacted'
        self.data.update(model=model.model_id, host=host, stage='configured')
        self.save()

    def save(self):
        temp = self.root/'report.tmp'
        with temp.open('w',encoding='utf-8') as f:
            json.dump(self.data,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(temp), str(self.root/'report.json'))

    def _advance(self):
        if self.current is not None:
            self.current.update(status='passed',stage='complete')
            self.current = None

    def begin(self, case, images, **metadata):
        from t4_evidence import encode_rgb
        self._advance()
        self.start = time.monotonic()
        checks = self.data['checks']
        self.current = dict(case=case,started_utc=_utc(),stage='request',status='running',
                            images=[],**metadata)
        checks.append(self.current)
        for i, image in enumerate(images,1):
            data = encode_rgb(image)
            name = '{:02d}-{}-{}.png'.format(len(checks),case,i)
            with (self.root/name).open('xb') as out:
                out.write(data)
            self.current['images'].append(dict(path=name,sha256=hashlib.sha256(data).hexdigest()))
        self.data['stage'] = 'request'
        self.save()

    def parsed(self, answer):
        # _parse already verified all enum domains, finite coordinates and
        # exactly the permitted observation fields. No free-form text is kept.
        allowed = ('visual','reported_visual','observations','visibility','source_container',
                   'target','source_box','object_box','object_xy','apple_xy','scope',
                   'source_match','target_inside','identity_cue','identity_fit')
        public = {k:answer[k] for k in allowed if k in answer}
        self.current.update(answer=public,stage='checking',seconds=round(time.monotonic()-self.start,4))
        self.data.update(stage='checking')
        self.save()

    def accept(self):
        self._advance()
        self.save()

    def reject(self, code):
        """Keep the failing case before moving to another independent probe."""
        self.current.update(status='failed',stage=_failure_stage(code,self.current),
                            error=code,seconds=round(time.monotonic()-self.start,4))
        self.current = None
        self.save()

    def finish(self, error=None):
        self.data['ended_utc'] = _utc()
        if error is None:
            self._advance()
            self.data.update(status='passed',stage='complete')
        else:
            stage = _failure_stage(error,self.current)
            self.data.update(status='failed',stage=stage,error=error)
            if self.current is not None:
                self.current.update(status='failed',stage=stage,error=error,
                                    seconds=round(time.monotonic()-self.start,4))
        self.data['passed_checks'] = sum(c['status']=='passed' for c in self.data['checks'])
        self.data['failed_checks'] = sum(c['status']=='failed' for c in self.data['checks'])
        self.save()


def run(action, function, client_cls, error_cls):
    try:
        journal = PreflightLog(action)
        print('OUTPUT_DIRECTORY='+str(journal.root), file=sys.stderr,flush=True)
        try:
            client = client_cls.from_env()
            journal.configured(client)
            result = function(client,journal=journal)
        except error_cls as err:
            # Only VLMError is allowed to carry a fixed diagnostic code.
            code = str(err)
            if not re.fullmatch(r'[a-z][a-z0-9_]{1,64}',code):
                code = 'invalid_diagnostic_code'
        except OSError:
            code = 'diagnostic_write_failed'
        except Exception:
            code = 'preflight_internal_error'
        else:
            journal.finish()
            return result
        journal.finish(code)
    except OSError:
        code = 'diagnostic_write_failed'
    raise SystemExit('T4 VLM {} failed: {}'.format(action,code))
