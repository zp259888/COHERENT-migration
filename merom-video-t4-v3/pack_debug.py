"""Offline v2.9 debug export. Use explicit OUTPUT_DIRECTORY values.
No VLM calls, scanning of other runs or edits to inputs. The evaluation/
subtree is for offline audit only, never for the controller.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import zipfile


FILES = """manifest.json result.json feedback.txt feedback-t2.jsonl execution-t1.jsonl
execution-budget.json events.jsonl t3-policy.json t4-summary.json goal.json plan.json
health.json post-health.json scene-variant.json shutdown-error.json arm-pose-diagnostics.json
camera-diagnostics.json camera-probe.json probe-aliengo_0.png probe-franka_0.png probe-quadrotor_0.png
console.log native.log native.log.gz planner/inputs.jsonl model/decisions.jsonl
evaluation/truth.jsonl evaluation/review.html video.json video-index.jsonl
first_person.mp4 third_person.mp4 first_person.avi third_person.avi""".split()
FRAME = r'[0-9]{4,}-(?:before|pre_retry|after|reobserve|k[1-6]|ks[12]|pre_view[345]|k4b|kl[0-9]{2})'
FOLDERS = {'planner/rgb': FRAME+r'\.png', 'sensor': FRAME+r'\.npy',
           'evaluation/rgb': r'[0-9]{4,}-verifier_retry\.png'}
PROBE = r'[0-9]{2}-(?:last_frame|aliengo_0|franka_0|positive|wrong_source|confirm_positive|confirm_wrong_source|confirm_other_crop|confirm_outside|empty|occluded)-[1-3]\.png'
SECRET = re.compile(rb'(?i)authorization\s*["\x27]?\s*[:=]|\bbearer\s+\S|sk-[A-Za-z0-9_-]{8,}'
                    rb'|COHERENT_VLM_(?:API_KEY|KEY_FILE)|(?:api[_-]?key|password|access_token|secret_key)'
                    rb'\s*["\x27]?\s*[:=]|-----BEGIN [A-Z ]*PRIVATE KEY-----')
TEXT_LIMIT = 128*1024*1024


def checked(path, directory=False):
    """Refuse links, junctions, devices and hard-linked files, including parents."""
    path = Path(path).absolute()
    for p in (*reversed(path.parents), path):
        st = p.lstat()
        if stat.S_ISLNK(st.st_mode) or (getattr(st, 'st_file_attributes', 0) & 0x400):
            raise ValueError('links are not allowed')
    if directory:
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError('expected a directory')
    elif not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError('expected a single regular file')
    return path.resolve(strict=True)


def credentials():
    # The configured credential is used only for exclusion, never archived.
    values = [os.getenv('COHERENT_VLM_API_KEY', '').encode()]
    name = os.getenv('COHERENT_VLM_KEY_FILE')
    if name:
        with checked(name).open('rb') as f:
            raw = f.read(65537)
        if not raw.strip() or len(raw) > 65536:
            raise ValueError('invalid credential file')
        values.extend((raw.strip(), name.encode()))
    return [v for v in values if v]


def text_bytes(path, keys):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as f:
        data = f.read(TEXT_LIMIT + 1)
    if (len(data) > TEXT_LIMIT or b'\x00' in data or SECRET.search(data)
            or any(k in data for k in keys)):
        raise ValueError('unsafe text')
    # Discard gzip metadata, including original filenames and comments.
    return gzip.compress(data, compresslevel=2) if path.suffix == '.gz' else data


def selection(root):
    for name in FILES:
        try:
            yield name, checked(root/name), None
        except FileNotFoundError:
            continue
    for folder, pattern in FOLDERS.items():
        try:
            directory = checked(root/folder, directory=True)
        except FileNotFoundError:
            continue
        for path in sorted(directory.iterdir()):
            if re.fullmatch(pattern, path.name):
                yield folder+'/'+path.name, checked(path), None


def probes(root, keys):
    report = checked(root/'report.json')
    data = json.loads(text_bytes(report, keys))
    mode = data.get('mode')
    if (data.get('version') != '2.9' or mode not in ('preflight','preflight-source','preflight-temporal')
            or data.get('source_images') != 'synthetic_only'):
        raise ValueError('not a v2.9 preflight')
    yield mode+'/report.json', report, None
    seen = set()
    for case in data['checks']:
        for image in case['images']:
            name, digest = image['path'], image['sha256']
            if (not re.fullmatch(PROBE,name) or name in seen
                    or not re.fullmatch('[a-f0-9]{64}',digest)):
                raise ValueError('invalid probe reference')
            seen.add(name)
            yield mode+'/'+name, checked(root/name), digest


def add(z, name, path, expected, keys):
    if path.suffix not in ('.png','.npy','.mp4','.avi'):
        try:
            data = text_bytes(path, keys)
        except (ValueError, EOFError, OSError):
            if path.name in ('manifest.json','report.json'):
                raise
            print('Skipped unsafe or unreadable log:',name,file=sys.stderr)
            return
        z.writestr(name, data)
        return
    digest = hashlib.sha256()
    overlap = max(map(len,keys),default=1)
    with path.open('rb') as src:
        head = src.read(12)
        if not {'.png':head.startswith(b'\x89PNG\r\n\x1a\n'),'.npy':head.startswith(b'\x93NUMPY'),
                '.mp4':head[4:8]==b'ftyp','.avi':head[:4]==b'RIFF' and head[8:]==b'AVI '}[path.suffix]:
            if expected:
                raise ValueError('invalid preflight image')
            print('Skipped invalid media:',name,file=sys.stderr)
            return
        src.seek(0)
        tail = b''
        with z.open(name,'w',force_zip64=True) as dst:
            for chunk in iter(lambda:src.read(1024*1024),b''):
                block = tail+chunk
                if any(k in block for k in keys):
                    raise ValueError('credential in media')
                tail = block[-overlap:]
                digest.update(chunk)
                dst.write(chunk)
    if expected and digest.hexdigest() != expected:
        raise ValueError('preflight image hash mismatch')


def pack(out, preflight=None):
    keys = credentials()
    root = checked(out,directory=True)
    if (root/'report.json').is_file() and not preflight:
        entries = list(probes(root,keys))
    else:
        manifest = json.loads(text_bytes(checked(root/'manifest.json'),keys))
        if manifest.get('t4_release') != 'T4-VLM-v2.9' or manifest.get('mode') not in ('all','health'):
            raise ValueError('expected a v2.9 run directory')
        entries = list(selection(root))
    if preflight:
        other = checked(preflight,directory=True)
        if other == root or root in other.parents or other in root.parents:
            raise ValueError('use separate output directories')
        entries.extend(probes(other,keys))
    fd, filename = tempfile.mkstemp(prefix='T4-VLM-v2.9-debug-',suffix='.zip',dir=str(Path.home()))
    dest = Path(filename)
    try:
        with os.fdopen(fd,'wb') as stream, zipfile.ZipFile(
                stream,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for entry in entries:
                add(z,*entry,keys)
        with zipfile.ZipFile(dest) as z:
            if z.testzip():
                raise ValueError('CRC error')
            names = z.namelist()
        for part in ('planner/rgb/','sensor/','arm-pose-diagnostics.json','camera-diagnostics.json',
                     'first_person.','third_person.','evaluation/truth.jsonl'):
            print(part,sum(n.startswith(part) for n in names),file=sys.stderr)
        return dest
    except BaseException:
        dest.unlink()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('preflight',nargs='?')
    args = parser.parse_args()
    try:
        print(pack(args.out,args.preflight))
    except Exception as exc:
        sys.exit('Export failed ({}). Check v2.9 directories, credentials, links and file integrity.'
                 .format(type(exc).__name__))
