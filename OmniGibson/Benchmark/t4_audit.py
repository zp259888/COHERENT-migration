"""Offline T4 audit with Python stdlib only. Never used to select robot actions."""
import hashlib
import json
from pathlib import Path
import struct
import zlib

from feedback_protocol import replay
from t4_contract import (STATES, VERSION, CAMERA_PREFIX, FRAME_SOURCES, digest, fuse, identity, labels, readings,
                         require, should_observe, sources)


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def check_png(path, ref):
    require(not path.is_symlink() and path.is_file(), 'Missing or redirected PNG')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == ref['sha256'], 'Image digest mismatch')
    w, h = ref['width'], ref['height']
    require(type(w) is int and type(h) is int and 8 <= min(h, w) <= max(h, w) <= 4096,
            'Invalid resolution')
    require(data[:8] == b'\x89PNG\r\n\x1a\n', 'Expected raw RGB PNG')
    offset = 8
    for name in (b'IHDR', b'IDAT', b'IEND'):
        size = int.from_bytes(data[offset:offset+4], 'big')
        chunk = data[offset+4:offset+8+size]
        crc = data[offset+8+size:offset+12+size]
        require(chunk[:4] == name and crc == struct.pack('>I', zlib.crc32(chunk)),
                'PNG corruption or unexpected metadata')
        if name == b'IHDR':
            require(chunk[4:] == struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0), 'Expected RGB8')
        if name == b'IDAT':
            count = h * (1 + w*3)
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(chunk[4:], count+1)
            except zlib.error as exc:
                raise ValueError('Bad image data') from exc
            require(len(raw) == count and decoder.eof and not decoder.unused_data
                    and not any(raw[::1+w*3]), 'Invalid RGB scanlines')
        if name == b'IEND':
            require(not size, 'Invalid image end')
        offset += 12 + size
    require(offset == len(data), 'Trailing data in RGB')


def check_public(packet, ident, item, mode):
    fb = packet['feedback']
    clean = dict(start_step=item['sim_step']-item['steps_used'], end_step=item['sim_step'])
    for key in ('before', 'after'):
        sample = fb[key]
        clean[key] = readings(ident['agent'], None if sample is None else sample['positions'])
    expected = dict(ident, version=VERSION, sources=sources(mode), feedback=clean,
                    images=packet['images'])
    require(digest(expected) == digest(packet), 'Non-public fields or misaligned step/identity')


def check_attempts(decision, packet, ident, actual):
    require(all(decision[k] == v for k, v in ident.items()) and decision['model'],
            'Model result not linked')
    attempts = decision['attempts']
    require(len(attempts) in (1, 2) and len(packet['images']) == 1+len(attempts),
            'Missing model attempt or unbounded observation')
    for n, attempt in enumerate(attempts, 2):
        partial = dict(packet, images=packet['images'][:n])
        out = attempt['output']
        require(attempt['input_sha256'] == digest(partial) and attempt['image_count'] == n and
                out['visual'] == attempt['visual'] and out['reason'] == attempt['reason'] and
                out.get('scope', 'skill_outcome') == attempt['scope'] and attempt['scope'] in actual,
                'Model input or scope mismatch')
        if not all(partial['images']) or packet['feedback']['start_step'] == packet['feedback']['end_step']:
            require(attempt['visual'] == 'unknown', 'Model inferred from missing or unstarted observation')
        require(all(attempt[k] == v for k, v in fuse(partial, attempt['visual']).items()),
                'Invalid conflict handling')
        if n == 2:
            require(should_observe(partial, attempt) == (len(attempts) == 2),
                    'Inconsistent supplementary observation')
    require(attempt['state'] == decision['state'] and attempt['scope'] == decision['scope'],
            'Incorrect final prediction')


def audit(root, rows=None):
    root = Path(root)
    folder = root/'planner'
    require(not folder.is_symlink() and not (folder/'rgb').is_symlink() and
            {p.name for p in folder.iterdir()} == {'inputs.jsonl', 'rgb'} and
            not (folder/'inputs.jsonl').is_symlink(), 'Unexpected planner files')
    if rows is None:
        rows = read_rows(root/'feedback-t2.jsonl')
    replay(rows)
    ends = [row['message'] for row in rows if row['message']['type'] == 'result']
    packets = read_rows(folder/'inputs.jsonl')
    decisions = read_rows(root/'model/decisions.jsonl')
    truths = read_rows(root/'evaluation/truth.jsonl')
    require(len(ends) == len(packets) == len(decisions) == len(truths) > 0, 'Incomplete trace')
    mode = truths[0]['mode']
    frame_sources = {}
    clock, mounts, files, previous, confusion = {}, {}, set(), {}, {}
    counts = dict(conflicts=0, reobservations=0, verifier_retries=0, observation_restored=0,
                  fault_commands=0, recovery_commands=0,
                  missing_frames=0, missing_truth=0, model_errors=0, sensor_retries=0)
    for index, (message, packet, decision, truth) in enumerate(zip(ends, packets, decisions, truths), 1):
        ((agent, item),) = message['results'].items()
        ident = identity(message, agent, item['skill'])
        check_public(packet, ident, item, mode)
        actual = labels(item)
        require(all(truth[k] == v for k, v in ident.items()) and truth['source'] == 'evaluation_only'
                and truth['mode'] == mode and truth['status'] == item['status']
                and truth['info'] == item['info'] and truth['labels'] == actual,
                'Wrong evaluator link, label or source')
        check_attempts(decision, packet, ident, actual)
        views = packet['images']
        require(len(truth['captures']) == len(views), 'Incomplete capture log')
        for role, ref, capture in zip(('before', 'after', 'reobserve'), views, truth['captures']):
            if ref is None:
                require(capture is None, 'Missing public image')
                counts['missing_frames'] += 1
                continue
            name = '{:04d}-{}.png'.format(index, role)
            at = item['sim_step'] - (item['steps_used'] if role == 'before' else 0)
            expected = dict(path='rgb/'+name, role=role, sim_step=at, sha256=ref['sha256'],
                            width=ref['width'], height=ref['height'])
            require(digest(ref) == digest(expected) and all(capture[k] == v for k,v in ref.items()),
                    'Image not bound to expected command and step')
            source, seq = capture['camera_id'], capture['frame_id']
            require(type(source) is str and source and type(seq) is int and
                    seq > clock.get(source, -1), 'Stale capture')
            require(mounts.setdefault(agent, source) == source and len(set(mounts.values())) == len(mounts),
                    'Robot camera mismatch')
            if mode == 'isaac':
                require(source == CAMERA_PREFIX+agent, 'Unrecognized robot camera')
                stamp = capture.get('frame_source')
                require(stamp in FRAME_SOURCES and frame_sources.setdefault(agent, stamp) == stamp,
                        'Invalid or mixed camera clock')
            clock[source] = seq
            check_png(folder/'rgb'/name, ref)
            files.add(name)
        for side in ('before', 'after'):
            sample = truth[side]
            if not sample or (mode == 'isaac' and not (sample.get('apple', {}).get('valid')
                    and isinstance(sample.get('contacts'), list) and 'holder' in sample
                    and 'apple_local_m' in sample.get('basket', {}))):
                counts['missing_truth'] += 1
        keys = {}
        if 'verifier_retry' in truth['keyframes']:
            counts['verifier_retries'] += 1
            retry = keys['verifier_retry'] = truth['keyframes']['verifier_retry']
            if not retry:
                counts['missing_frames'] += 1
            else:
                filename = 'rgb/{:04d}-verifier_retry.png'.format(index)
                require(retry['path'] == filename and retry['role'] == 'verifier_retry' and
                        packet['feedback']['start_step'] <= retry['sim_step'] <= item['sim_step'],
                        'Invalid verifier keyframe clock')
                for pos, sign in ((0, -1), (1, 1)):
                    bound = truth['captures'][pos]
                    if bound:
                        require(bound['camera_id'] == retry['camera_id'] and
                                sign*(bound['frame_id']-retry['frame_id']) > 0,
                                'Misordered verifier keyframe')
                check_png(root/'evaluation'/filename, retry)
                if mode == 'isaac':
                    require(retry.get('frame_source') in FRAME_SOURCES and
                            frame_sources.setdefault(agent, retry['frame_source']) == retry['frame_source'],
                            'Wrong verifier camera clock')
            if truth['status'] == 'succeeded':
                keys['observation_restored'] = views[1]
                counts['observation_restored'] += 1
        if truth['status'] != 'succeeded':
            keys['fault'] = views[1]
            counts['fault_commands'] += 1
        if truth['recovery_for'] is not None:
            require(previous.get(truth['recovery_for']) in ('failed', 'timeout', 'unknown'),
                    'Recovery not linked to earlier failure')
            keys.update(recovery_start=views[0], recovery_end=views[1])
            counts['recovery_commands'] += 1
        require(truth['keyframes'] == keys, 'Incorrect keyframe')
        previous[ident['command_id']] = truth['status']
        counts['reobservations'] += len(views)-2
        counts['conflicts'] += int(any(a['conflict'] for a in decision['attempts']))
        counts['model_errors'] += sum(i['source'] == 'model' for i in truth['issues'])
        counts['sensor_retries'] += sum(i['source'] in ('before', 'after', 'reobserve')
                                        for i in truth['issues'])
        scope = decision['scope']
        matrix = confusion.setdefault(scope, {})
        bucket = matrix.setdefault(actual[scope], dict.fromkeys(STATES, 0))
        bucket[decision['state']] += 1
    require(files == {f.name for f in (folder/'rgb').iterdir()}, 'Unlisted robot images')
    ok = not any(counts[k] for k in ('missing_frames', 'missing_truth', 'model_errors'))
    return dict(verified=ok, mode=mode, commands=len(ends), frames=len(files), frame_sources=frame_sources,
                task_steps=ends[-1]['results'][agent]['sim_step'],
                confusion=confusion, version=VERSION, **counts)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    summary = audit(parser.parse_args().root)
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary['verified'] else 1)
