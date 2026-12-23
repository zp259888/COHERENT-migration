"""Host-side checks for the 120-step T4 health run. Python standard library only."""
import json

from t4_audit import check_png, read_rows
from t4_contract import SKILLS, FRAME_SOURCES, CAMERA_PREFIX, require


def audit_health(root, result):
    def load(name):
        return json.loads((root/name).read_text(encoding='utf-8'))

    probe = load('camera-probe.json')
    diagnostics = load('camera-diagnostics.json')
    stream = result.get('video', {}).get('streams', {}).get('first_person', {})
    summary = dict(verified=False, valid_frames=stream.get('valid_frames', 0),
                   missing_frames=stream.get('missing_frames'), frame_sources={})
    require(probe == result.get('camera_probe') and set(probe['cameras']) == set(SKILLS),
            'Probe missing or from another run')
    errors = []
    for agent, row in probe['cameras'].items():
        if row.get('verified') is not True:
            errors.append(agent + ': ' + row.get('error', 'probe failed'))
            continue
        try:
            first, second = row['frame_ids']
            meta = diagnostics[agent]
            require(type(first) is int and type(second) is int and 0 <= first < second and
                    row['camera'] == CAMERA_PREFIX+agent and meta['successes'] >= 2 and
                    row['frame_source'] in FRAME_SOURCES and row['frame_source'] == meta['frame_source'],
                    'Missing or inconsistent camera stamps')
            require(meta['last']['attempts'][-1]['accepted'] == second, 'Probe not in diagnostics')
            filename = 'probe-'+agent+'.png'
            require(row['image'] == filename and (row['width'], row['height']) == (640, 480),
                    'Unexpected probe image')
            check_png(root/filename, row)
            summary['frame_sources'][agent] = row['frame_source']
        except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            errors.append(agent+': '+str(exc))

    # Decoding the first frame of an MP4 also succeeds for error placeholders.
    # Cross-check the recorded sensor samples and stamps instead.
    if (stream.get('status') != 'saved' or stream.get('first_frame_decodable') is not True
            or summary['valid_frames'] != 61 or summary['missing_frames'] != 0):
        errors.append('Incomplete first-person health stream')
    else:
        index = read_rows(root/'video-index.jsonl')
        agent = 'aliengo_0'  # health keeps the wrist camera selected throughout
        last = -1
        require(len(index) == 61, 'Incomplete video index')
        for n, entry in enumerate(index):
            view = entry['views']['first_person']
            require(entry['label'] == 'health' and entry['frame'] == n and entry['action_step'] == 2*n
                    and view['valid'] is True and view['source'] == 'robot_mounted_rgb'
                    and view['agent'] == agent and view['sensor'] == CAMERA_PREFIX+agent
                    and view['frame_source'] == diagnostics[agent]['frame_source']
                    and type(view['frame_id']) is int and view['frame_id'] > last,
                    'Invalid robot video sample '+str(n))
            last = view['frame_id']
        if probe['cameras'][agent]['verified']:
            require(probe['cameras'][agent]['frame_ids'][0] > last, 'Video frame reused for probe')
    summary.update(verified=not errors and probe['verified'] is True, errors=errors)
    return summary
