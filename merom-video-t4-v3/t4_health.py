"""Host-side checks for the 120-step T4 health run. Python standard library only."""
import json
import math

from t4_audit import check_png, read_rows
from t4_contract import SKILLS, FRAME_SOURCES, CAMERA_PREFIX, FRANKA_MOUNTS, FRANKA_AIM, require
from t4_contract import LEGACY_WRIST, LEGACY_AIM


def check_franka_mount(meta, config):
    profile = config.get('franka_mount')
    version = config.get('validation_version')
    if config.get('t4_release')=='T4-VLM-v2.9':
        require(version=='video-t4-v3-vlm2.9', 'Mismatched rig version')
    if config.get('t4_release')=='T4-VLM-v2.8':
        require(version=='video-t4-v3-vlm2.8', 'Mismatched rig version')
    if config.get('t4_release')=='T4-VLM-v2.7':
        require(version=='video-t4-v3-vlm2.7', 'Mismatched rig version')
    if config.get('t4_release')=='T4-VLM-v2.6':
        require(version=='video-t4-v3-vlm2.6', 'Mismatched rig version')
    if config.get('t4_release')=='T4-VLM-v2.5':
        require(version in (None,'video-t4-v3-vlm2.5'), 'Mismatched rig version')
    historical = version in ('video-t4-v3-vlm2.3','video-t4-v3-vlm2.4')
    offset,aim = ((LEGACY_WRIST,LEGACY_AIM) if historical else
                  (FRANKA_MOUNTS['wrist'],FRANKA_AIM))
    require(profile in FRANKA_MOUNTS and meta.get('camera') == CAMERA_PREFIX+'franka_0'
            and meta.get('mount_link') == '/World/franka_0/panda_hand'
            and meta.get('offset_m') == list(offset)
            and meta.get('aim_m') == list(aim), 'Franka camera mount mismatch')
    return profile


def check_rig(diagnostics, config):
    """Every input must come from its sole, original robot camera ID."""
    require(set(diagnostics) == set(SKILLS), 'Unexpected robot camera inventory')
    for agent, link in (('aliengo_0','gripperStator'), ('quadrotor_0','basket')):
        row = diagnostics[agent]
        require(row['camera'] == CAMERA_PREFIX+agent and
                row.get('mount_link') == '/World/'+agent+'/'+link, 'Unexpected robot camera link')
    return check_franka_mount(diagnostics['franka_0'], config)


def audit_arm_health(root):
    """Recheck both robot pose streams and warmed finger bindings on the host."""
    path = root/'arm-pose-diagnostics.json'
    require(path.is_file() and not path.is_symlink(), 'Missing or redirected arm-pose-diagnostics.json')
    log = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(log, dict), 'Invalid arm pose diagnostics')
    samples, touch = log.get('samples'), log.get('touch')
    require(isinstance(samples, list) and isinstance(touch, list), 'Missing arm samples or touch reports')
    arms = {'aliengo_0': ('link00', 'gripperStator', ('gripperStator', 'gripperMover')),
            'franka_0': ('panda_link0', 'panda_hand', ('panda_leftfinger', 'panda_rightfinger'))}
    phases = [('before_touch', 0), ('after_touch', 0), ('after_step', 1), ('ready', 120)]
    expected = [(phase, step, name) for phase, step in phases for name in arms]
    errors = []
    if log.get('verified') is not True or log.get('error'):
        errors.append(str(log.get('error') or log.get('reason') or 'Simulator arm checks did not pass'))
    if len(samples) != len(expected):
        errors.append('Expected 8 arm samples, found '+str(len(samples)))
    maxima, retries = {}, 0
    for row, (phase, step, name) in zip(samples, expected):
        tag = '{} step {} {}: '.format(phase, step, name)
        base, wrist, _ = arms[name]
        prefix = '/World/'+name+'/'
        if (not isinstance(row, dict) or row.get('agent') != name or row.get('phase') != phase
                or type(row.get('step')) is not int or row['step'] != step):
            errors.append(tag+'missing or out of order')
            continue
        if (row.get('base_path') != prefix+base or row.get('wrist_path') != prefix+wrist
                or row.get('source') != 'PhysX_dynamic_control/get_rigid_body'):
            errors.append(tag+'invalid robot body paths or pose source')
        if row.get('valid') is not True:
            errors.append(tag+str(row.get('reason') or row.get('error') or 'invalid pose'))
        for key in ('retries', 'base_retries'):
            value = row.get(key)
            if type(value) is int and value in (0, 1):
                retries += value
            else:
                errors.append(tag+'invalid '+key)
        for key, limit in [('position_error_m', .015), ('angle_error_rad', .10)]:
            value = row.get(key)
            if type(value) in (int, float) and 0 <= value < float('inf'):
                maxima[key] = max(maxima.get(key, 0), value)
            if type(value) not in (int, float) or not 0 <= value <= limit:
                errors.append(tag+'{}={} outside [0, {}]'.format(key, value, limit))
        vectors = [row.get(k) for k in ('measured_m', 'fk_m')]
        if (not all(isinstance(v, list) and len(v) == 3 and
                    all(type(x) in (int, float) and math.isfinite(x) for x in v) for v in vectors)
                or type(row.get('position_error_m')) not in (int, float)
                or not math.isclose(math.sqrt(sum((x-y)**2 for x, y in zip(*vectors))),
                                    row['position_error_m'], abs_tol=1.e-6)):
            errors.append(tag+'inconsistent measured and FK positions')
    ready = []
    if len(touch) != len(arms):
        errors.append('Expected two robot finger reports')
    for name, (_, _, fingers) in arms.items():
        reports = [r for r in touch if isinstance(r, dict) and r.get('agent') == name]
        if len(reports) != 1:
            errors.append(name+': missing or duplicate finger report')
            continue
        row = reports[0]
        if (row.get('paths') != ['/World/'+name+'/'+finger for finger in fingers]
                or row.get('configured') is not True or row.get('warmed') is not True
                or type(row.get('generation')) is not int or row['generation'] < 1):
            errors.append(name+': invalid finger bindings or warm-up')
        else:
            ready.append(name)
    return dict(verified=not errors, samples=len(samples), touch_ready=ready, retries=retries,
                max_position_error_m=maxima.get('position_error_m'),
                max_angle_error_rad=maxima.get('angle_error_rad'), errors=errors,
                failed_phase=log.get('failed_phase'), failed_agent=log.get('failed_agent'))


def audit_health(root, result):
    def load(name):
        return json.loads((root/name).read_text(encoding='utf-8'))

    probe = load('camera-probe.json')
    config = load('manifest.json') if (root/'manifest.json').is_file() else {}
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
            if result.get('perception') == 'vlm' and agent in ('aliengo_0', 'franka_0'):
                require(row.get('depth_source') in ('DistanceToImagePlane', 'DepthLinear'),
                        'Missing robot depth probe')
                if agent == 'franka_0' and (
                        config.get('t4_release') in ('T4-VLM-v2.6', 'T4-VLM-v2.7', 'T4-VLM-v2.8', 'T4-VLM-v2.9') or
                        config.get('validation_version') in (
                            'video-t4-v3-vlm2.3','video-t4-v3-vlm2.4','video-t4-v3-vlm2.5',
                            'video-t4-v3-vlm2.6','video-t4-v3-vlm2.7','video-t4-v3-vlm2.8','video-t4-v3-vlm2.9')):
                    summary['franka_mount'] = check_rig(diagnostics, config)
                    view = row.get('source_visibility', {})
                    require(row.get('visibility_frame_id') == first and
                            view.get('assessment') in ('obstructed','no_foreground_warning','inconclusive')
                            and all(type(view[k]) in (int,float) and 0 <= view[k] <= 1 for k in
                            ('valid_fraction','foreground_fraction','arm_fraction')),
                            'Missing Franka visibility probe')
                    summary['source_visibility'] = view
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
