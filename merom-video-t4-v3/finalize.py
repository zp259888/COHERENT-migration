"""Finalize even after a native process exit/timeout; compact original logs."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
from policy import (native_findings, blocking_collision_meshes,
                    allowed_collision_warnings, VALIDATION_POLICY)

def verify_direct_feedback(root, result):
    from feedback_protocol import header, replay
    with (root/'feedback-t2.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    check = replay(rows)
    with (root/'events.jsonl').open(encoding='utf-8') as stream:
        skills = [event for event in map(json.loads, stream) if event['event']=='skill_end']
    ends = [row for row in rows if row['message']['type']=='result']
    starts = [row['message']['command_id'] for row in rows if row['message']['type']=='progress'
              and next(iter(row['message']['results'].values()))['event']=='start']
    if not ends or len(ends)!=len(skills) or starts!=[e['message']['command_id'] for e in ends]:
        raise ValueError('Missing or duplicate skill feedback')
    for row, skill in zip(ends, skills):
        message = row['message']
        item = message['results'][skill['agent']]
        if (header(message)!=header(skill) or skill['info']!=item['info'] or
                skill['skill']!=item['skill'] or skill['success']!=item['success'] or
                str(skill['action'])!=message['subtask_id'] or skill['decision']!=row['decision']):
            raise ValueError('Execution and feedback disagree')
    if result['status']=='goal_verified' and not check['plan_complete']:
        raise ValueError('Plan incomplete')
    if result['status'] in ('budget_verified','skill_failed'):
        if not check['halted'] or result['failure_result']!=item:
            raise ValueError('Failure not preserved')
    if args.mode == 'all' or result.get('verifier'):
        from audit_t3 import audit
        result['t3_verification'] = audit(root, skills, result)
    check.pop('last')
    return dict(check, verified=True, skills=len(ends), progress=sum(
        row['message']['type']=='progress' for row in rows))


parser=argparse.ArgumentParser()
parser.add_argument('--output',required=True)
parser.add_argument('--mode', choices=['health','all'])
parser.add_argument('--exit-code',required=True,type=int)
args=parser.parse_args()
root=Path(args.output)
report=root/'result.json'
result=json.loads(report.read_text()) if report.exists() else {'status':'no_result'}
raw=root/'native.log'
native=native_findings(raw.read_text(errors='replace')) if raw.exists() else {}
result['container_exit_code']=args.exit_code
expected_failure = (result.get('status') in ('health_blocked', 'camera_unverified', 'goal_unverified', 'error', 'skill_failed', 'budget_not_observed')
                    and args.exit_code == result.get('exit_code'))
# A normal Python exit can preserve our semantic failure code. Native Kit
# shutdown sometimes instead returns zero; neither should erase the diagnosis.
if args.exit_code!=0 and not expected_failure:
    result['status']='timeout' if args.exit_code==124 else 'process_failed'
    result['exit_code']=args.exit_code
elif result.get('status') in ('running','no_result'):
    result['status']='incomplete';result['exit_code']=1
elif native.get('invalid_physx_transforms') or blocking_collision_meshes(native):
    if result.get('status') in ('goal_verified','health_passed','budget_verified'):
        result['status']='health_blocked';result['exit_code']=2
result['native_warning_summary']=native
# 始终标记调试策略，即使技能失败或容器超时，也不能混入严格基线。
result['validation_policy'] = VALIDATION_POLICY
result['allowed_collision_warnings'] = allowed_collision_warnings(native)
result['collision_fallback_verified'] = False
if (root/'shutdown-error.json').exists(): result['status']='shutdown_failed';result['exit_code']=1
result['transport']='direct_skill_calls_not_ROS'
variant_path = root/'scene-variant.json'
if variant_path.exists():
    result['scene_variant'] = json.loads(variant_path.read_text())
video_path = root/'video.json'
if video_path.exists(): result['video'] = json.loads(video_path.read_text())
if result['status'] in ('process_failed','timeout','incomplete'):
    # A killed process may never update result.json or flush its encoders.
    events = root/'events.jsonl'
    if events.exists():
        for line in reversed(events.read_text(encoding='utf-8',errors='replace').splitlines()):
            try:
                item = json.loads(line)
                if isinstance(item,dict) and item.get('phase'):
                    result.update(phase=item['phase'], last_event=item.get('event'))
                    break
            except ValueError:
                continue
    video = result.get('video',{})
    if video.get('status') == 'recording':
        video['status']='interrupted'
        for stream in video.get('streams',{}).values():
            if stream.get('file'):
                stream.setdefault('status','not_finalized')
if args.mode == 'health' and (result['status']=='health_passed' or
                              (result['status']=='camera_unverified' and 'camera_failure' not in result)):
    try:
        from t4_health import audit_health
        result['camera_health'] = audit_health(root, result)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ImportError) as exc:
        result['camera_health'] = dict(verified=False, errors=[str(exc)])
    if not result['camera_health']['verified']:
        result.update(status='camera_unverified', exit_code=1)
result.setdefault('execution_completed', False)
result['t1_case'] = result.get('case', 'normal')
result['t1_failure_info'] = result.get('failure_result', {}).get('info', {})
goal_path=root/'goal.json'
if goal_path.exists():
    goal=json.loads(goal_path.read_text(encoding='utf-8'))
    result['goal_checks']={k:goal[k] for k in (
        'released','carry_joint_present','stable','inside','on_top','inside_error','on_top_error',
        'basket_probe','basket_probe_error','physical_thresholds','goal_policy','native_relation_verified',
        'physical_containment_verified','physical_issues','verification_basis','goal_blockers',
        'goal_conditions_met','within_budget','budget_remaining') if k in goal}
manifest = root/'manifest.json'
if args.mode=='all' or (manifest.exists() and json.loads(manifest.read_text()).get('mode')=='all'):
    try:
        result['t2_feedback'] = verify_direct_feedback(root, result)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, ImportError) as exc:
        result['t2_feedback'] = dict(verified=False, error=str(exc))
        if result['status'] in ('goal_verified','budget_verified'):
            result.update(status='feedback_unverified',exit_code=1)
if args.mode == 'all':
    try:
        from t4_audit import audit as audit_t4
        t4 = audit_t4(root)
        expected_mode = 'offline_replay' if result.get('mock_cpu_only') else 'isaac'
        if t4['mode'] != expected_mode:
            raise ValueError('Mismatched camera acquisition mode')
        from t4_review import write_review
        write_review(root, t4)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ImportError) as exc:
        t4 = dict(verified=False, error=str(exc))
    result['t4_evidence'] = t4
    (root/'t4-summary.json').write_text(json.dumps(t4,indent=2)+'\n', encoding='utf-8')
    if not t4['verified'] and result['status'] in ('goal_verified','budget_verified'):
        result.update(physical_status=result['status'], status='evidence_unverified', exit_code=1)
result['test_outcome'] = ('passed' if result['status'] in ('goal_verified','budget_verified','health_passed')
                          else 'failed')
result['test_scope'] = ('budget_mechanism_only' if result['status']=='budget_verified' else
                        'scene_and_camera_health' if args.mode=='health' else 'normal_task')
report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
lines=['test_outcome: '+result['test_outcome'], 'test_scope: '+result['test_scope'],
       'status: '+result['status'],'phase: '+str(result.get('phase','unknown')),
       'container_exit_code: '+str(args.exit_code),
       'cooperation: '+str(result.get('cooperation','not_verified')),
       'invalid_physx_transforms: '+str(sum(native.get('invalid_physx_transforms',{}).values())),
       'invalid_collision_meshes: '+str(len(native.get('invalid_collision_meshes',[]))),
       'transport: direct skill calls; ROS not tested']
if 'camera_probe' in result:
    lines.append('camera_probe: '+json.dumps(result['camera_probe'],ensure_ascii=False))
if 'camera_health' in result:
    lines.append('camera_health: '+json.dumps(result['camera_health'],ensure_ascii=False))
if 'last_event' in result:
    lines.append('last_event: '+str(result['last_event']))
if 't4_evidence' in result:
    lines.append('t4_evidence: '+json.dumps(result['t4_evidence'],ensure_ascii=False))
    if 'physical_status' in result:
        lines.append('physical_status: '+result['physical_status'])
if 't3_verification' in result:
    lines.append('t3_verification: '+json.dumps(result['t3_verification'],ensure_ascii=False))
if 't2_feedback' in result:
    lines.append('t2_feedback: ' + json.dumps(result['t2_feedback'], ensure_ascii=False))
lines.append('scene_variant: microwave_isolated_v1; original microwave asset NOT repaired')
lines.append('validation_policy: ' + VALIDATION_POLICY)
lines.append('allowed_collision_warnings: ' + str(len(allowed_collision_warnings(native))))
lines.append('t1_case: ' + str(result['t1_case']))
lines.append('limit_source: ' + str(result['t1_failure_info'].get('limit_source')))
lines.append('execution_completed: ' + str(result['execution_completed']))
if result.get('failure_skill'):
    failure=result['t1_failure_info']
    lines.extend(['failure_skill: '+str(result['failure_skill']),
                  'failure_phase: '+str(failure.get('phase') or result.get('failure_result',{}).get('phase')),
                  'execution_started: '+str(failure.get('execution_started')),
                  'operation_started: '+str(failure.get('operation_started')),
                  'operation_steps: '+str(failure.get('operation_steps')),
                  'failure_reason: '+str(failure.get('reason'))])
    check=failure.get('verification', {})
    if check.get('binding_issues'):
        lines.append('binding_issues: '+', '.join(check['binding_issues']))
    for key in ('max_free_drift_m','arm_clearance_m','free_diameter_m','max_bind_shift_m','bound_diameter_m'):
        if key in check:
            lines.append(key+'m: {:.3f}'.format(check[key]*1000))
    for key in ('open_command_count','floor_enclosed','retreat_corrections',
                'release_verification_frames','speed_m_s','spin_rad_s'):
        if key in failure: lines.append(key+': '+str(failure[key]))
    for key in ('gap_m','xy_error_m','retreat_height_m','required_retreat_m','retreat_margin_m'):
        if isinstance(failure.get(key),(int,float)):
            lines.append(key+'m: {:.4f}'.format(failure[key]*1000))
if 'goal_checks' in result:
    for key in ('goal_policy','verification_basis','native_relation_verified',
                'physical_containment_verified','goal_conditions_met','goal_blockers','physical_issues'):
        if key in result['goal_checks']:
            lines.append(key+': '+str(result['goal_checks'][key]))
    lines.append('goal_checks: '+json.dumps(result['goal_checks'],ensure_ascii=False))
if result.get('video',{}).get('basket_last_file'):
    lines.append('basket_image: '+result['video']['basket_last_file'])
lines.append('video_status: ' + str(result.get('video',{}).get('status','not_created')))
for view in ('third_person','first_person'):
    stream=result.get('video',{}).get('streams',{}).get(view,{})
    lines.append(view+'_video_status: '+str(stream.get('status','not_created')))
    if stream.get('last_error'): lines.append(view+'_video_error: '+str(stream['last_error']))
lines.append('video_file: ' + str([v.get('file') for v in result.get('video',{}).get('streams',{}).values()]))
if result.get('error'): lines.append('error: '+result['error'])
(root/'feedback.txt').write_text('\n'.join(lines)+'\n')
# Preserve every original log byte in gzip, while avoiding duplicate raw logs.
if raw.exists():
    compressed=root/'native.log.gz'
    with raw.open('rb') as inp, gzip.open(str(compressed),'wb') as out:
        shutil.copyfileobj(inp,out)
    with gzip.open(str(compressed),'rb') as check:
        for _ in iter(lambda:check.read(1024*1024),b''): pass
    raw.unlink()
print('\n'.join(lines))
print('OUTPUT_DIRECTORY='+str(root))
raise SystemExit(result.get('exit_code',1))
