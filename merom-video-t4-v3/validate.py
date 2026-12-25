"""Read-only scene diagnostics and bounded direct execution of repo skills.

No ROS network is exercised: Translator definitions are loaded from the user's
publisher via AST, and commands are normalized like its ROS encoder/bridge.
The source repository and assets are never patched or filtered to force a pass.
"""
import argparse
import ast
import atexit
from copy import deepcopy
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
import traceback
from types import SimpleNamespace
from policy import (native_findings, health_decision, assess_goal, VALIDATION_POLICY,
                    GOAL_POLICY, TARGET_BASKET, SUPPORT_ROOTS, MAX_CENTER_ERROR_M, MAX_SETTLED_GAP_M)

OUT = Path("/validation-output")
CONSOLE = None
START = time.monotonic()
PHASE = "start"
TASK = "Merom_1_int_Task1"
APPLE = "apple_agveuv_0"
BASKET = TARGET_BASKET
VIDEO = None
LAST_TARGET_STATE = {}
from observation import rigid_sample, stability, Recorder
from t4_contract import CameraUnavailable, VALIDATION_STOPS
from t4_arm_health import ArmHealth, ArmHealthError
from t4_touch import FingerContactError
from t1_adapter import run_batch, StepGuard, SkillFailure, expected_budget_case, live_target_state


def isolation_config(cfg):
    """使用类别过滤接口，在加载前隔离唯一微波炉；不修改资产文件。"""
    config = deepcopy(cfg)
    source = Path(config['scene']['scene_file'])
    scene = json.loads(source.read_text())
    matched = sorted(name for name, info in scene['objects_info']['init_info'].items()
                     if info.get('args', {}).get('category') == 'microwave')
    # 拒绝悄悄排除其他微波炉；研究场景的改动范围必须可追溯。
    if matched != ['microwave_abzvij_0']:
        raise RuntimeError('Unexpected microwave selection: ' + repr(matched))
    excluded = config['scene'].get('not_load_object_categories') or []
    if isinstance(excluded, str): excluded = [excluded]
    if any(category != 'microwave' for category in excluded):
        raise RuntimeError('Other category exclusions found; refuse mixed intervention')
    config['scene']['not_load_object_categories'] = ['microwave']
    return config, {'variant': 'microwave_isolated_v1', 'excluded_objects': matched,
                    'excluded_categories': ['microwave'],
                    'source_scene_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'asset_repaired': False}


def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(v) for v in value]
    if hasattr(value, "tolist"): return safe(value.tolist())
    if isinstance(value, float) and not __import__('math').isfinite(value): return str(value)
    if value is None or isinstance(value, (str, int, float, bool)): return value
    return str(value)


def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(str(tmp), str(path))


def event(kind, **values):
    row = dict(t=round(time.monotonic()-START, 3), event=kind, phase=PHASE, **values)
    with (OUT / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(safe(row), ensure_ascii=False, allow_nan=False) + "\n")
    message = "[{:.1f}s] {} {}\n".format(row['t'], kind, values.get("message", ""))
    if CONSOLE is not None: os.write(CONSOLE, message.encode('utf-8'))
    print(message, end='', flush=True)


def native():
    sys.stdout.flush(); sys.stderr.flush()
    return native_findings((OUT / "native.log").read_text(errors="replace"))


def numeric(values, quaternion=False):
    import numpy as np
    array = np.asarray(values, dtype=float)
    return bool(np.isfinite(array).all() and
                (not quaternion or abs(np.linalg.norm(array)-1.0) < 0.02))


def pose(prim):
    from pxr import UsdGeom, Usd
    import numpy as np
    transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    # 世界矩阵含资产缩放；直接 ExtractRotationQuat 会产生非单位四元数，
    # 不能据此认定苹果、篮筐等刚体姿态损坏。先验证矩阵，再分离缩放。
    matrix = np.array([[transform[i][j] for j in range(4)] for i in range(4)])
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:3,:3])) < 1e-12:
        raise ValueError('Nonfinite or singular USD world transform')
    rotation = transform.RemoveScaleShear()
    q = rotation.ExtractRotationQuat()
    # 不直接归一化有问题的原始四元数来掩盖异常；分离缩放后仍须通过检查。
    if not numeric(list(q.GetImaginary()) + [q.GetReal()], True):
        raise ValueError('Rotation extraction failed after removing scale/shear')
    return list(transform.ExtractTranslation()), list(q.GetImaginary()) + [q.GetReal()]


def focus_runtime(env, cfg):
    """只读采集关节/刚体参数；不导出网格、密钥或解密后的资产。"""
    import omni.usd
    from pxr import Usd, UsdGeom
    stage = omni.usd.get_context().get_stage()
    names = ('microwave_abzvij_0', 'door_duymuw_0', 'door_duymuw_1')
    result = {'objects': {}, 'task_object_configs': [c for c in cfg.get('objects', [])
                                                   if c.get('name') in names]}
    for name in names:
        root = stage.GetPrimAtPath('/World/' + name)
        item = {'present': root.IsValid(), 'prims': []}
        result['objects'][name] = item
        if not root.IsValid(): continue
        for prim in Usd.PrimRange(root):
            attrs = {}
            for attr in prim.GetAttributes():
                key = attr.GetName()
                if key.startswith(('physics:', 'physx', 'drive:', 'state:', 'xformOp')):
                    try: attrs[key] = safe(attr.Get())
                    except Exception as exc: attrs[key] = {'read_error': repr(exc)}
            if not attrs: continue
            row = {'path': str(prim.GetPath()), 'type': prim.GetTypeName(),
                   'applied_schemas': list(prim.GetAppliedSchemas()), 'attributes': attrs}
            # 保留关节 body0/body1 指向，便于核对错误连接和初始化状态。
            row['relationships'] = {r.GetName(): [str(p) for p in r.GetTargets()]
                                    for r in prim.GetRelationships()
                                    if r.GetName().startswith('physics:')}
            if prim.IsA(UsdGeom.Xformable):
                try:
                    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    row['world_matrix'] = [[float(mat[i][j]) for j in range(4)] for i in range(4)]
                except Exception as exc: row['matrix_read_error'] = repr(exc)
            item['prims'].append(row)
    save('focus-runtime.json', result)


def snapshot(og, env, label):
    from pxr import UsdPhysics
    from omni.isaac.dynamic_control import _dynamic_control
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    dc = _dynamic_control.acquire_dynamic_control_interface()
    records, issues = {}, []
    # Examine every authored rigid body, not just the three robot root poses.
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI): continue
        path = str(prim.GetPath())
        row = {}
        try:
            row['usd_position'], row['usd_quaternion_xyzw'] = pose(prim)
            if not numeric(row['usd_position']) or not numeric(row['usd_quaternion_xyzw'], True):
                issues.append({"path": path, "reason": "invalid_usd_pose"})
            enabled = UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
            row['rigid_body_enabled'] = enabled
            if enabled is not False:
                handle = dc.get_rigid_body(path)
                if handle == _dynamic_control.INVALID_HANDLE:
                    raise RuntimeError("No live rigid body handle")
                body_pose = dc.get_rigid_body_pose(handle)
                row['physics_position'] = list(body_pose.p)
                row['physics_quaternion_xyzw'] = list(body_pose.r)
                row['linear_velocity'] = list(dc.get_rigid_body_linear_velocity(handle))
                row['angular_velocity'] = list(dc.get_rigid_body_angular_velocity(handle))
                for key in ('physics_position','physics_quaternion_xyzw','linear_velocity','angular_velocity'):
                    if not numeric(row[key], key.endswith('quaternion_xyzw')):
                        issues.append({"path": path, "reason": "invalid_" + key})
        except Exception as exc:
            row['read_error'] = repr(exc)
            issues.append({"path": path, "reason": "state_read_error", "detail": repr(exc)})
        records[path] = row
    joints = {}
    for obj in list(env.scene.objects) + list(env.agents):
        name = obj.name
        if not hasattr(obj, 'get_joint_positions'): continue
        try:
            count = getattr(obj, 'n_joints', None)
            if count is None: count = getattr(obj, 'num_dof', 0)
            if not count: continue
            positions = obj.get_joint_positions()
            if positions is None: continue
            row = {'positions': positions}
            if hasattr(obj, 'get_joint_velocities'): row['velocities'] = obj.get_joint_velocities()
            joints[name] = row
            for field, values in row.items():
                if values is not None and not numeric(values):
                    issues.append({'path': name, 'reason': 'invalid_joint_' + field})
        except Exception as exc:
            issues.append({'path': name, 'reason': 'joint_read_error', 'detail': repr(exc)})
    if not records: issues.append({'path':'/World', 'reason':'no_rigid_bodies_inspected'})
    snap = {'label':label, 'rigid_bodies':records, 'joints':joints, 'issues':issues}
    save('snapshot-' + label + '.json', snap)
    event('snapshot', message=label, rigid_bodies=len(records), issues=len(issues))
    return snap


def pictures(og):
    # Only two overview PNGs; this is a visual-review aid, not RGB dataset validation.
    import numpy as np
    import imageio
    views = [([-2.1072,6.8136,1.5588],[0.47629,-0.38767,-0.49749,0.61267]),
             ([4.86,7.85,1.05],[0.4576,0.46,0.54,0.536])]
    results = []
    for index, (position, orientation) in enumerate(views):
        try:
            og.sim.viewer_camera.set_position_orientation(np.array(position), np.array(orientation))
            for _ in range(3): og.sim.render()
            obs = og.sim.viewer_camera.get_obs()
            if isinstance(obs, tuple): obs = obs[0]
            rgb = np.asarray(obs['rgb'])
            if rgb.size == 0 or not np.isfinite(rgb).all(): raise RuntimeError('Invalid RGB array')
            if np.issubdtype(rgb.dtype, np.floating): rgb = (np.clip(rgb,0,1)*255).astype(np.uint8)
            imageio.imwrite(str(OUT / ('overview-{}.png'.format(index))), rgb[...,:3])
            results.append({'view':index,'status':'saved'})
        except Exception as exc:
            results.append({'view':index,'status':'unavailable','error':repr(exc)})
    save('visual-check.json', results)


def world_state(og, env):
    global LAST_TARGET_STATE
    import omni.usd
    from pxr import UsdGeom
    import numpy as np
    stage = omni.usd.get_context().get_stage()
    state = {}
    names = {o.name for o in env.scene.objects} | {a.name for a in env.agents}
    for name in names:
        prim = stage.GetPrimAtPath('/World/' + name)
        if prim.IsValid():
            pos, quat = pose(prim); state[name] = pos + quat
    for agent in env.agents:
        if hasattr(agent, 'base_pose_source'):
            pos, wxyz = agent.get_curr_position_orientation()
            state[agent.name] = list(pos)+[float(wxyz[i]) for i in (1,2,3,0)]
        if 'aliengo' in agent.name:
            pos, quat_wxyz = agent.get_arm_base_position_orientation()
            state[agent.name] += list(pos) + [float(quat_wxyz[i]) for i in (1,2,3,0)]
    authored = list(state[APPLE])
    sample = rigid_sample('/World/'+APPLE+'/base_link')
    units = float(UsdGeom.GetStageMetersPerUnit(stage))
    state = live_target_state(state, APPLE, sample, units)
    LAST_TARGET_STATE = dict(target=APPLE, source='PhysX_dynamic_control/base_link',
        authored_position=authored[:3], live_position=state[APPLE][:3],
        delta_m=float(np.linalg.norm(np.asarray(state[APPLE][:3])-authored[:3])*units),
        meters_per_unit=units)
    return state


def load_translator(get_state, source=None):
    import math, numpy as np, tasks, constants
    from scipy.spatial.transform import Rotation as R
    source = Path(source) if source is not None else Path('/repo/OmniGibson/Benchmark/ros2_hademo_ws/src/hademo_nodes/hademo_nodes/action_publisher.py')
    text = source.read_text()
    tree = ast.parse(text)
    wanted = {'Translator','_get_quat_from_euler','_get_quat_with_z_up'}
    nodes = [node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in wanted]
    plan = None
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==TASK+'_TextPlanList' for t in node.targets):
            plan = ast.literal_eval(node.value)
    if len(nodes)!=3 or not plan: raise RuntimeError('Publisher interface changed')
    namespace = dict(vars(constants)); namespace.update(vars(tasks))
    namespace.update(np=np, math=math, R=R, worldmodel=SimpleNamespace(get_state=lambda task:get_state()))
    # Keep original translator bodies; exclude rclpy imports and Node startup.
    module = ast.parse('')
    module.body = nodes
    exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), namespace)
    return namespace['Translator'](TASK), plan[1:]


def attachments(env):
    return {a.name:list(getattr(a,'attached_prim_list',[])) for a in env.agents}


from t3_goal import goal_evidence
from t3_config import POLICY, POLICY_HASH, VERSION


def cooperate(og, env, args, camera=None):
    """The public T4-VLM-v2.9 entry point has no nonvisual runtime mode."""
    if args.perception != 'vlm' or os.environ.get('COHERENT_T4_MODEL'):
        raise ValueError('T4-VLM-v2.9 requires the remote visual controller')
    if camera is None:
        raise CameraUnavailable('Visual control requires robot cameras')
    return _execute_itinerary(og, env, args, camera)


def _execute_itinerary(og, env, args, camera, *, fixture_state=None):
    """Legacy CPU regression fixtures inject their own fake state reader."""
    global PHASE
    import numpy as np
    from haskillset import SkillSet
    from t4_route import visual_translate
    control = fixture_state is None
    stage = os.environ.get('COHERENT_T4_STAGE', 'full') if control else 'full'
    if stage != 'full' and stage not in VALIDATION_STOPS:
        raise ValueError('Unknown COHERENT_T4_STAGE')
    stop = VALIDATION_STOPS.get(stage)
    import tasks
    agent_map = {a.name:a for a in env.agents}
    order = getattr(tasks,'defaults_'+TASK).agent_name_list
    PHASE='skill_initialization'; event('phase_begin')
    # SkillSet initialization is bounded by COHERENT_INIT_STEPS.
    skill = SkillSet(TASK, [agent_map[name] for name in order])
    from execution_runtime import ExecutionPolicy, ExecutionRunner, append_execution_event
    from feedback_protocol import FeedbackGate, journal, ready
    trace_path = os.environ.get("COHERENT_FEEDBACK_LOG")
    gate = FeedbackGate(TASK, journal(trace_path) if trace_path else None)
    gate.receive(ready(TASK))
    policy = ExecutionPolicy.from_environment()
    policy.skill_steps = args.skill_steps
    def inspect_runtime():
        if native()['invalid_physx_transforms']:
            raise RuntimeError('Physical anomaly during execution')
        if control:
            return  # T3 safety checks and separate evaluation retain private measurements.
        current = fixture_state(og, env)
        for target in list(order)+[APPLE]:
            if not numeric(current[target]):
                raise RuntimeError('Invalid task entity state: '+target)
    guard = StepGuard(og.sim.step, inspect_runtime, event)
    # A single runner owns all command batches; video hooks remain in og.sim.step.
    runner = ExecutionRunner(skill, guard, policy=policy, record=append_execution_event)
    if camera is not None:
        from t4_evidence import live_evidence
        runner.evidence = live_evidence(OUT, camera, skill, control=control)
    save('t3-policy.json', POLICY)
    save('execution-budget.json', dict(verifier=VERSION, config_sha256=POLICY_HASH, episode_id=gate.session['episode_id'], progress_steps=runner.progress_steps, skill_steps=policy.skill_steps, task_steps=policy.task_steps,
        stall_steps=policy.stall_steps, initialization_steps=policy.initialization_steps,
        command_wall_seconds=args.skill_seconds, case=os.environ.get('T1_CASE','normal'), validation_stage=stage,
        global_budget_scope='all dispatched steps including re-observation and final stability; initialization and health separate'))
    def route_state():
        if control:
            raise RuntimeError('Scene state unavailable to visual planner')
        return fixture_state(og, env)
    translator, plan = load_translator(route_state)
    save('plan.json',plan)
    PHASE='execution'
    evidence = None
    for action_index, text_action in enumerate(plan,1):
        if VIDEO: VIDEO.focus('action {}: {} {}'.format(action_index,text_action[0],text_action[1]),text_action[0])
        event('action_begin', index=action_index, action=text_action)
        if not control:
            before = fixture_state(og,env)
            event('target_pose_evidence', **LAST_TARGET_STATE)
        try:
            commands = (visual_translate(translator, text_action, agent_map) if control
                        else translator.translate(text_action))
        except Exception as exc:
            event('translation_failed', index=action_index,error=repr(exc)); raise
        if not commands:
            raise RuntimeError("No translated commands")
        for command_index, batch in enumerate(commands,1):
            active = [(name,value) for name,value in batch.items() if value]
            # The existing demo's command batches are sequential. Refuse an
            # unexpected concurrent batch instead of changing its semantics.
            if len(active)!=1: raise RuntimeError('Expected exactly one active skill per batch')
            name,(function,parameters)=active[0]
            if name not in agent_map or not function.startswith(name.split('_')[0]+'_'):
                raise RuntimeError('Unknown agent/skill combination: '+name+'/'+function)
            if VIDEO: VIDEO.focus('action {}: {}'.format(action_index,function),name)
            guard.begin(args.skill_seconds)
            if evidence is not None:
                raise RuntimeError('Commands after goal verification')
            if function == 'franka_verify_apple_goal':
                PHASE='goal_verification'
            try:
                terminal = run_batch(runner, batch, agent_map, event, action_index, command_index, gate)
            except SkillFailure as exc:
                failed = exc.result.get('info', {}).get('goal_checks')
                if failed:
                    save('goal.json', failed)
                    event('goal_evidence', **failed)
                raise
            # run_batch returns only when physical and visual gates both
            # permit advancement. Stop here, even inside a compound action.
            if stop and function == stop[0]:
                if (not terminal['success'] or skill.verifier.stage != stop[1]
                        or runner.task_steps > policy.task_steps):
                    raise RuntimeError('Unverified validation stop')
                gate.finish_plan()
                event('validation_stop', validation_stage=stage, skill=function,
                      skills=gate.advanced, task_steps=runner.task_steps)
                return True
            if function == 'franka_verify_apple_goal':
                evidence = terminal['info'].get('goal_checks')
                if not evidence:
                    raise RuntimeError('Goal skill returned no physical evidence')
        if control:
            event('action_end', index=action_index, action=text_action)
        else:
            after=fixture_state(og,env)
            event('action_end',index=action_index,action=text_action,
                  before={n:before[n] for n in list(order)+[APPLE]},
                  after={n:after[n] for n in list(order)+[APPLE]},attachments=attachments(env))
    if stop:
        raise RuntimeError('Requested validation stop was not reached')
    if evidence is None:
        event('goal_evidence', goal_conditions_met=False, goal_blockers=['missing_goal_command'])
        return False
    decision = assess_goal(evidence)
    if (not decision['goal_conditions_met'] or evidence.get('within_budget') is not True
            or runner.task_steps > policy.task_steps or skill.verifier.stage != 'goal_verified'):
        return False
    gate.finish_plan()
    save('goal.json',evidence)
    event('goal_evidence', **decision, **{k:evidence.get(k) for k in (
        'released','carry_joint_present','stable','inside','on_top',
        'position_diameter_m','max_linear_speed_m_s','max_angular_speed_rad_s',
        'basket_probe','basket_probe_error','inside_error','on_top_error','physical_thresholds')})
    return decision['goal_conditions_met']


def probe_cameras(camera, control=False):
    """Optional short health run. Prove two distinct render IDs at a fixed task boundary."""
    from t4_contract import PhysicsAdvanced, SKILLS
    from t4_evidence import encode_rgb
    samples = {}
    for name in SKILLS:
        try:
            depth = control and name in ('aliengo_0', 'franka_0')
            first = camera.capture(name, depth=True) if depth else camera.capture(name)
            second = camera.capture(name)
            if (first['camera_id'] != second['camera_id'] or
                    second['frame_id'] <= first['frame_id']):
                raise ValueError('Camera did not refresh')
            filename = 'probe-'+name+'.png'
            data = encode_rgb(second['rgb'])
            (OUT/filename).write_bytes(data)
            diagnostic = getattr(camera, 'diagnostics', None)
            meta = diagnostic.get(name, {}) if isinstance(diagnostic, dict) else {}
            samples[name] = dict(verified=True, camera=second['camera_id'], image=filename,
                                 sha256=hashlib.sha256(data).hexdigest(),
                                 width=second['rgb'].shape[1], height=second['rgb'].shape[0],
                                 frame_source=meta.get('frame_source'),
                                 frame_ids=[first['frame_id'], second['frame_id']])
            if depth:
                samples[name]['depth_source'] = first['geometry']['source']
                if name == 'franka_0':
                    # No load is expected at startup. Report line of sight only.
                    from t4_source_geometry import inspect_source
                    view = inspect_source(first['geometry'], first['rgb'], {})
                    samples[name]['source_visibility'] = dict(
                        assessment=('obstructed' if view['status'] == 'occluded' else
                                    'no_foreground_warning' if view['valid_fraction'] >= .8
                                    else 'inconclusive'),
                        valid_fraction=view['valid_fraction'],
                        foreground_fraction=view['foreground_fraction'],
                        arm_fraction=view['arm_fraction'])
                    samples[name]['visibility_frame_id'] = first['frame_id']
        except (PhysicsAdvanced, CameraUnavailable):
            raise
        except Exception as error:
            samples[name] = dict(verified=False, error=repr(error))
    report = dict(verified=all(s['verified'] for s in samples.values()), cameras=samples)
    save('camera-probe.json', report)
    return report


def camera_stopped(problem):
    """Persist a failed check even when the robot viewport failed on its first image."""
    message = str(problem)
    report = dict(status='camera_unverified', phase=PHASE, exit_code=1,
                  camera_failure=message, execution_completed=False,
                  camera_health=dict(verified=False, errors=[message]))
    if PHASE == 'health':
        health = OUT/'health.json'
        report.update(cooperation='not_started',
                      health=json.loads(health.read_text())['status'] if health.exists() else 'incomplete')
    save('result.json', report)
    event('CAMERA_STOPPED', message=message)


def _diagnose_flow():
    """LK support is diagnostic only. Probe failures must not block RGB-D control."""
    try:
        from t4_inspection import flow_capability
        return flow_capability()
    except Exception as exc:
        return dict(available=False, reason='flow_probe_error', error_type=type(exc).__name__)


def main():
    global CONSOLE,PHASE,VIDEO
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['health','all'],default='all')
    parser.add_argument('--skill-steps',type=int,default=int(os.environ.get('COHERENT_SKILL_STEPS','1200')))
    parser.add_argument('--skill-seconds',type=float,default=float(os.environ.get('COHERENT_SKILL_SECONDS','240')))
    args,unknown=parser.parse_known_args()
    args.perception = os.environ.get('COHERENT_T4_MODE', 'vlm')
    if args.perception != 'vlm' or os.environ.get('COHERENT_T4_MODEL'):
        parser.error('Unknown COHERENT_T4_MODE')
    os.environ['COHERENT_T4_MODE'] = args.perception
    if any(arg!='--allow-root' for arg in unknown): parser.error(str(unknown))
    if args.skill_steps<1 or args.skill_seconds<=0: parser.error('Skill limits must be positive')
    case=os.environ.get('T1_CASE','normal')
    if case not in ('normal','skill-budget','task-budget'): parser.error('Unknown T1_CASE')
    stage = os.environ.get('COHERENT_T4_STAGE','full')
    if stage != 'full' and (stage not in VALIDATION_STOPS or args.mode!='all' or case!='normal'):
        parser.error('Partial stages require all normal and pick, handover or receive')
    OUT.mkdir(parents=True,exist_ok=True)
    CONSOLE=os.dup(1)
    raw=os.open(str(OUT/'native.log'),os.O_CREAT|os.O_WRONLY|os.O_TRUNC,0o644)
    os.dup2(raw,1);os.dup2(raw,2);os.close(raw)
    faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=True)
    save('result.json',{'status':'running','mode':args.mode,'transport':'direct_skill_calls_not_ROS'})
    code=1;og=None;camera=None;arms=None
    try:
        PHASE='load';event('phase_begin')
        import omnigibson as og
        atexit.unregister(og.shutdown)
        from tasks.Merom_1_int_Task1 import cfg
        cfg, intervention = isolation_config(cfg)
        save('scene-variant.json', intervention)
        event('MICROWAVE_ISOLATION_REQUESTED', message='microwave_abzvij_0; asset NOT repaired')
        env=og.Environment(configs=cfg,physics_timestep=1/400.,action_timestep=16/400.)
        present = {obj.name for obj in env.scene.objects}
        if 'microwave_abzvij_0' in present:
            raise RuntimeError('Scene filter did not remove the microwave')
        required = {APPLE, BASKET, 'door_duymuw_0', 'door_duymuw_1', 'breakfast_table_skczfi_0'}
        if required - present:
            raise RuntimeError('Required scene objects missing: ' + repr(sorted(required-present)))
        if {a.name for a in env.agents} != {'aliengo_0', 'franka_0', 'quadrotor_0'}:
            raise RuntimeError('Unexpected robot set after scene filtering')
        intervention['absence_verified'] = True
        save('scene-variant.json', intervention)
        event('MICROWAVE_ABSENCE_VERIFIED')
        focus_runtime(env, cfg)
        sources={}
        for relative in ['omnigibson/__init__.py','omnigibson/envs/env_base.py','omnigibson/simulator.py',
                         'Benchmark/skill_verifier.py','Benchmark/t3_policy.json','Benchmark/t3_config.py',
                         'Benchmark/t3_observation.py','Benchmark/t3_goal.py','Benchmark/agents/aliengo_agent.py',
                         'Benchmark/feedback_protocol.py','Benchmark/execution_runtime.py','Benchmark/t1_skills.py','Benchmark/container_place.py','Benchmark/apple_approach.py','Benchmark/z1_joint_approach.py','Benchmark/apple_constraint.py','Benchmark/agents/unitree_arm.py',
                         'Benchmark/agents/quadrotor_agent.py','Benchmark/agents/franka_agent.py',
                         'Benchmark/haskillset.py','Benchmark/tasks/Merom_1_int_Task1.py',
                         'Benchmark/tasks/Merom_1_int_best.json',
                         'Benchmark/ros2_hademo_ws/src/hademo_nodes/hademo_nodes/action_publisher.py']:
            path=Path('/repo/OmniGibson')/relative
            sources[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
        for filename in ('t4_contract.py','t4_camera.py','t4_model.py','t4_evidence.py','t4_audit.py',
                         't4_vlm.py', 't4_localization.py', 't4_temporal.py', 't4_geometry.py',
                         't4_placement.py', 't4_touch.py', 'physical_agent_pose.py', 't4_arm_health.py',
                         't4_source.py', 't4_source_geometry.py', 't4_handover.py', 't4_franka_observe.py',
                         't4_hand.py', 't4_hand_review.py', 't4_hand_audit.py', 't4_task.py', 't4_object_geometry.py',
                         't4_tracking.py','t4_tracking_audit.py','t4_dog_observe.py',
                         't4_view_memory.py','t4_search.py','t4_search_policy.py','t4_search_audit.py',
                         't4_relative_motion.py','t4_relative_audit.py','t4_inspection.py',
                         't4_cycle.py','t4_fusion.py','t4_cycle_audit.py','t4_review_policy.py','t4_acceptance.py',
                         't4_support.py','t4_settle.py','t4_decision.py'):
            path = Path('/repo/OmniGibson/Benchmark')/filename
            sources['Benchmark/'+filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        for filename in ('validate.py','policy.py','observation.py','finalize.py','t1_adapter.py','audit_t3.py','t4_review.py','t4_health.py','t4_route.py'):
            sources['validation/'+filename]=hashlib.sha256((Path(__file__).parent/filename).read_bytes()).hexdigest()
        from t4_task import task_from_env
        from t4_route import ROUTE_SOURCES
        flow_backend = _diagnose_flow()
        event('OPTICAL_FLOW_CAPABILITY',**flow_backend)
        save('manifest.json',{'validation_version':'video-t4-v3-vlm2.9','goal_policy':GOAL_POLICY,'case':case,'validation_policy':VALIDATION_POLICY,'mode':args.mode,'source_sha256':sources,'skill_seconds':args.skill_seconds,
                             'optical_flow':flow_backend, 'optical_flow_mode':'diagnostic_only',
                             'clock':{'physics_dt_s':float(og.sim.get_physics_dt()),
                                      'rendering_dt_s':float(og.sim.get_rendering_dt())},
                             'perception':args.perception, 'route_sources':ROUTE_SOURCES,
                             't4_release':'T4-VLM-v2.9', 'validation_stage':stage,
                             'visual_roles':task_from_env(),
                             'franka_mount':os.getenv('COHERENT_T4_FRANKA_MOUNT', 'wrist'),
                             'wrist_mount':os.getenv('COHERENT_T4_WRIST_MOUNT', 'original'),
                             'lift_segments':int(os.getenv('COHERENT_T4_LIFT_SEGMENTS','4')),
                             'skill_steps':args.skill_steps,'scene_variant':intervention,
                             'health_steps':120,'health_sample_steps':[0,30,60,120]})
        focused=[]
        def collect(value, path=''):
            if isinstance(value,dict):
                for key,child in value.items():
                    current=path+'/'+str(key)
                    if any(name in str(key) for name in ('microwave_abzvij_0','door_duymuw_0','door_duymuw_1')):
                        focused.append({'json_path':current,'value':child})
                    else: collect(child,current)
            elif isinstance(value,list):
                for i,child in enumerate(value): collect(child,path+'/'+str(i))
        collect(json.loads(Path('/repo/OmniGibson/Benchmark/tasks/Merom_1_int_best.json').read_text()))
        save('focus-scene-state.json',focused)
        PHASE='health';event('phase_begin')
        from t4_camera import RobotCamera
        from t4_contract import PhysicsAdvanced
        save('result.json',dict(status='running', mode=args.mode, phase=PHASE))
        camera = RobotCamera(og, env, checkpoint=lambda data: save('camera-diagnostics.json',data))
        try:
            VIDEO=Recorder(og,env,OUT,event,view=os.environ.get('VIDEO_VIEW','top'))
            VIDEO.robot_camera = camera
            VIDEO.install()
            event('VIDEO_RECORDING',message='third_person.mp4 + first_person.mp4 (AVI fallback if needed)')
        except (PhysicsAdvanced, CameraUnavailable):
            raise
        except Exception as exc:
            if VIDEO is not None: VIDEO.error=repr(exc)
            else: save('video.json',{'status':'initialization_failed','error':repr(exc)})
            event('VIDEO_ERROR',message=repr(exc))
        snapshots=[snapshot(og,env,'initial')]
        arms = ArmHealth(env.agents, lambda data: save('arm-pose-diagnostics.json', data))
        arms.start()
        for step in range(1,121):
            og.sim.step()
            arms.after_step(step)
            if step in (30,60,120): snapshots.append(snapshot(og,env,'step'+str(step)))
        event('ARM_HEALTH_PASSED', samples=len(arms.data['samples']))
        # 视频使用任务区域相机，避免旧overview相机被门框遮挡。
        decision=health_decision(snapshots,native());save('health.json',decision)
        if decision['status']!='passed':
            code=2;event('HEALTH_BLOCKED',message=','.join(decision['blockers']))
            result={'status':'health_blocked','cooperation':'not_started','health':decision['status']}
        elif args.mode=='health':
            probe = probe_cameras(camera, args.perception == 'vlm')
            code = 0 if probe['verified'] else 1
            event('CAMERA_PROBE', verified=probe['verified'], message=json.dumps(probe['cameras']))
            result = dict(status='health_passed' if not code else 'camera_unverified',
                          cooperation='not_requested', camera_probe=probe, health='passed',
                          optical_flow=flow_backend)
        else:
            event('HEALTH_PASSED')
            verified=cooperate(og,env,args,camera)
            post=snapshot(og,env,'after_execution')
            post_health=health_decision([post],native());save('post-health.json',post_health)
            verified=verified and post_health['status']=='passed'
            code=0 if verified else 3
            if stage!='full':
                result=dict(status='stage_verified' if verified else 'stage_unverified',
                            cooperation='partial_skill_chain', validation_stage=stage,
                            health_after=post_health['status'])
                event('STAGE_VERIFIED' if verified else 'STAGE_UNVERIFIED', validation_stage=stage)
            else:
                result={'status':'goal_verified' if verified else 'goal_unverified',
                        'cooperation':'direct_skill_chain_executed','health_after':post_health['status']}
                event('GOAL_VERIFIED' if verified else 'GOAL_UNVERIFIED')
            if case != 'normal':
                code=1
                result.update(status='budget_not_observed', expected_case=case)
                event('EXPECTED_BUDGET_NOT_OBSERVED')
        result.update(execution_completed=result.get('cooperation')=='direct_skill_chain_executed',
                      exit_code=code,transport='direct_skill_calls_not_ROS',phase=PHASE, validation_stage=stage,
                      verifier=VERSION,config_sha256=POLICY_HASH,perception=args.perception,
                      interpretation='T3 physical evaluation, T4 '+args.perception+'. Direct skills, simplified grasp. ROS not tested.')
        save('result.json',result)
    except (ArmHealthError, FingerContactError) as exc:
        code=1
        if arms is None:
            save('arm-pose-diagnostics.json', dict(verified=False, failed_phase=PHASE,
                                                    error=str(exc), samples=[], touch=[]))
        save('health.json', dict(status='blocked', blockers=[str(exc)]))
        save('result.json', dict(status='arm_unverified', phase=PHASE, exit_code=code,
                                 perception=args.perception, cooperation='not_started',
                                 execution_completed=False, error=str(exc)))
        event('ARM_HEALTH_BLOCKED', message=str(exc))
    except CameraUnavailable as exc:
        code=1
        camera_stopped(exc)
    except SkillFailure as exc:
        verified=expected_budget_case(case, exc)
        code=0 if verified else 1
        visual = exc.result.get('evidence', {}).get('t4_visual')
        blocked = (exc.result.get('reason') in ('visual_precondition_blocked','source_observation_blocked') or
                   (exc.result.get('success') and args.perception == 'vlm'))
        save('result.json',dict(status='budget_verified' if verified else 'visual_blocked' if blocked else 'skill_failed',
            perception=args.perception, visual_gate=visual, validation_stage=stage,
            phase=PHASE,case=case,exit_code=code,execution_completed=False,verifier=VERSION,config_sha256=POLICY_HASH,
            transport='direct_skill_calls_not_ROS',failure_agent=exc.agent,
            failure_skill=exc.skill,failure_result=exc.result,
            interpretation=('Visual evidence did not authorize continuation.' if blocked else
                            'Budget-case pass is not whole-task success.' if verified else
                            'Skill verification failed; this is not a budget-case pass.')))
        event('T4_VISUAL_BLOCKED' if blocked else 'T1_BUDGET_VERIFIED' if verified else 'T1_SKILL_FAILED',
              message=str(visual) if blocked else str(exc))
    except (Exception,KeyboardInterrupt) as exc:
        traceback.print_exc()
        save('result.json',{'status':'error','phase':PHASE,'error':repr(exc),'exit_code':1})
        event('VALIDATION_ERROR',message=repr(exc));code=1
    if arms is not None:
        arms.save()
    if camera is not None:
        save('camera-diagnostics.json', camera.diagnostics)
    # 必须先关闭编码器；Kit的shutdown可能直接结束Python进程。
    if VIDEO is not None:
        try: VIDEO.close()
        except Exception as exc:
            save('video.json',{'status':'finalization_failed','error':repr(exc)})
            event('VIDEO_ERROR',message=repr(exc))
    # Save before app.close(), which can terminate the process internally.
    # Parent runner trusts result.json AND container exit status, never only one.
    if og is not None:
        event('shutdown_begin')
        try: og.shutdown()
        except SystemExit: pass
        except Exception as exc:
            save('shutdown-error.json',{'error':repr(exc)});code=1
    sys.stdout.flush();sys.stderr.flush();os._exit(code)


if __name__=='__main__': main()
