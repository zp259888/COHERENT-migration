"""Write a local, read-only comparison for human reviewers, outside planner/."""
from html import escape
from pathlib import Path

from t4_audit import read_rows


def _source_views(checks):
    """Review-only overlays. The original PNG and the model inputs stay untouched."""
    parts = ['<p>抓前对照 · 蓝框标出来源区域，橙色虚线框标出目标，黄点标出模型选择的表面像素。'
             '标记仅供复核，点击可查看原图。</p><section>']
    for index, check in enumerate(checks):
        ref = check.get('image')
        if not ref:
            continue
        view = '首次观察' if not index else '补充观察 '+str(index)
        path = '../planner/'+escape(ref['path'])
        parts.append('<figure class="source"><a href="{0}"><img alt="{1}" src="{0}">'.format(path,view))
        output = check.get('output', {})
        for key, style in [('source_box', 'source-box'), ('object_box', 'object-box')]:
            if output.get(key):
                x,y,r,b = output[key]
                parts.append('<span class="{}" style="left:{:.3%};top:{:.3%};width:{:.3%};'
                             'height:{:.3%}"></span>'.format(style,x,y,r-x,b-y))
        xy = output.get('object_xy') or output.get('apple_xy')
        if xy:
            parts.append('<span class="apple-point" style="left:{:.3%};top:{:.3%}"></span>'.format(
                *xy))
        parts.append('</a><figcaption>{} · 步 {} · {}</figcaption></figure>'.format(
            view, ref['sim_step'], escape(check['reason'])))
    return ''.join(parts)+'</section>'


def _motion(label, record):
    proof = record.get('motion') or {}
    elapsed = record.get('steps_used', 0)
    travel = proof.get('travel_m')
    detail = ' · 实测行程 {:.1f} mm'.format(1000*travel) if type(travel) in (int,float) else ''
    return '<p>{} · {} 步{} · {} · {}</p>'.format(
        label, elapsed, detail, escape(record.get('status') or '无状态'),
        escape(record.get('reason') or '无原因记录'))


def _measurements(geometry):
    lines = []
    for sample in geometry.get('measurements', []):
        detail = ''
        if 'held_fraction' in sample:
            detail = (' · 随腕匹配 {:.1%} · 静止匹配 {:.1%} · 静止预测处可见空隙 {:.1%}'
                      ' · 遮挡 {:.1%}').format(sample['held_fraction'],sample['static_fraction'],
                                             sample['free_fraction'],sample['occluded_fraction'])
        lines.append('<p>步 {} · 目标高度变化 {:.1f} mm · 相对腕部漂移 {:.1f} mm'
                     ' · 有效表面点 {}{}</p>'.format(sample['step'],1000*sample['rise_m'],
                     1000*sample['drift_m'],sample['samples'],detail))
    return ''.join(lines)


def write_review(root, summary):
    root = Path(root)
    packets = read_rows(root/'planner/inputs.jsonl')
    decisions = read_rows(root/'model/decisions.jsonl')
    truth = read_rows(root/'evaluation/truth.jsonl')
    mode = ('合成画面与日志回放，不能据此估计真实识别率' if summary['mode'] == 'offline_replay'
            else 'Isaac Sim 机载视角，需人工检查可见性与遮挡')
    html = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>T4 逐命令核验</title><style>
body{background:#f4f6f7;color:#142c40;margin:24px auto;max-width:1160px;padding:0 14px;
font:16px/1.6 system-ui,sans-serif}h1,h2,p{margin:4px 0}h1{font-size:24px}h2{font-size:18px}
article{background:white;border:1px solid #d4dce3;padding:18px;margin:18px 0;border-radius:8px}
section{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}figure{margin:0;max-width:31%;width:320px}
img{display:block;width:100%;max-height:260px;object-fit:contain;background:#f5f7fa}
figcaption,small{color:#526673}b{color:#087460}strong{color:#ac4208}code{overflow-wrap:anywhere}
.source{width:520px;max-width:48%}.source a{display:block;position:relative}
.source img{max-height:none}.source span{position:absolute;box-sizing:border-box;pointer-events:none}
.source-box{border:2px solid #00cdff;box-shadow:0 0 0 1px #0d4268}
.object-box{border:2px dashed #ff8b21;box-shadow:0 0 0 1px #863900}
.apple-point{width:11px;height:11px;transform:translate(-50%,-50%);background:#ffe000;
border-radius:50%;border:2px solid #182b39}
@media(max-width:650px){figure,.source{max-width:100%}}</style>
<h1>机器人协同操作 · T4 逐命令核验</h1>''',
            '<p>'+mode+'</p>', '<p>证据审计'+('通过' if summary['verified'] else '未通过')+
            ' · {commands} 条命令 · {frames} 张规划图像 · {reobservations} 次执行后补观测 · '
            '{conflicts} 条冲突</p>'.format(**summary),
            '<p>仅供评测。点击图片可看原始 PNG。飞行段的视觉判断仅评估载荷保持。' +
            ('关键技能需同时通过视觉检查与物理验收。</p>' if summary.get('control')
             else '当前为旁路对照，模型判断不控制物理任务推进。</p>')]
    if summary.get('control'):
        html.append('<p>{visual_checks} 条视觉检查命令 · {pre_reobservations} 次执行前补拍 · '
                    '{vlm_requests} 次模型请求，累计 {vlm_seconds:.2f} 秒</p>'.format(**summary))
    meanings = dict(succeeded='成功', failed='失败', unknown='无法确认',
                    not_evaluated='未评测', timeout='超时')
    diagnostics = {row['command_index']: row for row in summary.get('wrist_diagnostics', [])}
    links = ['<a href="#c{}">{} 腕部 · 第 {} 条</a>'.format(i, escape(p['agent']), i)
             for i, p in enumerate(packets, 1) if 'sequence' in p]
    if links:
        html.append('<nav aria-label="腕部观测">'+'　'.join(links)+'</nav>')
    skipped = dict(precondition_blocked='执行前检查未通过', execution_not_started='尚未开始执行',
                   execution_stopped_before_sampling='执行在腕部采样开始前中止',
                   execution_stopped_before_sequence='执行中止，未形成可用时序',
                   no_motion_samples='没有运动采样', insufficient_motion='缺少可区分的运动帧')
    for n, (p, d, t) in enumerate(zip(packets, decisions, truth), 1):
        diagnostic = diagnostics.get(n)
        fb = p['feedback']
        label = t['labels'][d['scope']]
        scope = '载荷保持' if d['scope'] == 'payload_retention' else '技能结果'
        style = 'b' if label == d['state'] and label in ('succeeded', 'failed') else 'strong'
        html.append('<article id="c{}"><h2>{:02d}　{}　{}</h2>'.format(
            n, n, escape(p['agent']), escape(p['skill'])))
        html.append('<small>子任务 {} · 任务步 {} → {} · 命令 <code>{}</code></small>'.format(
            escape(p['subtask_id']), fb['start_step'], fb['end_step'], escape(p['command_id'])))
        if 'landing_visual' in d:
            html.append('<p>降落画面的载荷判断　{}</p>'.format(escape(d['landing_visual'] or '无记录')))
        if t['info'].get('source_observation'):
            search=t['info']['source_observation']
            html.append(_motion('抓前主动观察',search))
            for i,leg in enumerate(search.get('rounds',[]),1):
                html.append(_motion('搜索移动 '+str(i),leg))
        if d.get('prechecks') and ('landing_visual' in d or any(
                'inspection' in c for c in d['prechecks'])):
            html.append(_source_views(d['prechecks']))
        for check in d.get('prechecks', []):
            hint = ''
            if check.get('localization'):
                hint = '，定位像素 ' + str([round(x, 1) for x in check['localization']['pixel_xy']])
            html.append('<p>执行前检查　{} · {}{}</p>'.format(
                meanings[check['state']], escape(check['reason']), escape(hint)))
            if 'probe' in check:
                reasons=' · '.join(escape(c['stage'])+' '+escape(c.get('error','有效响应'))
                                   for c in check['calls'])
                html.append('<p>无框探测　{} · 自身遮挡 {:.1%} · 空间网格 {} 个 · {}</p>'.format(
                    escape(check['probe']['reason']),check['probe']['arm_fraction'],
                    len(check['memory']['coverage']),reasons))
                if 'confirmation' in check:
                    result=check['confirmation']
                    html.append('<p>来源复核　{} · {}</p>'.format(
                        meanings[result['visual']],escape(result['reason'])))
                    if 'identity_fit' in result:
                        html.append('<p>辨认依据　{} · 身份匹配　{} · 目标在内部　{}</p>'.format(
                            escape(result['identity_cue']),escape(result['identity_fit']),
                            escape(result['target_inside'])))
                if check.get('exhausted'):
                    html.append('<p>已达到本次搜索视角上限，保持停止。</p>')
            if 'inspection' in check:
                obs = check['output']
                html.append('<p>模型原判　{} · {} · {} · {} · {}<br>近景占比 {:.1%} · 臂身附近 {:.1%} · {}</p>'.format(
                    escape(obs['visual']), escape(obs['source_container']), escape(obs['visibility']),
                    escape(obs.get('target') or obs.get('apple') or '无目标描述'),
                    escape(obs['reason']), check['inspection']['foreground_fraction'],
                    check['inspection']['arm_fraction'], escape(check['inspection']['reason'])))
        if p.get('pre_retry'):
            html.append('<a href="../planner/{}">查看执行前补拍</a>'.format(escape(p['pre_retry']['path'])))
        html.append('<p>执行{}　{}真值为{}　<{}>融合结果为{}</{}></p>'.format(
            meanings[t['status']], scope, meanings[label], style, meanings[d['state']], style))
        if diagnostic:
            if 'support' in diagnostic:
                for name,key in (('首次稳定','support'),('补看终点','terminal_support')):
                    patch=diagnostic.get(key)
                    if patch:
                        html.append('<p>{} · 原支撑区新露出 {:.1%} · 有效覆盖 {:.1%} · {} 个采样点 · {}</p>'.format(
                            name,patch['revealed_fraction'],patch['valid_fraction'],
                            patch['samples'],escape(patch['reason'])))
                if diagnostic.get('inspection_image_stable') is not None:
                    html.append('<p>补看静稳图像 {} · 机械臂运动许可 {} · {}</p>'.format(
                        '通过' if diagnostic['inspection_image_stable'] else '未通过',
                        '通过' if diagnostic['motion_ready'] else '未通过',
                        escape(diagnostic['inspection_outcome'] or '无')))
                if diagnostic.get('capture_only'):
                    html.append('<p><strong>速度反馈与位移不一致。末帧仅用于诊断，禁止搬运。</strong></p>')
            if diagnostic.get('separation'):
                sep=diagnostic['separation']
                flag=lambda key: '是' if diagnostic[key] else '否'
                if 'support' in diagnostic:
                    html.append('<p>申请补看 {} · 执行运动 {} · 有效新视角 {} · 冲突解除 {}</p>'.format(
                        *(flag(k) for k in ('inspection_requested','inspection_executed',
                                             'new_view_valid','conflict_resolved'))))
                else:
                    html.append('<p>原始冲突 {} · 闭爪后序列复读 {} · 申请补看 {} · 执行运动 {} · 有效新视角 {} · 冲突解除 {}</p>'.format(
                    *(flag(k) for k in ('raw_evidence_conflict','motion_context_read','inspection_requested',
                                         'inspection_executed','new_view_valid','conflict_resolved'))))
                html.append('<p>判据 {} · 观测结果 {} · 直接间隙 {} · 相对运动 {} · 原支撑区露出 {}</p>'.format(
                    escape(diagnostic.get('review_reason') or '无'), escape(diagnostic['inspection_outcome']),
                    escape(sep['visible_gap']), escape(sep['relative_motion']), escape(sep['source_vacated'])))
            if diagnostic.get('flow_mode')=='diagnostic_only':
                html.append('<p>腕部验收图像步号　{}。光流仅供离线诊断。</p>'.format(
                    ' ／ '.join(' → '.join(map(str,steps)) for steps in diagnostic['post_steps']) or '未调用'))
            if 'primary_flow' in diagnostic:
                if diagnostic['motion_conflict']:
                    html.append('<p><strong>首轮运动判断冲突</strong>　持物补看{} · RGB-D 随动 {} · 支撑区观察 {}</p>'.format(
                        '已申请' if diagnostic['inspection_requested'] else '未申请',
                        escape(' → '.join(x or '无有效答复' for x in diagnostic['motion_observations'])),
                        escape(' → '.join(x or '无有效答复' for x in diagnostic['separation_observations']))))
                for field,label in [('primary_flow','抬升光流'),('terminal_flow','终点光流')]:
                    flow=diagnostic.get(field)
                    if (not isinstance(flow,dict) or not isinstance(flow.get('state'),str)
                            or flow['state'] not in meanings or not isinstance(flow.get('reason'),str)):
                        html.append('<p>{}　无可用记录</p>'.format(label))
                        continue
                    html.append('<p>{}　{} · {}</p>'.format(label,meanings[flow['state']],escape(flow['reason'])))
                    rows=flow.get('measurements')
                    if (isinstance(rows,list) and rows and isinstance(rows[-1],dict) and
                            all(type(rows[-1].get(k)) in (int,float) for k in
                                ('step','held','stationary','reference','target_px','parallax_px'))):
                        m=rows[-1]
                        html.append('<p>步 {} · 随动 {} · 静止 {} · 背景参照 {} · 目标位移 {:.2f} px · 静止预测 {:.2f} px</p>'.format(
                            m['step'],m['held'],m['stationary'],m['reference'],m['target_px'],m['parallax_px']))
            html.append('<p>执行阶段　{} · 执行原因　{} · 时序请求 {} 次</p>'.format(
                escape(diagnostic['execution_phase']), escape(diagnostic['execution_reason'] or '无'),
                diagnostic['temporal_requests']))
            if diagnostic['skip_reason']:
                html.append('<p><strong>未调用时序模型，{}</strong></p>'.format(
                    escape(skipped.get(diagnostic['skip_reason'], diagnostic['skip_reason']))))
        reasons = [escape(a['reason'])+('（观测冲突）' if a['conflict'] else '')
                   for a in d['attempts'] if a.get('image_count')]
        if reasons:
            html.append('<p>观测记录　'+' → '.join(reasons)+'</p>')
        html.append('<section>')
        end_label = '稳定末帧' if 'sequence' in p and t['status']=='succeeded' else '执行后'
        for ref, key in zip(p['images'], ('执行前', end_label, '补观测')):
            if ref is None:
                html.append('<figure><strong>'+key+'缺帧</strong></figure>')
                continue
            path = '../planner/'+escape(ref['path'])
            html.append('<figure><a href="{0}"><img loading="lazy" alt="{1}" src="{0}"></a>'
                        '<figcaption>{1} · 步 {2}</figcaption></figure>'.format(path,key,ref['sim_step']))
        html.append('</section>')
        if 'sequence' in p:
            history = p['sequence']['frames']
            names = dict(k1='接近', k2='闭合前', k3='抬升前', k4='抬升中', k4b='备用抬升帧',
                         k5='抬升末端', k6='首次稳定验收', ks1='静稳采样一', ks2='静稳采样二',
                         after='稳定末帧' if t['status']=='succeeded' else '终止帧')
            html.append('<h2>{} 腕部相机 · 连续采样 {} 次，缺失 {} 次</h2>'.format(
                escape(p['agent']), t['wrist']['samples'], t['wrist']['missing']))
            held = t['info'].get('held_observation')
            if held:
                html.append(_motion('持物主动补观测', held))
                if held.get('status') == 'ready' and len(p['sequence']['trials']) < 2:
                    html.append('<p><strong>观察动作已结束，未提交换位后的新图。请核对末帧是否有效且提供新信息。</strong></p>')
            html.append('<section>')
            sequence_views = sorted(history.items(), key=lambda pair: pair[1]['sim_step'])
            if p['images'][1]:
                sequence_views.append(('after', p['images'][1]))
            for role, ref in sequence_views:
                path = '../planner/'+escape(ref['path'])
                html.append('<figure><a href="{0}"><img loading="lazy" alt="{1}" src="{0}"></a>'
                            '<figcaption>{1} · 步 {2}</figcaption></figure>'.format(
                                path, role.upper()+' '+names.get(role,'连续跟踪'), ref['sim_step']))
            html.append('</section>')
            for i, trial in enumerate(d['attempts'], 1):
                if not trial['roles']:
                    continue
                seq = ' → '.join(k.upper()+' '+names.get(k,'抓前定位') for k in trial['roles'])
                geo = trial.get('settled_geometry',trial.get('terminal_geometry',trial['geometry']))
                visual = meanings[trial['visual']] if 'observations' in trial['output'] else '调用或响应异常'
                html.append('<p>第 {} 轮　{}　模型{}，几何{}，本轮独立融合{}</p>'.format(i, seq,
                    visual, meanings[geo['state']], meanings[trial['state']]))
                html.append('<small>几何依据　{}</small>'.format(escape(geo['reason'])))
                obs=trial['output'].get('observations',{})
                if 'target_identity' in obs:
                    html.append('<p>同一目标 {} · 指间 {} · 滑脱 {} · 遮挡 {} · 原支撑区 {}</p>'.format(
                        *(escape(obs[k]) for k in ('target_identity','between_fingers',
                                                   'slipping','occlusion','support_view'))))
                html.append(_measurements(geo))
                if 'motion_context' in trial:
                    context = trial['motion_context']
                    html.append('<p>同一轨迹复读 K3 → K4 → K5　模型{} · {}</p>'.format(
                        meanings[context['visual']], escape(context['reason'])))
                if trial.get('lift_trace'):
                    html.append('<details><summary>其余抬升帧的 RGB-D 跟踪</summary>')
                    for key,track in sorted(trial['lift_trace'].items()):
                        html.append('<p>{} · {}</p>'.format(escape(key), escape(track['reason'])))
                        html.append(_measurements(dict(measurements=track.get('measurements',[])[1:2])))
                    html.append('</details>')
                witness = trial.get('witness_geometry')
                if witness:
                    html.append('<p>K4b 独立深度复核　{} · {}</p>'.format(
                        meanings[witness['state']], escape(witness['reason'])))
                    html.append(_measurements(witness))
                terminal = trial.get('terminal_geometry')
                if terminal:
                    html.append('<p>末帧几何复核　{} · {}</p>'.format(
                        meanings[terminal['state']], escape(terminal['reason'])))
                    rows = terminal.get('measurements', [])
                    if rows and rows[-1]['step'] == fb['end_step']:
                        html.append(_measurements(dict(measurements=rows[-1:])))
            fusion = d.get('fusion')
            if fusion and p['sequence']['trials']:
                html.append('<p>累计判定　{} · {} · {}　首段跟踪{}，末帧复核{}</p>'.format(
                    meanings[fusion['state']], escape(fusion['path']), escape(fusion['reason']),
                    meanings[fusion['primary']], meanings[fusion['terminal']]))
        retry = t['keyframes'].get('verifier_retry')
        if retry:
            html.append('<a href="{}">评测补观测关键帧 · 步 {}</a>'.format(
                escape(retry['path']),retry['sim_step']))
        if not diagnostic and t['info'].get('reason'):
            html.append('<p>执行原因　'+escape(str(t['info']['reason']))+'</p>')
        for issue in t['issues']:
            html.append('<p><strong>'+escape(issue['source'])+'</strong>　'+escape(issue['detail'])+'</p>')
        html.append('</article>')
    (root/'evaluation/review.html').write_text('\n'.join(html)+'</html>', encoding='utf-8')
