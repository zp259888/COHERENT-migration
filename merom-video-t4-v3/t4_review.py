"""Write a local, read-only comparison for human reviewers, outside planner/."""
from html import escape
from pathlib import Path

from t4_audit import read_rows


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
@media(max-width:650px){figure{max-width:100%}}</style>
<h1>苹果协同运输 · T4 逐命令核验</h1>''',
            '<p>'+mode+'</p>', '<p>证据审计'+('通过' if summary['verified'] else '未通过')+
            ' · {commands} 条命令 · {frames} 张规划图像 · {reobservations} 次视觉补观测 · '
            '{conflicts} 条冲突</p>'.format(**summary),
            '<p>仅供评测。点击图片可看原始 PNG。飞行段的视觉判断仅评估载荷保持。'
            '模型判断不控制物理任务推进。</p>']
    meanings = dict(succeeded='成功', failed='失败', unknown='无法确认',
                    not_evaluated='未评测', timeout='超时')
    for n, (p, d, t) in enumerate(zip(packets, decisions, truth), 1):
        fb = p['feedback']
        label = t['labels'][d['scope']]
        scope = '载荷保持' if d['scope'] == 'payload_retention' else '技能结果'
        style = 'b' if label == d['state'] and label in ('succeeded', 'failed') else 'strong'
        html.append('<article id="c{}"><h2>{:02d}　{}　{}</h2>'.format(
            n, n, escape(p['agent']), escape(p['skill'])))
        html.append('<small>子任务 {} · 任务步 {} → {} · 命令 <code>{}</code></small>'.format(
            escape(p['subtask_id']), fb['start_step'], fb['end_step'], escape(p['command_id'])))
        html.append('<p>执行{}　{}真值为{}　<{}>模型判断为{}</{}></p>'.format(
            meanings[t['status']], scope, meanings[label], style, meanings[d['state']], style))
        reasons = [escape(a['reason'])+('（与夹爪读数冲突）' if a['conflict'] else '') for a in d['attempts']]
        html.append('<p>模型依据　'+' → '.join(reasons)+'</p><section>')
        for ref, key in zip(p['images'], ('执行前', '执行后', '补观测')):
            if ref is None:
                html.append('<figure><strong>'+key+'缺帧</strong></figure>')
                continue
            path = '../planner/'+escape(ref['path'])
            html.append('<figure><a href="{0}"><img loading="lazy" alt="{1}" src="{0}"></a>'
                        '<figcaption>{1} · 步 {2}</figcaption></figure>'.format(path,key,ref['sim_step']))
        html.append('</section>')
        retry = t['keyframes'].get('verifier_retry')
        if retry:
            html.append('<a href="{}">评测补观测关键帧 · 步 {}</a>'.format(
                escape(retry['path']),retry['sim_step']))
        if t['info'].get('reason'):
            html.append('<p>执行原因　'+escape(str(t['info']['reason']))+'</p>')
        for issue in t['issues']:
            html.append('<p><strong>'+escape(issue['source'])+'</strong>　'+escape(issue['detail'])+'</p>')
        html.append('</article>')
    (root/'evaluation/review.html').write_text('\n'.join(html)+'</html>', encoding='utf-8')
