"""轻量研究记录 + 无损原始归档。仅用标准库，不改变规划、分类或成功判据。

历史批次用 pack 生成新目录，源文件不动。新运行显式选择 compact 时，只有在
归档与索引校验通过后才收起本次运行的展开文件。raw.zip 可恢复全部原始文件内容。
"""

import argparse
import gzip
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath

STORAGE_VERSION = 'coherent-storage-1'
CHUNK = 1024 * 1024


def digest_file(path):
    with Path(path).open('rb') as handle:
        return digest_stream(handle)


def digest_stream(handle):
    value = hashlib.sha256()
    for block in iter(lambda: handle.read(CHUNK), b''):
        value.update(block)
    return value.hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def safe_path(root, relative):
    """同时拒绝 Unix/Windows 绝对路径、反斜杠和上级路径；恢复不使用 extractall。"""
    rel = PurePosixPath(relative)
    if not relative or rel.is_absolute() or '..' in rel.parts or '\\' in relative or ':' in relative:
        raise ValueError(f'Unsafe archive path: {relative}')
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f'Path leaves directory: {relative}')
    return target


def archive_json(archive, member):
    with archive.open(member) as stream:
        return json.load(io.TextIOWrapper(stream, encoding='utf-8-sig'))


def archive_events(archive, member):
    with archive.open(member) as stream:
        for line_number, line in enumerate(io.TextIOWrapper(stream, encoding='utf-8-sig'), 1):
            if line.strip():
                yield line_number, json.loads(line)


def inventory(source):
    files = []
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Symlink not supported in a research archive: {path}')
        if path.is_file():
            rel = path.relative_to(source).as_posix()
            safe_path(source, rel)
            files.append((rel, path))
    return files


def require_unchanged(source, files):
    """只校验，不写入。归档期间或收起文件前源目录发生变化就停止。"""
    present = dict(inventory(source))
    if set(present) != set(files):
        raise ValueError('Source file list changed; keep originals and archive again after the run ends')
    for name, info in files.items():
        if present[name].stat().st_size != info['bytes'] or digest_file(present[name]) != info['sha256']:
            raise ValueError(f'Source changed: {name}; originals retained')


def make_indexes(archive, output):
    """分析表不重复存状态图/提示词；通过归档成员名 + 原始行号定位证据。"""
    meta = archive_json(archive, 'metadata.json')
    summary = archive_json(archive, 'summary.json')
    # 将来接入物理反馈后应升级导出 schema，而不是继续把已有真实标签写成未知。
    if meta.get('backend') != 'symbolic_graph' or meta.get('schema_version') != 3:
        raise ValueError('This index schema supports feedback-v3 symbolic runs only')
    expected = {f"{meta['env']}-task{task}-repeat{repeat:02d}"
                for task in meta['tasks'] for repeat in range(1, meta['repeat']+1)}
    if {r['attempt_id'] for r in summary['results']} != expected or len(summary['results']) != len(expected):
        raise ValueError('Batch is incomplete; retain full logs until all requested attempts finish')
    write_json(output / 'metadata.json', meta)
    overview = {k: v for k, v in summary.items() if k not in ('results', 'by_task')}
    overview['by_task'] = {k: {a: b for a, b in v.items() if a != 'results'}
                           for k, v in summary.get('by_task', {}).items()}
    write_json(output / 'overview.json', overview)
    rows, attempts, ids = 0, 0, set()
    with (output / 'episodes.jsonl').open('w', encoding='utf-8') as episodes, \
         (output / 'decisions.jsonl').open('w', encoding='utf-8') as decisions, \
         (output / 'feedback.txt').open('w', encoding='utf-8') as readable:
        for result in summary['results']:
            attempt = result['attempt_id']
            if attempt in ids or '/' in attempt or '\\' in attempt or ':' in attempt:
                raise ValueError(f'Invalid or duplicate attempt ID: {attempt}')
            ids.add(attempt)
            safe_path(output, attempt)
            if archive_json(archive, attempt + '/result.json') != result:
                raise ValueError(f'Summary/result mismatch: {attempt}')
            feedback_member = attempt + '/feedback.jsonl'
            feedback = {v['round']: v for _, v in archive_events(archive, feedback_member)} if feedback_member in archive.namelist() else {}
            member = attempt + '/events.jsonl'
            actual_rounds = dispatches = 0
            failures, warnings = Counter(), Counter()
            request_count = response_count = error_count = 0
            stage_calls, api_seconds = Counter(), 0.0
            first_time = last_time = None
            ended = False
            for line, event in archive_events(archive, member):
                if event.get('run_id') != meta['run_id'] or event.get('attempt_id') != attempt:
                    raise ValueError(f'Event context mismatch: {member}:{line}')
                first_time = first_time or event['timestamp']
                last_time = event['timestamp']
                kind = event['event']
                if kind == 'api_request':
                    request_count += 1
                    stage_calls[event['stage']] += 1
                elif kind in ('api_response', 'api_error'):
                    response_count += kind == 'api_response'
                    error_count += kind == 'api_error'
                    api_seconds += event.get('duration_seconds', 0)
                elif kind == 'attempt_end':
                    if event['result'] != result:
                        raise ValueError(f'Incomplete/inconsistent attempt: {attempt}')
                    ended = True
                elif kind == 'round_result':
                    actual_rounds += 1
                    n = event['round']
                    short = feedback.get(n)
                    if n != actual_rounds or short is None or short['decision_id'] != event['decision_id']:
                        raise ValueError(f'Missing or inconsistent feedback: {member}:{line}')
                    if short['evidence_ref'] != {'file': 'events.jsonl', 'line': line}:
                        raise ValueError(f'Broken evidence link: {member}:{line}')
                    if short['action'] != event['action'] or short['execution_status'] != event['execution']['status']:
                        raise ValueError(f'Feedback/action mismatch: {member}:{line}')
                    info = event.get('agent_info') or {}
                    root = event.get('failure_root')
                    if root:
                        failures[root['category']] += 1
                    for w in event.get('warnings', []):
                        warnings[w['stage'] + '/' + w['reason']] += 1
                    # 这里的预算是现有程序的“决策轮次预算”，不是研究模型的到位/
                    # 技能动作预算；不能将两者混用。原始未执行轮次必须保留。
                    row = {k: short[k] for k in ('run_id', 'attempt_id', 'task_id', 'env', 'repetition',
                           'decision_id', 'round', 'robot_id', 'action', 'status', 'failure', 'execution_status',
                           'action_validation', 'instruction_validation', 'physical_execution', 'task_complete')}
                    row.update(sample_id=meta['run_id'] + '/' + event['decision_id'],
                               subtask_id=None, instruction=event.get('instruction'),
                               candidate_action_count=len(info['action_list']) if 'action_list' in info else None,
                               rounds_remaining_before=max(0, 2 * result['gt_steps'] - n + 1),
                               executed_actions_before=dispatches,
                               warnings=short.get('warnings', []), format_recovered=short.get('format_recovered', False),
                               judge_status=short.get('judge_status', 'not_recorded'),
                               api_requests_by_stage=dict(stage_calls), api_duration_seconds=round(api_seconds, 6),
                               # 目前没有真实到位/子任务验收标签。不能把拒绝直接作到位=0，
                               # 也不能把符号动作成功当作到位后任务验收=1。
                               arrival_label=None, subtask_acceptance_label=None,
                               confidence_training_eligible=False,
                               evidence_ref={'archive': 'raw.zip', 'member': member, 'line': line})
                    decisions.write(encode(row) + '\n')
                    readable.write(f"{attempt} | Round {n:02d} | {short['status']} | {short['message']}\n")
                    dispatches += event['execution']['status'] in ('returned', 'raised_exception', 'started')
                    stage_calls, api_seconds = Counter(), 0.0
                    rows += 1
            if not ended or len(feedback) != actual_rounds or actual_rounds != result['rounds']:
                raise ValueError(f'Run is incomplete: {attempt}')
            if dispatches != result['executed_actions'] or warnings != Counter(result.get('warning_counts', {})):
                raise ValueError(f'Execution/warning counts differ: {attempt}')
            # setup_or_program_error 可能在 round_result 之前发生，其失败只在 result 中。
            if result['termination_reason'] != 'setup_or_program_error' and failures != Counter(result['failure_counts']):
                raise ValueError(f'Failure counts differ: {attempt}')
            if (request_count, response_count, error_count) != tuple(result['api'][k] for k in ('requests','responses','errors')):
                raise ValueError(f'API counts differ: {attempt}')
            episode = dict(result, run_id=meta['run_id'], env=meta['env'],
                           round_limit=2 * result['gt_steps'],
                           episode_wall_seconds=(datetime.fromisoformat(last_time)-datetime.fromisoformat(first_time)).total_seconds(),
                           task_ref={'archive':'raw.zip', 'member':attempt + '/task.json'})
            episodes.write(encode(episode) + '\n')
            attempts += 1
    return {'episodes': attempts, 'decisions': rows}


def pack_run(source, destination):
    """完整批次 -> 独立精简目录；历史源目录始终只读，已有目标不覆盖。"""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be separate directories, not ancestors')
    if destination.exists():
        raise FileExistsError(f'Destination already exists: {destination}')
    for name in ('metadata.json', 'summary.json'):
        if not (source / name).is_file():
            raise ValueError(f'Use a complete batch directory containing {name}')
    files = inventory(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.coherent-pack-', dir=destination.parent) as temp:
        staging = Path(temp)
        entries = {}
        with zipfile.ZipFile(staging/'raw.zip', 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, path in files:
                digest, size = hashlib.sha256(), 0
                with path.open('rb') as reader, archive.open(name, 'w', force_zip64=True) as writer:
                    for block in iter(lambda: reader.read(CHUNK), b''):
                        writer.write(block); digest.update(block); size += len(block)
                entries[name] = {'bytes':size, 'sha256':digest.hexdigest()}
        # 从刚生成的归档读取索引，保证索引与归档引用同一份数据。
        with zipfile.ZipFile(staging/'raw.zip') as archive:
            counts = make_indexes(archive, staging)
        derived = {p.name:{'bytes':p.stat().st_size, 'sha256':digest_file(p)}
                   for p in staging.iterdir() if p.name != 'raw.zip'}
        manifest = {'storage_version':STORAGE_VERSION, 'analysis_schema_version':1,
                    'producer':{'module':'PEFA/log_storage.py', 'sha256':digest_file(__file__)},
                    'raw_archive':'raw.zip', 'raw_sha256':digest_file(staging/'raw.zip'),
                    'original_bytes':sum(v['bytes'] for v in entries.values()),
                    'archive_bytes':(staging/'raw.zip').stat().st_size,
                    'raw_files':entries, 'analysis_files':derived, 'counts':counts,
                    'research_scope':{
                        'backend':'symbolic_graph', 'candidate_scope':'selected_robot_actions_only',
                        'budget_unit':'decision_round', 'arrival_and_subtask_labels':'not_collected',
                        'persistent_subtask_groups_faults_resources_rgb_force':'not_collected',
                        'confidence_scores':'not_collected', 'training_status':'analysis_samples_not_calibrated_training_labels',
                        'split_rule':'group by task/environment across repeats; do not randomly split adjacent rounds',
                        'raw_content':'all source file bytes preserved; originals retain their prior redaction',
                        'timing':'wall/API time only; no physical execution time or energy measurement'}}
        write_json(staging/'manifest.json', manifest)
        verify_archive(staging)
        require_unchanged(source, entries)
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    return destination


def verify_archive(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest['storage_version'] != STORAGE_VERSION or manifest['raw_archive'] != 'raw.zip':
        raise ValueError('Unsupported archive format')
    if digest_file(directory/'raw.zip') != manifest['raw_sha256']:
        raise ValueError('Raw archive checksum mismatch')
    with zipfile.ZipFile(directory/'raw.zip') as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(manifest['raw_files']):
            raise ValueError('Archive file list mismatch')
        for name, info in manifest['raw_files'].items():
            safe_path(directory, name)
            with archive.open(name) as stream:
                if archive.getinfo(name).file_size != info['bytes'] or digest_stream(stream) != info['sha256']:
                    raise ValueError(f'Original content checksum mismatch: {name}')
    for name, info in manifest['analysis_files'].items():
        p = safe_path(directory, name)
        if p.stat().st_size != info['bytes'] or digest_file(p) != info['sha256']:
            raise ValueError(f'Analysis index checksum mismatch: {name}')
    return manifest


def compact_new_run(source):
    """仅供 main 在新建且已结束的批次调用。历史 pack 命令不会调用本函数。

    先完成新目录、逐文件校验，再检查源目录毫无变化，最后收起本轮展开文件。
    出错时原始文件或已验证归档至少存在一份，绝不删除未进入归档的文件。
    """
    source = Path(source).resolve()
    destination = source.with_name(source.name + '-compact')
    pack_run(source, destination)
    manifest = verify_archive(destination)
    require_unchanged(source, manifest['raw_files'])
    # 使用明确清单逐项删除；不使用递归删除，不触碰别的批次或未知文件。
    for name in manifest['raw_files']:
        path = safe_path(source, name)
        if digest_file(path) != manifest['raw_files'][name]['sha256']:
            raise ValueError(f'File changed before cleanup: {name}; archive is at {destination}')
        path.unlink()
    for folder in sorted((p for p in source.rglob('*') if p.is_dir()), key=lambda p:len(p.parts), reverse=True):
        if folder.resolve().is_relative_to(source) and not any(folder.iterdir()):
            folder.rmdir()
    if not any(source.iterdir()):
        source.rmdir()
    return destination


def restore_run(directory, destination):
    directory, destination = Path(directory).resolve(), Path(destination).resolve()
    manifest = verify_archive(directory)
    if destination.exists() or directory in destination.parents or destination in directory.parents:
        raise ValueError('Restore into a new, separate directory')
    # 所有路径校验先于写入，不能让 ZIP 成员名逃出恢复目录。
    for name in manifest['raw_files']:
        safe_path(destination, name)
    destination.mkdir(parents=True)
    with zipfile.ZipFile(directory/'raw.zip') as archive:
        for name in manifest['raw_files']:
            target = safe_path(destination, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer, CHUNK)
    require_unchanged(destination, manifest['raw_files'])
    return destination


def iter_decisions(directory):
    with (Path(directory)/'decisions.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


def iter_evidence(directory):
    """按顺序流式读取，每个 events 成员只解压一次，适合大批次导出。"""
    with zipfile.ZipFile(Path(directory)/'raw.zip') as archive:
        member, events = None, None
        for row in iter_decisions(directory):
            ref = row['evidence_ref']
            if ref['member'] != member:
                if events is not None:
                    events.close()
                member, events = ref['member'], archive_events(archive, ref['member'])
            found = next((e for number,e in events if number == ref['line']), None)
            if found is None or found['event'] != 'round_result' or found['decision_id'] != row['decision_id']:
                raise ValueError('Evidence reference does not match original event')
            yield row, found
        if events is not None:
            events.close()


def export_samples(directory, destination):
    """导出待标注样本，不伪装成已具备到位/任务置信度标签的数据集。

    features 只放派发前该机器人可见观测、指令及当时动作候选。执行后图、
    整体任务结果和失败信息在 targets/references，不能作为派发前预测特征。
    """
    directory, destination = Path(directory).resolve(), Path(destination).resolve()
    verify_archive(directory)
    if destination.exists() or directory in destination.parents:
        raise ValueError('Export to a new .jsonl.gz file outside the compact archive directory')
    if not str(destination).endswith('.jsonl.gz'):
        raise ValueError('Use a .jsonl.gz output file')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as binary, gzip.GzipFile(fileobj=binary,mode='wb',mtime=0) as zipped:
        for row, event in iter_evidence(directory):
            info, index = event.get('agent_info') or {}, event.get('agent_index')
            observation = (event.get('observations') or {}).get(str(index)) if index is not None else None
            sample = {'sample_id':row['sample_id'], 'run_id':row['run_id'], 'attempt_id':row['attempt_id'],
                      'task_id':row['task_id'], 'env':row['env'], 'round':row['round'],
                      'split_group':row['env'] + '/task' + str(row['task_id']),
                      'features':{'observation_before':observation, 'instruction':event.get('instruction'),
                                  'selected_robot_id':event.get('agent_id'), 'candidate_actions':info.get('action_list'),
                                  'rounds_remaining_before':row['rounds_remaining_before']},
                      'targets':{k:row[k] for k in ('action','execution_status','action_validation',
                                 'instruction_validation','physical_execution','failure','task_complete',
                                 'arrival_label','subtask_acceptance_label','confidence_training_eligible')},
                      'evidence_ref':row['evidence_ref']}
            zipped.write((encode(sample)+'\n').encode('utf-8'))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pack = sub.add_parser('pack', help='Read an existing completed batch; preserve all original files')
    pack.add_argument('--batch-dir', required=True); pack.add_argument('--output', required=True)
    verify = sub.add_parser('verify'); verify.add_argument('--dataset', required=True)
    restore = sub.add_parser('restore'); restore.add_argument('--dataset', required=True); restore.add_argument('--output', required=True)
    show = sub.add_parser('show'); show.add_argument('--dataset', required=True)
    show.add_argument('--attempt', required=True); show.add_argument('--round', required=True, type=int)
    export = sub.add_parser('export-samples'); export.add_argument('--dataset', required=True); export.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'pack':
        result = pack_run(args.batch_dir, args.output)
        manifest = verify_archive(result)
        total = sum(p.stat().st_size for p in result.iterdir() if p.is_file())
        print(encode({'directory':str(result), 'original_bytes':manifest['original_bytes'], 'compact_bytes':total,
                      'reduction_percent':round(100*(1-total/manifest['original_bytes']),2), **manifest['counts']}))
    elif args.command == 'verify':
        print(encode({'verified':True, **verify_archive(args.dataset)['counts']}))
    elif args.command == 'restore':
        print(restore_run(args.dataset,args.output))
    elif args.command == 'export-samples':
        print(export_samples(args.dataset,args.output))
    elif args.command == 'show':
        verify_archive(args.dataset)
        for row,event in iter_evidence(args.dataset):
            if row['attempt_id']==args.attempt and row['round']==args.round:
                info = event.get('agent_info') or {}
                print(json.dumps({'decision':row, 'raw_reasoning':info.get('raw_outputs'),
                                  'failure_root':event.get('failure_root'), 'candidates':info.get('action_list'),
                                  'action_validation':event['subtask_validation']}, ensure_ascii=False,indent=2))
                break
        else:
            parser.error('Decision not found')


if __name__ == '__main__':
    main()
