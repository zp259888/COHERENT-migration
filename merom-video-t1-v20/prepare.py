"""Stage a separate v20 copy on the validation machine. Never patch the source."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


def verify(path, digest):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit('File missing or changed, existing files left untouched: '+str(path))


def ignore_generated(path, entries):
    excluded = {'.git', '__pycache__'}
    if Path(path).name == 'ros2_hademo_ws':
        excluded.update(('build', 'install', 'log'))
    return excluded.intersection(entries)


def prepare(base, package):
    target = base/'Code-T1-v20'
    manifest = json.loads((package/'T1-v20-manifest.json').read_text(encoding='utf-8'))
    files = {}
    for name, digest in manifest.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise SystemExit('Invalid package entry')
        if relative.parts[0] == 'merom-video-t1-v20':
            verify(package/relative, digest)
        if relative.parts[0] == 't1-code-v20':
            files[Path(*relative.parts[1:])] = digest
    if Path('OmniGibson/Benchmark/container_place.py') not in files:
        raise SystemExit('Incomplete v20 package')
    if target.is_symlink():
        raise SystemExit('Expected an independent directory: '+str(target))
    if target.exists():
        for name, digest in files.items():
            verify(target/name, digest)
        print('Verified '+str(target))
        return
    source = next((base/n for n in ('Code-T1-v19','Code-T1-v18','Code-T1-v15','Code-T1')
                   if (base/n/'OmniGibson/Benchmark').is_dir()),None)
    if source is None:
        raise SystemExit('Missing Code-T1-v19, Code-T1-v18, Code-T1-v15 or Code-T1 under '+str(base))
    print('Preparing '+str(target)+' from '+str(source), flush=True)
    with tempfile.TemporaryDirectory(dir=str(base),prefix='prepare-v20-') as tmp:
        stage = Path(tmp)/'copy'
        shutil.copytree(str(source), str(stage), symlinks=True, ignore=ignore_generated)
        for name, digest in files.items():
            src = package/'t1-code-v20'/name
            dst = stage/name
            verify(src, digest)
            if any((stage/p).is_symlink() for p in (name, *name.parents)):
                raise SystemExit('Refusing to write through a link: '+str(name))
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(str(src),str(dst))
            verify(dst, digest)
        if target.exists():
            raise SystemExit('Another process created '+str(target))
        stage.rename(target)
    print('Verified '+str(target))


if __name__ == '__main__':
    prepare(Path(sys.argv[1]).resolve(), Path(__file__).resolve().parents[1])
