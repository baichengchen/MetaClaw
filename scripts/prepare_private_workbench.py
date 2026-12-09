"""Package the existing static Antenna Studio export for the private installer.

No build, server, install or deployment is started. Assets are copied verbatim
from the reviewed static build. The normal installer size ceiling still applies.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
import zipfile

SCHEMA = 'metaclaw.private-workbench/1'
EXTENSIONS = {'.js', '.css', '.txt', '.json', '.svg', '.woff', '.woff2', '.ttf', '.png', '.webp'}
MAX_FILE = 25 * 1024 * 1024
MAX_TOTAL = 32 * 1024 * 1024


def plain(path: Path, *, absent=False) -> Path:
    path = Path(os.path.abspath(path))
    for item in reversed((path, *path.parents)):
        try:
            info = item.lstat()
        except FileNotFoundError:
            if absent:
                continue
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Linked workbench path refused')
    return path


def prepare(source: Path, output: Path, package_id: str):
    source, output = plain(source), plain(output, absent=True)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', package_id):
        raise ValueError('Invalid package identity')
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Private output overlaps static input')
    if output.exists():
        raise FileExistsError('Use a new retained output directory')
    selected = []
    for relative in ('antenna.html', 'antenna.txt', 'favicon.svg', 'frontend-release.yaml', 'models/rayban_meta.glb'):
        file = plain(source/relative)
        if not file.is_file():
            raise ValueError('Required workbench asset missing: ' + relative)
        selected.append(file)
    for relative in ('_next', 'dashboard/static'):
        directory = plain(source/relative)
        if not directory.is_dir():
            raise ValueError('Required workbench asset directory missing')
        for current, dirs, names in os.walk(directory, followlinks=False):
            for name in dirs:
                plain(Path(current)/name)
            for name in names:
                file = plain(Path(current)/name)
                if not file.is_file() or file.suffix.lower() not in EXTENSIONS or name.startswith('.'):
                    raise ValueError('Unexpected static asset: ' + file.name)
                selected.append(file)
    rows, payloads, seen = [], {}, set()
    total = 0
    for file in sorted(selected):
        relative = file.relative_to(source).as_posix()
        if relative.casefold() in seen:
            raise ValueError('Duplicate static asset')
        seen.add(relative.casefold())
        before = file.stat()
        if before.st_size > MAX_FILE:
            raise ValueError('Static file exceeds size bound')
        payload = file.read_bytes()
        after = plain(file).stat()
        if ((before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size)
                != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size)
                or len(payload) != before.st_size):
            raise ValueError('Static source changed during capture')
        payloads[relative] = payload
        rows.append({'path':relative, 'bytes':len(payload)})
        total += len(payload)
    if len(rows) > 2048 or total > MAX_TOTAL:
        raise ValueError('Workbench exceeds bounded private payload')
    # Check literal resource references in the HTML. Dynamic/API requests remain
    # the workbench's ordinary runtime behavior and require browser acceptance.
    html = payloads['antenna.html'].decode('utf-8')
    for value in re.findall(r'(?:src|href)="(/[^"]+)"', html):
        resource = value.split('?',1)[0].split('#',1)[0].lstrip('/')
        if resource.startswith(('_next/', 'dashboard/static/', 'models/')) and resource not in payloads:
            raise ValueError('Missing referenced workbench resource: ' + resource)
    manifest = {'schema':SCHEMA, 'package_id':package_id, 'files':rows}
    payloads['manifest.json'] = (json.dumps(manifest,indent=2)+'\n').encode('utf-8')
    output.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(output/'private-workbench.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,payload in sorted(payloads.items()):
            info = zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info,payload)
    receipt = {'schema':'metaclaw.private-workbench-package/1','created_utc':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'source':str(source),'package_id':package_id,'files':rows,'uncompressed_bytes':total,
        'archive':str(output/'private-workbench.zip'),'archive_bytes':(output/'private-workbench.zip').stat().st_size,
        'scope':'Verbatim existing workbench assets; no browser, install, solver or publication acceptance.'}
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--package-id',required=True)
    args=parser.parse_args()
    result=prepare(args.source,args.output,args.package_id)
    print(json.dumps({k:result[k] for k in ('archive','archive_bytes','uncompressed_bytes','package_id')}))
