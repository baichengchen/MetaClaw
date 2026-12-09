"""Serve the optional installed Antenna Studio bundle without a development server.

Only the online installer's fixed application directory is eligible. The
environment flag enables serving; it never selects a directory or a solver.
"""
from __future__ import annotations

import json
from html.parser import HTMLParser
import os
from pathlib import Path, PurePosixPath
import re
import stat

from flask import Response, abort, g, send_file

SCHEMA = 'metaclaw.private-workbench/1'
MAX_MANIFEST_BYTES = 256 * 1024
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024
SAME_ORIGIN_BOOTSTRAP = '''(function () {
  "use strict";
  const origin = window.location.origin;
  const url = new URL(origin);
  if (!["http:", "https:"].includes(url.protocol)
      || !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)) return;
  try { window.sessionStorage.setItem("metaclaw.configurator.active-base", origin); }
  catch (_) { /* Existing UI reports unavailable session storage. */ }
})();'''


def permitted_asset(name: str) -> bool:
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        return False
    parts = name.split('/')
    if any(part in ('', '.', '..') or part.startswith('.') for part in parts):
        return False
    if any(ord(char) < 32 or ord(char) == 127 for char in name):
        return False
    if name in {'antenna.html', 'antenna.txt', 'favicon.svg', 'frontend-release.yaml',
                'models/rayban_meta.glb'}:
        return True
    prefix = name.startswith('_next/') or name.startswith('dashboard/static/')
    return prefix and PurePosixPath(name).suffix.lower() in {
        '.js', '.css', '.txt', '.json', '.svg', '.woff', '.woff2', '.ttf', '.png', '.webp'}


def plain_path(path: Path) -> Path:
    """Reject reparse points before resolving, including directory junctions."""
    path = Path(os.path.abspath(path))
    for item in reversed((path, *path.parents)):
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Linked private workbench path')
    return path


def resolve_asset(name: str) -> Path | None:
    if os.environ.get('METACLAW_PRIVATE_WORKBENCH') != '1' or not permitted_asset(name):
        return None
    configured = os.environ.get('METACLAW_INSTALL_DIR')
    if not configured:
        return None
    installation = plain_path(Path(configured))
    # A source checkout with an arbitrary asset path must not impersonate an
    # installed application. The module itself and installer markers bind it.
    module = plain_path(Path(__file__))
    if module != installation/'python/simulation/private_workbench.py':
        return None
    for marker in ('metaclaw.exe', 'version.yaml'):
        if not plain_path(installation/marker).is_file():
            return None
    root = plain_path(installation/'application/private-workbench')
    manifest_path = plain_path(root/'manifest.json')
    if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError('Private workbench manifest exceeds its bound')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (not isinstance(manifest, dict) or set(manifest) != {'schema', 'package_id', 'files'}
            or manifest['schema'] != SCHEMA or not isinstance(manifest['package_id'], str)
            or not manifest['package_id'] or len(manifest['package_id']) > 128
            or not isinstance(manifest['files'], list) or not 1 <= len(manifest['files']) <= 2048):
        raise ValueError('Invalid private workbench manifest')
    files = {}
    total = 0
    for row in manifest['files']:
        if (not isinstance(row, dict) or set(row) != {'path', 'bytes'}
                or not permitted_asset(row['path']) or row['path'].casefold() in files
                or type(row['bytes']) is not int or not 0 <= row['bytes'] <= MAX_FILE_BYTES):
            raise ValueError('Invalid private workbench member')
        files[row['path'].casefold()] = row
        total += row['bytes']
    if total > MAX_TOTAL_BYTES or 'antenna.html' not in files:
        raise ValueError('Incomplete or oversized private workbench')
    row = files.get(name.casefold())
    if row is None or row['path'] != name:
        return None
    asset = plain_path(root/name)
    if not asset.is_file() or asset.stat().st_size != row['bytes']:
        raise ValueError('Private workbench member is incomplete')
    return asset


def serve_private_asset(name: str):
    try:
        target = resolve_asset(name)
    except (OSError, ValueError, TypeError, KeyError):
        abort(404)
    if target is None:
        abort(404)
    if name=='antenna.html':
        nonce=str(getattr(g,'metaclaw_csp_nonce',''))
        if not re.fullmatch(r'[A-Za-z0-9_-]{16,128}',nonce):
            abort(404)
        try:
            html=nonce_html(target.read_text(encoding='utf-8'),nonce,bootstrap=True)
        except (OSError,ValueError,UnicodeError):
            abort(404)
        response=Response(html,mimetype='text/html')
    else:
        response = send_file(target, conditional=True, max_age=0)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Cache-Control'] = 'no-store'
    return response


def nonce_html(html: str, nonce: str, *, bootstrap=False) -> str:
    """Decorate trusted exported tags for the existing strict Flask CSP.

    HTMLParser leaves script bodies alone, including strings containing opening
    tag text. The retained static file is never rewritten or templated.
    """
    if not re.fullmatch(r'[A-Za-z0-9_-]{16,128}',nonce): raise ValueError('Invalid response nonce')
    offsets=[0]
    for line in html.splitlines(keepends=True): offsets.append(offsets[-1]+len(line))
    insertions=[];heads=[]
    class Tags(HTMLParser):
        def handle_starttag(self,tag,attributes):
            line,column=self.getpos()
            if tag=='head': heads.append(offsets[line-1]+column+len(self.get_starttag_text()))
            if tag not in {'script','style','link'}: return
            if any(name.lower()=='nonce' for name,_ in attributes):
                raise ValueError('Static workbench already contains a nonce')
            match=re.match(r'<\s*[A-Za-z0-9]+',self.get_starttag_text())
            if match is None: raise ValueError('Invalid static opening tag')
            insertions.append((offsets[line-1]+column+match.end(),' nonce="'+nonce+'"'))
        def handle_startendtag(self,tag,attributes): self.handle_starttag(tag,attributes)
    parser=Tags(convert_charrefs=False);parser.feed(html);parser.close()
    if bootstrap:
        if len(heads)!=1: raise ValueError('Expected one static document head')
        insertions.append((heads[0],'<script nonce="'+nonce+'">'+SAME_ORIGIN_BOOTSTRAP+'</script>'
            +'<script nonce="'+nonce+'" src="/static/yaml-data.js"></script>'
            +'<script nonce="'+nonce+'" src="/static/private-workbench.js"></script>'))
    for position,text in sorted(insertions,reverse=True): html=html[:position]+text+html[position:]
    return html


def configurator_links(html: str) -> str:
    """Use the local Studio only for an admitted installed private bundle.

    The shared template remains static-exportable. Its two explicit public
    Antenna URL literals are changed only in this installed Flask response.
    """
    public='"https://metahz.ai/em"'
    if html.count(public)!=2:
        return html
    try:
        enabled=resolve_asset('antenna.html') is not None
    except (OSError,ValueError,TypeError,KeyError):
        enabled=False
    return html.replace(public,'"/antenna"') if enabled else html
