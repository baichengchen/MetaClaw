"""Bounded, atomic draft delivery archives over the existing portable bundle.

No solver is launched and no artifact is promoted to physical qualification.
Archive members are data, never executable import hooks. No filesystem extraction
is needed for inspection. Explicit source/analysis manifests remain external.
"""
from datetime import datetime, timezone
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile

from metaclaw_core import yaml_io
from .delivery import reopen_bundle
from .records import RfDesignError, has_errors

SCHEMA = 'metahz.rfdesign-delivery-archive/v1'
MAX_MEMBERS = 32
MAX_MEMBER_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024


def _routing_binding(audit,bundle):
    try:
        _routing_binding_checked(audit,bundle)
    except (TypeError,KeyError,AttributeError) as exc:
        _error('malformed routing attachment: '+str(exc))


def _routing_binding_checked(audit,bundle):
    binding=bundle['project'].get('process_geometry_binding')
    if not isinstance(binding,dict):_error('routing audit requires a bound process candidate')
    projection=bundle.get('process_geometry_artifacts',{}).get(binding['artifact_id'])
    if not isinstance(projection,dict):_error('routing audit requires its embedded geometry projection')
    if (not isinstance(audit,dict) or audit.get('schema')!='metahz.rfic-process-routing-audit/1'
            or audit.get('artifact_id')!=binding['artifact_id']
            or audit.get('design_id')!=bundle['project']['design_id']
            or audit.get('design_revision_id')!=binding['source_revision_id']
            or audit.get('architecture')!=binding['architecture']
            or audit.get('summary')!=projection.get('routing_audit_summary')
            or audit.get('fabrication_ready') is not False or audit.get('native_rf_launches')!=0
            or {i['component_id'] for i in audit.get('instances',[])}!=set(binding['component_ids'])
            or set(audit.get('masters',{}))!=set(projection['masters'])):
        _error('routing audit identity or summary differs from bound process geometry')


def _error(message):
    raise RfDesignError('DELIVERY_ARCHIVE_INVALID', message, 'archive')


def _safe_name(name):
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name
            or name.startswith('/') or any(p in ('', '.', '..') for p in name.split('/'))
            or PurePosixPath(name).is_absolute()):
        _error('unsafe archive member path')
    return name


def inspect_archive(path):
    """Read known bounded data and replay the canonical bundle without extraction."""
    path = Path(path)
    if path.stat().st_size > MAX_TOTAL_BYTES:
        _error('compressed archive exceeds the byte ceiling')
    try:
        with zipfile.ZipFile(path, 'r') as archive:
            members = archive.infolist()
            if not 1 <= len(members) <= MAX_MEMBERS:
                _error('archive member count exceeds the ceiling')
            names, total = set(), 0
            for member in members:
                _safe_name(member.filename)
                if member.filename in names:
                    _error('duplicate archive member')
                names.add(member.filename)
                mode = member.external_attr >> 16
                if member.is_dir() or stat.S_ISLNK(mode) or member.flag_bits & 1:
                    _error('only unencrypted regular file members are supported')
                if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    _error('unsupported archive compression')
                if member.file_size > MAX_MEMBER_BYTES:
                    _error('expanded member exceeds the byte ceiling')
                total += member.file_size
                if total > MAX_TOTAL_BYTES:
                    _error('expanded archive exceeds the byte ceiling')
            if not {'manifest.yaml', 'inputs/bundle.yaml', 'README.md'} <= names:
                _error('required delivery members missing')
            manifest = yaml_io.loads(archive.read('manifest.yaml').decode('utf-8'), max_bytes=MAX_MEMBER_BYTES)
            if (manifest.get('schema') != SCHEMA or manifest.get('delivery_state') != 'draft'
                    or manifest.get('fabrication_ready') is not False):
                _error('unsupported manifest or qualification claim')
            records = manifest.get('artifacts')
            if not isinstance(records, list) or len(records) != len(members) - 1:
                _error('artifact index differs from archive')
            indexed = set()
            for record in records:
                name = _safe_name(record.get('path'))
                if name in indexed or name == 'manifest.yaml' or name not in names:
                    _error('artifact index has an unknown or duplicate member')
                indexed.add(name)
                if record.get('bytes') != archive.getinfo(name).file_size:
                    _error('artifact size differs from index')
            if indexed != names - {'manifest.yaml'}:
                _error('unindexed archive member')
            bundle = yaml_io.loads(archive.read('inputs/bundle.yaml').decode('utf-8'), max_bytes=MAX_MEMBER_BYTES)
            routing = (yaml_io.loads(archive.read('reports/routing-audit.yaml').decode('utf-8'),max_bytes=MAX_MEMBER_BYTES)
                       if 'reports/routing-audit.yaml' in names else None)
    except (zipfile.BadZipFile, UnicodeError, KeyError, AttributeError, TypeError) as exc:
        _error('malformed delivery data: ' + str(exc))
    result = reopen_bundle(bundle)
    if has_errors(result['issues']):
        _error('canonical bundle failed replay: ' + result['issues'][0]['message'])
    project = result['project']
    if (manifest.get('design_id') != project['design_id']
            or manifest.get('architecture') != project['architecture']
            or manifest.get('design_revision_id') != project['revision']['design_revision_id']):
        _error('manifest design identity differs from canonical bundle')
    if routing is not None:_routing_binding(routing,bundle)
    return {'manifest': manifest, 'reopened': result, 'routing_audit':routing}


def write_archive(bundle, destination, *, cancel_check=None, routing_audit=None):
    """Finalize a draft archive only after complete canonical replay and bounded IO."""
    reopened = reopen_bundle(bundle)
    if has_errors(reopened['issues']):
        _error('cannot archive a bundle that fails replay')
    if routing_audit is not None:_routing_binding(routing_audit,bundle)
    destination = Path(destination)
    if destination.exists():
        _error('destination exists; preserve it and choose a new delivery path')
    destination.parent.mkdir(parents=True, exist_ok=True)
    project = reopened['project']
    manifest = {'schema': SCHEMA, 'delivery_state': 'draft',
        'created_at': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'design_id': project['design_id'], 'architecture': project['architecture'],
        'design_revision_id': project['revision']['design_revision_id'],
        'fabrication_ready': False, 'artifacts': [],
        'inspection_warnings': reopened['issues'],
        'source_identity': 'external checkout; this archive is a data snapshot, not a source release',
        'integrity_scope': 'bounded parsing, identity and history replay; no authenticity or RF qualification',
        'excluded': ['native solver directories', 'device model files', 'unbound field datasets',
                     'component campaign directories', 'hardware traffic'],
        'reproduction': {'inspect': 'python -m metaclaw_core.rfdesign inspect-archive --archive <this.zip>',
                         'offline_ui': 'Open inputs/bundle.yaml using RFIC Studio Open bundle',
                         'reprocess_analytical': 'python -m metaclaw_core.rfdesign reprocess --bundle inputs/bundle.yaml --out analytical-reprocessing.yaml',
                         'physical_rerun': 'Not admitted by this archive; requires compatible explicit model/tool bindings and a fresh bounded analysis plan'}}
    readme = ('# RFIC design snapshot\n\nThis is a draft, not a qualified physical transmitter.\n\n'
        f"Architecture: `{project['architecture']}`. Design revision: `{project['revision']['design_revision_id']}`.\n\n"
        'Open `inputs/bundle.yaml` with RFIC Studio **Open bundle** to inspect generated geometry, '
        'ports, revision history and retained analytical results without a solver. Process geometry '
        'is included only when bound in that canonical bundle. Earlier results retain their own revisions.\n\n'
        'From the repository with its configured Python environment, run:\n\n'
        '```powershell\n$env:PYTHONPATH=(Resolve-Path python).Path\n'
        'node scripts/run-python311.js -m metaclaw_core.rfdesign inspect-archive --archive <this.zip>\n```\n\n'
        'The manifest names omitted native/model artifacts. Their absence does not block inspection '
        'and does not authorize substituting analytical fields for physical results.\n')
    # The existing bundle owns geometry, ports, history and evaluations; duplicating
    # megabytes into sibling files would create competing authorities on import.
    content = [('README.md', readme.encode('utf-8'), 'text/markdown'),
        ('inputs/bundle.yaml', yaml_io.dumps(bundle, max_bytes=MAX_MEMBER_BYTES).encode('utf-8'), 'application/yaml')]
    if routing_audit is not None:
        content.append(('reports/routing-audit.yaml',yaml_io.dumps(routing_audit,max_bytes=MAX_MEMBER_BYTES).encode('utf-8'),'application/yaml'))
    total = 0
    temp = None
    try:
        with tempfile.NamedTemporaryFile(prefix='.'+destination.name+'.', suffix='.partial',
                dir=destination.parent, delete=False) as stream:
            temp = Path(stream.name)
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, raw, media in content:
                if cancel_check and cancel_check():
                    _error('export cancelled before finalization')
                total += len(raw)
                if len(raw) > MAX_MEMBER_BYTES or total > MAX_TOTAL_BYTES:
                    _error('delivery exceeds the byte ceiling')
                archive.writestr(name, raw)
                manifest['artifacts'].append({'path': name, 'bytes': len(raw), 'media_type': media})
            archive.writestr('manifest.yaml', yaml_io.dumps(manifest))
        if cancel_check and cancel_check():
            _error('export cancelled before finalization')
        # Atomic same-filesystem publication, with exclusive destination creation.
        # Unsupported filesystems fail rather than expose a partially copied ZIP.
        os.link(temp, destination)
        return manifest
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
