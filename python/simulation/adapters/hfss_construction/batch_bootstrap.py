"""Standard-library-only verification/progress preamble for new batch snapshots.

Importing is inert. The renderer supplies no native application body. A caller
must append and bind that body separately and supervise the exact child process.
"""
import ctypes
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import time
import uuid
from . import data_protocol

PROGRESS_SCHEMA = 'metaclaw.hfss-bootstrap-progress/2'
_PROGRESS_KEYS = {'schema', 'run_id', 'role', 'manifest_sha256', 'nonce', 'identity',
                  'completed', 'total', 'member', 'content_verified', 'native_launched'}


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def _hash(value):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ValueError('Exact lowercase SHA-256 or nonce required')
    return value


def _no_reparse(path):
    path = Path(path).absolute()
    for member in (path, *path.parents):
        info = member.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('Bootstrap reparse path refused')
    return path


def _member(runtime, relative):
    if (not isinstance(relative, str) or '\\' in relative or ':' in relative or
        any(p in {'', '.', '..'} for p in relative.split('/')) or PurePosixPath(relative).is_absolute()):
        raise ValueError('Noncanonical bootstrap member path')
    path = _no_reparse(runtime.joinpath(*relative.split('/'))).resolve(strict=True)
    if not path.is_relative_to(runtime) or not path.is_file():
        raise ValueError('Bootstrap member escaped or is not a regular file')
    return path


def _identity(value):
    if (not isinstance(value, dict) or set(value) != {'pid', 'creation_time_ns', 'executable'} or
        type(value['pid']) is not int or value['pid'] <= 0 or
        type(value['creation_time_ns']) is not int or value['creation_time_ns'] <= 0 or
        not isinstance(value['executable'], str) or not value['executable']):
        raise ValueError('Exact bootstrap process identity required')
    return dict(value)


def current_identity():
    """Read the current Windows process creation time without importing psutil."""
    if os.name != 'nt':
        raise RuntimeError('The production batch bootstrap requires Windows')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p, *([ctypes.POINTER(ctypes.c_uint64)]*4)]
    kernel.GetProcessTimes.restype = ctypes.c_int
    values = [ctypes.c_uint64() for _ in range(4)]
    if not kernel.GetProcessTimes(kernel.GetCurrentProcess(), *(ctypes.byref(v) for v in values)):
        raise OSError(ctypes.get_last_error(), 'GetProcessTimes failed')
    return {'pid': os.getpid(), 'creation_time_ns': (values[0].value-116444736000000000)*100,
            'executable': str(Path(sys.executable).resolve(strict=True))}


def publish_yaml(path, value, *, replace=False, replace_timeout=2.0):
    """Durable rolling progress, or an atomic create-only terminal receipt."""
    if type(replace_timeout) not in (int, float) or not 0 <= replace_timeout <= 2:
        raise ValueError('Progress replacement retry must remain within two seconds')
    path = data_protocol.require_yaml_path(path)
    _no_reparse(path.parent)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.writing')
    try:
        with temporary.open('xb') as stream:
            stream.write(data_protocol.document_bytes(value))
            stream.flush(); os.fsync(stream.fileno())
        if replace:
            if path.exists(): _no_reparse(path)
            # Windows readers/filters can briefly deny replacement even though
            # the last record was written successfully. Match the existing
            # construction journal's bounded retry; never retry indefinitely.
            deadline, delay = time.monotonic()+replace_timeout, 0.01
            while True:
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise
                    time.sleep(min(delay,remaining));delay=min(delay*2,0.1)
        else:
            # The same-filesystem hard link is atomic and cannot overwrite an
            # existing completed receipt; the temporary name is removed below.
            os.link(temporary, path)
    finally:
        if temporary.exists(): temporary.unlink()
    return _sha(path)


def verify_runtime(run_root, *, expected_manifest_sha256, nonce, role, identity, progress):
    """Verify every frozen byte before local imports, with completed-file progress."""
    if role not in {'worker', 'supervisor'} or not callable(progress):
        raise ValueError('Explicit bootstrap role and acknowledged progress required')
    expected_manifest_sha256, nonce = _hash(expected_manifest_sha256), _hash(nonce)
    identity = _identity(identity)
    root = _no_reparse(run_root).resolve(strict=True)
    runtime = _member(root, 'runtime/input-manifest.yaml').parent
    manifest_path = runtime/'input-manifest.yaml'
    with manifest_path.open('rb') as stream:
        payload = stream.read(data_protocol.MAX_BYTES + 1)
    if len(payload) > data_protocol.MAX_BYTES:
        raise ValueError('Batch manifest exceeds the native data byte limit')
    if hashlib.sha256(payload).hexdigest() != expected_manifest_sha256:
        raise ValueError('Bootstrap manifest differs from the controller binding')
    manifest = data_protocol.object_bytes(payload, 'Batch runtime manifest')
    if (manifest.get('schema') != 'metaclaw.hfss_bound_input_manifest/3.0' or
        manifest.get('encoding') != data_protocol.ENCODING or
        manifest.get('entrypoint') != 'hfss/runner.py' or manifest.get('import_root') != 'hfss'):
        raise ValueError('Exact batch runtime manifest required')
    files = manifest.get('files')
    if (not isinstance(files, dict) or not files or 'hfss/runner.py' not in files or
        'run_supervisor.py' not in files or 'input-manifest.yaml' in files):
        raise ValueError('Closed bootstrap entrypoint/file roster required')
    actual = set()
    for path in runtime.rglob('*'):
        _no_reparse(path)
        if path.is_file(): actual.add(path.relative_to(runtime).as_posix())
        elif not path.is_dir(): raise ValueError('Nonregular runtime member')
    if actual != set(files) | {'input-manifest.yaml'}:
        raise ValueError('Runtime contains missing or unbound files')
    seen = set()
    for index, (relative, digest) in enumerate(files.items()):
        path = _member(runtime, relative)
        key = str(path).casefold()
        if key in seen: raise ValueError('Aliased bootstrap member')
        seen.add(key)
        if _sha(path) != _hash(digest):
            raise ValueError('Bound runtime member changed: '+relative)
        record = {'schema': PROGRESS_SCHEMA, 'run_id': root.name, 'role': role,
            'manifest_sha256': expected_manifest_sha256, 'nonce': nonce, 'identity': dict(identity),
            'completed': index+1, 'total': len(files), 'member': relative,
            'content_verified': True, 'native_launched': False}
        if progress(record) is not True:
            raise RuntimeError('Bootstrap progress was not acknowledged')
    if _sha(manifest_path) != expected_manifest_sha256:
        raise ValueError('Manifest changed during bootstrap verification')
    return {'schema': 'metaclaw.hfss_bound_runtime_bootstrap/3.0', 'encoding': data_protocol.ENCODING, 'accepted': True,
        'run_id': root.name, 'role': role, 'nonce': nonce, 'identity': identity,
        'snapshot_root': str(runtime), 'manifest_path': str(manifest_path), 'manifest': manifest,
        'input_manifest_sha256': expected_manifest_sha256, 'verified_files': dict(files),
        'files_verified': len(files), 'verified_before_local_import': True, 'native_launched': False}


def progress_advanced(record, *, binding, members, assert_process, previous=None):
    """A supervisor may reset its stall timer only for authenticated advancing work.

    This does not grant native launch authority. The caller must continuously
    prove the exact child creation time/executable and its contained ancestry.
    """
    if not isinstance(record, dict) or set(record) != _PROGRESS_KEYS:
        raise ValueError('Exact bootstrap progress receipt required')
    if not isinstance(binding, dict) or set(binding) != {'run_id', 'role', 'manifest_sha256', 'nonce', 'pid'}:
        raise ValueError('Independent supervisor binding required')
    if (type(binding['pid']) is not int or binding['pid'] <= 0 or
        not isinstance(members, (list, tuple)) or not members or len(set(members)) != len(members)):
        raise ValueError('Exact child PID and unique frozen member roster required')
    if (record['schema'] != PROGRESS_SCHEMA or record['content_verified'] is not True or
        record['native_launched'] is not False or
        any(record[k] != binding[k] for k in ('run_id', 'role', 'manifest_sha256', 'nonce'))):
        raise ValueError('Bootstrap progress binding differs')
    _hash(record['manifest_sha256']); _hash(record['nonce'])
    identity = _identity(record['identity'])
    if (identity['pid'] != binding['pid'] or not callable(assert_process) or
        assert_process(identity) is not True):
        raise RuntimeError('Bootstrap progress is not from the exact owned child')
    count = record['completed']
    if (type(count) is not int or type(record['total']) is not int or not 1 <= count <= len(members) or
        record['total'] != len(members) or record['member'] != members[count-1]):
        raise ValueError('Bootstrap progress member/count differs')
    if previous is not None:
        progress_advanced(previous, binding=binding, members=members, assert_process=assert_process)
        if previous['identity'] != identity or count < previous['completed']:
            raise ValueError('Bootstrap progress process changed or counter regressed')
        if count == previous['completed']:
            if record != previous: raise ValueError('Same-counter bootstrap progress changed')
            return False
    return True


def render_preamble(role):
    """Return a standalone verified preamble; the caller appends a bound body."""
    if role not in {'worker', 'supervisor'}:
        raise ValueError('Unknown bootstrap role')
    # No unverified local module is imported by the standalone preamble. Its
    # owned canonical parser source is embedded before any snapshot file read.
    from metaclaw_hfss.runtime import native_protocol
    parser = Path(native_protocol.__file__).read_text(encoding='utf-8')
    inline = ('import types as _protocol_types\n'
              'data_protocol = _protocol_types.ModuleType("bound_native_protocol")\n'
              'data_protocol.__file__ = __file__ + "::native_protocol"\n'
              'exec(compile(' + repr(parser) + ', "<bound-native-protocol>", "exec"), data_protocol.__dict__)')
    source = Path(__file__).read_text(encoding='utf-8').replace('from . import data_protocol', inline, 1)
    return source + '\n' + _ENTRY.replace('ROLE_LITERAL', repr(role))


def stage_protocol(runtime):
    """Project the canonical codec into a newly staged, not-yet-sealed runtime."""
    from metaclaw_hfss.runtime import native_protocol
    runtime = _no_reparse(runtime).resolve(strict=True)
    if (runtime/'input-manifest.yaml').exists() or (runtime/'input-manifest.json').exists():
        raise ValueError('Cannot change a sealed runtime')
    destination = runtime/'hfss_construction/data_protocol.py'
    destination.parent.mkdir(parents=True, exist_ok=True)
    _no_reparse(destination.parent)
    if destination.exists():
        _no_reparse(destination)
    destination.write_bytes(Path(native_protocol.__file__).read_bytes())


_ENTRY = '''
import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument('run_root', type=Path)
_parser.add_argument('--manifest-sha256', required=True)
_parser.add_argument('--nonce', required=True)
_parser.add_argument('--preflight-only', action='store_true')
bootstrap_args = _parser.parse_args()
run = bootstrap_args.run_root.resolve(strict=True)
runtime = run/'runtime'
bootstrap_role = ROLE_LITERAL
_expected_self = runtime/('hfss/runner.py' if bootstrap_role == 'worker' else 'run_supervisor.py')
if Path(__file__).resolve(strict=True) != _expected_self.resolve(strict=True):
    raise RuntimeError('Bootstrap entrypoint identity differs')
_progress_path = run/(bootstrap_role+'-bootstrap-progress.yaml')
_report_path = run/(bootstrap_role+'-bootstrap.yaml')
if _progress_path.exists() or _report_path.exists():
    raise FileExistsError('Bootstrap already attempted; retain its receipts')
run_identity = current_identity()
def _retain_bootstrap(record):
    publish_yaml(_progress_path, record, replace=True)
    return True
runtime_verified = verify_runtime(run, expected_manifest_sha256=bootstrap_args.manifest_sha256,
    nonce=bootstrap_args.nonce, role=bootstrap_role, identity=run_identity, progress=_retain_bootstrap)
publish_yaml(_report_path, runtime_verified)
sys.dont_write_bytecode = True
sys.path.insert(0, str(runtime))
'''
