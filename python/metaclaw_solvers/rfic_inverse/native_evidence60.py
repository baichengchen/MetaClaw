"""Portable replay of conditional physical60 static/DC/native-terminal evidence.

Rebuilds the original static equations and reopens every native source column.
No simulator, factorization, model inference or external file lookup is used.
Passing this importer never qualifies the physical compact/EM interface.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import gzip
import json
import math
import os
import stat
import time
import zipfile
import numpy as np

from metaclaw_core import yaml_io
from . import conditional_native_bias60 as bias
from . import native60

VERSION = 'ngspice-47 : Circuit level simulation program'


def _admit_packet_tree(root):
    """Reject redirected subroots before any delegated raw-file reader runs."""
    count = total = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(directory)/name
            info = path.lstat()
            count += 1
            if (stat.S_ISLNK(info.st_mode) or
                    getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or
                    not path.resolve().is_relative_to(root)):
                raise ValueError('Redirected packet ancestor/file refused: '+str(path))
            if path.is_file():
                total += info.st_size
            if count > 32768 or total > 2*2**30:
                raise MemoryError('Whole retained packet admission exceeded')


def _file(root, relative, limit):
    path = root / relative
    if (not path.is_file() or path.is_symlink() or
            not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size > limit):
        raise ValueError('Confined bounded evidence file required: ' + str(relative))
    return path


def _json(root, relative, limit=16*2**20):
    return json.loads(_file(root, relative, limit).read_text(encoding='utf-8'))


def _npz(path, *, byte_limit, max_members, checkpoint):
    """Check decompressed NPY sizes/types before NumPy allocates arrays."""
    if path.stat().st_size > byte_limit:
        raise MemoryError('Compressed evidence array budget exceeded')
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (not 0 < len(members) <= max_members or
                len({m.filename for m in members}) != len(members)):
            raise ValueError('Unique bounded array roster required')
        total = 0
        for member in members:
            checkpoint()
            if (not member.filename.endswith('.npy') or '/' in member.filename or
                    '\\' in member.filename):
                raise ValueError('Flat numeric array member required')
            total += member.file_size
            if total > byte_limit:
                raise MemoryError('Aggregate decompressed array budget exceeded')
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                readers = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}
                if version not in readers:
                    raise ValueError('Supported numeric array version required')
                shape, _, dtype = readers[version](stream)
                if (dtype.hasobject or dtype.fields is not None or dtype.kind not in 'biufc' or
                        len(shape) > 3 or any(type(n) is not int or n < 0 for n in shape)):
                    raise ValueError('Bounded numeric array shape/type required')
                size = math.prod(shape)*dtype.itemsize
                if size > byte_limit or stream.tell()+size != member.file_size:
                    raise MemoryError('Exact admitted numeric payload required')
    with np.load(path, allow_pickle=False) as arrays:
        result = {name: arrays[name] for name in arrays.files}
    checkpoint()
    return result


def _closed(root):
    record = _json(root, 'completion.json', 2**20)
    if (record.get('child_exit') != 0 or record.get('failure') is not None or
            record.get('reaped') is not True or record.get('remaining_owned_pids') != [] or
            record.get('cleanup_errors') != [] or record.get('monitor_exception') is not None):
        raise ValueError('Closed successful original producer required')
    return record


def _equal_files(left, right, checkpoint):
    if left.stat().st_size != right.stat().st_size:
        raise ValueError('Original native input lengths differ')
    with left.open('rb') as a, right.open('rb') as b:
        while True:
            checkpoint()
            x, y = a.read(2**20), b.read(2**20)
            if x != y:
                raise ValueError('Original native inputs differ')
            if not x:
                return


def _native_provenance(root, scene, solver, *, ac, checkpoint):
    """Reconcile independent native receipt, ledger, raw inputs and producer."""
    _closed(root)
    receipt = yaml_io.read_yaml(_file(root, 'native/native-receipt.yaml', 2**20))
    ledger = _json(root, 'native-ledger-usage.json', 2**20)
    admission = _json(root, 'input-admission.json')
    producer = _json(root, 'native-producer-admission.json', 2**20)
    executions = ledger.get('executions', [])
    if (len(executions) != 1 or executions[0] != receipt or
            receipt.get('status') != 'process_completed' or receipt.get('exit_code') != 0 or
            receipt.get('engine') != 'ngspice' or receipt.get('engine_version') != VERSION or
            receipt.get('resources', {}).get('native_launches') != 1 or
            solver != dict(engine='ngspice', version=VERSION, receipt_id=receipt.get('id'), native_executed=True) or
            admission.get('candidate_id') != scene['candidate_id'] or
            producer.get('candidate_id') != scene['candidate_id'] or
            producer.get('physical_qualification') is not False):
        raise ValueError('Native receipt, ledger, candidate and solver disagree')
    resources = receipt['resources']
    if resources.get('dc_points') != 1 or (ac and resources.get('source_columns') != 18):
        raise ValueError('Original complete native operation required')
    model_records = admission['model_files']
    names = [r['name'] for r in model_records]
    if not names or len(set(names)) != len(names) or any(Path(n).name != n for n in names):
        raise ValueError('Exact distinct original model roster required')
    actual = {p.name for p in (root/'native/models').iterdir() if p.is_file()}
    if actual != set(names):
        raise ValueError('Native copied model roster differs')
    for row in model_records:
        a = _file(root, 'producer-inputs/models/'+row['name'], 32*2**20)
        b = _file(root, 'native/models/'+row['name'], 32*2**20)
        if a.stat().st_size != row['bytes']:
            raise ValueError('Original model byte count differs')
        _equal_files(a, b, checkpoint)
    _file(root, 'producer-inputs/ngspice_con.exe', 32*2**20)
    for name in ('input_matching.sch', 'LICENSE'):
        _equal_files(_file(root, 'producer-inputs/source/'+name, 8*2**20),
                     _file(root, 'native/source/'+name, 8*2**20), checkpoint)
    # Logs are supporting process artifacts; electrical proof comes from raw
    # equations below, never from interpreting a log's prose as instructions.
    for name in ('native.log', 'stdout.log', 'stderr.log'):
        _file(root, 'native/'+name, 8*2**20)
    return dict(receipt_id=receipt['id'], engine_version=VERSION,
                native_elapsed_seconds=receipt['elapsed_seconds'], model_names=names,
                original_inputs_and_execution_records_reconciled=True)


def _relocate_point(point, native_root):
    result = deepcopy(point)
    original = result['raw_directory']
    result['raw_directory'] = str(native_root.resolve())
    return result, dict(field='raw_directory', original=original, relocated=result['raw_directory'])


def read_packet(packet, *, expected_scene=None, memory_budget_bytes, timeout_seconds,
                checkpoint=None):
    """Recompute conditional static/DC/Y evidence from a moved packet.

    The caller must also supervise its process/memory deadline. Returned arrays
    are usable for conditional composition, not a qualification promotion.
    """
    if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or
            not 0 < timeout_seconds <= 600):
        raise ValueError('Explicit finite replay deadline up to600s required')
    start = time.monotonic()
    def check():
        if time.monotonic()-start > timeout_seconds:
            raise TimeoutError('Original evidence replay deadline exceeded')
        if checkpoint:
            checkpoint()
    root = Path(packet).resolve(strict=True)
    _admit_packet_tree(root)
    inputs = root/'prior-static/static-response/family/inputs'
    with gzip.open(_file(inputs, 'original-s1.json.gz', 2**20), 'rb') as stream:
        raw = stream.read(16*2**20+1)
    if len(raw) > 16*2**20:
        raise MemoryError('Original decompressed scene budget exceeded')
    scene = json.loads(raw)
    if expected_scene is not None and scene != expected_scene:
        raise ValueError('Packet geometry/lineage differs from the requested candidate')
    contract = _json(inputs, 'contact-contract.json')
    descriptor = contract['independently_supplied_descriptor']
    cad = dict(inputs=_json(inputs, 'source-bound-inputs.json'),
               raw=_json(inputs, 'original-cad-readback.json'),
               validation=_json(inputs, 'cad-validation.json'))
    mesh = _npz(_file(inputs, 'original-mesh-arrays.npz', 128*2**20),
                byte_limit=128*2**20, max_members=8, checkpoint=check)
    corrected = bias.read_refined_reduction(scene, descriptor, mesh, cad, contract,
        root/'correction/operation-001', memory_budget_bytes=memory_budget_bytes, checkpoint=check)
    reduction = corrected['reduction']
    check()
    dc_root, ac_root = root/'native-dc/operation-001', root/'native-ac/operation-001'
    saved = _json(dc_root, 'native-point.json', 2**20)
    point, relocation = _relocate_point(saved, dc_root/'native')
    dc_proof = _native_provenance(dc_root, scene, point['solver'], ac=False, checkpoint=check)
    observed = bias.readback_native_point(scene, reduction, dc_root/'native',
        solver_receipt=point['solver'], checkpoint=check)
    if observed != point:
        raise ValueError('Original native point differs from replayed raw observations')
    bias.validate_native_point(scene, reduction, observed)
    summary = yaml_io.read_yaml(_file(ac_root, 'native/summary.yaml', 2**20))
    if (summary.get('schema') != 'metahz.rfic60-native-device-characterization/1' or
            summary.get('candidate_id') != scene['candidate_id'] or summary.get('source_columns') != 18 or
            summary.get('frequency_count') != 5 or summary.get('physical_search_eligible') is not False or
            summary.get('physical_amplifier_result') is not False or summary.get('source_dc') != saved):
        raise ValueError('Original complete characterization summary/DC binding required')
    frequencies = np.array([58e9, 59e9, 60e9, 61e9, 62e9])
    if summary['frequencies_hz'] != frequencies.tolist():
        raise ValueError('Fixed five-frequency optimization roster required')
    ac_proof = _native_provenance(ac_root, scene, summary['solver'], ac=True, checkpoint=check)
    if set(ac_proof['model_names']) != set(dc_proof['model_names']):
        raise ValueError('DC/AC original model rosters differ')
    for name in dc_proof['model_names']:
        _equal_files(dc_root/'producer-inputs/models'/name, ac_root/'producer-inputs/models'/name, check)
    _equal_files(dc_root/'producer-inputs/ngspice_con.exe', ac_root/'producer-inputs/ngspice_con.exe', check)
    expected_raw = {'op.raw'} | {f'ac_{d["id"]}_{col}.raw' for d in scene['partition']['devices']
                                for col in range(len(native60.ORDERS[d['model']]))}
    if {p.name for p in (ac_root/'native').glob('*.raw')} != expected_raw:
        raise ValueError('Every original independent native column is required')
    networks = native60.readback(scene, reduction, observed, frequencies, ac_root/'native', regular=True)
    arrays = _npz(_file(ac_root, 'native/native-networks.npz', 2**20),
                  byte_limit=2**20, max_members=32, checkpoint=check)
    keys = ('Y_S', 'voltage_basis_rms_V', 'current_basis_into_rms_A')
    expected = {'frequencies_hz': frequencies}
    for network in networks:
        expected.update({network['device_id']+'_'+key: network[key] for key in keys})
    if set(arrays) != set(expected) or any(not np.array_equal(arrays[k], v) for k, v in expected.items()):
        raise ValueError('Stored native arrays differ from original independent raw columns')
    check()
    verification = dict(schema='metahz.rfic60-portable-conditional-native-replay/1',
        candidate_id=scene['candidate_id'], conditional_member=descriptor['member'],
        elapsed_seconds=time.monotonic()-start, corrected_static=corrected['verification'],
        DC=dc_proof, AC=ac_proof, raw_directory_relocation=relocation,
        original_native_DC_replayed=True, independent_native_columns=18,
        frequencies_hz=frequencies.tolist(), all_six_devices_replayed=True,
        DC_metrics=observed['metrics'], total_supply_power_W=observed['total_supply_power_W'],
        physical_interface_qualified=False, full_layout_RF_verified=False,
        physical_amplifier_qualified=False, joint_stability_admitted=False,
        native_runs=0, factorization_runs=0, independent_replay_passed=True)
    return dict(scene=scene, descriptor=descriptor, reduction=reduction,
                DC=observed, networks=networks, verification=verification)
