"""Read original physical60 artifacts without dispatch or caller-label promotion.

Execution receipts, numerical checks and physical qualification are separate.
The conditional metal-only DC fixture never becomes a qualified substrate model
because its original raw data can be reproduced.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path, PurePosixPath
import math
import os
import re
import time

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw
from metaclaw_solvers.rfic_amplifier import source_model
from . import dc60, native60
from .technology60 import validate_operating_point
from .coupling import measured_network

SCHEMA = 'metahz.rfic60-original-native-import/1'


def _file(root, name, *, maximum_bytes=256 * 1024**2):
    base = Path(root).resolve(strict=True)
    path = (base / name).resolve(strict=True)
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError('Retained evidence must stay inside its explicit run directory')
    if path.stat().st_size > maximum_bytes:
        raise MemoryError('Retained artifact exceeds its reader byte limit')
    return path


def _raw(root, name, *, plot, points=None):
    path = _file(root, name)
    text = path.read_text(encoding='ascii')
    try:
        header, _ = text.split('Values:\n', 1)
        metadata, variables = header.split('Variables:\n', 1)
        fields = dict(line.split(':', 1) for line in metadata.splitlines() if ':' in line)
        names = [line.split()[1] for line in variables.splitlines() if line.strip()]
        count = int(fields['No. Points'])
        valid = (fields['Plotname'].strip() == plot and count > 0
                 and len(names) == len(set(names)) == int(fields['No. Variables'])
                 and (points is None or count == points))
    except (ValueError, KeyError, IndexError) as exc:
        raise ValueError('Malformed original native raw header') from exc
    if not valid:
        raise ValueError('Native plot, point count or distinct variable roster differs')
    data = parse_raw(path)
    if (set(data) != set(names) or any(np.asarray(value).shape != (count,)
            or not np.isfinite(value).all() for value in data.values())):
        raise ValueError('Incomplete or nonfinite original native raw arrays')
    return data


def _receipt(root, *, case, solver):
    receipt = yaml_io.read_yaml(_file(root, 'native-receipt.yaml'))
    if (receipt.get('case') != case or receipt.get('engine') != 'ngspice'
            or receipt.get('status') != 'process_completed' or type(receipt.get('exit_code')) is not int
            or receipt['exit_code'] != 0 or not re.match(r'^ngspice-47(?:\b|$)', str(receipt.get('engine_version', '')))
            or solver.get('native_executed') is not True or solver.get('engine') != 'ngspice'
            or solver.get('receipt_id') != receipt.get('id')
            or solver.get('version') != receipt.get('engine_version')
            or not isinstance(receipt.get('id'), str) or not receipt['id']
            or not receipt.get('started_at') or not receipt.get('finished_at')):
        raise ValueError('Exact completed ngspice47 execution receipt required')
    log = _file(root, 'native.log', maximum_bytes=32 * 1024**2).read_text(encoding='utf-8')
    if 'ngspice-47 done' not in log.lower():
        raise ValueError('Original native log lacks ngspice47 completion')
    return receipt


def _models(root):
    """Compare the actual libraries with the existing pinned local source bundle.

    This is model-input binding, not a new checksum or dependency qualification.
    No library is executed, installed, or imported by this reader.
    """
    paths = list(source_model.admitted_models())
    bundle = Path(os.environ.get('METACLAW_RFIC_INVERSE_DEPENDENCIES',
                                'D:/MetaClaw/Dependencies/rfic-inverse')) / 'ihp-20260921/ngspice'
    paths.extend(p for p in bundle.iterdir() if p.is_file() and p.suffix in ('.lib', '.osdi'))
    expected = {}
    for path in paths:
        if path.name in expected and path.read_bytes() != expected[path.name].read_bytes():
            raise ValueError('Pinned active and passive bundles contain conflicting model files')
        expected[path.name] = path
    required = {'cornerHBT.lib', 'sg13g2_hbt_mod.lib', 'cornerRES.lib',
                'resistors_mod.lib', 'cornerCAP.lib', 'capacitors_mod.lib', 'r3_cmc.osdi'}
    if not required.issubset(expected):
        raise ValueError('Complete admitted active/passive model sources are unavailable')
    for name, original in expected.items():
        if _file(root, 'models/' + name).read_bytes() != original.read_bytes():
            raise ValueError('Retained native model differs from the pinned source: ' + name)
    return sorted(expected)


def _close(actual, expected, name, *, atol=1e-12, rtol=1e-10):
    try:
        a, b = np.asarray(actual), np.asarray(expected)
        valid = (a.dtype.kind in 'fci' and b.dtype.kind in 'fci'
                 and a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                 and np.allclose(a, b, atol=atol, rtol=rtol))
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(name + ' differs from original native data')


def _dc_observations(scene, reduction, data):
    def scalar(key):
        value = np.asarray(data[key.lower()])
        if value.shape != (1,) or not np.isfinite(value).all() or value[0].imag != 0:
            raise ValueError('Exactly one finite real DC observation required')
        return float(value[0].real)

    nodes = set(reduction['terminals']) | {node for device in scene['partition']['devices']
                                         for node in device['terminals'].values()}
    potentials = {node: scalar(f'v({node})') for node in nodes}
    kcl = {node: 0. for node in nodes}
    separated = reduction.get('schema') == 'metahz.rfic60-separated-bulk-reduction/1'
    metal_power, bulk_power, compact_power, load_power = 0., 0., 0., 0.
    branches = ([(name, b) for name in ('metal', 'bulk') for b in reduction[name]['dc_branches']]
                if separated else [('metal', b) for b in reduction['dc_branches']])
    for component, branch in branches:
        p, n = branch['p'], branch['n']
        voltage = potentials[p] - potentials[n]
        current = voltage / branch['value']
        kcl[p] += current; kcl[n] -= current
        if component == 'bulk': bulk_power += voltage * current
        else: metal_power += voltage * current
    devices = {}
    for device in scene['partition']['devices']:
        identifier, terms = device['id'], device['terminals']
        currents = {t: scalar(f'i(vs_{identifier}_{t})') for t in terms}
        for terminal, node in terms.items():
            _close(scalar(f'v(I_{identifier}_{terminal})'), potentials[node], 'Zero-volt compact sensor')
            kcl[node] += currents[terminal]
            compact_power += potentials[node] * currents[terminal]
        if abs(sum(currents.values())) > 1e-10:
            raise ValueError('Original native compact terminal KCL exceeds 1e-10 A')
        devices[identifier] = dict(terminal_voltages_V={t: potentials[n] for t,n in terms.items()},
            terminal_currents_into_A=currents,
            temperature_C=27. + scalar('v(xq1.t)') if identifier == 'Q1' else 27.)
    supplies = {}
    total_power = 0.
    ports = {p['id']:p for p in scene['ports']} if separated else {}
    for node, field in (('VCC', 'collector_supply_V'), ('VBIAS', 'base_bias_supply_V')):
        p, n = ((ports[node]['positive_node'], ports[node]['negative_node'])
                if separated else (node, 'RETURN_PAD'))
        v = potentials[p] - potentials[n]
        _close(v, scene['bias'][field], 'Supply voltage')
        i = scalar('i(v'+node+')')
        supplies[node] = dict(voltage_V=v, current_into_source_A=i)
        if separated: supplies[node].update(positive_node=p, negative_node=n)
        kcl[p] += i; kcl[n] -= i
        total_power -= v*i
    for node in ('RF_IN', 'RF_OUT'):
        p, n = ((ports[node]['positive_node'], ports[node]['negative_node'])
                if separated else (node, 'RETURN_PAD'))
        voltage = potentials[p] - potentials[n]
        current = voltage / 50.
        kcl[p] += current; kcl[n] -= current
        load_power += voltage * current
    kcl['RETURN_PAD'] += scalar('i(vreturn)')
    _close(potentials['RETURN_PAD'], 0., 'Native gauge voltage')
    if max(abs(x) for x in kcl.values()) > 1e-10:
        raise ValueError('Original complete physical DC network KCL exceeds 1e-10 A')
    if not math.isfinite(total_power) or total_power < 0:
        raise ValueError('Actual quiescent supplied power must be finite and nonnegative')
    _close(total_power, metal_power+bulk_power+compact_power+load_power, 'DC power balance', rtol=1e-8)
    q = devices['Q1']; v = q['terminal_voltages_V']
    nx = next(d['parameters']['Nx'] for d in scene['partition']['devices'] if d['id']=='Q1')
    operating = validate_operating_point(dict(vbe_V=v['B']-v['E'], vce_V=v['C']-v['E'],
        collector_current_A=q['terminal_currents_into_A']['C'], temperature_C=q['temperature_C']), nx=nx)
    result = dict(node_voltages_V=potentials, devices=devices, supplies=supplies,
        total_supply_power_W=total_power, operating_point=operating,
        node_KCL_residual_A=kcl, maximum_node_KCL_residual_A=max(abs(x) for x in kcl.values()),
        power_W=dict(supplied=total_power, metal=metal_power, compact=compact_power, loads=load_power))
    if separated:
        result['power_W']['exterior_bulk'] = bulk_power
        result['gauge_reference'] = dict(node='RETURN_PAD', voltage_V=potentials['RETURN_PAD'],
                                         current_A=scalar('i(vreturn)'))
    return result


def _compare_observation_tree(reported, observed, name):
    """Exact structural roster plus tolerant finite numerical readback."""
    if isinstance(observed, dict):
        if not isinstance(reported, dict) or set(reported) != set(observed):
            raise ValueError(name + ' has an incomplete or foreign observation roster')
        for key, value in observed.items():
            _compare_observation_tree(reported[key], value, name + '.' + key)
    elif isinstance(observed, str):
        if reported != observed:
            raise ValueError(name + ' changes the physical terminal identity')
    else:
        _close(reported, observed, name)


def read_separated_dc(scene, reduction, run_dir):
    """Replay independent bulk/metal DC components and every original current.

    This explicit revision cannot reinterpret the historical common-bulk fixture.
    Neither numerical reproducibility nor a native receipt qualifies its finite
    compact/exterior interface or spatial refinement.
    """
    from . import dc_interface60
    root = Path(run_dir)
    expected_deck = dc_interface60.compile_dc_deck(scene, reduction)
    if _file(root, 'circuit.cir').read_text(encoding='ascii') != expected_deck:
        raise ValueError('Retained separated-bulk DC deck differs from exact physical inputs')
    reported = yaml_io.read_yaml(_file(root, 'result.yaml'), max_bytes=32 * 1024**2)
    dc_interface60.validate_native_point(scene, reduction, reported)
    if (reported.get('physical_eligibility') is not False
            or reported.get('native_evidence_verified') is not False
            or reported.get('native_model_statements_unchanged') is not True):
        raise ValueError('Native diagnostic record cannot promote physical qualification')
    receipt = _receipt(root, case='physical60_separated_bulk_DC', solver=reported.get('solver', {}))
    models = _models(root)
    observed = _dc_observations(scene, reduction, _raw(root, 'op.raw', plot='Operating Point', points=1))
    for key in ('node_voltages_V', 'devices', 'supplies', 'operating_point',
                'gauge_reference', 'total_supply_power_W'):
        _compare_observation_tree(reported.get(key), observed[key], 'Separated DC ' + key)
    return dict(schema=SCHEMA, scope='separated_bulk_and_metal_dc', receipt_id=receipt['id'],
                raw_data_reproduced=True, model_sources_reproduced=models,
                physical_eligibility=False, external_substrate_qualified=False,
                observed=observed, original_result=deepcopy(reported))


def read_dc(scene, reduction, run_dir):
    """Recompute the conditional native DC result; grant no substrate/RF claim."""
    if reduction.get('schema') == 'metahz.rfic60-separated-bulk-reduction/1':
        return read_separated_dc(scene, reduction, run_dir)
    expected_deck = dc60.compile_dc_deck(scene, reduction)
    root = Path(run_dir)
    if _file(root, 'circuit.cir').read_text(encoding='ascii') != expected_deck:
        raise ValueError('Retained DC deck differs from candidate geometry and unchanged models')
    reported = yaml_io.read_yaml(_file(root, 'result.yaml'))
    if (reported.get('schema') != 'metahz.rfic60-conditional-physical-dc/1'
            or reported.get('candidate_id') != scene['candidate_id']
            or reported.get('geometry_input') != reduction['geometry_input']
            or reported.get('parameters') != scene['parameters'] or reported.get('bias') != scene['bias']):
        raise ValueError('Retained DC result belongs to a different physical candidate')
    receipt = _receipt(root, case='physical60_candidate_DC', solver=reported.get('solver', {}))
    models = _models(root)
    observed = _dc_observations(scene, reduction, _raw(root, 'op.raw', plot='Operating Point', points=1))
    for key in ('node_voltages_V', 'supplies', 'operating_point'):
        if set(reported.get(key, {})) != set(observed[key]):
            raise ValueError('Original native DC report has an incomplete ' + key)
        for name, value in observed[key].items():
            if isinstance(value, dict):
                if set(reported[key][name]) != set(value):
                    raise ValueError('Original native supply report is incomplete')
                for item, number in value.items(): _close(reported[key][name][item], number, key)
            else: _close(reported[key][name], value, key)
    if set(reported.get('devices', {})) != set(observed['devices']):
        raise ValueError('Original native device report is incomplete')
    for identifier, device in observed['devices'].items():
        for key, value in device.items():
            if isinstance(value, dict):
                if set(reported['devices'][identifier].get(key, {})) != set(value):
                    raise ValueError('Original native device terminal report is incomplete')
                for name, number in value.items(): _close(reported['devices'][identifier][key][name], number, key)
            else: _close(reported['devices'][identifier].get(key), value, key)
    _close(reported.get('total_supply_power_W'), observed['total_supply_power_W'], 'Reported DC power')
    if reported.get('operating_point_violations') != []:
        raise ValueError('Original native DC report has device-limit violations')
    return dict(schema=SCHEMA, scope='conditional_metal_dc', receipt_id=receipt['id'],
        raw_data_reproduced=True, model_sources_reproduced=models,
        physical_eligibility=False, external_substrate_qualified=False,
        observed=observed, original_result=deepcopy(reported))


def read_compacts(scene, reduction, dc_run_dir, frequencies_hz, run_dir):
    """Recover actual full device matrices from independently driven native columns."""
    # Public admission takes raw artifact locations, never a caller-created
    # "verified" dictionary. Recompute DC before reading the linearization.
    dc_import = read_dc(scene, reduction, dc_run_dir)
    dc = dc_import['original_result']
    root = Path(run_dir)
    summary = yaml_io.read_yaml(_file(root, 'summary.yaml'))
    if summary.get('source_dc') != dc or summary.get('candidate_id') != scene['candidate_id']:
        raise ValueError('Native linearization is not bound to this actual DC result')
    _close(summary.get('frequencies_hz'), frequencies_hz, 'Native frequency roster', atol=0, rtol=0)
    receipt = _receipt(root, case='physical60_all_native_compacts_at_actual_DC', solver=summary.get('solver', {}))
    models = _models(root)
    _, regular = native60.compile_deck(scene, reduction, dc, frequencies_hz)
    _raw(root, 'op.raw', plot='Operating Point', points=1)
    count = 0
    for device in scene['partition']['devices']:
        for column in range(len(native60.ORDERS[device['model']])):
            names = [f'ac_{device["id"]}_{column}.raw'] if regular else [
                f'ac_{device["id"]}_{column}_{i}.raw' for i in range(len(frequencies_hz))]
            for name in names:
                _raw(root, name, plot='AC Analysis', points=len(frequencies_hz) if regular else 1)
            count += 1
    if summary.get('source_columns') != count or summary.get('frequency_count') != len(frequencies_hz):
        raise ValueError('Native linearization source or frequency coverage differs')
    responses = native60.readback(scene, reduction, dc, frequencies_hz, root, regular=regular)
    for response in responses:
        response.update(model_unchanged=True, source_receipt_id=receipt['id'])
    return dict(schema=SCHEMA, scope='native_compact_linearizations', receipt_id=receipt['id'],
        source_dc_receipt_id=dc_import['receipt_id'],
        raw_data_reproduced=True, model_sources_reproduced=models, responses=responses,
        physical_eligibility=False, external_substrate_qualified=False)


def _recovered_full_state_stages(root, recovered_dir, *, source_count):
    """Admit only the observed duplicate-key emitter defect, preserving raw log.

    Recovery is explicit and byte-for-byte reproducible. Numeric content,
    ordinary events, ordering and failures cannot be changed by the supplied
    derived file. Strict YAML parsing still applies to every recovered event.
    """
    from metaclaw_solvers.pngf_reference import preparation_records
    raw = _file(root, 'matrices/stages.yaml',maximum_bytes=16*1024**2).read_bytes()
    documents = raw.split(b'---\n')
    repaired, changes = [], 0
    for document in documents:
        if b'stage: "full_state_output"\n' in document:
            needle = b'  schema: metaclaw.pngf-native-full-state/1\n'
            if document.count(needle) != 1:
                raise ValueError('Historical full-state emitter defect differs from reviewed recovery')
            head, tail = document.split(needle)
            if tail.count(b'  frequency_sequence: 1\n') != 1:
                raise ValueError('Historical repeated frequency sequence differs')
            document = head + b'  artifact_schema: metaclaw.pngf-native-full-state/1\n' + tail.replace(
                b'  frequency_sequence: 1\n', b'  artifact_frequency_sequence: 1\n', 1)
            changes += 1
        repaired.append(document)
    if changes != source_count:
        raise ValueError('Historical recovery must cover exactly one event per original source')
    derived = _file(recovered_dir, 'stages.yaml',maximum_bytes=16*1024**2)
    # Windows text-mode recovery scripts may use CRLF; this is the sole
    # permitted transport difference in the derived file.
    if derived.read_bytes().replace(b'\r\n',b'\n') != b'---\n'.join(repaired):
        raise ValueError('Derived log changes content beyond the two reviewed duplicate keys')
    return list(preparation_records.stage_records(derived.parent))


def _relocate_pngf_stage_paths(rows, process, root, frequency_hz):
    """Bind downloaded records to their original command before local readback."""
    command = process.get('command', [])
    if (not isinstance(command,list) or not command or any(not isinstance(x,str) for x in command)
            or command.count('--output-dir') != 1 or command.count('--stage-log') != 1):
        raise ValueError('Original native command must bind one output directory and stage log')
    try:
        original = PurePosixPath(command[command.index('--output-dir')+1])
        stage = PurePosixPath(command[command.index('--stage-log')+1])
    except IndexError as exc:
        raise ValueError('Incomplete original native output command') from exc
    if (not original.is_absolute() or '..' in original.parts or original.name!='matrices'
            or stage != original/'stages.yaml'
            or PurePosixPath(command[0]) != original.parent/'build/preparation-worker'):
        raise ValueError('Original native output/worker locations do not share the retained run')
    relocated = deepcopy(rows)
    expected_name = f'G-{frequency_hz/1e6:g}MHz.bin'
    for record in relocated:
        if record.get('stage')=='matrix_output':
            detail = record['detail']
            if detail.get('path') != str(original/expected_name):
                raise ValueError('Native matrix log points outside its exact process output')
            detail['path'] = str((root/'matrices'/expected_name).resolve())
    return relocated


def read_pngf_columns(scene, *, policy, frequency_hz, run_dir,
                      memory_budget_bytes, timeout_seconds=240, recovered_stage_dir=None):
    """Recompute original Maxwell residuals and port projections from full states.

    This accepts no declared residual or response in place of the original
    operator, source and both state components. Field/boundary calibration and
    mesh convergence are additional evidence, not implied by this numerical read.
    """
    from metaclaw_solvers.pngf_reference import preparation_pipeline, preparation_records, rfic_contract
    from . import pngf60, maxwell_solve

    if (type(memory_budget_bytes) is not int or memory_budget_bytes < 1
            or type(timeout_seconds) not in (int,float) or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 1800):
        raise ValueError('Finite positive reader memory and time limits required')
    deadline = time.monotonic() + timeout_seconds
    def checkpoint():
        if time.monotonic() > deadline:
            raise TimeoutError('Original Maxwell evidence read exceeded its declared deadline')
    root = Path(run_dir).resolve(strict=True)
    contract = yaml_io.read_yaml(_file(root,'contract.yaml'),max_bytes=32*1024**2)
    rfic_contract.validate_contract(contract)
    lowered = pngf60.lower_scene(scene, policy=policy, frequency_hz=frequency_hz)
    if contract['scene'] != lowered['scene'] or contract.get('projections') != lowered['projections']:
        raise ValueError('Native geometry/material/port lowering differs from the exact canonical candidate')
    count = len(scene['ports'])
    if (contract.get('factor_source_count') != count or contract.get('streamed_update_count',0) != 0
            or contract['matrix_dimension'] != count):
        raise ValueError('Complete unstreamed physical port-column basis required by this reader')
    process = preparation_records.read_process(root/'matrices')
    if process.get('exit_code') != 0 or process.get('process_completed') is not True or process.get('timed_out') is not False:
        raise ValueError('Native PNGF process did not complete successfully')
    build = preparation_records.read_build(root/'build')
    if build.get('contract') != contract:
        raise ValueError('Native build and retained physical contract differ')
    if recovered_stage_dir is None:
        rows = list(preparation_records.stage_records(root/'matrices'))
    else:
        rows = _recovered_full_state_stages(root,recovered_stage_dir,source_count=count)
    rows = _relocate_pngf_stage_paths(rows,process,root,frequency_hz)
    preparation_pipeline._completed_outputs_from_stages(root/'build',root/'matrices',[frequency_hz],rows,
        assembly_only=False,export_input=True,retain_state_budget_bytes=memory_budget_bytes)
    checkpoint()
    stem = f'G-{frequency_hz/1e6:g}MHz'
    operator_path = _file(root,'matrices/'+stem+'.apf',maximum_bytes=memory_budget_bytes)
    operator = maxwell_solve.read_native_operator(operator_path,source_count=count,
                                                 memory_budget_bytes=memory_budget_bytes)
    n, augmented = operator['native_unknowns'], operator['native_augmented_unknowns']
    if n != contract['grid']['maxwell_unknowns']:
        raise ValueError('Original native operator dimension differs from physical lowering')
    # Reserve mapping, sparse slices, three vectors and residual workspace.
    if 4*operator_path.stat().st_size + n*320 > memory_budget_bytes:
        raise MemoryError('Original Maxwell evidence arrays exceed the reader memory budget')
    raw_g_path = _file(root,'matrices/'+stem+'.bin',maximum_bytes=16*count*count)
    if raw_g_path.stat().st_size != 16*count*count:
        raise ValueError('Complete original complex port matrix is required')
    raw_g = np.fromfile(raw_g_path,dtype='<c16').reshape((count,count),order='F')
    projected = np.empty_like(raw_g)
    residuals = []
    for column in range(count):
        checkpoint()
        prefix = f'matrices/states/column-1-{column}'
        metadata = yaml_io.read_yaml(_file(root,prefix+'.yaml'))
        expected = dict(schema='metaclaw.pngf-native-full-state/1', frequency_sequence=1,
            column=column, column_kind='port', augmented_unknowns=augmented, interior_unknowns=n,
            schur_dimension=count, source_port_column=column, state_representation='complex128_high_plus_low',
            state_low_required=True, vector_dtype='complex128_little_endian', residual_tolerance=1e-10)
        if any(metadata.get(key)!=value for key,value in expected.items()):
            raise ValueError('Native original-state identity, complete basis or precision representation differs')
        arrays = []
        for suffix, key in (('.state-high.bin','state_high_file'),('.state-low.bin','state_low_file'),('.rhs.bin','source_file')):
            name = prefix+suffix
            if metadata.get(key) != Path(name).name:
                raise ValueError('Native state metadata redirects an original vector')
            path = _file(root,name,maximum_bytes=16*augmented)
            if path.stat().st_size != 16*augmented:
                raise ValueError('Original complete high/low/source vector is missing or truncated')
            value = np.memmap(path,dtype='<c16',mode='r')
            if not np.isfinite(value).all() or np.any(value[n:] != 0):
                raise ValueError('Original vector is nonfinite or changes the zero Schur boundary')
            arrays.append(value[:n,None])
        high,low,source = arrays
        expected_source = operator['sources'][:,column].toarray()
        if not np.array_equal(source,expected_source):
            raise ValueError('Retained impressed source differs from the original native operator')
        _, error = maxwell_solve.original_residual(operator['operator'],high,source,state_low=low,
                                                   checkpoint=checkpoint)
        if error[0] > 1e-10:
            raise ValueError('Independently recomputed original Maxwell residual exceeds 1e-10')
        residuals.append(float(error[0]))
        projected[:,column] = maxwell_solve.project_twofold(operator['observations'],high,low,
                                                           checkpoint=checkpoint)[:,0]
    _close(raw_g,projected,'Original native port projection',atol=1e-12,rtol=1e-10)
    refs = [p['reference_ohm'] for p in scene['ports']]
    current = np.eye(count,dtype=complex)[None]
    network = measured_network(projected[None],current,refs)
    sigma = float(np.linalg.svd(network['S'],compute_uv=False).max())
    if sigma > 1+1e-8:
        raise ValueError('Raw passive network violates the fixed passivity bound')
    checkpoint()
    return dict(schema=SCHEMA,scope='original_Maxwell_columns',candidate_id=scene['candidate_id'],
        frequency_hz=float(frequency_hz),port_ids=[p['id'] for p in scene['ports']],
        reference_ohm=refs,original_equation_residual=np.asarray(residuals),
        voltage_basis_rms_V=projected[None],current_basis_into_rms_A=current,S=network['S'],
        source_basis_condition=network['condition'],raw_data_reproduced=True,
        historical_stage_keys_recovered=recovered_stage_dir is not None,
        passive_sigma_max=sigma,physical_eligibility=False,mesh_convergence_verified=False,
        physical_source_normalization_verified=False,field_power_balance_verified=False,
        scope_note='Actual original operator and complete high/low source states replayed; physical interface and field/convergence gates remain separate.')
