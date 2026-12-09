"""Strict, bounded native HFSS mesh statistics readback; no solver execution.

The export reports the currently selected mesh, not adaptive-pass solved counts.
Its unitless columns require an independently observed model-unit binding. A
parsed file alone proves neither GenerateMesh, saved-mesh persistence nor an RF
solution. The owned caller supplies and verifies that lifecycle separately.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import stat

SCHEMA = 'metaclaw.rfic60-native-mesh-statistics/1'
MAXIMUM_BYTES = 16 * 2**20
MAXIMUM_PARTS = 4097
PHASES = ('initial_after_generate_mesh', 'initial_after_saved_reopen')
COLUMNS = ('Num Tets', 'Min edge length', 'Max edge length', 'RMS edge length',
           'Min tet vol', 'Max tet vol', 'Mean tet vol', 'Std Devn (vol)')
FIELDS = ('tetrahedra', 'minimum_edge_length', 'maximum_edge_length', 'rms_edge_length',
          'minimum_tetrahedron_volume', 'maximum_tetrahedron_volume',
          'mean_tetrahedron_volume', 'tetrahedron_volume_standard_deviation')
NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z')
INTEGER = re.compile(r'[1-9]\d*\Z')


def _require(value, message):
    if not value:
        raise ValueError(message)


def _identity(value):
    return (isinstance(value, str) and 0 < len(value) <= 256
            and value == value.strip() and not any(c in value for c in '\r\n|\x00'))


def _count(value):
    _require(INTEGER.fullmatch(value) is not None and len(value) <= 19,
             'Positive decimal native tetrahedron count required')
    number = int(value)
    _require(number <= 2**63-1, 'Native tetrahedron count exceeds bounded integer range')
    return number


def bind_conditional_mesh_roster(simir, node_object_map, native_solve_inside_names, *, model_unit):
    """Bind the policy's exact volume targets to uncached native material readback.

    This checks an already admitted SimIR, not its complete original-source
    reconstruction. The owned canonical entrypoint must still perform that gate.
    """
    from .hfss60_mesh_policy import derive_region_policy, POLICY_ID
    derived = derive_region_policy(simir)
    study = simir['studies'][0]
    _require(model_unit == simir['units']['length'] == 'um', 'Conditional native model unit differs')
    _require(study['mesh']['local_refinements'] == derived['local_refinements']
             and simir['metadata']['rfic60_conditional'].get('numerical_mesh_policy') == derived['receipt'],
             'Conditional saved region mesh policy differs from exact derivation')
    _require(isinstance(node_object_map, dict)
             and set(node_object_map) == {node['id'] for node in simir['nodes']}, 'Complete native node/object mapping required')
    mapped = []
    for row in node_object_map.values():
        _require(isinstance(row, list) and len(row) == 1 and _identity(row[0]), 'One native object per unchanged node required')
        mapped.append(row[0])
    _require(len(set(mapped)) == len(mapped), 'Native node/object mapping must be one to one')
    bodies = simir['metadata']['rfic60']['finite_volume_material_policy']['objects']
    names = [node_object_map[body['node_id']][0] for body in bodies]
    _require(type(native_solve_inside_names) in (list, tuple)
             and all(_identity(name) for name in native_solve_inside_names)
             and len(set(native_solve_inside_names)) == len(native_solve_inside_names)
             and set(native_solve_inside_names) == set(names), 'Native solve-inside volume roster differs')
    return dict(setup=study['id'], model_unit=model_unit, expected_parts=names,
                numerical_mesh_policy=POLICY_ID, exact_policy_derivation_verified=True)


def parse_mesh_stats(text, *, project, design, setup, expected_parts, model_unit,
                     observation_phase):
    """Parse the observed v242 pipe table against exact independently read names.

    ``expected_parts`` must come from the complete native solve-inside volume
    roster, including the surrounding domain and finite conductors. Source and
    PEC sheets have no tetrahedron rows. Neither a filename nor a cached wrapper
    material list is an adequate replacement for that roster/unit readback.
    """
    _require(isinstance(text, str) and 0 < len(text.encode('utf-8')) <= MAXIMUM_BYTES
             and '\x00' not in text, 'Bounded nonempty native mesh-statistics text required')
    _require(all(_identity(value) for value in (project, design, setup)),
             'Explicit exact native project/design/setup required')
    _require(type(expected_parts) in (list, tuple) and 0 < len(expected_parts) <= MAXIMUM_PARTS
             and all(_identity(value) for value in expected_parts)
             and len(set(expected_parts)) == len(expected_parts), 'Unique bounded native volume roster required')
    _require(model_unit in ('m', 'cm', 'mm', 'um', 'nm'), 'Independent native model-length unit required')
    _require(observation_phase in PHASES, 'Explicit mesh-only observation phase required')
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    _require(len(lines) >= 7 and lines[0] == 'HFSS Mesh Statistics', 'Native mesh-statistics header differs')
    for line, label, expected in zip(lines[1:4], ('Project', 'Design', 'Solution setup'), (project, design, setup)):
        _require(re.fullmatch(re.escape(label)+r':\s*'+re.escape(expected), line) is not None,
                 'Native mesh-statistics '+label+' binding differs')
    total_match = re.fullmatch(r'Total number of mesh elements:\s*([1-9]\d*)', lines[4])
    _require(total_match is not None, 'Exactly one native mesh total required')
    total = _count(total_match[1])
    header = tuple(item.strip() for item in lines[5].split('|'))
    _require(header == ('', *COLUMNS, ''), 'Native mesh-statistics columns differ')
    data = lines[6:]
    if data and data[-1] == '|':
        data = data[:-1]  # Observed v242 optional empty table terminator.
    _require(len(data) == len(expected_parts), 'Complete native volume mesh roster required')
    rows = {}
    expected_set = set(expected_parts)
    for line in data:
        values = [item.strip() for item in line.split('|')]
        _require(len(values) == len(COLUMNS)+2 and values[-1] == '', 'Native mesh row structure differs')
        name = values[0]
        _require(name in expected_set and name not in rows, 'Missing, duplicate or unexpected native mesh volume')
        count = _count(values[1])
        numbers = []
        for value in values[2:-1]:
            _require(NUMBER.fullmatch(value) is not None, 'Native mesh telemetry must be numeric')
            number = float(value)
            _require(math.isfinite(number), 'Native mesh telemetry must be finite')
            numbers.append(number)
        low, high, rms, minimum, maximum, mean, deviation = numbers
        _require(0 < low <= rms <= high, 'Native minimum/RMS/maximum edge telemetry is inconsistent')
        _require(0 < minimum <= mean <= maximum and deviation >= 0,
                 'Native minimum/mean/maximum volume telemetry is inconsistent')
        rows[name] = dict(zip(FIELDS, (count, *numbers)))
    _require(set(rows) == expected_set and sum(row['tetrahedra'] for row in rows.values()) == total,
             'Native per-volume tetrahedron sum differs from exact total')
    return dict(schema=SCHEMA, project=project, design=design, setup=setup,
                model_length_unit=model_unit, volume_unit=model_unit+'^3',
                observation_phase=observation_phase, count_semantics='current_native_mesh_inventory',
                total_tetrahedra=total, part_count=len(rows), parts=rows,
                structural_validation_passed=True, native_generation_verified=False,
                saved_mesh_persistence_verified=False, adaptive_pass_history=None,
                network_solution_verified=False, convergence_verified=False,
                physical_qualification=False, production_admission=False)


def read_mesh_stats(path, **bindings):
    """Read one regular non-reparse export within the fixed evidence ceiling."""
    path = Path(path)
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)
             and not (getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
             and 0 < info.st_size <= MAXIMUM_BYTES, 'Bounded regular native mesh export required')
    with path.open('rb') as stream:
        raw = stream.read(MAXIMUM_BYTES+1)
    _require(len(raw) == info.st_size, 'Native mesh export changed while read or exceeded byte ceiling')
    return parse_mesh_stats(raw.decode('utf-8-sig'), **bindings)


def compare_saved_mesh_stats(before, after):
    """Require unchanged complete inventory on a separate post-save reopen.

    The caller must prove the fresh reopen and ownership; this pure comparison
    cannot authenticate when/how the two native exports were obtained.
    """
    _require(before.get('schema') == after.get('schema') == SCHEMA
             and before.get('structural_validation_passed') is True
             and after.get('structural_validation_passed') is True
             and before.get('observation_phase') == PHASES[0]
             and after.get('observation_phase') == PHASES[1], 'Separate parsed generation/reopen exports required')
    keys = ('project', 'design', 'setup', 'model_length_unit', 'volume_unit',
            'count_semantics', 'total_tetrahedra', 'part_count', 'parts')
    _require(all(before[key] == after[key] for key in keys), 'Saved/reopened native mesh inventory changed')
    return dict(schema='metaclaw.rfic60-saved-mesh-inventory-comparison/1',
                saved_inventory_equal=True, total_tetrahedra=after['total_tetrahedra'],
                part_count=after['part_count'], owned_reopen_verified=False,
                adaptive_pass_history=None, network_solution_verified=False,
                physical_qualification=False, production_admission=False)
