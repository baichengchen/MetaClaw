"""Fresh, replayable planar STEP geometry observations in a caller-owned session.

This helper neither launches AEDT nor grants project readiness. The controller
must bind process ownership, licenses, source identity, validation and save/reopen
events separately. It does not substitute a boundary proof for body registration.
"""
from copy import deepcopy
from pathlib import Path

from . import planar_native as native, planar_raw_boundary as boundary
from .units import length_units_equivalent

SCHEMA = 'metaclaw.native-planar-export-observation/1'
PHASES = ('before-save', 'after-reopen', 'final-location')
MAX_BYTES = 2 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError('Native planar export: ' + message)


def _project(path, phase):
    path = Path(path)
    require(path.is_absolute() and path.suffix.lower() == '.aedt', 'explicit absolute AEDT project path required')
    require(not path.is_symlink(), 'project cannot be a symbolic link')
    if phase != 'before-save':
        require(path.is_file(), 'reopened/final project file is absent')
    return str(path.resolve())


def _snapshot(hfss, name, expected_project, expected_design, phase):
    require(_project(hfss.project_file, phase) == expected_project, 'native project location differs')
    require(hfss.design_name == expected_design and hfss.odesign.GetDesignType() == 'HFSS',
            'native design identity differs')
    editor = hfss.modeler.oeditor
    units = editor.GetModelUnits()
    require(length_units_equivalent(units, 'mm'), 'native model must retain source millimetres')
    inventory = native._inventory(editor)
    require(0 < len(inventory) <= 20000 and inventory.get(name) == 'Sheets', 'bounded sheet inventory required')
    object_id = native._ids([editor.GetObjectIDByName(name)], 'GetObjectIDByName')[0]
    faces = native._ids(editor.GetFaceIDs(name), 'GetFaceIDs')
    require(len(faces) == 1, 'one native planar face required')
    return {'project': expected_project, 'design': expected_design, 'units': units,
            'inventory': inventory, 'object_id': object_id, 'face_ids': faces}


def _raw(path):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= MAX_BYTES,
            'bounded regular native STEP export required')
    raw = path.read_bytes()
    require(0 < len(raw) <= MAX_BYTES and raw[:128].lstrip().startswith(b'ISO-10303-21;'),
            'native export is not a bounded STEP exchange')
    return raw


def capture(hfss, plan, *, name, output_dir, phase, expected_project, expected_design):
    """Export the exact current sheet; retain failures and never overwrite evidence.

    The caller supplies a phase-specific output directory and an already owned
    PyAEDT connection. There is no attach, save, reopen, solve, setter or fallback.
    Raw native geometry is retained next to the caller's eventual receipt.
    """
    require(phase in PHASES, 'explicit lifecycle phase required')
    native._name(name); native._name(expected_design)
    # Validate the complete source plan before calling a native exporter.
    require(plan.get('model_unit') == 'mm', 'source millimetres required')
    loops = plan.get('loops')
    require(isinstance(loops, list) and 1 <= len(loops) <= 8
            and all(isinstance(loop, dict) and isinstance(loop.get('points_model_decimal'), list) for loop in loops)
            and sum(len(loop['points_model_decimal']) for loop in loops) <= 2000, 'bounded source polygon required')
    native._plan(plan)
    expected_project = _project(expected_project, phase)
    root = Path(output_dir).resolve(strict=True)
    require(root.is_dir(), 'existing caller-owned evidence directory required')
    before = _snapshot(hfss, name, expected_project, expected_design, phase)
    folder = root / 'native-planar' / phase / name
    require(folder.resolve().is_relative_to(root), 'export escapes the evidence directory')
    folder.mkdir(parents=True, exist_ok=False)
    exported = hfss.modeler.export_3d_model('native', str(folder), '.step', assignment_to_export=[name])
    require(exported is True, 'native STEP export did not return success')
    raw = _raw(folder / 'native.step')
    after = _snapshot(hfss, name, expected_project, expected_design, phase)
    require(after == before, 'native project, sheet identity or inventory changed during export')
    proof = boundary.certify(plan, raw, name=name, allow_contractions=False)
    return {'schema': SCHEMA, 'phase': phase, 'assignment': name, 'project': expected_project,
            'design': expected_design, 'source_plan': deepcopy(plan), 'native_snapshot': before,
            'export': (folder / 'native.step').relative_to(root).as_posix(), 'export_bytes': len(raw),
            'geometry': proof, 'geometry_verified': True, 'native_launch_called': False,
            'save_called': False, 'solve_called': False, 'readiness_granted': False,
            'ownership_and_validation_require_controller_evidence': True}


def replay(record, *, output_dir, plan, name, phase, expected_project, expected_design):
    """Recompute the entire geometry certificate from its retained native export.

    This proves the retained geometry observation, not a fresh native reopening.
    Process and lifecycle evidence cannot be established by this offline helper.
    """
    require(isinstance(record, dict) and set(record) == {'schema', 'phase', 'assignment', 'project', 'design',
        'source_plan', 'native_snapshot', 'export', 'export_bytes', 'geometry', 'geometry_verified',
        'native_launch_called', 'save_called', 'solve_called', 'readiness_granted',
        'ownership_and_validation_require_controller_evidence'}, 'closed observation receipt required')
    require(phase in PHASES and record['schema'] == SCHEMA and record['phase'] == phase
            and record['assignment'] == native._name(name) and record['design'] == native._name(expected_design)
            and record['project'] == _project(expected_project, phase) and record['source_plan'] == plan,
            'source, project, design or lifecycle binding differs')
    require(record['geometry_verified'] is True and record['ownership_and_validation_require_controller_evidence'] is True
            and all(record[k] is False for k in ('native_launch_called', 'save_called', 'solve_called', 'readiness_granted')),
            'geometry observation cannot grant launch, lifecycle or readiness acceptance')
    relative = Path('native-planar') / phase / name / 'native.step'
    require(record['export'] == relative.as_posix(), 'export path does not belong to this phase and sheet')
    root = Path(output_dir).resolve(strict=True); path = root / relative
    require(path.resolve() == path, 'retained export is redirected or escapes evidence directory')
    raw = _raw(path)
    require(type(record['export_bytes']) is int and len(raw) == record['export_bytes'], 'export size changed')
    snapshot = record['native_snapshot']
    require(isinstance(snapshot, dict) and set(snapshot) == {'project', 'design', 'units', 'inventory', 'object_id', 'face_ids'}
            and snapshot['project'] == record['project'] and snapshot['design'] == expected_design
            and length_units_equivalent(snapshot['units'], 'mm') and isinstance(snapshot['inventory'], dict)
            and 0 < len(snapshot['inventory']) <= 20000 and snapshot['inventory'].get(name) == 'Sheets'
            and type(snapshot['object_id']) is int and snapshot['object_id'] > 0
            and isinstance(snapshot['face_ids'], list) and len(snapshot['face_ids']) == 1
            and type(snapshot['face_ids'][0]) is int and snapshot['face_ids'][0] > 0, 'retained native identity is invalid')
    proof = boundary.certify(plan, raw, name=name, allow_contractions=False)
    require(proof == record['geometry'], 'retained geometry certificate differs from native bytes')
    return proof
