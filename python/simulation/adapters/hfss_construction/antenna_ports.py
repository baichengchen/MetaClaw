"""Saved and live readback of the canonical antenna's single modal lumped port.

Creation-time BoundaryObject.props is a PyAEDT cache, not independent evidence.
This gate reads saved AEDT bytes and fresh native assignment/flag/edge getters.
It does not create sources, modify geometry, or claim cross-solver equivalence.
"""
from __future__ import annotations

import math
from pathlib import Path

from metaclaw_core.aedt_edit.document import AedtDocument
from .retained_field_native import _boolean, _children, _direct, _number, _oo_properties
from .modal_calibration_ports import quantity


def require(ok, message):
    if not ok:
        raise ValueError("Antenna lumped-port readback: " + message)


def _same(actual, expected):
    return (isinstance(actual, (list, tuple)) and len(actual) == len(expected)
            and all(not isinstance(a, bool) and math.isfinite(float(a))
                    and abs(float(a) - float(b)) <= 1e-8 for a, b in zip(actual, expected)))


def verify(hfss, simir, node_object_map, project_path, *, phase):
    """Fail closed on missing native fields or unsupported endpoint attachments.

The line grammar is the observed v242 attached EdgeCenter serialization. Each
attachment must resolve to an actual edge of the sheet or its declared contact,
and its native midpoint must agree with both saved and ordered source endpoints.
The fixed 1e-8 model-unit tolerance covers serialization, not physics error.
"""
    require(simir['metadata']['canonical_design']['kind'] == 'antenna_scene', 'wrong design family')
    require(phase in ('saved_before_reopen', 'reopened_before_solve',
                     'transition_reopened_before_solve', 'resident_after_solution_reset',
                 'batch_reopened_after_solve', 'transition_batch_reopened_after_solve',
                 'continuation_original_readback', 'continuation_before_analyze',
                 'continuation_after_analyze'), 'unknown lifecycle phase')
    require(len(simir['excitations']) == 1, 'one excitation is required')
    source = simir['excitations'][0]
    wave = source['waveform']
    require(source['id'] == 'P1' and source['kind'] == 'lumped_port', 'wrong excitation')
    require(wave['impedance'] == {'value': 50, 'unit': 'ohm'}
            and wave['renormalize'] is True and wave['deembed'] is False
            and wave.get('modes', 1) == 1, 'source normalization contract differs')
    require(hfss.modeler.model_units == simir['units']['length'], 'model units differ')
    mapping = {}
    for role, node in (('sheet', source['target_node']), ('signal', wave['signal_node']),
                       ('reference', wave['reference_node'])):
        names = node_object_map[node]
        require(len(names) == 1, 'port contact mapping is not one native object')
        mapping[role] = hfss.modeler[names[0]]
    sheet = mapping['sheet']
    require(sheet.object_type == 'Sheet' and len(sheet.faces) == 1, 'target is not one planar sheet face')
    module = hfss.odesign.GetModule('BoundarySetup')
    registry = list(module.GetExcitations())
    require(registry in (['P1', 'Lumped Port'], ['P1:1', 'Lumped Port']), 'one native lumped mode is required')
    assigned = list(module.GetBoundaryAssignment('P1'))
    require(assigned and all(str(v).isdigit() and int(v) > 0 for v in assigned), 'invalid native assignment IDs')
    assigned = list(map(int, assigned))
    require(assigned in ([int(sheet.id)], [int(sheet.faces[0].id)]), 'native assignment differs from the exact port sheet')
    flags = _oo_properties(hfss.odesign, 'Excitations/P1')
    observed = flags.get('values', {})
    for name, expected in (('Deembed', False), ('Renorm All Modes', True)):
        require(name in observed, 'native flag unavailable: ' + name)
        require(_boolean(observed[name]) is expected, 'native flag differs: ' + name)

    raw = Path(project_path).read_bytes()
    doc = AedtDocument(raw)
    base = ('AnsoftProject', 'HFSSModel')
    require(_direct(doc.block_bytes(base)).get('Name') == 'HFSSDesign1', 'saved design identity differs')
    path = base + ('BoundarySetup', 'Boundaries', 'P1')
    props = _direct(doc.block_bytes(path))
    require(props.get('BoundType') == 'Lumped Port' and props.get('LumpedPortType') == 'Modal'
            and props.get('Objects') == [int(sheet.id)], 'saved sheet/type assignment differs')
    require(props.get('DoDeembed') == 'false', 'saved deembedding differs')
    require(quantity(props.get('Impedance'), 'impedance') == 50, 'saved impedance differs')
    modes = _children(doc, path + ('Modes',))
    require([span.name for span in modes] == ['Mode1'], 'saved mode roster differs')
    mode_path = path + ('Modes', 'Mode1')
    mode = _direct(doc.block_bytes(mode_path))
    require(mode.get('ModeNum') == '1' and mode.get('UseIntLine') == 'true'
            and mode.get('CharImp') == 'Zpi', 'saved integration mode differs')
    require(quantity(mode.get('RenormImp'), 'impedance') == 50, 'saved renormalization impedance differs')
    positions = sorted(_children(doc, mode_path + ('IntLine',)), key=lambda span: span.start)
    require(len(positions) == 2 and all(p.name == 'GeometryPosition' for p in positions), 'saved line grammar is unsupported')
    endpoints = []
    for index, span in enumerate(positions):
        props = _direct(raw[span.start:span.end])
        require(props.get('IsAttachedToEntity') == props.get('hasXYZ') == 'true'
                and props.get('PositionType') == 'EdgeCenter', 'unsupported native endpoint attachment')
        edge_id = _number(props.get('EntityID'))
        require(edge_id > 0 and edge_id.is_integer(), 'invalid attached edge ID')
        edge_id = int(edge_id)
        role = ('signal', 'reference')[index]
        allowed_edges = {int(edge.id) for obj in (sheet, mapping[role]) for edge in obj.edges}
        require(edge_id in allowed_edges, 'endpoint attached to an unrelated object')
        saved = [_number(props.get(axis + 'Position')) for axis in 'XYZ']
        wanted = wave['integration_line'][('start', 'end')[index]]
        midpoint = hfss.modeler.get_edge_midpoint(edge_id)
        require(_same(saved, wanted) and _same(midpoint, wanted), 'ordered integration endpoint differs')
        endpoints.append({'edge_id': edge_id, 'contact_role': role, 'saved_coordinates': saved,
                          'native_midpoint': list(midpoint)})
    return {'schema': 'metaclaw.hfss-antenna-port-readback/1', 'verified': True, 'phase': phase,
            'evidence': 'Saved AEDT port plus fresh native assignment, modal flags and attached edge midpoints',
            'model_unit': simir['units']['length'], 'port': 'P1', 'sheet': sheet.name,
            'native_assignment_ids': assigned, 'native_registry': registry, 'native_flags': flags,
            'mode_count': 1, 'reference_impedance_ohm': 50, 'renormalize': True, 'deembed': False,
            'ordered_endpoints': endpoints, 'absolute_coordinate_tolerance_model_units': 1e-8,
            'cross_solver_port_equivalence_verified': False}
