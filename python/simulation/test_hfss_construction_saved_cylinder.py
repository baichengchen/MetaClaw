"""Synthetic history checks; actual project replay is separately retained."""
import copy
import pytest
from simulation.adapters.hfss_construction.saved_cylinder import verify_cylinder_history


def block(name, assignments=None, children=None):
    return {'name': name, 'assignments': assignments or {}, 'children': children or [], 'calls': []}


def fixture(axis='Z'):
    index = 'XYZ'.index(axis)
    parameters = {'XCenter': '0mm', 'YCenter': '0mm', 'ZCenter': '0mm',
                  'WhichAxis': axis, 'Radius': '2mm', 'Height': '6mm', 'NumSides': '0'}
    parameters[axis + 'Center'] = '-(6mm)/2'
    operation = block('Operation', {'OperationType': 'Cylinder', 'ParentPartID': '15', 'ReferenceCoordSystemID': '1',
                                  'IsSuppressed': 'false'}, [block('CylinderParameters', parameters)])
    part = block('GeometryPart', children=[block('Attributes', {'Name': 'hole', 'PartCoordinateSystem': '1'}),
                                         block('Operations', children=[operation])])
    node = {'id': 'hole', 'frame': 'world', 'geometry': {'kind': 'cylinder',
            'parameters': {'axis': axis.lower(), 'radius': 2, 'height': 6}}}
    simir = {'units': {'length': 'mm'}, 'frames': [{'id': 'world', 'parent': None, 'transform':
        {'translation': [0, 0, 0], 'scale': [1, 1, 1], 'rotation': {'kind': 'euler_xyz', 'value': [0, 0, 0]}}}]}
    sizes = [3 if i == index else 2 for i in range(3)]
    initial = {'node_id': 'hole', 'object_names': ['hole'], 'readback': {'verified': True, 'bounds_checked': True,
        'model_units': 'mm', 'actual_bounds': [[-s for s in sizes], sizes]}}
    return part, node, simir, initial


@pytest.mark.parametrize('axis', ['X', 'Y', 'Z'])
def test_initial_circular_cylinder_matches_axis_and_does_not_admit_csg(axis):
    part, node, simir, initial = fixture(axis)
    result = verify_cylinder_history(part, node=node, simir=simir, initial_native=initial)
    assert result['saved_initial_cylinder_verified'] and result['axis'] == axis
    assert not result['boolean_graph_verified'] and not result['final_topology_verified']
    assert not result['training_admitted'] and not result['native_calls']


@pytest.mark.parametrize('key,value', [('NumSides', '6'), ('Radius', '2.01mm'), ('WhichAxis', 'X'),
                                      ('Height', 'h'), ('ZCenter', '-2mm')])
def test_same_bounds_cannot_camouflage_changed_saved_geometry(key, value):
    part, node, simir, initial = fixture()
    part['children'][1]['children'][0]['children'][0]['assignments'][key] = value
    with pytest.raises(ValueError):
        verify_cylinder_history(part, node=node, simir=simir, initial_native=initial)


def test_literal_translation_and_unit_conversion_bind_to_the_correct_body():
    part, node, simir, initial = fixture()
    shift = [3, 4, 5]
    simir['frames'][0]['transform']['translation'] = shift
    initial['readback']['actual_bounds'] = [[x + s for x, s in zip(point, shift)] for point in initial['readback']['actual_bounds']]
    operations = part['children'][1]['children']
    operations[0]['children'][0]['assignments']['Radius'] = '.002m'
    move = block('Operation', {'OperationType': 'Move', 'ParentPartID': '15', 'ReferenceCoordSystemID': '1',
                              'IsSuppressed': 'false'}, [block('TranslateParameters',
        {'TargetID': '15', 'TranslateVectorX': '3mm', 'TranslateVectorY': '4mm', 'TranslateVectorZ': '5mm'})])
    operations.append(move)
    result = verify_cylinder_history(part, node=node, simir=simir, initial_native=initial)
    assert list(map(float, result['bounds_model_decimal'])) == [1, 2, 2, 5, 6, 8]
    move['children'][0]['assignments']['TargetID'] = '16'
    with pytest.raises(ValueError, match='another body'):
        verify_cylinder_history(part, node=node, simir=simir, initial_native=initial)


@pytest.mark.parametrize('change', ['scale', 'rotation', 'cycle', 'suppressed', 'wrong_body', 'readback', 'post_boolean_move'])
def test_unsupported_transform_or_unverified_native_record_stays_held(change):
    part, node, simir, initial = fixture()
    operation = part['children'][1]['children'][0]
    if change == 'scale': simir['frames'][0]['transform']['scale'] = [2, 1, 1]
    if change == 'rotation': simir['frames'][0]['transform']['rotation']['value'] = [0, 0, 90]
    if change == 'cycle': simir['frames'][0]['parent'] = 'world'
    if change == 'suppressed': operation['assignments']['IsSuppressed'] = 'true'
    if change == 'wrong_body': operation['assignments']['ParentPartID'] = '-1'
    if change == 'readback': initial['readback']['verified'] = False
    if change == 'post_boolean_move':
        subtract = copy.deepcopy(operation); subtract['assignments']['OperationType'] = 'Substract'
        move = copy.deepcopy(operation); move['assignments']['OperationType'] = 'Move'
        part['children'][1]['children'].extend([subtract, move])
    with pytest.raises(ValueError):
        verify_cylinder_history(part, node=node, simir=simir, initial_native=initial)
