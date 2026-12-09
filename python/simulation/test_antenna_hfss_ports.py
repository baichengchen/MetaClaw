"""No-launch regression tests for the antenna-only native port guard."""
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import antenna_ports as ports

CONTINUATION_PHASES = (
    'continuation_original_readback', 'continuation_before_analyze', 'continuation_after_analyze',
)


def block(name, lines):
    return "$begin '" + name + "'\n" + lines + "\n$end '" + name + "'"


@pytest.fixture
def case(tmp_path):
    def position(edge, z):
        return block('GeometryPosition', f"IsAttachedToEntity=true\nhasXYZ=true\nPositionType='EdgeCenter'\nEntityID={edge}\nXPosition='0'\nYPosition='-2.5'\nZPosition='{z}'")
    mode = block('Mode1', "ModeNum=1\nUseIntLine=true\nCharImp='Zpi'\nRenormImp='50ohm'\n" +
                 block('IntLine', position(11, .5) + '\n' + position(12, 0)))
    port = block('P1', "BoundType='Lumped Port'\nLumpedPortType='Modal'\nObjects(10)\nDoDeembed=false\nImpedance='50ohm'\n" + block('Modes', mode))
    raw = block('AnsoftProject', block('HFSSModel', "Name='HFSSDesign1'\n" + block('BoundarySetup', block('Boundaries', port))))
    path = tmp_path/'case.aedt'
    path.write_text(raw)
    flags = {'Deembed': False, 'Renorm All Modes': True}
    module = SimpleNamespace(GetExcitations=lambda: ['P1:1', 'Lumped Port'], GetBoundaryAssignment=lambda _: [10])
    native = SimpleNamespace(GetPropNames=lambda: list(flags), GetPropValue=lambda key: flags[key])
    design = SimpleNamespace(GetModule=lambda _: module, GetChildObject=lambda _: native)
    def obj(name, identity, edges):
        return SimpleNamespace(name=name, id=identity, object_type='Sheet',
                               faces=[SimpleNamespace(id=identity+100)], edges=[SimpleNamespace(id=e) for e in edges])
    objects = {'port': obj('port', 10, [11, 12]), 'signal': obj('signal', 20, [21]), 'return': obj('return', 30, [31])}
    class Modeler(dict):
        model_units = 'mm'
        midpoints = {11: [0, -2.5, .5], 12: [0, -2.5, 0]}
        def get_edge_midpoint(self, edge):
            return self.midpoints[edge]
    hfss = SimpleNamespace(odesign=design, modeler=Modeler(objects))
    wave = {'impedance': {'value': 50, 'unit': 'ohm'}, 'renormalize': True, 'deembed': False,
            'signal_node': 'signal', 'reference_node': 'return',
            'integration_line': {'start': [0, -2.5, .5], 'end': [0, -2.5, 0]}}
    simir = {'metadata': {'canonical_design': {'kind': 'antenna_scene'}}, 'units': {'length': 'mm'},
             'excitations': [{'id': 'P1', 'kind': 'lumped_port', 'target_node': 'port', 'waveform': wave}]}
    return hfss, simir, {name: [name] for name in objects}, path, flags, module


@pytest.mark.parametrize('phase', ['saved_before_reopen', 'reopened_before_solve',
                                 'transition_reopened_before_solve', 'resident_after_solution_reset',
                                 'batch_reopened_after_solve', 'transition_batch_reopened_after_solve'])
def test_exact_port_uses_native_and_saved_evidence(case, phase):
    result = ports.verify(*case[:4], phase=phase)
    assert result['verified'] and result['phase'] == phase
    assert result['ordered_endpoints'][0]['native_midpoint'] == [0, -2.5, .5]
    assert result['cross_solver_port_equivalence_verified'] is False


@pytest.mark.parametrize('phase', ['batch_reopened_after_solve', 'transition_batch_reopened_after_solve'])
def test_batch_phase_still_requires_actual_native_port_flags(case, phase):
    case[4]['Renorm All Modes'] = False
    with pytest.raises(ValueError):
        ports.verify(*case[:4], phase=phase)


@pytest.mark.parametrize('phase', ['after_something', 'continuation_original',
                                 'continuation_unknown', 'continuation_after_something'])
def test_unrecognized_lifecycle_phase_remains_rejected(case, phase):
    with pytest.raises(ValueError, match='unknown lifecycle phase'):
        ports.verify(*case[:4], phase=phase)


def test_every_continuation_call_phase_passes_real_port_readback(case):
    import ast
    import inspect
    from simulation.adapters.hfss_construction import antenna_adaptive_continuation
    tree = ast.parse(inspect.getsource(antenna_adaptive_continuation))
    phases = [kw.value.value for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id == 'antenna_ports'
              and node.func.attr == 'verify'
              for kw in node.keywords if kw.arg == 'phase' and isinstance(kw.value, ast.Constant)]
    assert phases == list(CONTINUATION_PHASES)
    for phase in phases:
        # Exercise the production verifier, including saved project parsing and
        # live native getters. No replacement of antenna_ports.verify.
        result = ports.verify(*case[:4], phase=phase)
        assert result['verified'] and result['phase'] == phase
        assert result['reference_impedance_ohm'] == 50
        assert result['ordered_endpoints'][0]['contact_role'] == 'signal'


@pytest.mark.parametrize('phase', CONTINUATION_PHASES)
@pytest.mark.parametrize('fault,match', [
    ('renormalization', 'native flag differs'),
    ('sheet', 'native assignment differs'),
    ('impedance', 'saved impedance differs'),
    ('endpoint', 'ordered integration endpoint differs'),
])
def test_continuation_phase_preserves_physical_port_checks(case, phase, fault, match):
    if fault == 'renormalization':
        case[4]['Renorm All Modes'] = False
    elif fault == 'sheet':
        case[5].GetBoundaryAssignment = lambda _: [20]
    elif fault == 'impedance':
        path = case[3]
        path.write_text(path.read_text(encoding='utf-8').replace("Impedance='50ohm'", "Impedance='75ohm'"),
                        encoding='utf-8')
    else:
        case[0].modeler.midpoints = {11: [0, -2.5, 0], 12: [0, -2.5, .5]}
    with pytest.raises(ValueError, match=match):
        ports.verify(*case[:4], phase=phase)


def test_canonical_batch_call_phase_passes_real_port_readback(case):
    import ast
    import inspect
    from simulation.adapters.hfss_construction import canonical_design
    tree = ast.parse(inspect.getsource(canonical_design))
    phases = [kw.value.value for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id == 'verify_antenna_ports'
              for kw in node.keywords if kw.arg == 'phase'
              and isinstance(kw.value, ast.Constant)
              and kw.value.value == 'batch_reopened_after_solve']
    assert phases == ['batch_reopened_after_solve']
    assert ports.verify(*case[:4], phase=phases[0])['verified']


@pytest.mark.parametrize('old,new', [
    ('Objects(10)', 'Objects(20)'),
    ("Impedance='50ohm'", "Impedance='75ohm'"),
    ("RenormImp='50ohm'", "RenormImp='75ohm'"),
    ("RenormImp='50ohm'", "RenormImp='50'"),
    ('ModeNum=1', 'ModeNum=2'),
    ('UseIntLine=true', 'UseIntLine=false'),
    ("CharImp='Zpi'", "CharImp='Zpv'"),
    ('DoDeembed=false', 'DoDeembed=true'),
    ("ZPosition='0.5'", "ZPosition='0'"),
    ('EntityID=11', 'EntityID=31'),
    ("PositionType='EdgeCenter'", "PositionType='FaceCenter'"),
    ('IsAttachedToEntity=true', 'IsAttachedToEntity=false'),
    ("Name='HFSSDesign1'", "Name='Other'"),
])
def test_incorrect_or_unsupported_saved_port_rejected(case, old, new):
    path = case[3]
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        ports.verify(*case[:4], phase='reopened_before_solve')


@pytest.mark.parametrize('key,value', [('Deembed', True), ('Renorm All Modes', False), ('Renorm All Modes', 1)])
def test_native_flag_contradictions_rejected(case, key, value):
    case[4][key] = value
    with pytest.raises(ValueError):
        ports.verify(*case[:4], phase='saved_before_reopen')


def test_missing_native_renormalization_not_inferred_from_saved_impedance(case):
    del case[4]['Renorm All Modes']
    case[4]['RenormalizeAllTerminals'] = True
    with pytest.raises(ValueError, match='native flag unavailable'):
        ports.verify(*case[:4], phase='reopened_before_solve')


def test_native_midpoint_cannot_disagree_with_saved_coordinates(case):
    case[0].modeler.midpoints = {11: [0, -2.5, 0], 12: [0, -2.5, .5]}
    with pytest.raises(ValueError, match='ordered integration endpoint'):
        ports.verify(*case[:4], phase='reopened_before_solve')


@pytest.mark.parametrize('assignment', [[20], [10, 20], [True], []])
def test_native_assignment_must_be_complete_exact_sheet(case, assignment):
    case[5].GetBoundaryAssignment = lambda _: assignment
    with pytest.raises(ValueError):
        ports.verify(*case[:4], phase='saved_before_reopen')


def test_single_face_assignment_is_verified_against_same_sheet(case):
    case[5].GetBoundaryAssignment = lambda _: [110]
    assert ports.verify(*case[:4], phase='reopened_before_solve')['verified']


def test_extra_native_mode_is_rejected(case):
    case[5].GetExcitations = lambda: ['P1:1', 'Lumped Port', 'P1:2', 'Lumped Port']
    with pytest.raises(ValueError, match='one native lumped mode'):
        ports.verify(*case[:4], phase='saved_before_reopen')
