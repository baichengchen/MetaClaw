"""Real generated consumers with no Desktop, profile admission or license call."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as modal,hfss60_native
from simulation.adapters.hfss_construction import canonical_design

ROOT=Path(__file__).resolve().parents[4]


@pytest.fixture(scope='module')
def consumer():
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    captured=ROOT/'tmp/modal01/case-A/bound-runtime/hfss/runner.py'
    source=captured.read_text(encoding='utf-8') if captured.is_file() else render_hfss_pyaedt_script()
    namespace={'__name__':'unexecuted_generated_consumer','__file__':str(captured)}
    exec(compile(source,namespace['__file__'],'exec'),namespace)
    return namespace


def request(design):
    stamp=datetime(2000,1,1,tzinfo=timezone.utc)
    return modal.build_request(design,created_at=stamp.isoformat(),controls=modal.controls_for_slot(design,stamp),resource_policy=modal.resource_binding())


def test_original_captured_failure_is_reproduced_by_real_consumers(consumer):
    original=ROOT/'tmp/modal01/case-A/bound-runtime/hfss/simir_input.yaml'
    if not original.is_file():pytest.skip('Retained operation is local evidence, not a portable test fixture')
    doc=yaml_io.read_yaml(original)
    result=consumer['output_lowering_validation_payload'](doc)
    assert result['valid'] is False and result['invalid_outputs'][0]['kind']=='custom'
    resource=consumer['inline_resource_policy_spec'](doc['studies'][0])
    assert resource['valid'] is False
    assert any('requested_cores' in e for e in resource['errors'])
    with pytest.raises(ValueError,match='inline resource'):
        modal.build_case('A',created_at=doc['metadata']['created_at'],resource_policy=doc['studies'][0]['solver_hints']['resource_policy'])


@pytest.mark.parametrize('design',['A','B'])
def test_corrected_producer_enters_every_pure_preflight_and_canonical_native_consumer(consumer,design,tmp_path):
    doc=yaml_io.loads(yaml_io.dumps(request(design)))
    modal.validate_input(doc)
    canonical_design.validate_design(doc,rebuild=True,family_hooks=hfss60_native.family_hooks())
    for name in ('setup_frequency_validation_payload','frequency_sweep_validation_payload',
        'port_excitation_validation_payload','geometry_lowering_validation_payload',
        'boolean_relation_validation_payload','mesh_refinement_validation_payload',
        'material_reference_validation_payload','material_definition_validation_payload',
        'source_boundary_lowering_validation_payload','output_lowering_validation_payload'):
        result=consumer[name](doc)
        assert result['valid'] is True,(name,result)
    assert consumer['setup_evidence_policy_spec'](doc['studies'][0])['valid'] is True
    assert consumer['inline_resource_policy_spec'](doc['studies'][0])['valid'] is True
    # Actual native-dispatch resource consumer, using the existing product
    # member record format. No new admission semantics are mocked as successful.
    member=tmp_path/'hfss/resource-policy.yaml';member.parent.mkdir()
    source=ROOT/'python/simulation/adapters/assets/resource-policy-v1.yaml'
    member.write_bytes(source.read_bytes());binding=modal.resource_binding()
    bound={'accepted':True,'root':str(tmp_path),'manifest_sha256':'synthetic-control-only',
        'files':{'hfss/resource-policy.yaml':{'path':str(member),
            'sha256':binding['policy_sha256'],'size_bytes':binding['policy_byte_count']}}}
    assert consumer['validate_bound_resource_policy'](doc,member,bound)['accepted'] is True
    from simulation.adapters.hfss_construction.setups import excitation_context,verify_excitation_context
    names=doc['metadata']['rfic60']['modal_calibration']['source_order']
    raw=[part for name in names for part in (name,'Lumped Port' if name=='P:1' else 'Wave Port')]
    ctx=excitation_context(doc,SimpleNamespace(**consumer))
    assert verify_excitation_context(SimpleNamespace(oboundary=SimpleNamespace(GetExcitations=lambda:raw)),ctx)['native_roster_verified']
    sources=hfss60_native.bind_sources(doc,raw)
    discrete=canonical_design.discrete_source_contract(doc['studies'][0],sources,doc)
    assert discrete['excitation_count']==len(names)
    frames={f['id']:f for f in doc['frames']}
    output=consumer['sparameter_touchstone_output_spec'](doc['studies'][0],doc['studies'][0]['outputs'][0],doc,frames,'mm')
    assert output['file_extension']=='.s'+str(len(names))+'p'
    # Exercise the declared generic export call rather than checking only its
    # plan; additional fixed family E/H exports remain separately tested.
    calls=[]
    def export(**kwargs):
        assert kwargs['renormalization'] is False and kwargs['sweep']=='Modal60'
        path=Path(kwargs['output_file']);path.write_text('synthetic consumer control, no native result')
        calls.append(kwargs);return str(path)
    assert consumer['export_sparameter_touchstone_outputs'](SimpleNamespace(export_touchstone=export),doc,doc['studies'][0],doc['studies'][0]['id'],frames,'mm',tmp_path)
    assert len(calls)==1


@pytest.mark.parametrize('field,value',[('requested_cores',8),('requested_gpus',1),('require_configuration_restoration',False)])
def test_resource_changes_are_refused_before_profile_admission(field,value):
    binding=modal.resource_binding();binding[field]=value
    with pytest.raises(ValueError,match='inline resource'):
        modal.build_case('A',created_at='2000-01-01T00:00:00+00:00',resource_policy=binding)


def test_full_network_output_cannot_be_replaced_after_closed_construction():
    doc=request('B');doc['studies'][0]['outputs'][0]['target']='S11'
    with pytest.raises(ValueError,match='fixed construction'):modal.validate_input(doc)


def test_native_mode_quantity_formatting_preserves_exact_physics_and_types():
    from simulation.adapters.hfss_construction import modal_calibration_ports as ports
    from metaclaw_solvers.rfic_inverse.hfss60_modal_calibration import expected_wave_properties
    expected=expected_wave_properties('L');actual=deepcopy(expected)
    actual['Modes']['Mode1']['IntLine']={'Start':['-0.003m','1500um','0mm'],'End':['-3mm','1.5mm','100um']}
    assert ports.properties_equal(actual,expected)
    for key,value in [('Start',['-3mm','1.5mm','0.00001mm']),('End',['-3mm','1.5mm','0.101mm'])]:
        bad=deepcopy(actual);bad['Modes']['Mode1']['IntLine'][key]=value
        assert not ports.properties_equal(bad,expected)
    bad=deepcopy(actual);bad['NumModes']=True
    assert not ports.properties_equal(bad,expected)
    bad=deepcopy(actual);bad['Faces']=[123];bad.pop('Objects')
    assert not ports.properties_equal(bad,expected)  # No unproven assignment coercion.
    for value in ('0','nanmm','1*mm','0inch'):
        with pytest.raises(ValueError):ports.quantity(value,'length')
