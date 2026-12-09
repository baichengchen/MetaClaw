"""Closed numerical variant; real generated consumers, no AEDT admission."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as modal
from metaclaw_solvers.rfic_inverse import hfss60_modal_calibration as model
from metaclaw_solvers.rfic_inverse import hfss60_native
from metaclaw_core import yaml_io

START=datetime(2026,9,27,tzinfo=timezone.utc)
PROFILE=model.ZERO_ORDER_PROFILE
HEADER="""$begin 'Header'
NumSources=4
DataFormat='BINARY'
DataPrecision='Float'
Frequency=6e+10
Source_1='Port_1__Mode_1'
Source_2='Port_1__Mode_2'
Source_3='Port_2__Mode_1'
Source_4='Port_2__Mode_2'
MixedOrder='false'
HighestOrder=1
$end 'Header'
"""


def request():
    return modal.build_request('A',created_at=START.isoformat(),
        controls=modal.minimal_controls(START,measured=True),
        resource_policy=modal.resource_binding(),numerical_profile=PROFILE)


@pytest.fixture(scope='module')
def consumer():
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    ns={'__name__':'unexecuted_generated_consumer','__file__':'generated-control.py'}
    exec(compile(render_hfss_pyaedt_script(),ns['__file__'],'exec'),ns)
    return ns


def test_physics_and_default_policy_unchanged():
    old=model.fixture('A');new=model.fixture('A',numerical_profile=PROFILE)
    assert old['setup']['basis_order']==1 and new['setup']['basis_order']==0
    changed=deepcopy(new);changed.pop('numerical_profile')
    changed['setup'].pop('material_lambda_target');changed['setup']['basis_order']=1
    assert changed==old
    assert model.validate_fixture(new)==new
    assert 'numerical_profile' not in model.field_bank_metadata(old)
    assert model.field_bank_metadata(new)['numerical_profile']==PROFILE
    assert modal.zero_order_proposal()['native_authorized'] is False


@pytest.mark.parametrize('design,profile',[('B',PROFILE),('A','anything'),('A',True)])
def test_only_closed_A_variant(design,profile):
    with pytest.raises(ValueError):model.fixture(design,numerical_profile=profile)


@pytest.mark.parametrize('change',[
    lambda d:d['metadata']['canonical_design']['request']['lowering_options'].pop('numerical_profile'),
    lambda d:d['metadata']['rfic60']['modal_calibration']['setup'].update(basis_order=False),
    lambda d:d['studies'][0]['solver_hints']['evidence_policy'].update(material_lambda_target=.05),
    lambda d:d['studies'][0]['mesh']['local_refinements'][0]['max_cell_size'].update(value=.2),
])
def test_requested_changes_refused_before_admission(change):
    doc=request();change(doc)
    with pytest.raises(ValueError):modal.validate_input(doc)


def test_every_current_generated_consumer_and_canonical_reconstruction(consumer):
    from simulation.adapters.hfss_construction import canonical_design
    from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
    doc=yaml_io.loads(yaml_io.dumps(request()))
    modal.validate_input(doc,require_native=True)
    canonical_design.validate_design(doc,rebuild=True,family_hooks=hfss60_native.family_hooks())
    assert HfssPyaedtAdapter().assess(doc).compatible
    for name in ('setup_frequency_validation_payload','frequency_sweep_validation_payload',
        'port_excitation_validation_payload','geometry_lowering_validation_payload',
        'boolean_relation_validation_payload','mesh_refinement_validation_payload',
        'material_reference_validation_payload','material_definition_validation_payload',
        'source_boundary_lowering_validation_payload','output_lowering_validation_payload'):
        result=consumer[name](doc);assert result['valid'],(name,result)
    spec=consumer['setup_evidence_policy_spec'](doc['studies'][0])
    assert spec['valid'] and spec['props']['BasisOrder']==0
    assert {k:spec['props'][k] for k in ('DoLambdaRefine','DoMaterialLambda','SetLambdaTarget','Target')}=={
        'DoLambdaRefine':True,'DoMaterialLambda':True,'SetLambdaTarget':True,'Target':.04}
    assert consumer['setup_policy_readback'](SimpleNamespace(props=spec['props']),spec)['verified']
    assert consumer['inline_resource_policy_spec'](doc['studies'][0])['valid']


@pytest.mark.parametrize('field,value',[('basis_order',False),('basis_order',1),('material_lambda_target',.1),
    ('material_lambda_target',True),('material_lambda_target',float('nan')),('maximum_passes',13),
    ('numerical_profile','external'),('current_adapter_applies_setup_policy',False)])
def test_actual_lowerer_rejects_nonclosed_policy(consumer,field,value):
    study=request()['studies'][0];study['solver_hints']['evidence_policy'][field]=value
    assert not consumer['setup_evidence_policy_spec'](study)['valid']


def test_no_generic_zero_order_or_current_driven_bypass(consumer):
    study=request()['studies'][0]
    assert not consumer['setup_evidence_policy_spec'](study,current_sheet_context=True)['valid']
    study['id']='other';assert not consumer['setup_evidence_policy_spec'](study)['valid']
    study['id']='modal60A';p=study['solver_hints']['evidence_policy']
    p.pop('numerical_profile');p.pop('material_lambda_target')
    assert not consumer['setup_evidence_policy_spec'](study)['valid']
    p['basis_order']=1;assert consumer['setup_evidence_policy_spec'](study)['valid']


@pytest.mark.parametrize('field,value',[('BasisOrder',1),('DoLambdaRefine',False),('DoMaterialLambda','true'),
    ('SetLambdaTarget',1),('Target',.05)])
def test_fresh_native_property_readback_must_match(consumer,field,value):
    spec=consumer['setup_evidence_policy_spec'](request()['studies'][0]);actual=deepcopy(spec['props']);actual[field]=value
    with pytest.raises(RuntimeError):consumer['setup_policy_readback'](SimpleNamespace(props=actual),spec)


@pytest.mark.parametrize('replace',[
    ('HighestOrder=1','HighestOrder=2'),('NumSources=4','NumSources=1'),
    ("DataPrecision='Float'","DataPrecision='Double'"),('Frequency=6e+10','Frequency=nan'),
    ("Source_4='Port_2__Mode_2'","Source_4='Port_2__Mode_1'"),
])
def test_actual_field_header_grammar_is_independent_and_strict(tmp_path,replace):
    project=tmp_path/'CanonicalDesign.aedt';project.write_text('synthetic owned header control')
    header=project.with_suffix('.aedtresults')/'HFSSDesign1.results/DV1/fields.evtrs';header.parent.mkdir(parents=True)
    header.write_text(HEADER)
    result=modal.read_zero_order_headers(project)
    assert result['setup_basis_order']==0 and result['native_highest_polynomial_order']==1
    assert not result['double_precision_claimed'] and not result['coherence_verified']
    header.write_text(HEADER.replace(*replace))
    with pytest.raises(ValueError):modal.read_zero_order_headers(project)


def test_original_header_remains_order_two_and_empty_variant_refused(tmp_path):
    assert modal.curl_header(HEADER.replace('HighestOrder=1','HighestOrder=2').encode())['native_rhs_count']==4
    project=tmp_path/'CanonicalDesign.aedt';project.write_text('synthetic')
    with pytest.raises(ValueError):modal.read_zero_order_headers(project)


def test_one_explicit_new_solve_uses_existing_phase_watchdog_no_B(tmp_path,monkeypatch):
    seen=[]
    def run(doc,root,**kwargs):
        modal.validate_input(doc);seen.append(doc)
        return {'success':False,'synthetic_no_native':True}
    monkeypatch.setattr(hfss60_native,'run',run)
    root=tmp_path/'issued'
    modal.run_minimal(root,runtime_descriptor={},authorized=True,measured=True,numerical_profile=PROFILE)
    assert len(seen)==1 and seen[0]['studies'][0]['solver_hints']['evidence_policy']['basis_order']==0
    intent=yaml_io.read_yaml(root/'issued-intent.yaml');receipt=yaml_io.read_yaml(root/'operation-receipt.yaml')
    assert intent['aggregate_seconds']==4200 and intent['cutoffs_seconds']==[1800,2100,3300,3900,4200]
    assert receipt['case_B_launched'] is False
    with pytest.raises(ValueError):modal.run_minimal(root,runtime_descriptor={},authorized=True,measured=True,numerical_profile=PROFILE)


def test_raw_profile_and_saved_project_independent_zero_order_binding():
    from metaclaw_solvers.rfic_inverse import hfss60_modal_receipts as r
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_modal_receipts import profile,geometry_fixture,project_bytes
    text,convergence=profile();text=text.replace('Solution Basis Order: 1','Solution Basis Order: 0')
    assert r.native_profile(text,'A',convergence,numerical_profile=PROFILE)['independent_native_rhs_per_pass']==4
    with pytest.raises(ValueError):r.native_profile(text,'A',convergence)
    _,report=geometry_fixture()
    raw=project_bytes(report).replace(b'BasisOrder=1',b'BasisOrder=0\nDoLambdaRefine=true\nDoMaterialLambda=true\nSetLambdaTarget=true\nTarget=0.040000000000000001')
    # Native textual Decimal quantities bind the exact selected value; a saved
    # binary-to-decimal expansion is not silently called exactly 0.04 here.
    with pytest.raises(ValueError):r.saved_project(raw,report,'A',numerical_profile=PROFILE)
    raw=raw.replace(b'0.040000000000000001',b'.04')
    assert r.saved_project(raw,report,'A',numerical_profile=PROFILE)
    for before,after in [(b'Target=.04',b'Target=.05'),(b'DoMaterialLambda=true',b'DoMaterialLambda=false'),
                         (b'BasisOrder=0',b'BasisOrder=1')]:
        with pytest.raises(ValueError):r.saved_project(raw.replace(before,after),report,'A',numerical_profile=PROFILE)


def test_zero_order_header_attachment_cannot_be_omitted_or_mixed():
    from metaclaw_solvers.rfic_inverse import hfss60_modal_receipts as r
    names=[f'basis_{i:02d}_points_{component}_{part}.fld' for i in range(4)
        for component in ('Ex','Ey','Ez','Hx','Hy','Hz') for part in ('real','imag')]
    names+=['quadrature.pts','modal-basis.npz','readback.yaml','restored-source.yaml',
        'native-network.s4p','zero-order-fields.yaml']
    raw={'design':'A','numerical_profile':PROFILE};record={**raw,'files':names}
    assert r.bind_native_exports(record,raw,'A')
    with pytest.raises(ValueError):r.bind_native_exports({**raw,'files':names[:-1]},raw,'A')


def test_complete_zero_order_producer_raw_codec_reader_and_no_old_profile_reuse(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_modal_minimal import prepared
    from metaclaw_solvers.rfic_inverse import hfss60_modal_results as reader,hfss60_modal_receipts as receipts
    app,_,root=prepared(tmp_path,monkeypatch);value=request()
    project=Path(app.project_file);project.parent.mkdir(parents=True,exist_ok=True)
    app.save_project(str(project))
    header=project.with_suffix('.aedtresults')/'HFSSDesign1.results/DV1/fields.evtrs'
    header.parent.mkdir(parents=True);header.write_text(HEADER)
    result=modal.export_case(app,value,output_dir=root,checkpoint=lambda:None,backend=None,byte_limit=128*2**20)
    raw=yaml_io.read_yaml(root/'readback.yaml')
    assert receipts.bind_native_exports(result,raw,'A')
    assert reader.read_network(root,'A',numerical_profile=PROFILE)['raw_network_replayed']
    basis=reader.read_exports(root,'A',numerical_profile=PROFILE)
    assert basis['numerical_profile']==PROFILE and basis['raw_replay']['scalar_files_replayed']==48
    coherent=reader.read_coherent(root,basis)
    assert coherent['field_linearity_passed'] and coherent['analytic_fields_passed']
    with pytest.raises(ValueError):reader.read_exports(root,'A')
    with pytest.raises(ValueError):reader.read_network(root,'A')
