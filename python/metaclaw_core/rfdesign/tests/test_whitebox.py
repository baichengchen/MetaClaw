from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_core import rfdesign, yaml_io
from metaclaw_core.rfdesign.design import effective_parameters
from metaclaw_core.rfdesign.process_geometry import source_input
from metaclaw_core.rfdesign.whitebox import compile_whitebox, current, validate_whitebox
from metaclaw_core.rfdesign.whitebox_adoption import prepare_adoption, transitive_products
from metaclaw_core.rfdesign.circuit_source import inspect_circuit_source


def fixture(project=None):
    project=project or rfdesign.create_project()
    primitive=dict(id='fixture_signature',family='bipolar_transistor',origin='admitted_local_pdk',
        process_ref='declared_test_process',model_ref='test_hbt',model_terminal_order=['c','b','e','bn'],
        physical_terminal_names=['C','B','E'],pcell_ref='declared_test_pcell',
        parameter_rules={'Nx':dict(unit='1',quantity_kind='count',minimum=1,maximum=10,integer=True)},
        owned_effects=['intrinsic_device','compact_access'],domain={'scope':'software fixture only'},
        spice=dict(prefix='X',model='test_hbt',parameters={'Nx':'Nx'},value_parameter=None))
    cid='pa_ch_00'
    cell=dict(component_id=cid,family='amplifier',source_revision_id=project['revision']['design_revision_id'],
        architecture=project['architecture'],source_parameters=effective_parameters(project['design'],'master_amplifier_placeholder',cid),
        source=dict(origin='local_generated',generator_id='software_fixture',generator_version='1',recipe_id='test',recipe_version='1'),
        external_pins=[dict(name=n,role=r,net=n) for n,r in [('RF_IN','rf_input'),('RF_OUT','rf_output'),('GND','return')]],
        nets=[dict(id=n,role='internal') for n in ('RF_IN','RF_OUT','GND','BULK')],
        devices=[dict(id='Q1',primitive_id='fixture_signature',parameters={'Nx':dict(value=1,unit='1',quantity_kind='count')},
            connections={'c':'RF_OUT','b':'RF_IN','e':'GND','bn':'BULK'},layout_ref=None)],
        ownership=[],unresolved=[])
    return project,dict(cells=[cell],primitive_bindings=[primitive])


def projection(project,source):
    cid='pa_ch_00';mid='test_master'
    layer=dict(id='Metal1',z_min_m=0.,thickness_m=1e-6)
    polygon=dict(id='polygon1',source_shape_id='polygon1',source_instance_id=cid+'.Q1',layer_id='Metal1',
        outer_m=[[0.,0.],[1e-6,0.],[0.,1e-6]],holes_m=[],z_min_m=0.,thickness_m=1e-6,external_em_included=False)
    terms=[dict(id=cid+'.Q1.'+pin,polygon_um=[[0.,0.],[1.,0.],[0.,1.]],physical_layer_id='Metal1',
        circuit_binding={'pin':logical,'net':net},position_3d_m=[0.,0.,0.],contact_check='test_only')
        for pin,logical,net in [('C','c','RF_OUT'),('B','b','RF_IN'),('E','e','GND')]]
    result=dict(schema='metahz.rfic-array-process-projection/1',artifact_id='test_geometry',units='m',
        source_revision_id=project['revision']['design_revision_id'],architecture=project['architecture'],
        technology_ref='ihp_sg13g2_open_preview',source_input=source_input(project),physical_qualified=False,
        fabrication_ready=False,solver_admission='blocked',source_layers=[layer],
        masters={mid:dict(id=mid,source_component_id=cid,polygons=[polygon])},
        fit_passed=True,fit_issues=[],
        instances=[dict(component_id=cid,channel_id='ch_00',body_id='die',master_id=mid,rotation_rad=0,
            scale=1,translation_m=[0.,0.,0.],parameter_binding={'Nx':1},terminals=terms,fits_reserved_footprint=True)])
    source['cells'][0]['devices'][0]['layout_ref']=dict(master_id=mid,device_id=cid+'.Q1',parameter_binding={'Nx':1},
        terminal_map={'c':'C','b':'B','e':'E'},object_ids=['polygon1'],status='incomplete')
    source['cells'][0]['ownership']=[dict(effect_id='Q1.'+effect,owner_id='Q1',object_ids=['polygon1'],
        boundary_terminal_ids=[t['id'] for t in terms],documentation_ref='software fixture')
        for effect in ('intrinsic_device','compact_access')]
    return result


def test_one_source_emits_exact_primitive_circuit_and_stays_unqualified():
    p,s=fixture();w=compile_whitebox(p,**s)
    assert current(p,w) and validate_whitebox(p,w)==w
    c=w['components'][0]
    assert 'XQ1 RF_OUT RF_IN GND BULK test_hbt Nx=1' in c['circuit_text']
    assert c['devices'][0]['connections']['bn']=='pa_ch_00.BULK'
    assert c['extraction_partition']['device_boundaries'][0]['physical_terminal_order']==[None]*4
    assert c['extraction_partition']['device_boundaries'][0]['wave_reference_impedances_ohm'] is None
    assert not c['adoption_ready'] and not w['model_authenticity_verified']
    assert len(c['extraction_partition']['device_boundaries'][0]['missing_effect_ids'])==2


def test_candidate_geometry_needs_exact_source_and_preserves_missing_body():
    p,s=fixture();g=projection(p,s);w=compile_whitebox(p,**s,layout_projection=g)
    validate_whitebox(p,w,layout_projection=g)
    boundary=w['components'][0]['extraction_partition']['device_boundaries'][0]
    assert boundary['physical_terminal_order']==['pa_ch_00.Q1.C','pa_ch_00.Q1.B','pa_ch_00.Q1.E',None]
    assert boundary['missing_model_pins']==['bn']
    assert len(w['physical_object_sets'])==1
    wrong=deepcopy(g);wrong['source_input']['architecture']='single_die_aip'
    with pytest.raises(ValueError):compile_whitebox(p,**s,layout_projection=wrong)


def test_actual_pin_mismatch_and_parameter_mismatch_remain_blocked():
    p,s=fixture();g=projection(p,s)
    g['instances'][0]['terminals'][1]['circuit_binding']['net']='UNRELATED'
    s['cells'][0]['devices'][0]['layout_ref']['parameter_binding']['Nx']=2
    w=compile_whitebox(p,**s,layout_projection=g)
    codes={d['code'] for d in w['diagnostics']}
    assert {'PHYSICAL_CIRCUIT_TERMINAL_MISMATCH','LAYOUT_PARAMETER_BINDING_MISMATCH'}<=codes


@pytest.mark.parametrize('mutation', ['missing_pin','extra_parameter','noninteger','behavioral','duplicate_owner','unknown_owner','nested_macro','wrong_source','dummy','model_alias'])
def test_rejects_invalid_shared_contracts(mutation):
    p,s=fixture();d=s['cells'][0]['devices'][0]
    if mutation=='missing_pin':del d['connections']['bn']
    elif mutation=='extra_parameter':d['parameters']['ignored']=dict(value=1,unit='1',quantity_kind='count')
    elif mutation=='noninteger':d['parameters']['Nx']['value']=1.5
    elif mutation=='behavioral':s['primitive_bindings'][0]['spice']['prefix']='E'
    elif mutation in ('duplicate_owner','unknown_owner'):
        projection(p,s)
        if mutation=='duplicate_owner':s['cells'][0]['ownership'].append(deepcopy(s['cells'][0]['ownership'][0]))
        else:s['cells'][0]['ownership'][0]['effect_id']='Q1.hypothetical_gain'
    elif mutation=='nested_macro':d['devices']=[deepcopy(d)]
    elif mutation=='wrong_source':s['cells'][0]['source_parameters']['footprint_width']*=2
    elif mutation=='dummy':d['connections']={pin:'GND' for pin in d['connections']}
    elif mutation=='model_alias':s['primitive_bindings'][0]['spice']['model']='hidden_gain_macro'
    with pytest.raises(ValueError):compile_whitebox(p,**s)


def test_deterministic_validation_rejects_evidence_and_netlist_tamper():
    p,s=fixture();w=compile_whitebox(p,**s)
    for path,value in [('physical_qualified',True),('circuit_text','fake')]:
        bad=deepcopy(w)
        if path=='physical_qualified':bad[path]=value
        else:bad['components'][0][path]=value
        with pytest.raises(ValueError):validate_whitebox(p,bad)


def test_recursive_hierarchy_finds_hidden_behavior_and_missing_macro():
    signatures={'hbt':['c','b','e','bn']}
    valid='.subckt top IN OUT GND\nXlocal IN OUT GND child\n.ends top\n.subckt child I O R\nXq O I R R hbt Nx=1\n.ends child\n'
    result=inspect_circuit_source(valid,top='top',primitive_signatures=signatures)
    assert result['leaves'][0]['id']=='top.Xlocal.Xq'
    assert not result['model_authenticity_verified']
    cases=[valid.replace('Xq O I R R hbt Nx=1','Ehidden O R I R 100'),
           valid.replace('Xq O I R R hbt Nx=1','Xrecursive I O R child'),
           valid.replace('Xq O I R R hbt Nx=1','Xopaque I O R unknown_macro'),
           valid.replace('Nx=1','Nx={hidden_expression}')]
    for text in cases:
        with pytest.raises(ValueError,match='top.Xlocal'):inspect_circuit_source(text,top='top',primitive_signatures=signatures)
    # Internal compact-model controlled sources are outside this cell audit.
    internal=valid+'.subckt hbt c b e bn\nEphysical c e b e 1\n.ends hbt\n'
    assert len(inspect_circuit_source(internal,top='top',primitive_signatures=signatures)['leaves'])==1


def test_adoption_preparation_is_cas_transaction_and_transitive_invalidation():
    p,s=fixture();baseline=compile_whitebox(p,**s)
    tx=dict(expected_revision_id='rev_0001',idempotency_key='candidate-edit',operations=[dict(op='set_parameter',
        scope='instance',entity_id='pa_ch_00',parameter='footprint_width',value={'value':310e-6,'unit':'m'})])
    draft=rfdesign.apply_transaction(p,tx)['project'];_,changed=fixture(draft)
    changed['cells'][0]['devices'][0]['parameters']['Nx']['value']=2
    candidate=compile_whitebox(draft,**changed)
    result=prepare_adoption(p,tx,baseline=baseline,candidate=candidate)
    assert result['status']=='blocked_pending_verification' and not result['committed']
    assert 'loaded_state_solution' in result['invalidated_products']
    assert p['revision']['design_revision_id']=='rev_0001'
    assert transitive_products(['physical_model'])
    bad=deepcopy(tx);bad['expected_revision_id']='rev_9999'
    assert prepare_adoption(p,bad,baseline=baseline,candidate=candidate)['status']=='conflict'


def test_whitebox_cli_emits_reopenable_source_without_solver(tmp_path):
    from metaclaw_core.rfdesign.__main__ import main
    p,s=fixture();project=tmp_path/'project.yaml';source=tmp_path/'source.yaml';out=tmp_path/'out.yaml'
    yaml_io.write_yaml(project,p);yaml_io.write_yaml(source,s)
    assert main(['whitebox','--project',str(project),'--sources',str(source),'--out',str(out)])==0
    assert validate_whitebox(p,yaml_io.read_yaml(out))['native_jobs_launched']==0


def test_adoption_cli_preserves_source_edit_even_when_geometry_is_missing(tmp_path):
    from metaclaw_core.rfdesign.__main__ import main
    p,s=fixture();before=compile_whitebox(p,**s)
    tx=dict(expected_revision_id='rev_0001',idempotency_key='physical-edit',operations=[dict(op='set_parameter',
        scope='instance',entity_id='pa_ch_00',parameter='footprint_width',value={'value':310e-6,'unit':'m'})])
    draft=rfdesign.apply_transaction(p,tx)['project'];_,new=fixture(draft);after=compile_whitebox(draft,**new)
    paths={k:tmp_path/(k+'.yaml') for k in ('project','request','baseline','candidate','out')}
    for key,value in [('project',p),('request',tx),('baseline',before),('candidate',after)]:yaml_io.write_yaml(paths[key],value)
    args=['whitebox-adoption']
    for key,path in paths.items():args.extend(['--'+key,str(path)])
    assert main(args)==0
    plan=yaml_io.read_yaml(paths['out'])
    assert plan['component_changes'][0]['source_changed']
    assert plan['status']=='blocked_pending_verification'
    assert plan['optimization_decision']['candidate_rank'] is None


def test_retained_actual_sources_optional_portable_roundtrip():
    base=Path(__file__).resolve().parents[4]/'research/artifacts/rfic-whitebox-v2-20261002/passives-02'
    if not (base/'whitebox-sources.json').is_file():pytest.skip('Optional local actual process artifact is not packaged')
    p=json.loads((base/'geometry/project.json').read_text());s=json.loads((base/'whitebox-sources.json').read_text())
    g=json.loads((base/'geometry-projection.json').read_text());w=compile_whitebox(p,**s,layout_projection=g)
    assert len(w['components'])==32 and sum(len(c['devices']) for c in w['components'])==480
    assert validate_whitebox(p,w,layout_projection=g)==w


def test_historical_source_is_replayed_for_bound_offline_whitebox_and_tamper_rejected():
    from metaclaw_core.rfdesign.process_geometry import make_binding
    from metaclaw_core.rfdesign.delivery import source_at_revision
    p,s=fixture();g=projection(p,s);g['whitebox']=compile_whitebox(p,**s,layout_projection=g)
    binding=make_binding(p,g['artifact_id'],['pa_ch_00'])
    newer=rfdesign.apply_transaction(p,dict(expected_revision_id='rev_0001',idempotency_key='bind-candidate',
        operations=[dict(op='bind_process_geometry',binding=binding)]))['project']
    assert newer['revision']['design_revision_id']=='rev_0002'
    assert source_at_revision(newer,'rev_0001')==p
    bundle=rfdesign.export_bundle(newer,process_geometry_artifacts={g['artifact_id']:g})
    assert not rfdesign.reopen_bundle(bundle)['issues']
    broken=deepcopy(bundle)
    broken['process_geometry_artifacts'][g['artifact_id']]['whitebox']['components'][0]['circuit_text']='wrong'
    assert any(i['code']=='WHITEBOX_ARTIFACT_INVALID' for i in rfdesign.reopen_bundle(broken)['issues'])
    with pytest.raises(ValueError):source_at_revision(newer,'rev_9999')


def test_source_masks_remain_2d_and_cannot_be_extruded():
    from metaclaw_core.rfdesign.process_geometry import validate_projection
    p,s=fixture();g=projection(p,s)
    g['source_layers'].append(dict(id='mask',role='source_mask_2d',z_min_m=None,thickness_m=None,material=None))
    mask=deepcopy(g['masters']['test_master']['polygons'][0]);mask.update(id='mask1',layer_id='mask',
        z_min_m=None,thickness_m=None,render_scope='top_view_only')
    g['masters']['test_master']['mask_polygons_2d']=[mask]
    validate_projection(g)
    mask['thickness_m']=1e-6
    with pytest.raises(ValueError):validate_projection(g)
