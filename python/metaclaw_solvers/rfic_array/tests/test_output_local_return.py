"""Actual output08 copy-on-write return, independent cut/partition controls."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import physical_rf_access as subject,physical_design,process_routing

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'
SIX={CID+'.'+s for s in ('m_in_ref_ser.S','m_in_ref_sh.D','tl_ref.signal_a','tl_ref.signal_b','m_out_ref_ser.D','m_out_ref_sh.D')}


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained source unavailable')
    root=Path(pointer.read_text().strip());base=root/'phase-reference-output-candidate-08'
    if not (base/'process-geometry.json').is_file():pytest.skip('Actual output08 unavailable')
    geometry=json.loads((base/'process-geometry.json').read_text())
    observed=json.loads((root/'phase-reference-output-readback-08/positive-native-observation.json').read_text())
    assessment=yaml_io.read_yaml(root/'phase-reference-output-readback-08/positive-summary.yaml')
    return base,geometry,observed,assessment


@pytest.fixture(scope='module')
def generated(retained,tmp_path_factory):
    base,geometry,observed,assessment=retained;original=next(iter(geometry['masters'].values()))
    source=base/original['gds_path'];saved=source.read_bytes();circuit=(base/'pc_ch_00.sp').read_bytes();cases=[]
    for omit in (False,True):
        directory=tmp_path_factory.mktemp('output_return_missing' if omit else 'output_return_positive')
        master=physical_design.copy_master(original,base,directory);target=directory/master['gds_path']
        scene,manifest=subject.route_output_local_reference_return(master['scene'],master['manifest'],target,
            pdk_source=PDK,source_observation=observed,output_assessment=assessment,omit_via1=omit)
        record=manifest['output_local_reference_return']
        assert record['status']==('generated_missing_via1_return_control' if omit else 'generated_local_reference_return'),record
        assert record['source_geometry_modified'] is True and record['original_polygons_preserved'] is True
        assert {k:manifest[k] for k in original['manifest']}==original['manifest']
        assert master['manifest']==original['manifest']
        assert Path(record['baseline_gds']).read_bytes()==saved and target.read_bytes()!=saved
        assert Path(scene['source']['path'])==target.resolve()
        result=deepcopy(geometry);master.update(scene=scene,manifest=manifest);result['masters'][master['id']]=master
        result['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
        cases.append((result,manifest,target))
    assert source.read_bytes()==saved and (base/'pc_ch_00.sp').read_bytes()==circuit
    return cases


def test_actual_output_rail_and_landing_are_derived_from_source(retained):
    _,data,_,_=retained;master=next(iter(data['masters'].values()))
    rails=[s for s in master['scene']['flattened_shapes'] if s.get('instance_id')==CID+'.m_out_ref_sh' and s['layer_id']=='gds:30:0']
    expected={(222.27,41.255),(222.56,41.255),(222.56,42.585),(222.27,42.585)}
    assert sum({tuple(p) for p in s['outer_um']}==expected and s['holes_um']==[] for s in rails)==1
    rule=subject.local_return_rules(PDK);sheet=master['manifest']['local_reference_return']['return_sheet']
    assert subject.return_landing_centres(sheet['outer_um'],[222.415,41.920],rule=rule,dbu=.001)[0]==[211.21,11.21]


def test_actual_production_positive_and_only_missing_via1_control(generated):
    import pya
    positive,negative=generated
    p=positive[1]['output_local_reference_return'];n=negative[1]['output_local_reference_return']
    assert p['stack']==n['stack'] and p['plan']==n['plan']
    assert p['terminal_ids']==[CID+'.m_out_ref_sh.S',CID+'.tl_ref.return_b']
    assert p['diagnostic_omitted_cut'] is None and n['diagnostic_omitted_cut']=='Via1'
    assert p['new_via_count']==2 and n['new_via_count']==1
    layouts=[]
    for _,_,path in generated:
        layout=pya.Layout();layout.read(str(path));layouts.append(layout)
    def regions(layout):
        return {(layout.get_info(i).layer,layout.get_info(i).datatype):pya.Region(layout.top_cell().begin_shapes_rec(i))
            for i in layout.layer_indexes()}
    a,b=map(regions,layouts);different={key for key in set(a)|set(b) if not (a.get(key,pya.Region())^b.get(key,pya.Region())).is_empty()}
    assert different=={(19,0)}
    missing=pya.Region(process_routing._polygon(p['stack']['polygons_um']['via1_drw'],[],layouts[0].dbu))
    assert ((a[(19,0)]-b[(19,0)])^missing).is_empty()
    assert (b[(19,0)]-a[(19,0)]).is_empty()


@pytest.mark.parametrize('index',[0,1])
def test_reopened_global_groups_keep_six_terminal_reference_and_body_separate(generated,index):
    data,manifest,_=generated[index];audit=process_routing.audit_component(data,CID)
    assert not audit['unexpected_multinet_groups']
    paths=[r for r in audit['distributed_element_dc_paths'] if r.get('kind')=='finite_access_to_distributed_input']
    assert len(paths)==1 and set(paths[0]['terminal_ids'])==SIX
    pins={p['id']:p['conductive_group_id'] for p in audit['terminal_contacts']}
    assert (pins[CID+'.m_out_ref_sh.S']==pins[CID+'.tl_ref.return_b'])==(index==0)
    assert pins[CID+'.m_in_ref_sh.S']==pins[CID+'.tl_ref.return_a']==pins[CID+'.tl_ref.return_b']
    assert pins[CID+'.m_out_ref_sh.S']!=pins[CID+'.m_out_ref_sh.D']
    assert manifest['output_local_reference_return']['physical_qualified'] is False


@pytest.mark.parametrize('mutation',['wrong_source','wrong_sheet','wrong_reference_state','body_alias','stale_binding'])
def test_observed_prerequisite_mutations_fail_before_any_gds_write(retained,tmp_path,mutation):
    base,geometry,source,assessment=retained;original=next(iter(geometry['masters'].values()))
    master=physical_design.copy_master(original,base,tmp_path);target=tmp_path/master['gds_path'];saved=target.read_bytes()
    observed=deepcopy(source);summary=deepcopy(assessment)
    rows={p['terminal_id']:p for p in observed['phase']['observation']['terminal_observations']}
    if mutation=='wrong_source':rows[CID+'.m_out_ref_sh.S']['net_ids']=['wrong_native_net']
    if mutation=='wrong_sheet':rows[CID+'.m_in_ref_sh.S']['net_ids']=['wrong_native_net']
    if mutation=='wrong_reference_state':summary['diagnostic_open']=True
    if mutation=='body_alias':
        for p in observed['phase']['assessment']['body_escape_connections']:
            p['source_guard_native_net_id']=rows[CID+'.m_out_ref_sh.S']['net_ids'][0]
    if mutation=='stale_binding':summary['request_binding']['request_id']='different_request'
    with pytest.raises(ValueError):
        subject.route_output_local_reference_return(master['scene'],master['manifest'],target,pdk_source=PDK,
            source_observation=observed,output_assessment=summary)
    assert target.read_bytes()==saved
    assert not list(target.parent.glob('output_reference_local_return*.gds'))


def synthetic_native(generated,retained,omitted):
    """Explicit test-only net merge and finite polygons, never native evidence."""
    from metaclaw_solvers.rfic_array import extraction_database as database
    baseline=retained[2];observed=deepcopy(baseline);manifest=generated[int(omitted)][1]
    record=manifest['output_local_reference_return']
    observed['request_binding']['geometry_artifact_id']='synthetic_output_return_control' if omitted else 'synthetic_output_return_positive'
    source_net=record['source_rail_native_support']['net_ids'][0];sheet_net=record['return_sheet_native_support']['net_ids'][0]
    def merge(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key=='net_ids' and isinstance(item,list):value[key]=[sheet_net if n==source_net else n for n in item]
                elif key=='net_id' and item==source_net:value[key]=sheet_net
                else:merge(item)
        elif isinstance(value,list):
            for item in value:merge(item)
    if not omitted:merge(observed)
    # Add only the known new M3 route and landing to the synthetic support;
    # retain every original primitive, source support and plane from08.
    net=source_net if omitted else sheet_net
    row=next(r for r in observed['native_regions'] if r['native_layer_symbol']=='metal3_con' and r['net_id']==net)
    for polygon in [*record['plan']['polygons_um'],record['stack']['polygons_um']['metal3_drw']]:
        row['polygons'].append(database.source_polygon_dbu(polygon,[],source_dbu_um=.005,native_dbu_um=observed['request_binding']['dbu_um']))
    return observed,manifest,baseline


@pytest.mark.parametrize('omitted',[False,True])
def test_readback_expected_local_topology_without_rf_promotion(generated,retained,omitted):
    observed,manifest,baseline=synthetic_native(generated,retained,omitted)
    result=subject.assess_output_local_reference_return(observed,manifest,baseline_observation=baseline)
    assert result['expected_topology_observed'] is True
    assert result['local_shunt_return_same_saved_net'] is not omitted
    assert result['primitive_inventory_and_terminal_partition_preserved'] is True
    assert result['prior_finite_reference_connection_preserved'] is True
    assert result['physical_qualified'] is False and result['external_ground_connected'] is False


@pytest.mark.parametrize('mutation',['foreign_rf_join','primitive_parameter','missing_route_support','changed_source_identity'])
def test_readback_rejects_unrelated_changes(generated,retained,mutation):
    observed,manifest,baseline=synthetic_native(generated,retained,False)
    rows={p['terminal_id']:p for p in observed['phase']['observation']['terminal_observations']}
    if mutation=='foreign_rf_join':rows[CID+'.m_out_ref_ser.S']['net_ids']=rows[CID+'.m_out_ref_sh.S']['net_ids']
    if mutation=='primitive_parameter':observed['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']+=.005
    if mutation=='missing_route_support':observed['native_regions']=[r for r in observed['native_regions'] if r['native_layer_symbol']!='metal3_con']
    if mutation=='changed_source_identity':
        observed['request_binding']['source_revision_id']='rev_wrong'
        with pytest.raises(ValueError):subject.assess_output_local_reference_return(observed,manifest,baseline_observation=baseline)
        return
    result=subject.assess_output_local_reference_return(observed,manifest,baseline_observation=baseline)
    assert result['expected_topology_observed'] is False
