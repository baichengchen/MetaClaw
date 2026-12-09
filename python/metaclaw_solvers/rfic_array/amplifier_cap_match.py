"""Two actual CMIM variables in the existing two-CE nominal diagnostic.

No new stage or ideal matching component is introduced. Standalone input and
output masks accompany dimension-identical cards. Parent placement, coupled
extraction, model-domain qualification and the frozen20dB target remain open.
"""
from copy import deepcopy
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same,identifier
from . import amplifier_output_block as output,channel_circuit as cc

SCHEMA='metahz.rfic-two-ce-cmim-matching-diagnostic/1'
VERSION='two-ce-process-cmim-input-output-20261005-v1'
COMPACT_VERSION='two-ce-process-cmim-compact-output-20261005-v2'
INPUT='XS1_CQ'


def input_recipe(pdk_source,capacitance_f):
    part=output.recipe(pdk_source,capacitance_f)
    part.update(id=INPUT,connections={'PLUS':'RF_IN','MINUS':'S1_MATCH'},
        initial_hypothesis='Input coupling/matching CMIM is an explicit source-sized development variable; no predicted gain acceptance')
    return part


def topology(seed,input_part,*,compact_output=False):
    if type(compact_output) is not bool:raise ValueError('Explicit compact-output policy required')
    if seed.get('version')!=output.VERSION or seed.get('case')!='output_block_cmim':raise ValueError('Exact physical-output diagnostic source required')
    graph=deepcopy(seed);leaves=graph['leaves'];matches=[r for r in leaves if r['id']==INPUT]
    if len(leaves)!=21 or len({r['id'] for r in leaves})!=21 or len(matches)!=1:raise ValueError('Exact two-stage primitive/fixture roster required')
    old=matches[0]
    if old['terminals']!=['RF_IN','S1_MATCH'] or old['ownership']!='actual_compact_model' or old['source_leaf_id']!='XCQ' or old['source_tail'][0]!='cap_cmim':raise ValueError('Only actual stage1 input CMIM is variable')
    if input_part['id']!=INPUT or input_part['model']!='cap_cmim' or input_part['connections']!={'PLUS':'RF_IN','MINUS':'S1_MATCH'}:raise ValueError('Exact input primitive model/pin correspondence required')
    params=input_part['model_parameters']
    if set(params)!={'w','l'} or any(type(v) not in (int,float) or not output.math.isfinite(v) or v<=0 for v in params.values()):raise ValueError('Finite source model dimensions required')
    changed=deepcopy(old);changed['source_tail']=['cap_cmim',*[f'{k}={params[k]:.17g}' for k in ('w','l')]]
    changed['card']=' '.join([INPUT,*old['terminals'],*changed['source_tail']]);leaves[leaves.index(old)]=changed
    graph.update(version=COMPACT_VERSION if compact_output else VERSION,case='cmim_input_output',parent_version=output.VERSION,input_matching=deepcopy(input_part),
        replaced_input_leaf=deepcopy(old),physical_placement='two_standalone_cmim_cells_no_new_parent_placement',
        topology_change_reason='Only source-sized input CQ and output C12 CMIM dimensions change; all bias/HBT/interstage/fixture terms retained')
    return graph


def _geometry(pdk_source,part):
    import pya
    layout=pya.Layout();layout.dbu=.005;source=Path(pdk_source).resolve(strict=True)
    cell,parameters,pins=output.process_terminals.generate_pcell(layout,source,output.pc._pdk(source),'cmim',INPUT,part['pcell_parameters'],output.process_stack.manifest(source))
    if {p['terminal']:p['layer'] for p in pins}!={'PLUS':'TopMetal1','MINUS':'Metal5'}:raise ValueError('Actual input CMIM source pin layers changed')
    terminals=[output.process_terminals.transform_terminal(pin,component_id='pa_ch_00',device_id=INPUT,
        circuit_binding=dict(device=INPUT,pin=pin['terminal'],net=part['connections'][pin['terminal']],binding_scope='standalone unrouted source intent')) for pin in pins]
    return layout,cell,dict(schema='metahz.rfic-input-cmim-source/1',version=VERSION,top_cell=INPUT,dbu_um=layout.dbu,
        recipe=deepcopy(part),actual_pcell_parameters=parameters,terminals=terminals,placement=None,
        parent_fit_verified=False,physical_qualified=False,rf_qualified=False,adopted=False)


def _request(seed,part,graph,artifact_id,*,compact_output=False):
    identifier(artifact_id,'development_artifact_id');request=deepcopy(seed)
    request.update(schema=SCHEMA,version=COMPACT_VERSION if compact_output else VERSION,case='cmim_input_output',topology=graph,input_matching=part,
        development_artifact_id=artifact_id,output_seed=deepcopy(seed),input_geometry='input-matching.gds',input_record='input-matching.yaml',
        physical_geometry='output_seed/output-block.gds',physical_record='output_seed/output-block.yaml',
        geometry_scope='Two standalone actual CMIMs; baseline parent CQ placement not reused for changed dimensions',
        matched_gain_requirement_db=20.,physical_qualified=False,rf_qualified=False,adopted=False)
    if compact_output:request['output_coupling_policy']=output.COMPACT_SIZING_VERSION
    return request


def _deck(graph):
    return output.band.deck(graph).replace('source_diagnostic/','output_seed/source_diagnostic/')


def prepare(capsule_root,destination,*,pdk_source,artifact_id,input_capacitance_f,maximum_output_reactance_ohm,model_root=cc.MODEL_ROOT,executable=None):
    return _prepare(capsule_root,destination,pdk_source=pdk_source,artifact_id=artifact_id,input_capacitance_f=input_capacitance_f,
        maximum_output_reactance_ohm=maximum_output_reactance_ohm,model_root=model_root,executable=executable,compact_output=False)


def prepare_compact_output(capsule_root,destination,*,pdk_source,artifact_id,input_capacitance_f,maximum_output_reactance_ohm,model_root=cc.MODEL_ROOT,executable=None):
    """Explicit v2 combined candidate; never substitutes a retained v1 result."""
    return _prepare(capsule_root,destination,pdk_source=pdk_source,artifact_id=artifact_id,input_capacitance_f=input_capacitance_f,
        maximum_output_reactance_ohm=maximum_output_reactance_ohm,model_root=model_root,executable=executable,compact_output=True)


def _prepare(capsule_root,destination,*,pdk_source,artifact_id,input_capacitance_f,maximum_output_reactance_ohm,model_root,executable,compact_output):
    identifier(artifact_id,'development_artifact_id');root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    prepare_output=output.prepare_compact_reactance_limited if compact_output else output.prepare_reactance_limited
    seed=prepare_output(capsule_root,root/'output_seed',pdk_source=pdk_source,artifact_id=artifact_id+'_output',
        maximum_series_reactance_ohm=maximum_output_reactance_ohm,model_root=model_root,executable=executable)
    part=input_recipe(pdk_source,input_capacitance_f);graph=topology(seed['topology'],part,compact_output=compact_output);layout,cell,physical=_geometry(pdk_source,part)
    physical.update(artifact_id=artifact_id,source_binding=deepcopy(seed['source_binding']))
    layout.write(str(root/'input-matching.gds'));yaml_io.write_yaml(root/'input-matching.yaml',physical)
    request=_request(seed,part,graph,artifact_id,compact_output=compact_output);yaml_io.write_yaml(root/'request.yaml',request)
    (root/'circuit.cir').write_text(_deck(graph),encoding='utf-8',newline='\n')
    return validate_prepared(root)


def validate_prepared(run_dir):
    import pya
    root=Path(run_dir).resolve(strict=True);request=yaml_io.read_yaml(root/'request.yaml',max_bytes=32*1024**2)
    if request.get('schema')!=SCHEMA or request.get('version') not in (VERSION,COMPACT_VERSION):raise ValueError('Explicit two-CMIM source version required')
    compact=request['version']==COMPACT_VERSION
    if compact:output.validate_compact_prepared(root/'output_seed')
    elif (root/'output_seed'/output.COMPACT_SIZING_FILE).exists():raise ValueError('Compact policy cannot be relabeled as legacy matching')
    seed=output.validate_prepared(root/'output_seed');part=input_recipe(seed['pdk_source'],request['input_matching']['requested_f'])
    graph=topology(seed['topology'],part,compact_output=compact);expected=_request(seed,part,graph,request['development_artifact_id'],compact_output=compact)
    if not same(expected,request) or (root/'circuit.cir').read_text()!=_deck(graph):raise ValueError('Exact source-sized matching request/deck changed')
    regenerated,cell,physical=_geometry(seed['pdk_source'],part);physical.update(artifact_id=request['development_artifact_id'],source_binding=deepcopy(seed['source_binding']))
    if not same(physical,yaml_io.read_yaml(root/'input-matching.yaml')):raise ValueError('Input physical model/pin binding changed')
    actual=pya.Layout();actual.read(str(root/'input-matching.gds'))
    if actual.dbu!=regenerated.dbu or [c.name for c in actual.top_cells()]!=[INPUT]:raise ValueError('Input process cell grid/top changed')
    output.exact._equal(output.exact._observed(regenerated,cell,pya.Trans()),output.exact._observed(actual,actual.cell(INPUT),pya.Trans()))
    return request


def _compact_constraint(policy,samples):
    return output._compact_loading_verdict(policy,dict(samples=[
        dict(frequency_hz=s['frequency_hz'],independent_drives=s['output_loading']) for s in samples]))


def parse(run_dir):
    from .amplifier_two_stage_physical import _Witness
    root=Path(run_dir).resolve(strict=True);witness=_Witness();witness.tree(root)
    stored=yaml_io.read_yaml(root/'request.yaml',max_bytes=32*1024**2)
    source=yaml_io.read_yaml(root/'output_seed/source_diagnostic/request.yaml')
    for row in source['snapshots']:witness.file(row['original'])
    files=output._pcell_files(stored['pdk_source'])
    for _,path in files:witness.file(path)
    witness.file(source['command'][0])
    request=validate_prepared(root);receipt=output.single._receipt(root,request)
    if {p.name for p in root.glob('*.raw')}-{p for p in request['outputs'] if p.endswith('.raw')}:raise ValueError('Unexpected native plot')
    samples=[];first=None
    for i,frequency in enumerate(output.band.FREQUENCIES):
        value=output.single._parse_outputs(root,request,receipt,frequency_hz=frequency,ac_outputs=output.band.ac_names(i))
        if first is None:first=value
        elif not same(first['stage_dc'],value['stage_dc']) or not same(first['boundary_dc_V'],value['boundary_dc_V']):raise ValueError('Shared DC operating point changed')
        loading=[output.loading_sample(output.single._analysis_raw(root/name),frequency_hz=frequency,
            series_resistance_ohm=request['model_ownership']['series_resistance_ohm']) for name in output.band.ac_names(i)]
        if not output.math.isclose(loading[0]['intrinsic_capacitance_from_native_f'],loading[1]['intrinsic_capacitance_from_native_f'],rel_tol=1e-8,abs_tol=0.):raise ValueError('Independent output drives disagree')
        samples.append(dict(frequency_hz=frequency,S_ri=value['S_ri'][0],voltage_ri=value['voltage_ri'][0],current_into_dut_ri=value['current_into_dut_ri'][0],
            incident_condition=value['incident_condition'][0],matched_transducer_gain_db=value['matched_transducer_gain_db'],
            frequency_local_linear_stability=value['frequency_local_linear_stability'],output_loading=loading,
            power_identity_absolute_error_W=value['power_identity_absolute_error_W']))
    gains=[s['matched_transducer_gain_db'] for s in samples]
    if files!=output._pcell_files(stored['pdk_source']):raise ValueError('PCell source membership changed during matching readback')
    witness.current()
    result=dict(request=request,execution_receipt=receipt,stage_dc=first['stage_dc'],boundary_dc_V=first['boundary_dc_V'],samples=samples,
        sampled_minimum_matched_transducer_gain_db=min(gains) if all(g is not None for g in gains) else None,
        native_numerical_diagnostics=deepcopy(first['native_numerical_diagnostics']),
        matched_gain_requirement_db=20.,model_validity=first['model_validity'],continuous_band_verified=False,
        physical_qualified=False,rf_qualified=False,adopted=False,
        limitations=['Nominal five-sample diagnostic only;20dB requirement unchanged',
            'Actual CMIM dimensions/cards generated; complete PA placement/routing and coupled extraction not established',
            'L8, emitter/substrate and inductor-loss fixtures retained explicitly, not physically optimized'])
    if request['version']==COMPACT_VERSION:
        policy=output.validate_compact_prepared(root/'output_seed')
        result['native_output_loading_constraint']=_compact_constraint(policy,samples)
        result['output_coupling_policy']=deepcopy(policy)
        witness.current()
    return result
