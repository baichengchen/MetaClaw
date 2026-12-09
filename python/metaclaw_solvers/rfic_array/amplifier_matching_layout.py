"""Selected executed CMIM diagnostic to a fresh private eleven-device layout.

Old ten-device recognition is ancestry, never evidence for resized CQ. Existing
positive base/emitter metal can be carried only with exact source verification
and fresh complete-mask/partition screens. No RF equivalence or adoption.
"""
from copy import deepcopy
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import json
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same,identifier
from . import amplifier_cap_match as match,amplifier_output_assembly as assembly
from . import amplifier_two_stage_routes as base,amplifier_emitter_access as emitter

SCHEMA='metahz.rfic-two-ce-selected-matching-layout/1'
VERSION='selected-two-cmim-private-layout-20261005-v1'
FINITE_COLLECTOR_VERSION='selected-two-cmim-finite-collector-layout-20261005-v2'
FILE='matching-layout.yaml'
GDS='matching-layout.gds'
CQ=match.INPUT


def selected_change(original,request):
    """Exact allowed circuit delta; neither old ideal C12 nor CQ is laundered."""
    if request.get('version') not in (match.VERSION,match.COMPACT_VERSION):raise ValueError('Explicit matching source version required')
    compact=request['version']==match.COMPACT_VERSION
    if compact and request.get('output_coupling_policy')!=match.output.COMPACT_SIZING_VERSION:raise ValueError('Exact compact coupling policy required')
    expected=match.topology(match.output.topology(original['topology'],request['output_block']),request['input_matching'],compact_output=compact)
    if request.get('schema')!=match.SCHEMA or not same(expected,request['topology']):
        raise ValueError('Selected actual two-CMIM circuit differs from original PA')
    if not same(original['source_binding'],request['source_binding']):raise ValueError('Selected diagnostic source revision differs')
    return expected


def _merge_witness(witness,other):
    witness.current();other.current()
    for tree in other.trees:witness.tree(tree)
    for path in other.files:witness.file(path)
    other.current();witness.current()


def _source(development,readback,route_root):
    if route_root is None:
        original,rows,witness=base._admit(development,readback)
        return original,rows,witness,Path(development).resolve()/'two-stage.gds',None,[]
    # Each existing route verifier already freshly admits the complete original
    # native pair and reconstructs its source. Reuse only that same operation's
    # returned values/witness, never a supplied report or serialized token.
    root=Path(route_root).resolve(strict=True)
    if (root/'emitter-access.yaml').exists():
        prior,original,rows,witness=emitter._verify_inputs(root);witness.current()
        if prior['plan']['conductor_open'] is not False:raise ValueError('Positive emitter source required')
        if prior.get('schema')==emitter.PAIR_SCHEMA:emitter.access_plans(prior,positive_only=True)
        path=root/'emitter-access.gds';added=deepcopy(prior['plan']['new_polygons'])
        if prior['prior_base_route']:
            base.positive_routes(prior['prior_base_route']);added=deepcopy(prior['prior_base_route']['plan']['new_polygons'])+added
    elif (root/'route.yaml').exists():
        prior,original,rows,witness=base._verify_inputs(root);witness.current();base.positive_routes(prior)
        path=root/'routed.gds';added=deepcopy(prior['plan']['new_polygons'])
    else:raise ValueError('Only source-reverified positive base/emitter parents admitted; bias-feed parent lacks complete admission')
    if (Path(prior['source_root']).resolve()!=Path(development).resolve()
        or Path(prior['source_readback_root']).resolve()!=Path(readback).resolve()
        or prior['source_artifact_id']!=original['artifact_id']
        or not same(prior['source_binding'],original['source_binding'])
        or not same(prior['source_request_binding'],rows['positive']['request_binding'])):
        raise ValueError('Route ancestry differs from selected baseline')
    witness.current()
    return original,rows,witness,path,prior,added


def _shapes(layout,cell,transform,identity):
    result=[]
    for mask,region in assembly.placement._layer_regions(layout,cell).items():
        for row in assembly._shape(identity+'.mask.%s.%s'%mask,'gds:%s:%s'%mask,region.transformed(transform),layout.dbu):
            row.update(instance_id='pa_ch_00.'+identity,ownership='compact_model',external_em_included=False,mapping='selected_process_cmim')
            result.append(row)
    return result


def replace_input(layout,top,original,input_layout,physical,request):
    """Replace one exact local master, retain its occurrence transform and pins."""
    import pya
    instances=[i for i in top.each_inst() if layout.cell(i.cell_index).name==CQ]
    old=[r for r in original['occurrences'] if r['id']==CQ]
    if len(instances)!=1 or len(old)!=1 or layout.dbu!=input_layout.dbu or layout.dbu!=.005:raise ValueError('One exact-grid input occurrence required')
    instance=instances[0];row=deepcopy(old[0]);transform=instance.trans
    if instance.is_regular_array() or instance.cplx_trans!=pya.ICplxTrans(pya.Trans(0,False,*row['translation_dbu'])):raise ValueError('Original input placement changed')
    part=request['input_matching']
    if not same(physical['recipe'],part) or physical['top_cell']!=CQ:raise ValueError('Selected input source recipe differs')
    cell=layout.cell(CQ);before=_mask_record(base.source.exact._observed(layout,cell,pya.Trans()))
    # Delete only this top occurrence and its now-unused master; source input is
    # private in-memory. No original GDS or other master is edited.
    instance.delete();layout.delete_cell(cell.cell_index())
    cell=layout.create_cell(CQ);cell.copy_tree(input_layout.cell(CQ));top.insert(pya.CellInstArray(cell.cell_index(),transform))
    shifted=pya.DTrans(0,False,*[v*layout.dbu for v in row['translation_dbu']]);pins=[]
    for pin in physical['terminals']:
        pins.append(assembly.process_terminals.transform_terminal(pin,component_id='pa_ch_00',device_id=CQ,transform=shifted,circuit_binding=deepcopy(pin['circuit_binding'])))
    if {p['terminal']:p['circuit_binding']['net'] for p in pins}!={'PLUS':'RF_IN','MINUS':'S1_MATCH'}:raise ValueError('Selected input physical pins changed')
    bbox=cell.bbox();row.update(source_leaf=deepcopy(next(l for l in request['topology']['leaves'] if l['id']==CQ)),
        source_parameters=deepcopy(physical['actual_pcell_parameters']),source_bbox_dbu=[bbox.left,bbox.bottom,bbox.right,bbox.top])
    result=deepcopy(original);result['occurrences']=[row if r['id']==CQ else deepcopy(r) for r in original['occurrences']]
    result['terminals']=[deepcopy(p) for p in original['terminals'] if p['device_id']!='pa_ch_00.'+CQ]+pins
    result['topology']=deepcopy(request['topology'])
    # Keep precise source record for oracle dimensions; old masks/recipe are
    # recorded as ancestry, never attached as the current CQ master.
    row['selected_cmim_source']=deepcopy(physical)
    changed=base.source.exact._observed(layout,cell,pya.Trans())
    return result,_shapes(layout,cell,transform,CQ),dict(old_parameters=deepcopy(old[0]['source_parameters']),new_parameters=deepcopy(row['source_parameters']),
        unchanged_occurrence_translation_dbu=deepcopy(row['translation_dbu']),mask_geometry_changed=not same(before,_mask_record(changed)))


def _mask_record(observed):
    masks,labels=observed
    return dict(masks={str(k):str(v.merged()) for k,v in masks.items()},labels=repr(labels))


def screen_replacement(old_scene,new_scene,original,current,stack,*,rule):
    """Exact per-layer foreign/cut screens and unchanged pre-existing partition."""
    import pya
    dbu=.005;new=[s for s in new_scene['flattened_shapes'] if s.get('instance_id')=='pa_ch_00.'+CQ]
    foreign=[s for s in new_scene['flattened_shapes'] if s.get('instance_id')!='pa_ch_00.'+CQ]
    bounds=pya.Region(pya.Box(0,0,*current['reservation_size_dbu']));issues=[]
    all_new=assembly._union(new,dbu)
    if not (all_new-bounds).is_empty():issues.append('CQ_OUTSIDE_FIXED_RESERVATION')
    # No recognition-mask overlap exemption: preserve the historical design
    # gap to every other source mask/route, independent of native net names.
    gap=base.source.exact._units(base.source.GAP_UM,dbu)
    if not (all_new.sized(gap)&assembly._union(foreign,dbu)).is_empty():issues.append('CQ_FOREIGN_SOURCE_MASK_OR_ROUTE_CLEARANCE')
    before=base._audit(old_scene,original,stack);after=base._audit(new_scene,current,stack)
    try:base.branch.check_partition(base._groups(before),base._groups(after),[])
    except ValueError as exc:issues.append('CQ_OR_PRIOR_ROUTE_PARTITION_CHANGED:'+str(exc))
    if after['unexpected_multinet_groups']:issues.append('CQ_FOREIGN_NET_JOIN')
    return issues


def _inputs(development,readback,selected,*,pdk_source,artifact_id,route_root,omit_via1,source_rule_spacing=False):
    identifier(artifact_id,'artifact_id')
    if type(omit_via1)is not bool:raise ValueError('Exact output cut control required')
    if type(source_rule_spacing)is not bool:raise ValueError('Exact matching collector policy required')
    return _render_inputs(development,readback,selected,pdk_source=pdk_source,artifact_id=artifact_id,
        route_root=route_root,omit_via1=omit_via1,source_rule_spacing=source_rule_spacing,
        source=_source(development,readback,route_root))


def _render_inputs(development,readback,selected,*,pdk_source,artifact_id,route_root,omit_via1,source_rule_spacing,source,_selected_reader=None):
    """Reconstruct one case from this operation's freshly admitted common source."""
    import pya
    identifier(artifact_id,'artifact_id')
    if type(omit_via1)is not bool:raise ValueError('Exact output cut control required')
    if type(source_rule_spacing)is not bool:raise ValueError('Exact matching collector policy required')
    original,rows,witness,input_gds,prior,added=source
    selected=Path(selected).resolve(strict=True);witness.tree(selected)
    request=yaml_io.read_yaml(selected/'request.yaml',max_bytes=32*1024**2)
    source_request=yaml_io.read_yaml(selected/'output_seed/source_diagnostic/request.yaml')
    for item in source_request['snapshots']:witness.file(item['original'])
    witness.file(source_request['command'][0]);files=match.output._pcell_files(pdk_source)
    for _,path in files:witness.file(path)
    witness.current()
    diagnostic=match.parse(selected) if _selected_reader is None else _selected_reader(selected,witness)
    if request.get('version')==match.COMPACT_VERSION and diagnostic['native_output_loading_constraint']['status']!='PASS':
        raise ValueError('Actual combined compact-output loading constraint not met')
    if not same(request,diagnostic['request']) or Path(request['pdk_source']).resolve()!=Path(pdk_source).resolve():raise ValueError('Selected source/PDK changed')
    graph=selected_change(original,request)
    if artifact_id in {original['artifact_id'],request['development_artifact_id'],*(r['request_binding']['geometry_artifact_id'] for r in rows.values())}:raise ValueError('Fresh physical artifact identity required')
    _,stack=base._process_inputs(pdk_source,witness);rule=assembly.rules(pdk_source)
    kl=pya.Layout();kl.read(str(input_gds));top=kl.cell(base.source.TOP)
    inp=pya.Layout();inp.read(str(selected/'input-matching.gds'));physical=yaml_io.read_yaml(selected/'input-matching.yaml')
    old_scene=base.source.exact._read(Path(development)/'scene.json');old_scene['flattened_shapes']+=added
    current,cq_shapes,delta=replace_input(kl,top,original,inp,physical,request)
    scene=deepcopy(old_scene);scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if s.get('instance_id')!='pa_ch_00.'+CQ]+cq_shapes
    issues=screen_replacement(old_scene,scene,original,current,stack,rule=rule);placed=None;plan=None;fitted=None
    cap_root=selected/'output_seed';cap=pya.Layout();cap.read(str(cap_root/'output-block.gds'));cap_record=yaml_io.read_yaml(cap_root/'output-block.yaml')
    if not issues:
        width,height=original['reservation_size_dbu'];gap=base.source.exact._units(base.source.GAP_UM,kl.dbu)
        fitted=assembly.placement.place_fixed(assembly.placement._region(kl,top),{match.output.CELL:assembly.placement._region(cap,cap.cell(match.output.CELL))},width=width,height=height,gap=gap,allow_rotate=False)
        if fitted['status']=='blocked_no_fit':issues.append('OUTPUT_CMIM_NO_FIXED_SOURCE_FIT')
        else:
            placed,shapes=assembly._placed_cap(kl,top,cap_root,cap_record,fitted['placements'][match.output.CELL]);scene['flattened_shapes']+=shapes
            policy={'source_rule_spacing':True} if source_rule_spacing else {}
            plan=assembly.plan(scene,current,placed,stack,rule=rule,omit_via1=omit_via1,**policy)
            if plan['status']!='screened_output_access':issues.append('OUTPUT_ACCESS_BLOCKED')
            else:assembly._install(kl,top,plan)
    record=dict(schema=SCHEMA,version=FINITE_COLLECTOR_VERSION if source_rule_spacing else VERSION,artifact_id=artifact_id,source_binding=deepcopy(original['source_binding']),
        source_root=str(Path(development).resolve()),source_readback_root=str(Path(readback).resolve()),selected_root=str(selected),
        route_root=None if route_root is None else str(Path(route_root).resolve()),pdk_source=str(Path(pdk_source).resolve()),
        selected_request=deepcopy(request),selected_execution_receipt=deepcopy(diagnostic['execution_receipt']),
        historical_native_request=deepcopy(rows['positive']['request_binding']),prior_routes=deepcopy(prior),
        status='blocked' if issues else 'screened_selected_matching',diagnostics=issues,omit_via1=omit_via1,
        dbu_um=kl.dbu,top_cell=base.source.TOP,reservation_size_dbu=deepcopy(original['reservation_size_dbu']),
        reservation_bounds_um=deepcopy(original['reservation_bounds_um']),current_primitives=current,input_change=delta,
        capacitor=placed,placement=fitted,plan=plan,topology=graph,expected_device_count=11,
        unimplemented_fixture_leaves=[deepcopy(r) for r in graph['leaves'] if r['id'] not in set(base.source.ROSTER)|{match.output.CELL}],
        parent_transform=None,canonical_parent_fit=False,physical_qualified=False,rf_qualified=False,adopted=False,
        limitations=['Actual selected RF diagnostic is not gain acceptance','Fresh eleven-device extraction required; old ten-device receipt is ancestry only',
            'CQ replacement invalidates previous CQ geometry evidence','Bias-feed parent admission/impedance remains blocked; no implicit coil import',
            'Compact CMIM intrinsic/series terms owned once; finite access/substrate/coupling remain unextracted'])
    if source_rule_spacing:record['source_rule_spacing']=True
    if files!=match.output._pcell_files(pdk_source):raise ValueError('PCell membership changed')
    witness.current();return record,original,rows,witness,kl


def _compare(layout,path):
    import pya
    actual=pya.Layout();actual.read(str(path));top=actual.cell(base.source.TOP);expected=layout.cell(base.source.TOP)
    if top is None or actual.dbu!=layout.dbu:raise ValueError('Selected layout top/grid changed')
    a={layout.cell(i.cell_index).name:i for i in expected.each_inst()};b={actual.cell(i.cell_index).name:i for i in top.each_inst()}
    if set(a)!=set(b) or len(list(top.each_inst()))!=len(a):raise ValueError('Selected layout occurrence inventory changed')
    for name,old in a.items():
        new=b[name]
        if old.cplx_trans!=new.cplx_trans or new.is_regular_array():raise ValueError('Selected occurrence moved')
        base.source.exact._equal(base.source.exact._observed(layout,layout.cell(old.cell_index),pya.Trans()),base.source.exact._observed(actual,actual.cell(new.cell_index),pya.Trans()))
    base.source.exact._equal(base.source.exact._observed(layout,expected,pya.Trans()),base.source.exact._observed(actual,top,pya.Trans()))


def build(development_root,readback_root,selected_root,destination,*,pdk_source,artifact_id,route_root=None,omit_via1=False,source_rule_spacing=False):
    record,_,_,witness,kl=_inputs(development_root,readback_root,selected_root,pdk_source=pdk_source,artifact_id=artifact_id,route_root=route_root,omit_via1=omit_via1,source_rule_spacing=source_rule_spacing)
    root=base._destination(destination,witness);root.mkdir(parents=True,exist_ok=False)
    yaml_io.write_yaml(root/FILE,record,max_bytes=64*1024**2)
    (root/'intended.sp').write_text('\n'.join(r['card'] for r in record['topology']['leaves'])+'\n',encoding='utf-8',newline='\n')
    if record['status']=='screened_selected_matching':kl.write(str(root/GDS));_compare(kl,root/GDS)
    witness.current();return record


def _routing_options(record):
    if record.get('schema')!=SCHEMA or record.get('version') not in (VERSION,FINITE_COLLECTOR_VERSION):raise ValueError('Explicit selected matching source version required')
    current=record['version']==FINITE_COLLECTOR_VERSION
    if current:
        if record.get('source_rule_spacing') is not True:raise ValueError('Finite collector matching requires explicit source-rule policy')
    elif 'source_rule_spacing' in record:raise ValueError('Historical matching cannot be silently assigned a new routing policy')
    plan=record.get('plan')
    if plan is not None and (not isinstance(plan,dict) or plan.get('version')!=(assembly.FINITE_COLLECTOR_VERSION if current else assembly.VERSION)):raise ValueError('Matching and output plan routing versions differ')
    return {'source_rule_spacing':True} if current else {}


def _verify_with(root,inputs):
    root=Path(root).resolve(strict=True);stored=yaml_io.read_yaml(root/FILE,max_bytes=64*1024**2)
    policy=_routing_options(stored)
    record,original,rows,witness,kl=inputs(stored['source_root'],stored['source_readback_root'],stored['selected_root'],pdk_source=stored['pdk_source'],artifact_id=stored['artifact_id'],route_root=stored['route_root'],omit_via1=stored['omit_via1'],**policy)
    witness.tree(root)
    if not same(stored,yaml_io.loads(witness.files[root/FILE].decode('utf-8-sig'))) or not same(record,stored) or (root/'intended.sp').read_text()!='\n'.join(r['card'] for r in record['topology']['leaves'])+'\n':raise ValueError('Selected source/intent changed')
    if record['status']=='screened_selected_matching':_compare(kl,root/GDS)
    elif (root/GDS).exists():raise ValueError('Blocked selected source cannot expose accepted geometry')
    witness.current();return record,original,rows,witness


def _verify(root):return _verify_with(root,_inputs)


def verify(root):return _verify(root)[0]


def _path(path):
    raw=Path(path).absolute()
    for item in (raw,*raw.parents):base.reader._Witness._plain(item)
    return raw.resolve(strict=True)


def _captured_yaml(witness,path,*,max_bytes=yaml_io.MAX_BYTES):
    path=Path(path).absolute()
    if path not in witness.files:raise ValueError('Matching evidence must already be captured: '+str(path))
    raw=witness.files[path]
    return yaml_io.loads(raw,max_bytes=max_bytes)


class _OperationWitness(base.reader._Witness):
    """Inherited readers cannot replace an already captured membership baseline."""
    def __init__(self,fresh):
        fresh.current();self.files=dict(fresh.files)
        self.trees={root:set(members) for root,members in fresh.trees.items()};self.size=fresh.size
        fresh.current();self.current()

    def tree(self,path):
        path=Path(path).absolute();self.current();self._plain(path)
        if path not in self.trees:super().tree(path)
        self.current()


def _operation_stage(method):
    @wraps(method)
    def guarded(self,*args,**kwargs):
        try:
            self.check();value=method(self,*args,**kwargs);self.check();return value
        except BaseException:
            self.close();raise
    return guarded


class _Operation:
    """One fresh path-created ancestor; case reconstruction is never cached."""
    def __init__(self,source_root,*,cancelled=None):
        self._closed=True;self._cancelled=cancelled;self._source=None;self._identities={}
        self._selected_diagnostic=None
        if cancelled is not None and not callable(cancelled):raise TypeError('Cancellation must be callable')
        self._cancel();self._root=_path(source_root)
        bootstrap=base.reader._Witness();bootstrap.tree(self._root)
        initial=_captured_yaml(bootstrap,self._root/FILE,max_bytes=64*1024**2)
        self._policy=_routing_options(initial);self._paths=self._binding(initial)
        development,readback,selected,pdk,route=self._paths
        admitted=_source(development,readback,route)
        bootstrap.current();self._cancel()
        original,rows,fresh,input_gds,prior,added=admitted
        self._witness=_OperationWitness(fresh)
        self._witness.tree(self._root)
        for path,raw in bootstrap.files.items():
            if self._witness.files.get(path)!=raw:raise ValueError('Matching source changed during admission')
        bootstrap.current()
        self._witness.tree(selected)
        self._pcells=match.output._pcell_files(pdk)
        for _,path in self._pcells:self._witness.file(_path(path))
        self._source=(deepcopy(original),deepcopy(rows),self._witness,Path(input_gds),deepcopy(prior),deepcopy(added))
        self._closed=False;self.check()

    @staticmethod
    def _binding(record):
        return tuple(_path(record[key]) for key in ('source_root','source_readback_root','selected_root','pdk_source'))+(
            None if record['route_root'] is None else _path(record['route_root']),)

    def _cancel(self):
        if self._cancelled is not None and self._cancelled():raise KeyboardInterrupt('Matching operation cancelled')

    def close(self):
        self._closed=True;self._source=None;self._identities.clear()
        self._selected_diagnostic=None

    def check(self):
        if self._closed:raise ValueError('Matching operation closed')
        try:
            self._cancel()
            for path in (self._root,*self._paths):
                if path is not None and _path(path)!=path:raise ValueError('Matching ancestry path changed')
            self._witness.current()
            if self._pcells!=match.output._pcell_files(self._paths[3]):raise ValueError('PCell source membership changed')
            self._cancel()
        except BaseException:
            self.close();raise

    @_operation_stage
    def _read_selected(self,selected,witness):
        """One fresh parse inside this live owner; every consumer gets a copy."""
        if witness is not self._witness or _path(selected)!=self._paths[2]:
            raise ValueError('Selected diagnostic must retain exact live matching owner')
        if self._selected_diagnostic is None:
            diagnostic=match.parse(selected)
            self.check()
            self._selected_diagnostic=deepcopy(diagnostic)
        return deepcopy(self._selected_diagnostic)

    def _inputs(self,development,readback,selected,*,pdk_source,artifact_id,route_root,omit_via1,source_rule_spacing=False):
        self.check()
        paths=self._binding(dict(source_root=development,source_readback_root=readback,
            selected_root=selected,pdk_source=pdk_source,route_root=route_root))
        if paths!=self._paths or source_rule_spacing!=self._policy.get('source_rule_spacing',False):
            raise ValueError('Matching case must retain exact admitted ancestry and policy')
        original,rows,witness,input_gds,prior,added=self._source
        source=(deepcopy(original),deepcopy(rows),witness,input_gds,deepcopy(prior),deepcopy(added))
        value=_render_inputs(development,readback,selected,pdk_source=pdk_source,artifact_id=artifact_id,
            route_root=route_root,omit_via1=omit_via1,source_rule_spacing=source_rule_spacing,source=source,
            _selected_reader=self._read_selected)
        self.check();return value

    def _verified(self,root):
        root=_path(root);self._witness.tree(root)
        value=_verify_with(root,self._inputs);record=value[0]
        identity=record['artifact_id'];owner=(root,record['omit_via1'])
        if identity in self._identities and self._identities[identity]!=owner:
            raise ValueError('Independent matching case artifact identities required')
        self._identities[identity]=owner
        return value

    @_operation_stage
    def verify(self,root):return deepcopy(self._verified(root)[0])

    @_operation_stage
    def inspect_native(self,job_dir,source_root):
        value=self._verified(source_root)
        return deepcopy(_inspect_native_current(job_dir,source_root,value))


@contextmanager
def _operation(source_root,*,cancelled=None):
    operation=_Operation(source_root,cancelled=cancelled)
    try:yield operation;operation.check()
    finally:operation.close()


def oracle(record,original):
    value=assembly._oracle(record,original)
    current=record['current_primitives'];part=record['selected_request']['input_matching'];row=next(d for d in value['devices'] if d['id']==CQ)
    occurrence=next(r for r in current['occurrences'] if r['id']==CQ);b=occurrence['source_bbox_dbu'];t=occurrence['translation_dbu']
    row.update(parameters={k:dict(value=v*1e6,unit='um') for k,v in part['model_parameters'].items()}|{'m':dict(value=1.,unit='1')},
        source_bbox_dbu=[b[i]+t[i%2] for i in range(4)],
        pins=[dict(terminal=deepcopy(p),native_role='mim_top' if p['terminal']=='PLUS' else 'mim_btm') for p in current['terminals'] if p['device_id']=='pa_ch_00.'+CQ])
    return value


def _context(record,original):
    value=base.reader.context(original)
    _routing_options(record)
    value['selected_matching']=dict(version=record['version'],selected_artifact_id=record['selected_request']['development_artifact_id'],
        selected_execution_id=record['selected_execution_receipt']['ledger_receipt']['id'],omit_via1=record['omit_via1'],input_change=deepcopy(record['input_change']),topology=deepcopy(record['topology']))
    return value


def prepare_native(root,destination,*,profile):
    root=Path(root).resolve(strict=True);record,original,rows,witness=_verify(root)
    if record['status']!='screened_selected_matching':raise ValueError('Selected layout blocked; no native admission')
    if not same(profile,assembly._baseline_profile(rows)):raise ValueError('Actual source profile differs')
    base._destination(destination,witness)
    request=base.extraction_request.prepare(GDS,'intended.sp',input_root=root,top_cell=base.source.TOP,profile=profile,destination=destination,
        context=_context(record,original),source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
    yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',dict(primitives=oracle(record,original),external_face=record['plan']['external_face']))
    witness.current();return request


def assess_native(baseline,current,record):
    """Fresh eleven-device parameters; historic CQ is not a current oracle."""
    issues=[];joined=False;output_joined=False
    try:
        original,old=assembly._partition(baseline,10);actual,new=assembly._partition(current,11)
        if set(actual)!=set(original)|{match.output.CELL}:raise ValueError('Exact eleven source occurrences required')
        if not same({k:v for k,v in original.items() if k!=CQ},{k:actual[k] for k in original if k!=CQ}):raise ValueError('Unchanged nine primitive parameters changed')
        links={r['source_occurrence_id']:r['native_device_ids'] for r in current['assessment']['occurrence_matches']}
        devices={r['id']:r for r in current['saved_inventory']['devices']}
        for ident,part in ((CQ,record['selected_request']['input_matching']),(match.output.CELL,record['selected_request']['output_block'])):
            d=devices[links[ident][0]];wanted={k:dict(value=v*1e6,unit='um') for k,v in part['model_parameters'].items()}|{'m':dict(value=1.,unit='1')}
            if d['family']!='cap_cmim' or not base.reader._parameters(d,wanted) or {t['role'] for t in d['terminals']}!=set(base.reader.ALL_ROLES['cap_cmim']):raise ValueError('Selected actual CMIM dimensions or ordered roles changed')
        for pin,role in ((assembly.PLUS,'mim_top'),(assembly.MINUS,'mim_btm'),('pa_ch_00.'+CQ+'.PLUS','mim_top'),('pa_ch_00.'+CQ+'.MINUS','mim_btm')):
            ident=match.output.CELL if pin in (assembly.PLUS,assembly.MINUS) else CQ
            if not new.get(('pin',pin)) or new[('pin',pin)]!=new.get(('primitive',ident,role)):raise ValueError('Selected finite plate/native primitive correspondence unknown')
        c=('pin',assembly.COLLECTOR);primitive_c=('primitive','XS2_npn13G3','C')
        if not old.get(c) or old[c]!=old.get(primitive_c) or new.get(c)!=new.get(primitive_c):raise ValueError('Collector support unknown')
        plus=('independent_new_cap_plus',) if record['omit_via1'] else old[c];minus=('independent_new_cap_minus',)
        old.update({('primitive',match.output.CELL,'mim_top'):plus,('primitive',match.output.CELL,'mim_btm'):minus,('pin',assembly.PLUS):plus,('pin',assembly.MINUS):minus,('external',assembly.EXTERNAL):minus})
        face=current['output_observation'];nets=face['full_pin_net_ids']
        if face['support_status']!='OBSERVED' or len(nets)!=1 or not same(face['source_terminal'],record['plan']['external_face']):raise ValueError('Finite output face unknown')
        new[('external',assembly.EXTERNAL)]=nets[0];edges=[];prior=record['prior_routes']
        if prior:
            base_route=prior.get('prior_base_route') if prior.get('schema') in (emitter.SCHEMA,emitter.PAIR_SCHEMA) else prior
            if base_route:
                for part in base.positive_routes(base_route):
                    a,b=part['terminal_ids'];stage=part['stage']
                    edges.extend([(('pin',a),('pin',b)),(('primitive',f'XS{stage}_R1','rhigh_2'),('primitive',f'XS{stage}_npn13G3','B'))])
            if prior.get('schema')==emitter.SCHEMA:
                observed=current['prior_emitter_landing'];wanted=prior['plan']['landing'];e=('pin',prior['plan']['source_terminal']['id'])
                if observed['support_status']!='OBSERVED' or not same(observed['source_terminal'],wanted) or observed['full_pin_net_ids']!=[new.get(e)]:raise ValueError('Retained emitter finite landing lost support')
            elif prior.get('schema')==emitter.PAIR_SCHEMA:
                if set(current['prior_emitter_landings'])!={'1','2'}:raise ValueError('Both retained finite emitter landings required')
                for part in emitter.access_plans(prior,positive_only=True):
                    observed=current['prior_emitter_landings'][str(part['stage'])];wanted=part['landing'];e=('pin',part['source_terminal']['id'])
                    if not old.get(e) or not new.get(e) or observed['support_status']!='OBSERVED' or not same(observed['source_terminal'],wanted) or observed['full_pin_net_ids']!=[new[e]]:
                        raise ValueError('Retained cumulative emitter finite landing lost support')
                    key=('retained_emitter_landing',wanted['id']);old[key]=old[e];new[key]=observed['full_pin_net_ids'][0]
        base.branch.check_partition(old,new,edges)
        joined=new[c]==new[('pin',assembly.PLUS)];output_joined=nets[0]==new[('pin',assembly.MINUS)]
        if joined==record['omit_via1'] or not output_joined:raise ValueError('Independent output cut/plate relationship not observed')
        if current.get('unavailable_conductor_symbols'):raise ValueError('Required conductor query unavailable')
    except (ValueError,KeyError,TypeError,StopIteration) as exc:issues.append(dict(code='CURRENT_SELECTED_ELEVEN_DEVICE_PARTITION_UNESTABLISHED',detail=str(exc)))
    return dict(schema='metahz.rfic-selected-matching-native-assessment/1',request_binding=deepcopy(current['request_binding']),
        historical_request_binding=deepcopy(baseline['request_binding']),device_count=len(current['saved_inventory']['devices']),
        expected_topology_observed=not issues,collector_plus_same_saved_net=joined,minus_output_same_saved_net=output_joined,
        selected_input_dimensions_current=not issues,diagnostics=issues,omit_via1=record['omit_via1'],
        physical_qualified=False,rf_qualified=False,adopted=False,full_lvs=False,body_access_qualified=False,
        scope='Current eleven source occurrences and finite pins; declared CQ resizing and output access only; historical native receipt is ancestry')


def inspect_native(job_dir,source_root):
    """Actual current saved database; no supplied observation or synthetic receipt."""
    return _inspect_native_current(job_dir,source_root,_verify(source_root))


def _inspect_native_current(job_dir,source_root,verified):
    """Private live operation only; every saved database is still read independently."""
    import pya
    from . import extraction_database as database,extraction_backend
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=Path(job_dir).resolve(strict=True);source_root=Path(source_root).resolve(strict=True)
    record,original,rows,witness=verified;witness.current();witness.tree(root)
    if record['status']!='screened_selected_matching':raise ValueError('Blocked layout cannot enter native readback')
    request=yaml_io.read_yaml(root/'request.yaml');base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00' or request['top_cell']!=base.source.TOP
        or request['required_families']!=base.reader.FAMILIES or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_context(record,original))
        or Path(request['inputs']['layout']['source_path']).resolve()!=source_root/GDS
        or Path(request['inputs']['intended']['source_path']).resolve()!=source_root/'intended.sp'):raise ValueError('Current matching request/source differs')
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,assembly._baseline_profile(rows)):raise ValueError('Current source profile differs')
    receipt=base.reader._receipt(root,request);expected=oracle(record,original)
    if not same(yaml_io.read_yaml(root/'source-expectation.yaml'),dict(primitives=expected,external_face=record['plan']['external_face'])):raise ValueError('Fresh eleven-device source expectation changed')
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root);extraction_backend.collect(yaml_io.read_yaml(root/'extraction-plan.yaml'),exit_code=0)
    if result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'} or result['reduction_map']:raise ValueError('Unreduced current native recognition required')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    symbols=sorted({base.reader.METALS[p['terminal']['layer']] for d in expected['devices'] if d['family']!='inductor' for p in d['pins']}|set(support['symbols']))
    if record['prior_routes'] and record['prior_routes'].get('schema')==emitter.SCHEMA:
        symbols=sorted(set(symbols)|{base.reader.METALS[record['prior_routes']['plan']['landing']['layer']]})
    elif record['prior_routes'] and record['prior_routes'].get('schema')==emitter.PAIR_SCHEMA:
        symbols=sorted(set(symbols)|{base.reader.METALS[p['landing']['layer']] for p in emitter.access_plans(record['prior_routes'],positive_only=True)})
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in symbols:
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat selected layout required')
            for net in _read(circuit,'each_net'):
                polys=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polys:regions.append(dict(id=f'pa.match.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',native_layer_symbol=symbol,
                    source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polys))
    pins=base.reader._pin_observations(expected,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(expected,saved,request=request);assessment=base.reader.assess(expected,saved,pins,local)
    assessment['scope']='Current eleven dimension-bound primitive occurrences and finite pins only'
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,assessment=assessment,
        strict_raw_saved_replay=database.compare(raw,saved),native_contact_regions=regions,
        output_observation=assembly.observe_output(record['plan']['external_face'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        unavailable_conductor_symbols=unavailable,execution_receipt=receipt,source_root=str(source_root),native_root=str(root))
    if record['prior_routes'] and record['prior_routes'].get('schema')==emitter.SCHEMA:
        current['prior_emitter_landing']=emitter.observe_landing(record['prior_routes']['plan']['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um'])
    elif record['prior_routes'] and record['prior_routes'].get('schema')==emitter.PAIR_SCHEMA:
        current['prior_emitter_landings']={str(p['stage']):emitter.observe_landing(p['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um'])
            for p in emitter.access_plans(record['prior_routes'],positive_only=True)}
    summary=assess_native(rows['positive'],current,record);witness.current()
    return dict(schema='metahz.rfic-selected-matching-native-readback/1',source=record,observation=current,summary=summary,physical_qualified=False,rf_qualified=False,adopted=False)
