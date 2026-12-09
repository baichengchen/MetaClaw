"""Finite XC_INT.MINUS to stage-two R1.PLUS0 on an admitted first-leg parent.

Only this existing S2_MATCH edge is added. C13, RLQ, supplies, substrate and
loaded RF obligations are not inferred from a conductor connection.
"""
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import math
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import amplifier_interstage_route as first
from . import extraction_backend, extraction_database as database, process_rule_check

assembly=first.assembly
base=first.base
SCHEMA='metahz.rfic-second-interstage-route/1'
VERSION='selected-eleven-second-interstage-metal-stack-20261005-v1'
FILE='second-interstage-route.yaml'
GDS='second-interstage-route.gds'
CELL='pa_second_interstage_access'
MINUS=first.MINUS
RESISTOR='pa_ch_00.XS2_R1.PLUS0'
BASE_RESISTOR='pa_ch_00.XS2_R1.MINUS0'
BASE_TRANSISTOR='pa_ch_00.XS2_npn13G3.B'
SCOPE=('Existing XC_INT.MINUS to XS2_R1.PLUS0 S2_MATCH edge only; C13 and RLQ branches, '
       'supplies, substrate/return impedance, timing, full LVS and RF remain unqualified')


def _claims():
    return dict(physical_qualified=False,rf_qualified=False,adopted=False,full_lvs=False,
        body_access_qualified=False,complete_matching_network_connected=False,
        external_supply_connected=False,external_return_connected=False,extracted_impedance=None)


def _case(case):
    first._case(case)


def _path(path):
    raw=Path(path).absolute()
    for part in (raw,*raw.parents):base.reader._Witness._plain(part)
    return raw.resolve(strict=True)


def _endpoints(parent):
    if (parent.get('schema')!=first.SCHEMA or parent.get('version')!=first.VERSION
        or parent.get('case')!='positive' or parent['plan']['status']!='screened_first_interstage_access'):
        raise ValueError('Exact positive first-interstage source required')
    matching=parent['parent'];first._endpoints(matching)
    value=dict(terminals=first._terminals(matching))
    a=assembly._pin(value,MINUS,'Metal5','MINUS','S2_MATCH')
    b=assembly._pin(value,RESISTOR,'Metal1','1','S2_MATCH')
    for pin,identity,layer in ((a,'XC_INT',67),(b,'XS2_R1',8)):
        if pin['device_id']!='pa_ch_00.'+identity or pin['gds_layer']!=layer or pin['datatype']!=2:
            raise ValueError('Exact original finite capacitor/resistor pin ownership required')
    assembly._pin(value,BASE_RESISTOR,'Metal1','2','S2_BASE')
    assembly._pin(value,BASE_TRANSISTOR,'Metal1','b','S2_BASE')
    leaves={row['id']:row for row in matching['topology']['leaves']}
    if (leaves['XC_INT']['terminals']!=['S1_COLLECTOR','S2_MATCH']
        or leaves['XS2_R1']['terminals']!=['S2_MATCH','S2_BASE','S2_SUBSTRATE']):
        raise ValueError('Exact existing interstage and resistor circuit intent required')
    return a,b


def _metal5_wire(face,end,shapes,*,allowed,rule,dbu,bounds):
    """A full-width source-grid access inside this exact unchanged MINUS face."""
    import pya
    if (face['id']!=MINUS or face['layer']!='Metal5' or face['gds_layer']!=67
        or face['datatype']!=2 or face['circuit_binding']['pin']!='MINUS'
        or face['circuit_binding']['net']!='S2_MATCH'):
        raise ValueError('Exact XC_INT.MINUS finite Metal5 source required')
    poly=base._region(dict(outer_um=face['polygon_um'],holes_um=face.get('holes_um',[])),dbu).merged()
    base._manhattan(poly)
    owned=assembly._union([s for s in shapes if s['id'] in allowed and s['layer_id']==rule['masks']['Metal5']],dbu)
    if poly.count()!=1 or not (poly-owned).is_empty():raise ValueError('Complete original MINUS face support required')
    half=math.ceil(rule['metals']['Metal5']['width']/(2*dbu)-1e-8)
    free=(poly.sized(-half)&pya.Region(pya.Box(half,half,bounds[0]-half,bounds[1]-half))).merged()
    points=set()
    for polygon in free.each():
        box=polygon.bbox();points.add((box.center().x,box.center().y))
        for ring in [list(polygon.each_point_hull())]+[list(polygon.each_point_hole(i)) for i in range(polygon.holes())]:
            for i,p in enumerate(ring):
                q=ring[(i+1)%len(ring)];points.update(((p.x,p.y),((p.x+q.x)//2,(p.y+q.y)//2)))
        if len(points)>50000:return None,dict(code='FINITE_MINUS_CANDIDATE_BOUND')
    eligible=[]
    for x,y in points:
        if (pya.Region(pya.Box(x-half,y-half,x+half,y+half))-poly).is_empty():
            eligible.append([round(x*dbu,9),round(y*dbu,9)])
    eligible.sort(key=lambda p:(sum(abs(a-b) for a,b in zip(p,end)),p))
    attempts=[]
    for point in eligible[:64]:
        wire,detail=assembly._wire(point,end,shapes,metal='Metal5',allowed=allowed,rule=rule,dbu=dbu,bounds=bounds)
        attempts.append(dict(access_center_um=point,accepted=wire is not None,detail=detail))
        if wire is not None:return wire,dict(source_terminal=deepcopy(face),access_center_um=point,attempts=attempts)
    return None,dict(code='NO_FULL_WIDTH_INTERSTAGE_MINUS_ACCESS',attempts=attempts,search_complete=False)


def _queries(generated,audit,groups,rule):
    shape_groups={}
    for island in audit['conductive_islands']:
        for identity in island['source_shape_ids']:shape_groups.setdefault(identity,set()).add(island['conductive_group_id'])
    result=[]
    for shape in generated:
        names=[name for name in rule['metals'] if rule['masks'][name]==shape['layer_id']]
        if not names:continue
        actual=shape_groups.get(shape['id'],set())
        if len(actual)!=1:raise ValueError('Whole new metal needs one source group')
        group=next(iter(actual));endpoint=MINUS if group==groups[MINUS] else RESISTOR if group==groups[RESISTOR] else None
        if endpoint is None:raise ValueError('New metal joined an unrelated source net')
        result.append(dict(id=shape['id'],layer_id=shape['layer_id'],symbol=base.reader.METALS[names[0]],
            outer_um=deepcopy(shape['outer_um']),holes_um=deepcopy(shape['holes_um']),expected_endpoint=endpoint))
    if not result:raise ValueError('Complete new-metal queries required')
    return result


def plan(scene,parent,stack,*,rule,case='positive'):
    """Reuse full conservative BEOL screens; no process values or grid relaxation."""
    _case(case);a,b=_endpoints(parent);matching=parent['parent'];pins=first._terminals(matching)
    dbu=parent['dbu_um'];bounds=matching['reservation_size_dbu'];shapes=scene['flattened_shapes']
    if scene['source']['precision_m']*1e6!=dbu:raise ValueError('Exact source grid required')
    before=base._audit(scene,dict(terminals=pins),stack);contacts={p['id']:p for p in before['terminal_contacts']}
    groups=base._groups(before)
    if (len(contacts)!=len(pins) or before['unexpected_multinet_groups']
        or any(contacts[p]['contact_status']!='resolved' for p in (MINUS,RESISTOR,first.COLLECTOR,first.PLUS,BASE_RESISTOR,BASE_TRANSISTOR))
        or groups[first.COLLECTOR]!=groups[first.PLUS] or groups[BASE_RESISTOR]!=groups[BASE_TRANSISTOR]
        or len({groups[MINUS],groups[RESISTOR],groups[first.PLUS],groups[BASE_TRANSISTOR]})!=4):
        raise ValueError('Actual first leg/base route and four distinct endpoint groups required')
    def allowed(identity):
        return {sid for island in before['conductive_islands'] if island['conductive_group_id']==groups[identity]
                for sid in island['source_shape_ids']}
    probe=assembly.stack_proposal([0.,0.],rule,dbu)
    half=max(max(abs(r.bbox().left),abs(r.bbox().right)) for r in probe.values())
    space=math.ceil(max(v['spacing'] for v in rule['metals'].values())/dbu-1e-8)
    cap=next(row for row in matching['current_primitives']['occurrences'] if row['id']=='XC_INT')
    box=[cap['source_bbox_dbu'][i]+cap['translation_dbu'][i%2] for i in range(4)]
    xs={box[0]-space-half,box[2]+space+half,round(b['anchor_um'][0]/dbu)}
    ys={box[1]-space-half,box[3]+space+half,round(b['anchor_um'][1]/dbu)}
    candidates=sorted(((x,y) for x in xs for y in ys),key=lambda q:(abs(q[0]*dbu-b['anchor_um'][0])+abs(q[1]*dbu-b['anchor_um'][1]),q))
    result=dict(status='blocked',version=VERSION,case=case,new_polygons=[],native_queries=[],
        terminal_ids=[MINUS,RESISTOR],source_terminals=deepcopy([a,b]),rejected_candidates=[],
        search='At most nine source-edge external stacks; no feasibility/completeness claim',**_claims())
    for x,y in candidates:
        center=[x*dbu,y*dbu];regions=assembly.stack_proposal(center,rule,dbu)
        errors=assembly.screen_stack(regions,shapes,rule=rule,dbu=dbu,bounds=bounds)
        if errors:result['rejected_candidates'].append(dict(center_um=center,diagnostics=errors));continue
        generated=[]
        for name,region in regions.items():generated+=assembly._shape('second_interstage.stack.'+name,rule['masks'][name],region,dbu)
        combined=shapes+generated;target={r['id'] for r in generated}
        metal1,lower=assembly._collector_wire(b['anchor_um'],center,combined,source_ids=allowed(RESISTOR),
            target_ids=target,rule=rule,dbu=dbu,bounds=bounds)
        if metal1 is None:result['rejected_candidates'].append(dict(center_um=center,diagnostics=[lower]));continue
        metal5,upper=_metal5_wire(a,center,combined,allowed=allowed(MINUS)|target,rule=rule,dbu=dbu,bounds=bounds)
        if metal5 is None:result['rejected_candidates'].append(dict(center_um=center,diagnostics=[upper]));continue
        generated+=assembly._shape('second_interstage.resistor',rule['masks']['Metal1'],metal1,dbu)
        generated+=assembly._shape('second_interstage.minus',rule['masks']['Metal5'],metal5,dbu)
        after=base._audit(dict(scene,flattened_shapes=shapes+generated),dict(terminals=pins),stack)
        try:
            base.branch.check_partition(groups,base._groups(after),[(MINUS,RESISTOR)])
            if after['unexpected_multinet_groups']:raise ValueError('Foreign intended-net join')
            queries=_queries(generated,after,base._groups(after),rule)
        except ValueError as error:result['rejected_candidates'].append(dict(center_um=center,diagnostics=[str(error)]));continue
        if case=='missing_via1':
            generated=[r for r in generated if not r['id'].startswith('second_interstage.stack.Via1.')]
            after=base._audit(dict(scene,flattened_shapes=shapes+generated),dict(terminals=pins),stack)
            try:
                base.branch.check_partition(groups,base._groups(after),[])
                if after['unexpected_multinet_groups']:raise ValueError('Control changed foreign partition')
                queries=_queries(generated,after,base._groups(after),rule)
            except ValueError as error:
                result['rejected_candidates'].append(dict(center_um=center,diagnostics=['INDEPENDENT_CUT_NOT_OBSERVED',str(error)]));return result
        result.update(status='screened_second_interstage_access',new_polygons=generated,native_queries=queries,
            stack_center_um=center,resistor_access=lower,minus_access=upper,
            omitted_polygon=base._polygons(regions['Via1'],dbu) if case=='missing_via1' else None)
        return result
    return result


def _admit_first(owner,source_root,readback_root):
    """Re-read both actual native cases and selected rules inside one live owner."""
    witness=owner._admitted[3];root=_path(readback_root);first._capture_current_tree(witness,root)
    summary=first._captured_yaml(witness,root/'summary.yaml',max_bytes=32*1024**2)
    done=[];identities=[];positive=None;records=[]
    for case in ('positive','missing_via1'):
        retained=first._captured_yaml(witness,root/(case+'.yaml'),max_bytes=64*1024**2)
        native=_path(retained['observation']['native_root']);candidate=_path(retained['observation']['source_root'])
        actual=owner.inspect_native(native,candidate);record=actual['source'];report=actual['summary']
        if (not same(actual,retained) or record['case']!=case or report.get('case')!=case or report['expected_topology_observed'] is not True
            or type(report['device_count']) is not int or report['device_count']!=11):
            raise ValueError('Fresh exact first-leg positive/control saved evidence required')
        if case=='positive':
            if candidate!=source_root:raise ValueError('Exact positive first-leg source required')
            positive=actual
        identities.append(actual['observation']['request_binding']);records.append(record);done.append(deepcopy(report))
    for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
        if len({row[key] for row in identities})!=2:raise ValueError('Independent first-leg attempts required')
    for key in ('parent','source_binding','source_root','source_readback_root','source_artifact_id','source_request_binding','pdk_source','dbu_um','top_cell'):
        if not same(records[0][key],records[1][key]):raise ValueError('First-leg control ancestor changed')
    expected_cut=[p for p in records[0]['plan']['new_polygons'] if p['id'].startswith('interstage.stack.Via1.')]
    expected_rest=[p for p in records[0]['plan']['new_polygons'] if not p['id'].startswith('interstage.stack.Via1.')]
    if (len(expected_cut)!=1 or not same(expected_rest,records[1]['plan']['new_polygons'])
        or not same(records[1]['plan']['omitted_polygon'],[{k:p[k] for k in ('outer_um','holes_um')} for p in expected_cut])):
        raise ValueError('Exact independent first-leg Via1 omission required')
    selected=summary['selected_process'];execution=_path(selected['raw_refs']['execution'])
    if execution.name!='execution.yaml':raise ValueError('Actual first-leg selected-rule receipt required')
    first._capture_current_tree(witness,execution.parent)
    rule=first._captured_yaml(witness,execution.parent/'process-rule-plan.yaml',max_bytes=32*1024**2)
    profile=owner.parent()['profile'];record=positive['source']
    if (Path(rule['job_dir']).resolve()!=execution.parent or _path(rule['source_layout'])!=source_root/first.GDS
        or rule['top_cell']!=base.source.TOP or rule['rule_set']!='main_core' or rule['scope']!='rfic_component'
        or not same(rule['profile'],profile)
        or not same(rule['source_binding'],dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='pa_ch_00'))):
        raise ValueError('Exact first-leg positive source/rule binding required')
    first._capture_current_tree(witness,_path(rule['source_deck']))
    for key in ('source_technology','source_versions'):witness.file(_path(rule[key]))
    actual_rule=process_rule_check.collect(rule)
    if (not same(selected,actual_rule)
        or not same(actual_rule,first._captured_yaml(witness,execution.parent/'process-rule-result.yaml',max_bytes=32*1024**2))
        or actual_rule['execution_status']!='PROCESS_COMPLETED' or actual_rule['rule_status']!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
        or type(actual_rule['violation_count']) is not int or actual_rule['violation_count']!=0
        or not same(summary,dict(cases=done,selected_process=actual_rule,physical_qualified=False,rf_qualified=False,adopted=False))):
        raise ValueError('Complete first-leg native/control/rule readback required')
    owner.check();return positive,records


def _stage(method):
    @wraps(method)
    def guarded(self,*args,**kwargs):
        try:
            self.check()
            value=method(self,*args,**kwargs);self.check();return value
        except BaseException:
            self._closed=True
            raise
    return guarded


class _Operation:
    """Private extension of one freshly opened first-leg operation, not a token."""
    def __init__(self,owner,source,readback):
        self._owner=owner;self._source=source;self._readback=readback;self._closed=False;self._identities={}
        self._positive,self._cases=_admit_first(owner,source,readback)
        self._parent=self._positive['source'];_endpoints(self._parent)
        self._witness=owner._admitted[3];self._original=deepcopy(owner._admitted[1]);self._profile=owner.parent()['profile']
        self.check()

    def check(self):
        if self._closed:raise ValueError('Second-interstage operation closed')
        self._owner.check()

    def _render(self,*,artifact_id,case):
        import pya
        self.check();identifier(artifact_id,'artifact_id');_case(case)
        reserved=first._reserved_artifacts(*self._owner._admitted[:3],self._owner._admitted[4],
            self._parent['source_readback_root'],self._witness)
        reserved|={row['artifact_id'] for row in self._cases}
        if artifact_id in reserved:raise ValueError('Fresh second-leg artifact identity required')
        _,stack=base._process_inputs(self._parent['pdk_source'],self._witness);rule=assembly.rules(self._parent['pdk_source'])
        kl=pya.Layout();kl.read(str(self._source/first.GDS));top=kl.cell(base.source.TOP)
        if top is None or kl.dbu!=self._parent['dbu_um'] or kl.cell(CELL) is not None:raise ValueError('Exact unchanged first-leg top/grid required')
        proposal=plan(first._scene(kl,top),self._parent,stack,rule=rule,case=case)
        record=dict(schema=SCHEMA,version=VERSION,artifact_id=artifact_id,case=case,parent=deepcopy(self._parent),
            source_root=str(self._source),source_readback_root=str(self._readback),source_artifact_id=self._parent['artifact_id'],
            source_binding=deepcopy(self._parent['source_binding']),source_request_binding=deepcopy(self._positive['observation']['request_binding']),
            pdk_source=self._parent['pdk_source'],dbu_um=kl.dbu,top_cell=top.name,plan=proposal,
            expected_device_count=11,parent_transform=None,scope=SCOPE,**_claims())
        if proposal['status']=='screened_second_interstage_access':
            cell=kl.create_cell(CELL)
            for shape in proposal['new_polygons']:
                _,layer,datatype=shape['layer_id'].split(':')
                for poly in base._region(shape,kl.dbu).each():cell.shapes(kl.layer(int(layer),int(datatype))).insert(poly)
            top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
        self.check();return record,kl,top

    def _claim(self,root,record):
        identity=record['artifact_id'];value=(Path(root).absolute(),record['case'])
        if identity in self._identities and self._identities[identity]!=value:raise ValueError('Independent second-leg case artifacts required')
        self._identities[identity]=value

    @_stage
    def build(self,destination,*,artifact_id,case='positive'):
        record,kl,top=self._render(artifact_id=artifact_id,case=case);out=base._destination(destination,self._witness)
        self._claim(out,record);out.mkdir(parents=True,exist_ok=False)
        (out/'intended.sp').write_bytes(first._captured_bytes(self._witness,self._source/'intended.sp',max_bytes=64*1024**2))
        yaml_io.write_yaml(out/FILE,record,max_bytes=64*1024**2)
        if record['plan']['status']=='screened_second_interstage_access':top.write(str(out/GDS));first.bias._compare_top(kl,top,out/GDS)
        first._capture_current_tree(self._witness,out);self.check();return deepcopy(record)

    def _verify(self,root):
        root=_path(root);first._capture_current_tree(self._witness,root)
        retained=first._captured_yaml(self._witness,root/FILE,max_bytes=64*1024**2)
        if (retained.get('schema')!=SCHEMA or retained.get('version')!=VERSION
            or _path(retained['source_root'])!=self._source or _path(retained['source_readback_root'])!=self._readback):
            raise ValueError('Exact second-leg source/ancestry/version required')
        record,kl,top=self._render(artifact_id=retained['artifact_id'],case=retained['case'])
        if not same(record,retained):raise ValueError('Current second-leg source differs')
        if first._captured_bytes(self._witness,root/'intended.sp',max_bytes=64*1024**2)!=first._captured_bytes(self._witness,self._source/'intended.sp',max_bytes=64*1024**2):
            raise ValueError('Original eleven-device circuit changed')
        if record['plan']['status']=='screened_second_interstage_access':first.bias._compare_top(kl,top,root/GDS)
        elif (root/GDS).exists():raise ValueError('Blocked route cannot expose accepted geometry')
        self._claim(root,record);self.check();return record

    @_stage
    def verify(self,root):return deepcopy(self._verify(root))

    @_stage
    def prepare_native(self,root,destination,*,profile):
        record=self._verify(root)
        if record['plan']['status']!='screened_second_interstage_access' or not same(profile,self._profile):
            raise ValueError('Screened second leg and exact admitted native profile required')
        base._destination(destination,self._witness)
        request=base.extraction_request.prepare(GDS,'intended.sp',input_root=root,top_cell=base.source.TOP,
            profile=profile,destination=destination,context=_context(record,self._original),source_binding=record['source_binding'],
            geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
        yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',_expectation(record,self._original))
        self.check();return deepcopy(request)

    @_stage
    def inspect_native(self,job_dir,root):
        record=self._verify(root);result=_inspect_native(job_dir,root,record,self)
        self.check();return deepcopy(result)


@contextmanager
def _operation(source_root,readback_root,*,cancelled=None):
    source=_path(source_root);readback=_path(readback_root)
    bootstrap=base.reader._Witness();bootstrap.file(source/first.FILE)
    initial=first._captured_yaml(bootstrap,source/first.FILE,max_bytes=64*1024**2)
    if initial.get('schema')!=first.SCHEMA or initial.get('version')!=first.VERSION or initial.get('case')!='positive':
        raise ValueError('Exact positive first-interstage parent required')
    bootstrap.current()
    with first._operation(initial['source_root'],initial['source_readback_root'],cancelled=cancelled) as owner:
        witness=owner._admitted[3];bootstrap.current();witness.file(source/first.FILE)
        if witness.files[source/first.FILE]!=bootstrap.files[source/first.FILE]:raise ValueError('First-leg source changed during admission')
        operation=_Operation(owner,source,readback)
        try:yield operation;operation.check()
        finally:operation._closed=True;operation._identities.clear()


def build(source_root,readback_root,destination,*,artifact_id,case='positive',cancelled=None):
    with _operation(source_root,readback_root,cancelled=cancelled) as op:return op.build(destination,artifact_id=artifact_id,case=case)


@contextmanager
def _record_operation(root,*,cancelled=None):
    root=_path(root);bootstrap=base.reader._Witness();bootstrap.file(root/FILE)
    record=first._captured_yaml(bootstrap,root/FILE,max_bytes=64*1024**2)
    if record.get('schema')!=SCHEMA or record.get('version')!=VERSION:raise ValueError('Explicit second-leg source required')
    with _operation(record['source_root'],record['source_readback_root'],cancelled=cancelled) as op:
        bootstrap.current();op._witness.file(root/FILE)
        if op._witness.files[root/FILE]!=bootstrap.files[root/FILE]:raise ValueError('Second-leg source changed during admission')
        yield op;bootstrap.current();op.check()


def verify(root,*,cancelled=None):
    with _record_operation(root,cancelled=cancelled) as op:return op.verify(root)


def prepare_native(root,destination,*,profile,cancelled=None):
    with _record_operation(root,cancelled=cancelled) as op:return op.prepare_native(root,destination,profile=profile)


def inspect_native(job_dir,source_root,*,cancelled=None):
    with _record_operation(source_root,cancelled=cancelled) as op:return op.inspect_native(job_dir,source_root)


def _context(record,original):
    value=first._context(record['parent'],original)
    value['second_interstage']=dict(version=VERSION,case=record['case'],terminal_ids=[MINUS,RESISTOR],
        native_queries=deepcopy(record['plan']['native_queries']),scope=SCOPE)
    return value


def _expectation(record,original):
    primitives=first._oracle(record['parent'],original);primitives['artifact_id']=record['artifact_id']
    return dict(primitives=primitives,queries=record['plan']['native_queries'],first_leg_queries=record['parent']['plan']['native_queries'])


def assess_native(baseline,current,record):
    issues=[];joined=False
    try:
        _case(record['case'])
        if (not same(baseline['request_binding'],record['source_request_binding'])
            or current['request_binding']['geometry_artifact_id']!=record['artifact_id']
            or current['request_binding']['source_revision_id']!=record['source_binding']['design_revision_id']
            or current['request_binding']['component_id']!='pa_ch_00'):raise ValueError('Exact second-leg source identities required')
        for key in ('profile_id','source_revision_id','top_cell','dbu_um'):
            if not same(current['request_binding'][key],baseline['request_binding'][key]):raise ValueError('Exact profile/revision/top/grid required')
        for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
            if current['request_binding'][key]==baseline['request_binding'][key]:raise ValueError('Independent second-leg native attempt required')
        old_inventory,old=assembly._partition(baseline,11);inventory,new=assembly._partition(current,11)
        if not same(old_inventory,inventory):raise ValueError('All eleven primitive identities, parameters and roles required')
        for pin,identity,role in ((MINUS,'XC_INT','mim_btm'),(RESISTOR,'XS2_R1','rhigh_1'),
            (first.PLUS,'XC_INT','mim_top'),(first.COLLECTOR,'XS1_npn13G3','C'),
            (BASE_RESISTOR,'XS2_R1','rhigh_2'),(BASE_TRANSISTOR,'XS2_npn13G3','B')):
            key=('pin',pin);device=('primitive',identity,role)
            if not old.get(key) or not new.get(key) or old.get(device)!=old[key] or new.get(device)!=new[key]:
                raise ValueError('Whole source finite pin and corresponding native role required')
        if (old[('pin',first.PLUS)]!=old[('pin',first.COLLECTOR)]
            or old[('pin',BASE_RESISTOR)]!=old[('pin',BASE_TRANSISTOR)]
            or old[('pin',MINUS)]==old[('pin',RESISTOR)]):raise ValueError('Actual first/base connections and initially open second edge required')
        for report,groups in ((baseline,old),(current,new)):
            faces=dict(report['prior_emitter_landings']);faces['output']=report['output_observation']
            if set(faces)!={'1','2','output'}:raise ValueError('Both emitter and output faces required')
            for key,face in faces.items():
                prior=baseline['output_observation'] if key=='output' else baseline['prior_emitter_landings'][key]
                if face['support_status']!='OBSERVED' or len(face['full_pin_net_ids'])!=1 or not same(face['source_terminal'],prior['source_terminal']):
                    raise ValueError('Prior finite access lost or relabelled')
                groups[('retained_face',face['source_terminal']['id'])]=face['full_pin_net_ids'][0]
        base.branch.check_partition(old,new,[(('pin',MINUS),('pin',RESISTOR))] if record['case']=='positive' else [])
        joined=new[('pin',MINUS)]==new[('pin',RESISTOR)]
        if joined!=(record['case']=='positive'):raise ValueError('Exact causal second-leg Via1 partition required')
        for queries,observed in ((record['plan']['native_queries'],current['route_observations']),
                (record['parent']['plan']['native_queries'],current['first_leg_observations'])):
            if not queries or len(queries)!=len(observed):raise ValueError('Every full current and prior route polygon required')
            for query,item in zip(queries,observed,strict=True):
                if (not same(query,item['query']) or item['support']['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'
                    or item['support']['net_ids']!=[new[('pin',query['expected_endpoint'])]]):raise ValueError('Full route source/native support changed')
        if current.get('unavailable_conductor_symbols'):raise ValueError('Required native conductor unavailable')
    except (ValueError,KeyError,TypeError,IndexError) as error:issues.append(dict(code='SECOND_INTERSTAGE_ROUTE_UNESTABLISHED',detail=str(error)))
    return dict(schema='metahz.rfic-second-interstage-assessment/1',request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']),case=record['case'],
        expected_topology_observed=not issues,interstage_minus_resistor_plus_same_saved_net=joined,
        device_count=len(current['saved_inventory']['devices']),diagnostics=issues,scope=SCOPE,**_claims())


def _inspect_native(job_dir,source_root,record,op):
    import pya
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=_path(job_dir);source_root=_path(source_root);witness=op._witness;first._capture_current_tree(witness,root)
    if record['plan']['status']!='screened_second_interstage_access':raise ValueError('Blocked second leg cannot enter native readback')
    request=first._captured_yaml(witness,root/'request.yaml');base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
        or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
        or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_context(record,op._original))
        or _path(request['inputs']['layout']['source_path'])!=source_root/GDS
        or _path(request['inputs']['intended']['source_path'])!=source_root/'intended.sp'):
        raise ValueError('Exact second-leg native/source binding required')
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,op._profile):raise ValueError('Actual admitted profile changed')
    receipt=base.reader._receipt(root,request);expectation=_expectation(record,op._original);expected=expectation['primitives']
    if not same(first._captured_yaml(witness,root/'source-expectation.yaml'),expectation):raise ValueError('Independent primitive/route oracle changed')
    result=first._captured_yaml(witness,root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(first._captured_yaml(witness,root/'extraction-plan.yaml'),exit_code=0)
    if (result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'}
        or result['process_rules']!={'status':'not_requested'} or result['reduction_map']):raise ValueError('Unreduced actual source recognition required')
    raw=first._captured_json(witness,root/'native/raw-extraction.json',max_bytes=database.MAX_JSON_BYTES)
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    queries=record['plan']['native_queries']+record['parent']['plan']['native_queries']
    symbols=({base.reader.METALS[p['terminal']['layer']] for d in expected['devices'] if d['family']!='inductor' for p in d['pins']}
        |set(support['symbols'])|{q['symbol'] for q in queries})
    matching=record['parent']['parent'];landings=first.emitter.access_plans(matching['prior_routes'],positive_only=True)
    symbols|={base.reader.METALS[p['landing']['layer']] for p in landings}
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in sorted(symbols):
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat private PA native top required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.second_interstage.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',
                    native_layer_symbol=symbol,source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(expected,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(expected,saved,request=request)
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=base.reader.assess(expected,saved,pins,local),strict_raw_saved_replay=database.compare(raw,saved),
        native_contact_regions=regions,unavailable_conductor_symbols=unavailable,execution_receipt=receipt,
        source_root=str(source_root),native_root=str(root),
        output_observation=assembly.observe_output(matching['plan']['external_face'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        prior_emitter_landings={str(p['stage']):first.emitter.observe_landing(p['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']) for p in landings},
        route_observations=first.observe_route(record['plan'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        first_leg_observations=first.observe_route(record['parent']['plan'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']))
    summary=assess_native(op._positive['observation'],current,record);op.check()
    return dict(schema='metahz.rfic-second-interstage-readback/1',source=record,observation=current,summary=summary,**_claims())
