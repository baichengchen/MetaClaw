"""Finite RF_IN TopMetal1 access after independently admitted input matching.

This adds one conductor face, not an external source, return, wave port or
compact device. The source circuit and every existing physical mask remain.
"""
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import math
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import amplifier_input_matching_route as input_route
from . import extraction_backend, extraction_database as database, process_rule_check

first=input_route.first
base=input_route.base
assembly=input_route.assembly
SCHEMA='metahz.rfic-input-access/1'
VERSION='selected-eleven-input-topmetal1-face-20261005-v1'
FILE='input-access.yaml'
GDS='input-access.gds'
CELL='pa_input_topmetal1_access'
SOURCE=input_route.PLUS
LANDING='pa_ch_00.input_access.RF_IN'
CASES=('positive','wire_gap')
SCOPE=('Finite external TopMetal1 RF_IN face only; no external source/return, wave port, '
       'impedance, support-circuit completion, full LVS or loaded RF qualification')


def _claims():
    return dict(physical_qualified=False,rf_qualified=False,adopted=False,full_lvs=False,
        body_access_qualified=False,complete_matching_network_connected=False,
        external_source_connected=False,external_supply_connected=False,external_return_connected=False,
        is_wave_port=False,reference_terminal_id=None,extracted_impedance=None)


def _case(case):
    if case not in CASES:raise ValueError('Explicit positive or interior wire-gap case required')


_path=input_route._path


def _matching(parent):return input_route._matching(parent['parent'])


def endpoint(parent):
    if (parent.get('schema')!=input_route.SCHEMA or parent.get('version')!=input_route.VERSION
        or parent.get('case')!='positive' or parent['plan']['status']!='screened_input_matching_access'):
        raise ValueError('Exact admitted positive input-matching source required')
    input_route._endpoints(parent['parent']);matching=_matching(parent)
    pin=assembly._pin(dict(terminals=first._terminals(matching)),SOURCE,'TopMetal1','PLUS','RF_IN')
    if pin['device_id']!='pa_ch_00.XS1_CQ' or pin['gds_layer']!=126 or pin['datatype']!=2:
        raise ValueError('Exact finite selected CQ top-plate ownership required')
    for ring in [pin['polygon_um'],*pin.get('holes_um',[])]:
        for point in ring:
            for coordinate in point:base.source.exact._units(coordinate,.005)
    return pin


def _landing(pin,region,dbu):
    polygons=base._polygons(region,dbu)
    if len(polygons)!=1 or polygons[0]['holes_um']:raise ValueError('One finite input landing required')
    value=deepcopy(pin)
    value.update(id=LANDING,device_id='pa_ch_00.input_access',terminal='external_input_face',datatype=0,
        polygon_um=polygons[0]['outer_um'],holes_um=[],anchor_um=None,
        circuit_binding=dict(device='input_access',pin='external',net='RF_IN',physical_net_verified=False),
        evidence=dict(kind='generated_external_metal_face',generator_version=VERSION,
            source_terminal_id=SOURCE,compact_device_terminal=False),**_claims())
    value.pop('position_m',None);value.pop('position_3d_m',None)
    return value


def _queries(polygons,audit,groups,rule):
    support={}
    for island in audit['conductive_islands']:
        for identity in island['source_shape_ids']:support.setdefault(identity,set()).add(island['conductive_group_id'])
    result=[]
    for row in polygons:
        observed=support.get(row['id'],set())
        if len(observed)!=1:raise ValueError('Whole new input wire requires one source group')
        group=next(iter(observed))
        terminal=SOURCE if group==groups[SOURCE] else LANDING if group==groups[LANDING] else None
        if terminal is None:raise ValueError('Input access joined unrelated material')
        result.append(dict(id=row['id'],layer_id=rule['masks']['TopMetal1'],symbol=base.reader.METALS['TopMetal1'],
            outer_um=deepcopy(row['outer_um']),holes_um=deepcopy(row['holes_um']),expected_endpoint=terminal))
    if not result:raise ValueError('Full new input metal queries required')
    return result


def plan(scene,parent,stack,*,rule,case='positive',extension_um=12.):
    """Screen finite orthogonal extensions; a bounded search is not proof of fit."""
    import pya
    _case(case);pin=endpoint(parent);matching=_matching(parent);pins=first._terminals(matching)
    dbu=parent['dbu_um'];shapes=scene['flattened_shapes'];bounds=matching['reservation_size_dbu']
    if dbu!=.005 or scene['source']['precision_m']*1e6!=dbu or rule['grid_um']!=dbu:
        raise ValueError('Exact five-nanometre source and process grids required')
    if type(extension_um) not in (int,float) or not math.isfinite(extension_um) or extension_um<=0:
        raise ValueError('Positive finite input-access design extension required')
    extension=base.source.exact._units(extension_um,dbu)
    if len({row['id'] for row in shapes})!=len(shapes):raise ValueError('Unique original source objects required')
    before=base._audit(scene,dict(terminals=pins),stack);contacts={p['id']:p for p in before['terminal_contacts']}
    groups=base._groups(before)
    edges=input_route._required_edges()+[(input_route.MINUS,input_route.RESISTOR)]
    required={SOURCE,'pa_ch_00.LS1_LQ.LA',input_route.BASE_RESISTOR}|{p for edge in edges for p in edge}
    if (len(contacts)!=len(pins) or before['unexpected_multinet_groups']
        or any(contacts[p]['contact_status']!='resolved' for p in required)
        or any(groups[a]!=groups[b] for a,b in edges)
        or len({groups[p] for p in (SOURCE,input_route.MINUS,input_route.BASE_RESISTOR,'pa_ch_00.LS1_LQ.LA')})!=4
        or {p for p in groups if groups[p]==groups[SOURCE]}!={SOURCE}):
        raise ValueError('Complete cumulative routes and isolated RF_IN top plate required')
    allowed={sid for island in before['conductive_islands'] if island['conductive_group_id']==groups[SOURCE]
        for sid in island['source_shape_ids']}
    source=assembly._union([s for s in shapes if s['id'] in allowed and s['layer_id']==rule['masks']['TopMetal1']],dbu)
    face=base._region(dict(outer_um=pin['polygon_um'],holes_um=pin.get('holes_um',[])),dbu).merged()
    box=face.bbox();base._manhattan(face)
    if face.count()!=1 or face.area()!=box.area() or not (face-source).is_empty():
        raise ValueError('Exact fully supported rectangular CQ top face required')
    limits=rule['metals']['TopMetal1'];half=math.ceil(limits['width']/(2*dbu)-1e-8);width=2*half
    gap=math.ceil(limits['spacing']/dbu-1e-8)
    if width<2 or gap<1 or extension<=gap+4*width:raise ValueError('Extension too short for an independent interior gap')
    candidates=[]
    for y in sorted({box.bottom+half,box.top-half,(box.bottom+box.top)//2}):
        if box.bottom+half<=y<=box.top-half:
            candidates.extend([('left',(box.left+half,y),(box.left-extension+half,y)),
                ('right',(box.right-half,y),(box.right+extension-half,y))])
    for x in sorted({box.left+half,box.right-half,(box.left+box.right)//2}):
        if box.left+half<=x<=box.right-half:
            candidates.extend([('down',(x,box.bottom+half),(x,box.bottom-extension+half)),
                ('up',(x,box.top-half),(x,box.top+extension-half))])
    result=dict(status='blocked',version=VERSION,case=case,extension_um=extension_um,source_terminal=deepcopy(pin),
        original_anchor_unchanged=deepcopy(pin['anchor_um']),new_polygons=[],native_queries=[],landing=None,
        rejected_candidates=[],search='At most twelve exact orthogonal source-face extensions; no completeness claim',**_claims())
    for direction,start,end in candidates:
        pad=pya.Region(pya.Box(end[0]-half,end[1]-half,end[0]+half,end[1]+half))
        if not (pad&source).is_empty():continue
        wire,detail=assembly._wire([v*dbu for v in start],[v*dbu for v in end],shapes,
            metal='TopMetal1',allowed=allowed,rule=rule,dbu=dbu,bounds=bounds)
        if wire is None:result['rejected_candidates'].append(dict(direction=direction,start_dbu=list(start),detail=detail));continue
        # Only straight local access is admitted here. A detour is a different
        # proposal and cannot turn this control into a second route search.
        expected=pya.Region(pya.Box(min(start[0],end[0])-half,min(start[1],end[1])-half,
            max(start[0],end[0])+half,max(start[1],end[1])+half))
        if not (wire^expected).is_empty():
            result['rejected_candidates'].append(dict(direction=direction,codes=['NOT_STRAIGHT_LOCAL_ACCESS']));continue
        port=_landing(pin,pad,dbu)
        positive=assembly._shape('input_access.wire',rule['masks']['TopMetal1'],wire,dbu)
        after=base._audit(dict(scene,flattened_shapes=shapes+positive),dict(terminals=pins+[port]),stack)
        old=dict(groups);old[LANDING]=('new_input_landing',LANDING)
        try:
            base.branch.check_partition(old,base._groups(after),[(SOURCE,LANDING)])
            if after['unexpected_multinet_groups']:raise ValueError('Foreign circuit join')
            _queries(positive,after,base._groups(after),rule)
        except ValueError as error:
            result['rejected_candidates'].append(dict(direction=direction,codes=[str(error)]));continue
        cut=None;generated=positive
        if case=='wire_gap':
            wb=wire.bbox()
            if direction in ('left','right'):
                low,high=(wb.left+width,box.left) if direction=='left' else (box.right,wb.right-width)
                mid=(low+high)//2;cut=pya.Region(pya.Box(mid-gap//2,wb.bottom-1,mid-gap//2+gap,wb.top+1))
            else:
                low,high=(wb.bottom+width,box.bottom) if direction=='down' else (box.top,wb.top-width)
                mid=(low+high)//2;cut=pya.Region(pya.Box(wb.left-1,mid-gap//2,wb.right+1,mid-gap//2+gap))
            split=(wire-cut).merged()
            bad=(not (cut&(source+pad)).is_empty() or split.count()!=2 or (split+source).merged().count()!=2
                or not split.width_check(width).is_empty() or not split.space_check(gap).is_empty()
                or (limits['area'] is not None and any(p.area()*dbu**2+1e-12<limits['area'] for p in split.each())))
            if bad:
                result['rejected_candidates'].append(dict(direction=direction,codes=['NONDISCRIMINATING_OR_INVALID_INTERIOR_GAP']))
                return result
            generated=assembly._shape('input_access.wire',rule['masks']['TopMetal1'],split,dbu)
            after=base._audit(dict(scene,flattened_shapes=shapes+generated),dict(terminals=pins+[port]),stack)
            base.branch.check_partition(old,base._groups(after),[])
            if after['unexpected_multinet_groups']:raise ValueError('Gap changed foreign circuit-net joins')
        result.update(status='screened_input_access',new_polygons=generated,landing=port,direction=direction,
            start_dbu=list(start),end_dbu=list(end),positive_polygons=positive,access=detail,
            control_polygon=None if cut is None else base._polygons(cut,dbu),
            native_queries=_queries(generated,after,base._groups(after),rule))
        return result
    return result


def _admit_input(owner,source_root,readback_root):
    """Re-import both exact upstream cases and their selected process result."""
    witness=owner._witness;root=_path(readback_root);first._capture_current_tree(witness,root)
    summary=first._captured_yaml(witness,root/'summary.yaml',max_bytes=32*1024**2)
    done=[];identities=[];positive=None;records=[]
    for case in ('positive','missing_via1'):
        retained=first._captured_yaml(witness,root/(case+'.yaml'),max_bytes=64*1024**2)
        native=_path(retained['observation']['native_root']);candidate=_path(retained['observation']['source_root'])
        actual=owner.inspect_native(native,candidate);record=actual['source'];report=actual['summary']
        if (not same(actual,retained) or record['case']!=case or report.get('case')!=case
            or report['expected_topology_observed'] is not True or type(report['device_count']) is not int
            or report['device_count']!=11 or report['input_minus_resistor_plus_same_saved_net'] is not (case=='positive')):
            raise ValueError('Fresh exact input-matching positive and causal control required')
        if case=='positive':
            if candidate!=source_root:raise ValueError('Exact positive input-matching source required')
            positive=actual
        identities.append(actual['observation']['request_binding']);records.append(record);done.append(deepcopy(report))
    for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
        if len({row[key] for row in identities})!=2:raise ValueError('Independent input-matching attempts required')
    a,b=records
    for key in ('parent','source_binding','source_root','source_readback_root','source_artifact_id','source_request_binding','pdk_source','dbu_um','top_cell'):
        if not same(a[key],b[key]):raise ValueError('Input-matching control ancestor changed')
    for key in ('source_terminals','terminal_ids','stack_center_um','resistor_access','minus_access'):
        if not same(a['plan'][key],b['plan'][key]):raise ValueError('Input control changed the positive route')
    cut=[p for p in a['plan']['new_polygons'] if p['id'].startswith('input_matching.stack.Via1.')]
    rest=[p for p in a['plan']['new_polygons'] if not p['id'].startswith('input_matching.stack.Via1.')]
    if (len(cut)!=1 or a['plan']['omitted_polygon'] is not None or not same(rest,b['plan']['new_polygons'])
        or not same(b['plan']['omitted_polygon'],[{k:p[k] for k in ('outer_um','holes_um')} for p in cut])):
        raise ValueError('Exact single new Via1 causal omission required')
    selected=summary['selected_process'];execution=_path(selected['raw_refs']['execution'])
    if execution.name!='execution.yaml':raise ValueError('Actual input-matching selected-rule receipt required')
    first._capture_current_tree(witness,execution.parent)
    rule=first._captured_yaml(witness,execution.parent/'process-rule-plan.yaml',max_bytes=32*1024**2)
    profile=owner._profile;record=positive['source']
    if (Path(rule['job_dir']).resolve()!=execution.parent or _path(rule['source_layout'])!=source_root/input_route.GDS
        or rule['top_cell']!=base.source.TOP or rule['rule_set']!='main_core' or rule['scope']!='rfic_component'
        or not same(rule['profile'],profile)
        or not same(rule['source_binding'],dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='pa_ch_00'))):
        raise ValueError('Exact input-matching positive source/rule binding required')
    first._capture_current_tree(witness,_path(rule['source_deck']))
    for key in ('source_technology','source_versions'):witness.file(_path(rule[key]))
    actual_rule=process_rule_check.collect(rule)
    if (not same(selected,actual_rule)
        or not same(actual_rule,first._captured_yaml(witness,execution.parent/'process-rule-result.yaml',max_bytes=32*1024**2))
        or actual_rule['execution_status']!='PROCESS_COMPLETED' or actual_rule['rule_status']!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
        or type(actual_rule['violation_count']) is not int or actual_rule['violation_count']!=0
        or not same(summary,dict(cases=done,selected_process=actual_rule,physical_qualified=False,rf_qualified=False,adopted=False))):
        raise ValueError('Complete input-matching native/control/rule readback required')
    owner.check();return positive,records


def _stage(method):
    @wraps(method)
    def guarded(self,*args,**kwargs):
        try:
            self.check();value=method(self,*args,**kwargs);self.check();return value
        except BaseException:
            self._closed=True
            raise
    return guarded


class _Operation:
    """One live input-matching owner; never persisted or accepted from a caller."""
    def __init__(self,owner,source,readback):
        self._owner=owner;self._source=source;self._readback=readback;self._closed=False;self._identities={}
        self._positive,self._cases=_admit_input(owner,source,readback)
        self._parent=self._positive['source'];endpoint(self._parent)
        self._witness=owner._witness;self._original=deepcopy(owner._original);self._profile=deepcopy(owner._profile)
        self.check()

    def check(self):
        if self._closed:raise ValueError('Input-access operation closed')
        self._owner.check()

    def _render(self,*,artifact_id,case,extension_um):
        import pya
        self.check();identifier(artifact_id,'artifact_id');_case(case)
        first_owner=self._owner._owner._owner._owner
        reserved=first._reserved_artifacts(*first_owner._admitted[:3],first_owner._admitted[4],
            self._parent['parent']['parent']['parent']['source_readback_root'],self._witness)
        for cases in (self._cases,self._owner._cases,self._owner._owner._cases,self._owner._owner._owner._cases):
            reserved|={row['artifact_id'] for row in cases}
        if artifact_id in reserved:raise ValueError('Fresh input-access artifact identity required')
        _,stack=base._process_inputs(self._parent['pdk_source'],self._witness);rule=assembly.rules(self._parent['pdk_source'])
        kl=pya.Layout();kl.read(str(self._source/input_route.GDS));top=kl.cell(base.source.TOP)
        if top is None or kl.dbu!=self._parent['dbu_um'] or kl.cell(CELL) is not None:raise ValueError('Exact cumulative input source/top/grid required')
        proposal=plan(first._scene(kl,top),self._parent,stack,rule=rule,case=case,extension_um=extension_um)
        record=dict(schema=SCHEMA,version=VERSION,artifact_id=artifact_id,case=case,parent=deepcopy(self._parent),
            source_root=str(self._source),source_readback_root=str(self._readback),source_artifact_id=self._parent['artifact_id'],
            source_binding=deepcopy(self._parent['source_binding']),source_request_binding=deepcopy(self._positive['observation']['request_binding']),
            pdk_source=self._parent['pdk_source'],dbu_um=kl.dbu,top_cell=top.name,plan=proposal,
            expected_device_count=11,parent_transform=None,scope=SCOPE,**_claims())
        if proposal['status']=='screened_input_access':
            cell=kl.create_cell(CELL)
            for shape in proposal['new_polygons']:
                _,layer,datatype=shape['layer_id'].split(':')
                for poly in base._region(shape,kl.dbu).each():cell.shapes(kl.layer(int(layer),int(datatype))).insert(poly)
            top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
        self.check();return record,kl,top

    def _claim(self,root,record):
        identity=record['artifact_id'];value=(Path(root).absolute(),record['case'])
        if identity in self._identities and self._identities[identity]!=value:raise ValueError('Independent input-access case artifacts required')
        self._identities[identity]=value

    @_stage
    def build(self,destination,*,artifact_id,case='positive',extension_um=12.):
        record,kl,top=self._render(artifact_id=artifact_id,case=case,extension_um=extension_um);out=base._destination(destination,self._witness)
        self._claim(out,record);out.mkdir(parents=True,exist_ok=False)
        (out/'intended.sp').write_bytes(first._captured_bytes(self._witness,self._source/'intended.sp',max_bytes=64*1024**2))
        yaml_io.write_yaml(out/FILE,record,max_bytes=64*1024**2)
        if record['plan']['status']=='screened_input_access':top.write(str(out/GDS));first.bias._compare_top(kl,top,out/GDS)
        first._capture_current_tree(self._witness,out);self.check();return deepcopy(record)

    def _verify(self,root):
        root=_path(root);first._capture_current_tree(self._witness,root)
        retained=first._captured_yaml(self._witness,root/FILE,max_bytes=64*1024**2)
        if (retained.get('schema')!=SCHEMA or retained.get('version')!=VERSION
            or _path(retained['source_root'])!=self._source or _path(retained['source_readback_root'])!=self._readback):
            raise ValueError('Exact input-access source/ancestry/version required')
        record,kl,top=self._render(artifact_id=retained['artifact_id'],case=retained['case'],extension_um=retained['plan']['extension_um'])
        if not same(record,retained):raise ValueError('Current input-access source differs')
        if first._captured_bytes(self._witness,root/'intended.sp',max_bytes=64*1024**2)!=first._captured_bytes(self._witness,self._source/'intended.sp',max_bytes=64*1024**2):
            raise ValueError('Original eleven-device circuit changed')
        if record['plan']['status']=='screened_input_access':first.bias._compare_top(kl,top,root/GDS)
        elif (root/GDS).exists():raise ValueError('Blocked access cannot expose accepted geometry')
        self._claim(root,record);self.check();return record

    @_stage
    def verify(self,root):return deepcopy(self._verify(root))

    @_stage
    def prepare_native(self,root,destination,*,profile):
        record=self._verify(root)
        if record['plan']['status']!='screened_input_access' or not same(profile,self._profile):
            raise ValueError('Screened input access and exact admitted native profile required')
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
    bootstrap=base.reader._Witness();bootstrap.file(source/input_route.FILE)
    initial=first._captured_yaml(bootstrap,source/input_route.FILE,max_bytes=64*1024**2)
    if initial.get('schema')!=input_route.SCHEMA or initial.get('version')!=input_route.VERSION or initial.get('case')!='positive':
        raise ValueError('Exact positive input-matching parent required')
    bootstrap.current()
    with input_route._operation(initial['source_root'],initial['source_readback_root'],cancelled=cancelled) as owner:
        witness=owner._witness;bootstrap.current();witness.file(source/input_route.FILE)
        if witness.files[source/input_route.FILE]!=bootstrap.files[source/input_route.FILE]:raise ValueError('Input source changed during admission')
        operation=_Operation(owner,source,readback)
        try:yield operation;operation.check()
        finally:operation._closed=True;operation._identities.clear()


def build(source_root,readback_root,destination,*,artifact_id,case='positive',extension_um=12.,cancelled=None):
    with _operation(source_root,readback_root,cancelled=cancelled) as op:
        return op.build(destination,artifact_id=artifact_id,case=case,extension_um=extension_um)


@contextmanager
def _record_operation(root,*,cancelled=None):
    root=_path(root);bootstrap=base.reader._Witness();bootstrap.file(root/FILE)
    record=first._captured_yaml(bootstrap,root/FILE,max_bytes=64*1024**2)
    if record.get('schema')!=SCHEMA or record.get('version')!=VERSION:raise ValueError('Explicit input-access source required')
    with _operation(record['source_root'],record['source_readback_root'],cancelled=cancelled) as op:
        bootstrap.current();op._witness.file(root/FILE)
        if op._witness.files[root/FILE]!=bootstrap.files[root/FILE]:raise ValueError('Input-access source changed during admission')
        yield op;bootstrap.current();op.check()


def verify(root,*,cancelled=None):
    with _record_operation(root,cancelled=cancelled) as op:return op.verify(root)


def prepare_native(root,destination,*,profile,cancelled=None):
    with _record_operation(root,cancelled=cancelled) as op:return op.prepare_native(root,destination,profile=profile)


def inspect_native(job_dir,source_root,*,cancelled=None):
    with _record_operation(source_root,cancelled=cancelled) as op:return op.inspect_native(job_dir,source_root)


def _context(record,original):
    value=input_route._context(record['parent'],original)
    value['input_access']=dict(version=VERSION,case=record['case'],source_terminal_id=SOURCE,
        landing=deepcopy(record['plan']['landing']),native_queries=deepcopy(record['plan']['native_queries']),scope=SCOPE)
    return value


def _prior_plans(record):
    return [('input_matching_observations',record['parent']['plan']),*input_route._prior_plans(record['parent'])]


def _retained_route_queries(record):return input_route._retained_route_queries(record['parent'])


def _expectation(record,original):
    primitives=input_route._expectation(record['parent'],original)['primitives'];primitives['artifact_id']=record['artifact_id']
    return dict(primitives=primitives,queries=record['plan']['native_queries'],landing=deepcopy(record['plan']['landing']),
        prior_queries={name:deepcopy(plan['native_queries']) for name,plan in _prior_plans(record)},
        retained_route_queries=_retained_route_queries(record))


def observe_landing(landing,regions,*,source_dbu_um,native_dbu_um):
    """Exact full TopMetal1 face; no nearest-net or point fallback."""
    import pya
    if (landing['id']!=LANDING or landing['layer']!='TopMetal1' or landing['gds_layer']!=126 or landing['datatype']!=0
        or landing['terminal']!='external_input_face' or landing.get('holes_um')!=[]
        or landing['evidence']!=dict(kind='generated_external_metal_face',generator_version=VERSION,
            source_terminal_id=SOURCE,compact_device_terminal=False)
        or landing['is_wave_port'] is not False or landing['reference_terminal_id'] is not None
        or landing['circuit_binding']!=dict(device='input_access',pin='external',net='RF_IN',physical_net_verified=False)):
        raise ValueError('Exact generated external input face required')
    polygon=database.source_polygon_dbu(landing['polygon_um'],[],source_dbu_um=source_dbu_um,native_dbu_um=native_dbu_um)
    face=base.reader._polygon_region(polygon)
    if face.is_empty():raise ValueError('Finite external input face required')
    by_net={};ids=set();symbol=base.reader.METALS['TopMetal1']
    for row in regions:
        if row['id'] in ids or row['coordinate_frame']!='NATIVE_NET_CIRCUIT_LOCAL' or row['dbu_um']!=native_dbu_um:
            raise ValueError('Exact unique native circuit-local polygon regions required')
        ids.add(row['id'])
        if row['native_layer_symbol']!=symbol:continue
        net=row['net_id']
        if not isinstance(net,str) or not net:raise ValueError('Actual native net identity required')
        by_net.setdefault(net,pya.Region())
        for coordinates in row['polygons']:by_net[net]+=base.reader._polygon_region(coordinates)
    nets=sorted(net for net,region in by_net.items() if (face-region).is_empty())
    return dict(full_pin_net_ids=nets,source_polygon_dbu=polygon,source_terminal=deepcopy(landing),
        association_scope='SOURCE_FINITE_EXTERNAL_INPUT_FACE',native_symbols=[symbol],
        support_status='OBSERVED' if len(nets)==1 else 'UNKNOWN',**_claims())


def assess_native(baseline,current,record):
    issues=[];joined=False
    try:
        _case(record['case'])
        if (not same(baseline['request_binding'],record['source_request_binding'])
            or current['request_binding']['geometry_artifact_id']!=record['artifact_id']
            or current['request_binding']['source_revision_id']!=record['source_binding']['design_revision_id']
            or current['request_binding']['component_id']!='pa_ch_00'):
            raise ValueError('Exact input-access source identities required')
        if record['dbu_um']!=.005 or current['request_binding']['dbu_um']!=.001:
            raise ValueError('Exact five-nanometre source and one-nanometre native grids required')
        for key in ('profile_id','source_revision_id','top_cell','dbu_um'):
            if not same(current['request_binding'][key],baseline['request_binding'][key]):raise ValueError('Exact profile/revision/top/grid required')
        for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
            if current['request_binding'][key]==baseline['request_binding'][key]:raise ValueError('Independent input-access native attempt required')
        old_inventory,old=assembly._partition(baseline,11);inventory,new=assembly._partition(current,11)
        if not same(old_inventory,inventory):raise ValueError('All eleven primitive identities, parameters and roles required')
        roles=[(SOURCE,'XS1_CQ','mim_top'),(input_route.MINUS,'XS1_CQ','mim_btm'),
            (input_route.RESISTOR,'XS1_R1','rhigh_1'),(input_route.BASE_RESISTOR,'XS1_R1','rhigh_2'),
            (input_route.BASE_TRANSISTOR,'XS1_npn13G3','B'),
            (input_route.feedback.PLUS,'XS2_C13','mim_top'),(input_route.feedback.MINUS,'XS2_C13','mim_btm'),
            (input_route.second.MINUS,'XC_INT','mim_btm'),(input_route.second.RESISTOR,'XS2_R1','rhigh_1'),
            (first.PLUS,'XC_INT','mim_top'),(first.COLLECTOR,'XS1_npn13G3','C'),
            (input_route.second.BASE_RESISTOR,'XS2_R1','rhigh_2'),(input_route.second.BASE_TRANSISTOR,'XS2_npn13G3','B'),
            ('pa_ch_00.LS1_LQ.LA','LS1_LQ','inductor_1')]
        for pin,identity,role in roles:
            key=('pin',pin);device=('primitive',identity,role)
            if not old.get(key) or not new.get(key) or old.get(device)!=old[key] or new.get(device)!=new[key]:
                raise ValueError('Whole source pin and corresponding native role required')
        edges=input_route._required_edges()+[(input_route.MINUS,input_route.RESISTOR)]
        if (any(old[('pin',a)]!=old[('pin',b)] for a,b in edges)
            or len({old[('pin',p)] for p in (SOURCE,input_route.MINUS,input_route.BASE_RESISTOR,'pa_ch_00.LS1_LQ.LA')})!=4):
            raise ValueError('Actual cumulative routes and separate RF_IN/R1/RLQ required')
        for report,groups in ((baseline,old),(current,new)):
            faces=dict(report['prior_emitter_landings']);faces['output']=report['output_observation']
            if set(faces)!={'1','2','output'}:raise ValueError('Both emitter and output faces required')
            for key,face in faces.items():
                prior=baseline['output_observation'] if key=='output' else baseline['prior_emitter_landings'][key]
                if face['support_status']!='OBSERVED' or len(face['full_pin_net_ids'])!=1 or not same(face['source_terminal'],prior['source_terminal']):
                    raise ValueError('Prior finite access lost or relabelled')
                groups[('retained_face',face['source_terminal']['id'])]=face['full_pin_net_ids'][0]
        # The inherited base/emitter/output material, not just its pins, stays
        # in the unchanged partition. Recent routes are queried in full below.
        queries=_retained_route_queries(record)
        previous=first.observe_route({'native_queries':queries},baseline['native_contact_regions'],
            source_dbu_um=record['dbu_um'],native_dbu_um=baseline['request_binding']['dbu_um'])
        observed=current['retained_route_observations']
        if len(previous)!=len(queries) or len(observed)!=len(queries):raise ValueError('Complete retained route support required')
        for query,a,b in zip(queries,previous,observed,strict=True):
            for row,groups in ((a,old),(b,new)):
                support=row['support']
                if not same(row['query'],query) or support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(support['net_ids'])!=1:
                    raise ValueError('Whole retained routing material lost or split')
                groups[('retained_route',query['id'])]=support['net_ids'][0]
        face=current['input_observation']
        if (face['support_status']!='OBSERVED' or len(face['full_pin_net_ids'])!=1
            or not same(face['source_terminal'],record['plan']['landing'])):raise ValueError('Exact full input landing required')
        landing=('input_face',LANDING);old[landing]=('new_isolated_face',LANDING);new[landing]=face['full_pin_net_ids'][0]
        base.branch.check_partition(old,new,[(('pin',SOURCE),landing)] if record['case']=='positive' else [])
        joined=new[('pin',SOURCE)]==new[landing]
        if joined!=(record['case']=='positive'):raise ValueError('Exact causal input wire-gap partition required')
        groups_to_check=[(record['plan']['native_queries'],current['route_observations'])]
        groups_to_check += [(plan['native_queries'],current[name]) for name,plan in _prior_plans(record)]
        for queries,observed in groups_to_check:
            if not queries or len(queries)!=len(observed):raise ValueError('Every full current and prior route polygon required')
            for query,item in zip(queries,observed,strict=True):
                target=new[landing] if query['expected_endpoint']==LANDING else new[('pin',query['expected_endpoint'])]
                if (not same(query,item['query']) or item['support']['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'
                    or item['support']['net_ids']!=[target]):raise ValueError('Full route source/native support changed')
        if current.get('unavailable_conductor_symbols'):raise ValueError('Required native conductor unavailable')
    except (ValueError,KeyError,TypeError,IndexError) as error:issues.append(dict(code='INPUT_ACCESS_UNESTABLISHED',detail=str(error)))
    return dict(schema='metahz.rfic-input-access-assessment/1',request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']),case=record['case'],
        expected_topology_observed=not issues,input_face_same_saved_net=joined,
        device_count=len(current['saved_inventory']['devices']),diagnostics=issues,scope=SCOPE,**_claims())


def _inspect_native(job_dir,source_root,record,op):
    import pya
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=_path(job_dir);source_root=_path(source_root);witness=op._witness;first._capture_current_tree(witness,root)
    if record['plan']['status']!='screened_input_access':raise ValueError('Blocked input access cannot enter native readback')
    request=first._captured_yaml(witness,root/'request.yaml');base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
        or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
        or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_context(record,op._original))
        or _path(request['inputs']['layout']['source_path'])!=source_root/GDS
        or _path(request['inputs']['intended']['source_path'])!=source_root/'intended.sp'):
        raise ValueError('Exact input-access native/source binding required')
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,op._profile):raise ValueError('Actual admitted profile changed')
    receipt=base.reader._receipt(root,request);expectation=_expectation(record,op._original);expected=expectation['primitives']
    if not same(first._captured_yaml(witness,root/'source-expectation.yaml'),expectation):raise ValueError('Independent primitive/route/face oracle changed')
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
    queries=record['plan']['native_queries']+[q for _,plan in _prior_plans(record) for q in plan['native_queries']]
    queries+=expectation['retained_route_queries']
    symbols=({base.reader.METALS[p['terminal']['layer']] for d in expected['devices'] if d['family']!='inductor' for p in d['pins']}
        |set(support['symbols'])|{q['symbol'] for q in queries}|{base.reader.METALS['TopMetal1']})
    matching=_matching(record['parent']);landings=first.emitter.access_plans(matching['prior_routes'],positive_only=True)
    symbols|={base.reader.METALS[p['landing']['layer']] for p in landings}
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in sorted(symbols):
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat private PA native top required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.input_access.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',
                    native_layer_symbol=symbol,source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(expected,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(expected,saved,request=request)
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=base.reader.assess(expected,saved,pins,local),strict_raw_saved_replay=database.compare(raw,saved),
        native_contact_regions=regions,unavailable_conductor_symbols=unavailable,execution_receipt=receipt,
        source_root=str(source_root),native_root=str(root),
        input_observation=observe_landing(record['plan']['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        output_observation=assembly.observe_output(matching['plan']['external_face'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        prior_emitter_landings={str(p['stage']):first.emitter.observe_landing(p['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']) for p in landings},
        route_observations=first.observe_route(record['plan'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        retained_route_observations=first.observe_route({'native_queries':expectation['retained_route_queries']},regions,
            source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        **{name:first.observe_route(plan,regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']) for name,plan in _prior_plans(record)})
    summary=assess_native(op._positive['observation'],current,record);op.check()
    return dict(schema='metahz.rfic-input-access-readback/1',source=record,observation=current,summary=summary,**_claims())
