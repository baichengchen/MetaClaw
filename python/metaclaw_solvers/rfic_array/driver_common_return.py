"""Explicit private common-return topology and finite Metal1 route.

Original source bytes are retained. This changes the parent wrapper deliberately;
it never aliases the separate phase SUBSTRATE port or claims external ground.
"""
from copy import deepcopy
from collections import Counter
from pathlib import Path
import json
import math
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier,same
from . import driver_selector_route as selector,driver_output_access as output
from . import phase_driver_parent as parent,channel_layout as layout
from . import physical_rf_access as access,process_repair as repair,phase_return_join as returns
from . import phase_control_complement as polygons,extraction_database as database
from . import extraction_request,extraction_backend

SCHEMA='metahz.rfic-driver-common-return/1'
VERSION='ihp-driver-vss-phase-gnd-metal1-20261005-v1'
CELL='driver_vss_phase_gnd_metal1_v1'
ENDPOINTS=('control_driver_ch_00.VSS','pc_ch_00.GND')
PORT_MAPPING={'VSS_DRIVER':'GND','GND':'GND','SUBSTRATE':'SUBSTRATE'}
SCOPE='Private local driver VSS to phase GND hard-metal connection; phase SUBSTRATE remains independent; no external ground, body-domain, timing, PEX or RF qualification'


def common_return_circuit(original):
    """Change only exact original parent wrapper lines, preserving leaf bytes."""
    if not isinstance(original,bytes):raise ValueError('Original exact circuit bytes required')
    top=parent.TOP;driver=parent.driver.TOP
    pairs=[(f'.subckt {top} RF_IN RF_OUT CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER GND SUBSTRATE',
            f'.subckt {top} RF_IN RF_OUT CTRL_SEL CTRL_SEL_N VDD_DRIVER GND SUBSTRATE'),
           (f'XDRIVER CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER SEL SEL_N {driver}',
            f'XDRIVER CTRL_SEL CTRL_SEL_N VDD_DRIVER GND SEL SEL_N {driver}'),
           ('* Intended future signal routes only; this parent has NO added interconnect.',
            '* Private common-return topology; local metal assertions require separate native evidence.')]
    required=f'XPHASE RF_IN RF_OUT SEL SEL_N GND SUBSTRATE pc_ch_00'.encode()
    lines=original.splitlines()
    if lines.count(required)!=1:raise ValueError('Exact separate phase GND/SUBSTRATE interface required')
    result=original
    for old,new in pairs:
        old=old.encode();new=new.encode()
        if lines.count(old)!=1 or result.count(old)!=1:raise ValueError('Exact original parent topology required')
        result=result.replace(old,new,1)
    return result


def _full(shape,regions):
    result=access.full_polygon_support(output._poly(shape,.001),regions,symbol='metal1_con')
    if result['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(result['net_ids'])!=1:raise ValueError('Whole finite Metal1 support required')
    return result


def _phase_body_nets(saved):
    """Identify phase bodies in the exact reviewed post-mapping native stage.

    IHP rfmos_model_mapping.lvs replaces RF aliases with base MOS classes and
    an explicit rfmode parameter. This is saved-net identity only, not a
    conductor-access or body-domain admission. Never infer a missing mode.
    """
    devices=saved.get('devices')
    if not isinstance(devices,list) or len(devices)!=56:
        raise ValueError('Exact56-device saved parent inventory required')
    counts=Counter();identities=set();phase=set()
    for device in devices:
        if not isinstance(device,dict):raise ValueError('Explicit saved device record required')
        identity=device.get('id')
        if not isinstance(identity,str) or not identity or identity in identities:
            raise ValueError('Unique saved parent device identities required')
        identities.add(identity)
        family=device.get('family');parameters=device.get('parameters')
        if not isinstance(parameters,list) or any(not isinstance(p,dict) for p in parameters):
            raise ValueError('Explicit saved parameter records required')
        modes=[p for p in parameters if p.get('name')=='rfmode']
        if family=='rhigh':
            if modes:raise ValueError('Unexpected resistor RF mode')
            mode=None;body_role='rhigh_sub';roles={'rhigh_1','rhigh_2','rhigh_sub'}
        elif family in ('sg13_lv_nmos','sg13_lv_pmos'):
            if (len(modes)!=1 or type(modes[0].get('value')) not in (int,float)
                or not math.isfinite(modes[0]['value']) or modes[0]['value'] not in (0,1)
                or modes[0].get('unit')!='unknown'):
                raise ValueError('Exact saved MOS RF mode required')
            mode=modes[0]['value'];body_role='B';roles={'S','G','D','B'}
        else:raise ValueError('Unreviewed saved-stage parent device family')
        terms=device.get('terminals')
        if (not isinstance(terms,list) or len(terms)!=len(roles)
            or any(not isinstance(t,dict) or not isinstance(t.get('role'),str) for t in terms)
            or {t['role'] for t in terms}!=roles):
            raise ValueError('Exact saved terminal roles required')
        body=next(t.get('net_id') for t in terms if t['role']==body_role)
        if not isinstance(body,str) or not body:raise ValueError('Explicit saved body net required')
        counts[family,mode]+=1
        if family=='rhigh' or family=='sg13_lv_nmos' and mode==1:phase.add(body)
    if counts!=Counter({('sg13_lv_nmos',1):40,('rhigh',None):8,('sg13_lv_nmos',0):4,('sg13_lv_pmos',0):4}):
        raise ValueError('Exact40RF/8resistor/4baseNMOS/4basePMOS saved inventory required')
    return phase


def _screen(region,rule,dbu):
    import pya
    parts=[pya.Region(p) for p in region.merged().each()]
    for i,p in enumerate(parts):
        if (not p.width_check(layout._units(rule['width_um'],dbu)).is_empty()
            or not p.notch_check(layout._units(rule['values']['M1_b'],dbu)).is_empty()
            or p.area()*dbu**2+1e-12<rule['minimum_area_um2']):return False
        if any(not p.separation_check(q,math.ceil(rule['clearance_um']/dbu-1e-9)).is_empty() for q in parts[:i]):return False
    return True


def plan(endpoints,shapes,regions,*,rule,bounds,wire_gap=False):
    """Actual Metal1 groups only; no well/substrate net used as a conductor."""
    import pya
    selector._control(wire_gap);dbu=.001
    if [e['id'] for e in endpoints]!=list(ENDPOINTS):raise ValueError('Exact VSS and phase GND endpoints required')
    nets=[e['native_net_id'] for e in endpoints]
    if len(set(nets))!=2 or any(not isinstance(n,str) or not n for n in nets):raise ValueError('Two distinct original return nets required')
    if len({s['id'] for s in shapes})!=len(shapes):raise ValueError('Unique source shapes required')
    masks=rule['masks'];groups=[pya.Region(),pya.Region()];allowed=set();support=[]
    shape_regions=[]
    for shape in shapes:output._poly(shape,dbu);shape_regions.append((shape,output._region(shape,dbu)))
    for e in endpoints:
        if not e['faces']:raise ValueError('Complete hard-metal source pin unions required')
        for face in e['faces']:
            if face['layer_id']!=masks['metal1_drw']:raise ValueError('Source Metal1 drawing required')
            found=_full(face,regions)
            if found['net_ids']!=[e['native_net_id']]:raise ValueError('Finite return face/native mismatch')
            support.append(found)
    for shape,r in shape_regions:
        if shape['layer_id']!=masks['metal1_drw']:continue
        found=_full(shape,regions)
        if found['net_ids'][0] in nets:groups[nets.index(found['net_ids'][0])]+=r;allowed.add(shape['id'])
    for e,g in zip(endpoints,groups):
        for face in e['faces']:
            if not (output._region(face,dbu)-g).is_empty():raise ValueError('Whole return face absent from actual drawing')
        x,y=[layout._units(v,dbu) for v in e['anchor_um']]
        if not (pya.Region(pya.Box(x-1,y-1,x+1,y+1))-g).is_empty():raise ValueError('Return anchor not inside hard metal')
    if not (groups[0]&groups[1]).is_empty():raise ValueError('Source return groups already touch')
    original=(groups[0]+groups[1]).merged();forbidden=pya.Region();spacing=math.ceil(rule['clearance_um']/dbu-1e-9)
    for shape,r in shape_regions:
        if shape['id'] in allowed:continue
        if shape['layer_id'] in (masks['metal1_drw'],masks['metal1_filler']):forbidden+=r.sized(spacing)
        elif shape['layer_id'] in (masks['cont_drw'],masks['via1_drw']):
            # Existing enclosed source cuts are preserved; all other cut faces
            # are forbidden even if a native well annotation shares a name.
            if not (r-original).is_empty():forbidden+=r.sized(1)
    path=repair.plan_metal2_path(endpoints[0]['anchor_um'],endpoints[1]['anchor_um'],forbidden=forbidden.merged(),bounds=bounds,width_um=rule['width_um'],dbu=dbu,grid_um=rule['grid_um'])
    if path['status']!='proposed':return {'status':'blocked','reason':path['reason'],'route':path}
    try:
        for point in path['centerline_um']:
            for v in point:layout._units(v,rule['grid_um'])
    except ValueError:return {'status':'blocked','reason':'RETURN_PATH_OFF_SOURCE_GRID','route':path}
    wire=polygons._path_region(path['centerline_um'],rule['width_um'],dbu).merged()
    if not (wire&forbidden).is_empty() or not _screen(wire+original,rule,dbu):return {'status':'blocked','reason':'RETURN_FULL_UNION_RULE_SCREEN','route':path}
    if [0,1] not in selector._members(wire+original,groups):raise ValueError('Finite return union not established geometrically')
    cut=None;opened=None;step=layout.conversion_factor(rule['grid_um'],dbu)
    half=layout._units(rule['width_um']/2,dbu);gap=math.ceil(rule['control_gap_um']/(2*rule['grid_um']))*2*step
    for a,b in sorted(zip(path['centerline_um'],path['centerline_um'][1:]),key=lambda pair:-sum(abs(x-y) for x,y in zip(*pair))):
        axis=0 if a[1]==b[1] else 1;mid=[round((a[i]+b[i])/(2*rule['grid_um']))*step for i in (0,1)]
        lo=mid.copy();hi=mid.copy();lo[axis]-=gap//2;hi[axis]+=gap//2;lo[1-axis]-=half+1;hi[1-axis]+=half+1
        candidate=pya.Region(pya.Box(*lo,*hi));trial=(wire-candidate).merged()
        if not (candidate&original).is_empty() or [0,1] in selector._members(trial+original,groups) or not _screen(trial+original,rule,dbu):continue
        cut=polygons._polygons(candidate,dbu)[0];opened=trial;break
    if cut is None:return {'status':'blocked','reason':'NO_SOURCE_PRESERVING_RETURN_GAP','route':path}
    installed=[dict(p,id=f'local_return_wire_{i}',layer_id=masks['metal1_drw'],ownership='external_local_return_partition_pending') for i,p in enumerate(polygons._polygons(opened if wire_gap else wire,dbu))]
    for shape in installed:database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=rule['grid_um'],native_dbu_um=dbu)
    return {'status':'proposed','wire_gap':wire_gap,'route':path,'gap':cut,'installed':installed,'source_support':support,
        'expected_old_net_union':[] if wire_gap else nets,'added_cuts':0,'diagnostics':[]}


def assess(record,original,saved,regions,*,unavailable=()):
    gap=selector._control(record['wire_gap']);nets=[e['native_net_id'] for e in record['endpoints']]
    if (record['status']!='generated_common_return' or record['port_mapping']!=PORT_MAPPING
        or [e['id'] for e in record['endpoints']]!=list(ENDPOINTS) or len(set(nets))!=2
        or saved['dbu_um']!=.001 or original['saved_inventory']['dbu_um']!=.001):raise ValueError('Exact private return topology required')
    body=_phase_body_nets(original['saved_inventory'])
    current_body=_phase_body_nets(saved)
    if body&set(nets):raise ValueError('Phase SUBSTRATE must remain separate from both hard-return endpoints')
    mapping=parent._map_conductors(original['native_regions'],regions,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    issues=[];accepted=[]
    for issue in mapping['diagnostics']:
        if not gap and issue['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED' and set(issue['source_nets'])==set(nets):accepted.append(issue)
        else:issues.append(issue)
    primitives=parent._primitive_correspondence({'source':{'devices':original['saved_inventory']['devices'],'net_map':mapping['net_map']}},saved)
    issues+=deepcopy(primitives['diagnostics'])+output._body_partition(primitives,mapping['net_map'])
    current=[mapping['net_map'].get(n) for n in nets];relation=parent._relation(*current)
    if current_body&set(current):issues.append({'code':'PHASE_BODY_ON_LOCAL_RETURN'})
    if relation!=('DISTINCT_SAVED_NATIVE_NETS' if gap else 'SAME_SAVED_NATIVE_NET'):issues.append({'code':'LOCAL_RETURN_RELATION_FAILED'})
    supports=[]
    for shape in record['plan']['installed']:
        row=access.full_polygon_support(output._poly(shape,.001),regions,symbol='metal1_con');supports.append(row)
        if row['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(row['net_ids'])!=1 or row['net_ids'][0] not in current:issues.append({'code':'LOCAL_RETURN_WIRE_SUPPORT_FAILED'})
    if not supports or (gap and {n for s in supports for n in s['net_ids']}!=set(current)):issues.append({'code':'LOCAL_RETURN_WIRE_PARTITION_FAILED'})
    if unavailable:issues.append({'code':'NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'})
    return {'schema':'metahz.rfic-driver-common-return-assessment/1','wire_gap':gap,'device_count':len(saved['devices']),
        'port_mapping':deepcopy(PORT_MAPPING),'original_conductor_support':mapping,'accepted_declared_union':accepted,
        'primitive_correspondence':primitives,'endpoint_relation':relation,'wire_support':supports,'diagnostics':issues,
        'expected_topology_observed':not issues,'body_access_verified':False,'external_ground_connected':False,
        'physical_qualified':False,'rf_qualified':False,'parent_adopted':False,'scope':SCOPE}


class _Context:
    """One complete parent witness through all preceding selector controls."""
    def __init__(self,source,*,cases,readback,selected_rule_result,pdk_source,outputs,cancelled=None):
        self.source=output._Inputs.plain(source);self.rows,_=selector._sel_rows(cases,new=False)
        if self.source!=Path(self.rows[0]['source']):raise ValueError('Common return requires positive SEL source')
        first=selector._sel_record(self.source)
        self.base=selector._SelContext(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],
            selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=outputs,cancelled=cancelled)
        self.batch=self.base.batch;self.profile=self.base.profile
        self.readback=output._Inputs.plain(readback);self.rules_path=output._Inputs.plain(selected_rule_result)
        inputs=self.batch.inputs;inputs.tree(self.readback);inputs.rules(self.rules_path)
        for row in self.rows:inputs.tree(row['source']);inputs.native(row['native'])
        output._safe_outputs(inputs,outputs);self.check();seen={k:set() for k in ('request_id','attempt_id','nonce')}
        for row in self.rows:
            record=selector._verify_sel(row['source'],self.base,pdk_source)
            if record['artifact_id']!=row['artifact_id'] or record['control']!=row['control']:raise ValueError('Actual SEL case identity changed')
            native=Path(row['native']);output._request_identity(inputs.read(native/'request.yaml'),seen)
            report=selector._inspect_native(native,Path(row['source']),record,self.base)
            if not same(report,inputs.read(self.readback/(row['name']+'-native-observation.json'))):raise ValueError('Actual complete SEL observation differs')
            summary=deepcopy(report['assessment'])
            if summary['expected_topology_observed'] is not True:raise ValueError('All SEL positive/controls must pass')
            if row['control'] is None:
                summary['selected_process_result']=parent._collect_rule_result(self.rules_path,source_layout=self.source/'parent.gds',top_cell=record['top_cell'],
                    source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
                self.original=report;self.record=record
            if not same(summary,inputs.read(self.readback/(row['name']+'-summary.yaml'))):raise ValueError('Actual SEL rule/summary differs')
            self.check()
    def check(self):self.batch.check()


def _geometry(ctx,pdk_source):
    import pya
    kl=pya.Layout();kl.read(str(ctx.source/'parent.gds'));top=kl.cell(ctx.record['top_cell'])
    if kl.dbu!=.001 or top is None or kl.cell(CELL) is not None:raise ValueError('Exact prior parent/grid required')
    shapes=[]
    for (layer,datatype),r in sorted(layout._observed(kl,top,pya.Trans())[0].items()):
        for poly in r.merged().each():shapes.append(output._shape(f'old_{layer}_{datatype}_{len(shapes)}',f'gds:{layer}:{datatype}',pya.Region(poly),.001))
    rule=returns.rules(pdk_source);original=ctx.batch.admission[0];occ={o['component_id']:o for o in original['occurrences']}
    driver=ctx.batch.inputs.read(Path(original['source_driver_root'])/'driver.json');shift=occ['control_driver_ch_00']['translation_um']
    if [layout._units(v,.001) for v in shift]!=occ['control_driver_ch_00']['translation_dbu']:raise ValueError('Driver transform differs')
    pins=[p for p in driver['terminals'] if p['terminal']=='VSS']
    if {p['id'] for p in pins}!={'control_driver_ch_00.SEL.VSS','control_driver_ch_00.SEL_N.VSS'}:raise ValueError('Both exact original VSS pin unions required')
    faces=[]
    for p in pins:
        for i,poly in enumerate(p['polygons']):
            if poly['layer']!='Metal1':raise ValueError('Actual driver VSS Metal1 view required')
            faces.append(selector._shift_shape(dict(poly,id=p['id']+str(i),layer_id=rule['masks']['metal1_drw']),shift))
    found=[_full(f,ctx.original['native_regions']) for f in faces]
    if not found or len({s['net_ids'][0] for s in found})!=1:raise ValueError('Both complete VSS pins must share current hard-metal support')
    vss=found[0]['net_ids'][0]
    # Native identity is insufficient: require one actual drawing island to
    # cover every full VSS pin, independently of well/body annotations.
    union=pya.Region()
    for f in faces:union+=output._region(f,.001)
    islands=[s for s in shapes if s['layer_id']==rule['masks']['metal1_drw'] and (union-output._region(s,.001)).is_empty()]
    if len(islands)!=1 or _full(islands[0],ctx.original['native_regions'])['net_ids']!=[vss]:raise ValueError('One complete actual VSS Metal1 island required')
    candidate=ctx.batch.inputs.read(Path(original['source_phase_root'])/'process-geometry.json')
    entry=next(e for e in candidate['components'] if e['component_id']=='pc_ch_00');manifest=candidate['masters'][entry['master_id']]['manifest']
    pin=next(p for p in manifest['terminals'] if p['id']=='pc_ch_00.m_in_ref_sh.S')
    if pin['circuit_binding']['net']!='0' or pin['circuit_binding']['pin']!='s':raise ValueError('Original phase source GND pin required')
    pshift=occ['pc_ch_00']['translation_um']
    if [layout._units(v,.001) for v in pshift]!=occ['pc_ch_00']['translation_dbu']:raise ValueError('Phase transform differs')
    face=selector._shift_shape(output._plain(pin['id'],rule['masks']['metal1_drw'],pin['polygon_um']),pshift)
    ground=_full(face,ctx.original['native_regions'])['net_ids'][0]
    body=_phase_body_nets(ctx.original['saved_inventory'])
    if body&{vss,ground}:raise ValueError('Phase SUBSTRATE must remain independent of local return')
    # Anchor at a full original rectangle center, not a projected native name.
    first=faces[0]['outer_um'];anchor=[(min(p[i] for p in first)+max(p[i] for p in first))/2 for i in (0,1)]
    endpoints=[{'id':ENDPOINTS[0],'native_net_id':vss,'faces':faces,'anchor_um':anchor},
        {'id':ENDPOINTS[1],'native_net_id':ground,'faces':[face],'anchor_um':[round(pin['anchor_um'][i]+pshift[i],12) for i in (0,1)]}]
    bounds=[round(v+pshift[i%2],12) for i,v in enumerate(original['private_placement']['phase_reservation_local_um'])]
    return kl,top,shapes,endpoints,rule,bounds


def _generate(ctx,out,pdk_source,artifact_id,gap):
    import pya
    kl,top,shapes,endpoints,rule,bounds=_geometry(ctx,pdk_source)
    old=(ctx.source/'intended-parent.cir').read_bytes();new=common_return_circuit(old)
    proposal=plan(endpoints,shapes,ctx.original['native_regions'],rule=rule,bounds=bounds,wire_gap=gap)
    record={'schema':SCHEMA,'version':VERSION,'artifact_id':artifact_id,'source_binding':deepcopy(ctx.record['source_binding']),
        'source_root':str(ctx.source),'source_cases':deepcopy(ctx.rows),'source_readback':str(ctx.readback),'source_rule_result':str(ctx.rules_path),
        'baseline_request_binding':deepcopy(ctx.original['request_binding']),'top_cell':top.name,'dbu_um':.001,'scope':SCOPE,
        'port_mapping':deepcopy(PORT_MAPPING),'intended_circuit_changed':True,'source_circuit_retained':'source-intended-parent.cir',
        'endpoints':endpoints,'rules':rule,'bounds_um':bounds,'plan':proposal,'wire_gap':gap,'status':'blocked',
        'native_extraction':'not_run','process_rules':'not_run','physical_qualified':False,'rf_qualified':False,
        'body_access_verified':False,'external_ground_connected':False,'parent_adopted':False}
    ctx.check();out.mkdir(parents=True,exist_ok=False);(out/'source-intended-parent.cir').write_bytes(old)
    if proposal['status']=='proposed':
        cell=kl.create_cell(CELL)
        for shape in proposal['installed']:
            _,layer,datatype=shape['layer_id'].split(':');cell.shapes(kl.layer(int(layer),int(datatype))).insert(output._region(shape,.001))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));kl.write(str(out/'parent.gds'))
        a=pya.Layout();a.read(str(ctx.source/'parent.gds'));b=pya.Layout();b.read(str(out/'parent.gds'))
        selector._preserved(a,b,top.name,proposal['installed'],owned_cell=CELL)
        (out/'intended-parent.cir').write_bytes(new);(out/'project.json').write_bytes((ctx.source/'project.json').read_bytes())
        record['status']='generated_common_return'
    ctx.check();yaml_io.write_yaml(out/'common-return.yaml',record,max_bytes=layout.LIMIT);return record


def _record(root):
    r=parent._yaml(Path(root)/'common-return.yaml');identifier(r['artifact_id'],'return artifact');selector._control(r['wire_gap'])
    if (r['schema']!=SCHEMA or r['version']!=VERSION or r['scope']!=SCOPE or r['status']!='generated_common_return'
        or r['port_mapping']!=PORT_MAPPING or r['intended_circuit_changed'] is not True or r['source_circuit_retained']!='source-intended-parent.cir'
        or r['native_extraction']!='not_run' or r['process_rules']!='not_run'
        or any(r[k] is not False for k in ('physical_qualified','rf_qualified','body_access_verified','external_ground_connected','parent_adopted'))):raise ValueError('Exact private local-return identity required')
    return r


def _verify(root,ctx,pdk_source):
    import pya
    root=output._Inputs.plain(root);ctx.batch.inputs.tree(root);ctx.check();r=_record(root)
    if (output._Inputs.plain(r['source_root'])!=ctx.source or not same(r['source_cases'],ctx.rows)
        or output._Inputs.plain(r['source_readback'])!=ctx.readback or output._Inputs.plain(r['source_rule_result'])!=ctx.rules_path):raise ValueError('Exact admitted source changed')
    kl,top,shapes,endpoints,rule,bounds=_geometry(ctx,pdk_source)
    proposal=plan(endpoints,shapes,ctx.original['native_regions'],rule=rule,bounds=bounds,wire_gap=r['wire_gap'])
    expected={'source_binding':ctx.record['source_binding'],'baseline_request_binding':ctx.original['request_binding'],'top_cell':top.name,'dbu_um':.001,
        'endpoints':endpoints,'rules':rule,'bounds_um':bounds,'plan':proposal}
    if proposal['status']!='proposed' or any(not same(r[k],v) for k,v in expected.items()):raise ValueError('Source return plan changed')
    current=pya.Layout();current.read(str(root/'parent.gds'))
    if current.dbu!=.001:raise ValueError('Source grid changed')
    selector._preserved(kl,current,top.name,proposal['installed'],owned_cell=CELL)
    old=(ctx.source/'intended-parent.cir').read_bytes()
    if ((root/'source-intended-parent.cir').read_bytes()!=old or (root/'intended-parent.cir').read_bytes()!=common_return_circuit(old)
        or (root/'project.json').read_bytes()!=(ctx.source/'project.json').read_bytes()):raise ValueError('Exact explicit circuit transformation/source retention differs')
    ctx.check();return r


def _native_context(record):
    return {'mode':'component_local_with_parent_obligations','parent_obligations':deepcopy(parent.OBLIGATIONS),'scope':SCOPE,
        'baseline_request_binding':record['baseline_request_binding'],'wire_gap':record['wire_gap'],'port_mapping':deepcopy(PORT_MAPPING),
        'intended_circuit_changed':True,'expected_device_count':56}


def prepare_pair(source,*,cases,readback,selected_rule_result,pdk_source,profile,route_cases,receipt_path,cancelled=None):
    rows=_rows(route_cases,new=True)
    receipt=output._output_path(receipt_path)
    if receipt.exists():raise FileExistsError('Return receipt is immutable')
    paths=[Path(r[k]) for r in rows for k in ('source','native')]
    ctx=_Context(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,outputs=[receipt,*paths],cancelled=cancelled)
    if not same(profile,ctx.profile):raise ValueError('Original complete profile required')
    done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            ctx.check();root=Path(row['source']);r=_generate(ctx,root,pdk_source,row['artifact_id'],row['wire_gap']);ctx.batch.inputs.tree(root);ctx.check()
            if r['status']!='generated_common_return':raise ValueError('Local return route blocked; exact proposal retained')
            r=_verify(root,ctx,pdk_source)
            request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=r['top_cell'],profile=ctx.profile,destination=row['native'],
                source_binding=r['source_binding'],geometry_artifact_id=r['artifact_id'],component_id='ch_00',required_families=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos'],context=_native_context(r))
            prepared=extraction_backend.prepare(request,row['native'],profile=ctx.profile);ctx.batch.inputs.native(row['native']);ctx.check()
            if not same(ctx.batch.inputs.read(Path(row['native'])/'extraction-plan.yaml'),prepared):raise ValueError('Frozen return plan changed')
            output._request_identity(request,seen);done.append(row)
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(receipt,'prepare_common_return',done,error,inputs=ctx.batch.inputs);raise error
    output._batch_receipt(receipt,'prepare_common_return',done,inputs=ctx.batch.inputs);return done


def _rows(rows,*,new):
    if not isinstance(rows,list) or len(rows)!=2:raise ValueError('Return positive and gap required')
    result=deepcopy(rows);paths=[];ids=set()
    for row,name,gap in zip(result,('positive','wire_gap'),(False,True)):
        if set(row)!={'name','wire_gap','source','native','artifact_id'} or row['name']!=name or selector._control(row['wire_gap'])!=gap:raise ValueError('Exact ordered return cases required')
        identifier(row['artifact_id'],'return artifact')
        if row['artifact_id'] in ids:raise ValueError('Distinct return artifacts required')
        ids.add(row['artifact_id'])
        for key in ('source','native'):
            path=output._output_path(row[key]) if new else output._Inputs.plain(row[key])
            if new and path.exists():raise FileExistsError('Return cases are immutable')
            if any(path==p or path.is_relative_to(p) or p.is_relative_to(path) for p in paths):raise ValueError('Disjoint return cases required')
            paths.append(path);row[key]=str(path)
    return result


def _inspect(native,source,r,ctx):
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_reconciliation,channel_observations
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    request=ctx.batch.inputs.read(native/'request.yaml');extraction_request.validate_staged(request,native)
    if (request['context']!=_native_context(r) or request['geometry_artifact_id']!=r['artifact_id'] or request['component_id']!='ch_00'
        or request['source_binding']!=r['source_binding'] or request['source_revision_id']!=r['source_binding']['design_revision_id']
        or request['profile_id']!=ctx.profile['profile_id'] or request['top_cell']!=r['top_cell'] or request['dbu_um']!=.001
        or request['required_families']!=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos']
        or output._Inputs.plain(request['inputs']['layout']['source_path'])!=source/'parent.gds'
        or output._Inputs.plain(request['inputs']['intended']['source_path'])!=source/'intended-parent.cir'):raise ValueError('Exact common-return source and changed intended circuit required')
    receipt=ctx.batch.inputs.read(native/'execution.yaml');tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY) or receipt.get('status')!='COLLECTED'
        or receipt.get('process_release')!='owned context closed' or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
        or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):raise ValueError('Actual stopped owned extraction required')
    result=ctx.batch.inputs.read(native/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=native)
    if result['recognition']['status']!='complete' or result['reduction_map']!=[] or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'}:raise ValueError('Unreduced recognition-only native import required')
    profile=extraction_reconciliation._admitted_profile(native,request)
    if not same(profile,ctx.profile):raise ValueError('Complete original profile required')
    raw=ctx.batch.inputs.read(native/'native/raw-extraction.json')
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat saved observation required')
    bindings=database.source_layer_bindings(request,raw);db=pya.LayoutToNetlist();db.read_l2n(str(database._bounded(native/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(db,database_id=request['attempt_id']+'.saved_readback',top_cell=r['top_cell'],dbu_um=.001,
        source_bindings=bindings,rule_locators=database.connection_rule_locators(native/'native/deck'),families=profile['families'])
    symbols={row['native_layer_symbol'] for row in ctx.original['native_regions']}|{'metal1_con'}
    if not symbols<=CONDUCTIVE_SYMBOLS:raise ValueError('Unknown old conductor symbol')
    regions,unavailable=channel_observations._regions(db,saved,bindings,symbols)
    report=assess(r,ctx.original,saved,regions,unavailable=unavailable)
    extraction_request.validate_staged(request,native);ctx.check()
    return {'schema':'metahz.rfic-driver-common-return-observation/1','request_binding':{k:request[k] for k in database.IDENTITY},
        'source_root':str(source),'source_database':str(native/'native/result.l2n'),'saved_inventory':saved,'native_regions':regions,
        'unavailable_queries':unavailable,'assessment':report,'raw_saved_replay':database.compare(raw,saved),
        'raw_diagnostics':deepcopy(raw.get('diagnostics',[])),'normalized_diagnostics':deepcopy(result['diagnostics']),
        'physical_qualified':False,'rf_qualified':False,'parent_adopted':False}


def inspect_pair(route_cases,*,pdk_source,destination,selected_rule_result,cancelled=None,include_projection=False):
    if type(include_projection) is not bool:raise ValueError('Explicit projection boolean required')
    rows=_rows(route_cases,new=False);out=output._output_path(destination)
    if out.exists():raise FileExistsError('Return readback is immutable')
    first=_record(rows[0]['source'])
    ctx=_Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=[out],cancelled=cancelled)
    for row in rows:ctx.batch.inputs.tree(row['source']);ctx.batch.inputs.native(row['native'])
    ctx.batch.inputs.rules(selected_rule_result);output._safe_outputs(ctx.batch.inputs,[out]);ctx.check();out.mkdir(parents=True,exist_ok=False)
    done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')};positive=None;positive_root=None
    try:
        for row in rows:
            r=_verify(row['source'],ctx,pdk_source)
            if r['artifact_id']!=row['artifact_id'] or r['wire_gap']!=row['wire_gap']:raise ValueError('Return case identity changed')
            native=Path(row['native']);output._request_identity(ctx.batch.inputs.read(native/'request.yaml'),seen)
            report=_inspect(native,Path(row['source']),r,ctx);summary=deepcopy(report['assessment'])
            if not row['wire_gap']:
                positive=r;positive_root=Path(row['source'])
                summary['selected_process_result']=parent._collect_rule_result(selected_rule_result,source_layout=Path(row['source'])/'parent.gds',top_cell=r['top_cell'],
                    source_binding=dict(r['source_binding'],artifact_id=r['artifact_id'],component_id='ch_00'))
            observation=out/(row['name']+'-native-observation.json');assessment=out/(row['name']+'-summary.yaml')
            observation.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');yaml_io.write_yaml(assessment,summary,max_bytes=layout.LIMIT)
            ctx.batch.inputs.add(observation);ctx.batch.inputs.add(assessment);ctx.check();done.append({'name':row['name'],'request_binding':report['request_binding'],'assessment':summary})
            if summary['expected_topology_observed'] is not True:raise ValueError('Actual local return assertion failed; evidence retained')
        if include_projection:
            from .parent_projection import _write_routed_projection
            _write_routed_projection(positive,ctx,out,source_root=positive_root)
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(out/'batch-receipt.yaml','inspect_common_return',done,error,inputs=ctx.batch.inputs);raise error
    result={'cases':done,'physical_qualified':False,'rf_qualified':False,'parent_adopted':False}
    yaml_io.write_yaml(out/'summary.yaml',result,max_bytes=layout.LIMIT);output._batch_receipt(out/'batch-receipt.yaml','inspect_common_return',done,inputs=ctx.batch.inputs)
    return result
