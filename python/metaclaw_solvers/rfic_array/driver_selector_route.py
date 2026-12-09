"""Opt-in SEL_N driver/phase Metal2 connection after actual driver20 admission.

No new device, cut, ideal source, body alias or inferred semiconductor-to-metal
connection. The positive and central-wire-gap control retain identical intended
circuit bytes. Native recognition, selected rules and RF remain separate.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import math
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import driver_output_access as output, phase_driver_parent as parent
from . import channel_layout as layout, phase_control_complement as complement
from . import process_repair as repair, extraction_database as database
from . import extraction_request, extraction_backend, physical_rf_access as access

SCHEMA='metahz.rfic-driver-selector-route/1'
VERSION='ihp-driver-sel-n-metal2-20261005-v2'
CELL='driver_sel_n_metal2_v1'
DRIVER='control_driver_ch_00.SEL_N.X'
PHASE=tuple('pc_ch_00.'+role for role in complement.ROLES)
SCOPE='Finite driver SEL_N.X to four resistor pin1 SEL_N accesses; other selector, supply, return, timing, body-domain and RF qualification remain unestablished'
SEL_SCHEMA='metahz.rfic-driver-selector-access-route/1'
SEL_VERSION='ihp-driver-sel-pin1-access-metal2-20261005-v1'
SEL_CELL='driver_sel_pin1_access_metal2_v1'
SEL_DRIVER='control_driver_ch_00.SEL.X'
SEL_SCOPE='Finite driver SEL.X to original four resistor pin1 SEL island, preserving prior SEL_N connection; supply, return, timing, body-domain and RF qualification remain unestablished'


def _control(value):
    if type(value) is not bool:raise ValueError('Explicit wire-gap boolean required')
    return value


def _support(shape,regions,dbu):
    result=access.full_polygon_support(output._poly(shape,dbu),regions,symbol='metal2_con')
    if result['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(result['net_ids'])!=1:
        raise ValueError('Full finite Metal2 polygon lacks unique native support')
    return result


def _members(whole,groups):
    """Whole-polygon source-group incidence, with no centroid/net-name repair."""
    import pya
    memberships=[]
    for poly in whole.merged().each():
        region=pya.Region(poly)
        members=[i for i,group in enumerate(groups) if not (region&group).is_empty()]
        if members:memberships.append(members)
    return memberships


def _same_net_screen(whole,wire,*,rule,dbu):
    # Existing source wide areas are preserved; newly added wide material is
    # outside this first narrow-wire recipe. Check complete merged endpoints.
    errors=complement._opened_geometry_errors(whole,wire_rule=rule,dbu=dbu)
    if not complement._wide_material(wire,wire_rule=rule,dbu=dbu).is_empty():
        errors.append({'code':'NEW_WIRE_OUTSIDE_NARROW_SCOPE'})
    return errors


def plan(endpoints,shapes,regions,*,rule,dbu,bounds,wire_gap=False):
    """One exact M2 wire between already admitted finite M2 faces.

    Endpoint identities and native nets come from the production admission
    below; this geometric kernel independently checks every source mask face.
    """
    import pya
    _control(wire_gap)
    if dbu!=.001 or len(endpoints)!=2 or [r['id'] for r in endpoints]!=[DRIVER,'pc_ch_00.SEL_N']:
        raise ValueError('Exact parent-grid driver and phase selector endpoints required')
    masks=rule['source_masks'];nets=[r['native_net_id'] for r in endpoints]
    if any(not isinstance(n,str) or not n for n in nets) or len(set(nets))!=2:
        raise ValueError('Two distinct source-native endpoint nets required')
    if len({s['id'] for s in shapes})!=len(shapes):raise ValueError('Unique source shape ownership required')
    layout.conversion_factor(rule['grid_um'],dbu)
    selected=[];supports=[]
    for endpoint in endpoints:
        face=endpoint['shape']
        if face['layer_id']!=masks['metal2_drw']:raise ValueError('Actual Metal2 drawing face required')
        region=output._region(face,dbu);support=_support(face,regions,dbu)
        if support['net_ids']!=[endpoint['native_net_id']]:raise ValueError('Source face/native endpoint mismatch')
        anchor=[layout._units(v,dbu) for v in endpoint['anchor_um']]
        center=pya.Region(pya.Box(anchor[0]-1,anchor[1]-1,anchor[0]+1,anchor[1]+1))
        if not (center-region).is_empty():raise ValueError('Exact anchor must lie inside full source face')
        selected.append(region);supports.append(support)
    for s in shapes:output._poly(s,dbu) # Refuse sub-native-grid masks before region conversion.
    source_regions=[(s,output._region(s,dbu)) for s in shapes]
    groups=[pya.Region(),pya.Region()];allowed=set()
    for shape,region in source_regions:
        if shape['layer_id']!=masks['metal2_drw']:continue
        support=_support(shape,regions,dbu)
        if support['net_ids'][0] in nets:
            groups[nets.index(support['net_ids'][0])]+=region;allowed.add(shape['id'])
    if any(not (face-group).is_empty() for face,group in zip(selected,groups)):
        raise ValueError('Complete endpoint is absent from actual source drawing')
    if not (groups[0]&groups[1]).is_empty():raise ValueError('Source-native nets overlap in metal')
    allowed_metal=(groups[0]+groups[1]).merged();allowed_cuts=[];foreign=[]
    for shape,region in source_regions:
        if shape['id'] in allowed:continue
        if shape['layer_id'] in (masks['via1_drw'],masks['via2_drw']) and (region-allowed_metal).is_empty():
            # These unchanged cuts already lie entirely in an admitted face.
            # They are never enlarged, deleted or used as a new transition.
            allowed_cuts.append(shape['id']);continue
        foreign.append((shape,region))
    forbidden=complement._metal2_obstacles(foreign,wire_rule=rule,dbu=dbu)
    return _wire_plan([e['anchor_um'] for e in endpoints],groups,forbidden,rule=rule,dbu=dbu,bounds=bounds,
        wire_gap=wire_gap,nets=nets,supports=supports,allowed=allowed,allowed_cuts=allowed_cuts)


def _wire_plan(anchors,groups,forbidden,*,rule,dbu,bounds,wire_gap,nets,supports,allowed,allowed_cuts):
    """Geometry only: proposed faces never become fabricated native regions."""
    import pya
    masks=rule['source_masks'];allowed_metal=(groups[0]+groups[1]).merged()
    route=repair.plan_metal2_path(anchors[0],anchors[1],
        forbidden=forbidden,bounds=bounds,width_um=rule['width_um'],dbu=dbu,grid_um=rule['grid_um'])
    if route['status']!='proposed':return dict(status='blocked',reason=route['reason'],route=route)
    try:
        for point in route['centerline_um']:
            for value in point:layout._units(value,rule['grid_um'])
    except ValueError:
        return dict(status='blocked',reason='WIRE_COORDINATES_OFF_PROCESS_DRAWING_GRID',route=route)
    wire=complement._path_region(route['centerline_um'],rule['width_um'],dbu).merged()
    if not (wire&forbidden).is_empty():raise ValueError('Wire intersects foreign drawing/filler/cut keepout')
    whole=(wire+allowed_metal).merged()
    errors=_same_net_screen(whole,wire,rule=rule,dbu=dbu)
    if errors:return dict(status='blocked',reason='MERGED_ENDPOINT_RULE_SCREEN',diagnostics=errors,route=route)
    if [0,1] not in _members(whole,groups):raise ValueError('Full wire fails independent source-group union')
    gap=None;opened=None
    half=layout._units(rule['width_um']/2,dbu)
    size=math.ceil(rule['wide_clearance_um']/(2*dbu))*2
    segments=list(zip(route['centerline_um'],route['centerline_um'][1:]))
    for a,b in sorted(segments,key=lambda ab:-sum(abs(x-y) for x,y in zip(*ab))):
        axis=0 if a[1]==b[1] else 1
        process_step=layout.conversion_factor(rule['grid_um'],dbu)
        center=[round((a[i]+b[i])/(2*rule['grid_um']))*process_step for i in range(2)]
        lo=center.copy();hi=center.copy();lo[axis]-=size//2;hi[axis]+=size//2
        lo[1-axis]-=half+1;hi[1-axis]+=half+1
        cut=pya.Region(pya.Box(*lo,*hi))
        if not (cut&allowed_metal).is_empty():continue
        trial=(wire-cut).merged();whole_cut=(trial+allowed_metal).merged()
        if [0,1] in _members(whole_cut,groups):continue
        if _same_net_screen(whole_cut,trial,rule=rule,dbu=dbu):continue
        if any(not any(i in members for members in _members(whole_cut,groups)) for i in (0,1)):continue
        gap=complement._polygons(cut,dbu)[0];opened=trial;break
    if gap is None:return dict(status='blocked',reason='NO_SOURCE_PRESERVING_DISCRIMINATING_WIRE_GAP',route=route)
    actual=opened if wire_gap else wire
    installed=[dict(p,id=f'sel_n_wire_{i}',layer_id=masks['metal2_drw'],ownership='external_selector_route_partition_pending')
        for i,p in enumerate(complement._polygons(actual,dbu))]
    for shape in installed:
        database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=rule['grid_um'],native_dbu_um=dbu)
    return {'status':'proposed','route':route,'gap':gap,'wire_gap':wire_gap,'installed':installed,
        'source_endpoint_support':supports,'allowed_source_shape_ids':sorted(allowed),
        'unchanged_endpoint_cut_ids':sorted(allowed_cuts),'expected_old_net_union':[] if wire_gap else nets,
        'added_vias':0,'diagnostics':[]}


def assess(record,original,saved,regions,*,unavailable=()):
    """Preserve all original native polygons and primitives, except one union."""
    if record['status']!='generated_selector_route' or saved['dbu_um']!=.001 or original['saved_inventory']['dbu_um']!=.001:
        raise ValueError('Exact generated parent-grid route required')
    gap=_control(record['wire_gap']);nets=[e['native_net_id'] for e in record['endpoints']]
    if (len(nets)!=2 or len(set(nets))!=2 or [e['id'] for e in record['endpoints']]!=[DRIVER,'pc_ch_00.SEL_N']):
        raise ValueError('Two fixed original endpoint nets required')
    body_nets={t['net_id'] for d in original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    if body_nets&set(nets):raise ValueError('Body role cannot be a selector route endpoint')
    mapping=parent._map_conductors(original['native_regions'],regions,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    accepted=[];issues=[]
    for issue in mapping['diagnostics']:
        if (not gap and issue['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED'
            and set(issue['source_nets'])==set(nets)):accepted.append(deepcopy(issue))
        else:issues.append(deepcopy(issue))
    try:
        primitives=parent._primitive_correspondence({'source':{'devices':original['saved_inventory']['devices'],
            'net_map':mapping['net_map']}},saved)
        issues+=deepcopy(primitives['diagnostics'])+output._body_partition(primitives,mapping['net_map'])
    except (ValueError,KeyError,TypeError) as error:
        primitives={'diagnostics':[{'code':'PRIMITIVE_CORRESPONDENCE_INVALID','detail':str(error)}]}
        issues+=deepcopy(primitives['diagnostics'])
    current=[mapping['net_map'].get(n) for n in nets]
    relation=parent._relation(*current)
    wanted='DISTINCT_SAVED_NATIVE_NETS' if gap else 'SAME_SAVED_NATIVE_NET'
    if relation!=wanted:issues.append({'code':'SELECTOR_WIRE_RELATION_FAILED','expected':wanted,'observed':relation})
    supports=[]
    for shape in record['plan']['installed']:
        support=access.full_polygon_support(output._poly(shape,.001),regions,symbol='metal2_con');supports.append(support)
        if (support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(support['net_ids'])!=1
            or support['net_ids'][0] not in current):issues.append({'code':'NEW_WIRE_FINITE_SUPPORT_FAILED'})
    if not supports:issues.append({'code':'NEW_WIRE_INVENTORY_EMPTY'})
    if gap and set(n for s in supports for n in s['net_ids'])!=set(current):issues.append({'code':'GAP_PIECES_DO_NOT_REACH_BOTH_ENDPOINTS'})
    if unavailable:issues.append({'code':'NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'})
    return {'schema':'metahz.rfic-driver-selector-route-assessment/1','wire_gap':gap,'device_count':len(saved['devices']),
        'original_conductor_support':mapping,'accepted_declared_union':accepted,'primitive_correspondence':primitives,
        'endpoint_relation':relation,'wire_support':supports,'diagnostics':issues,'expected_topology_observed':not issues,
        'body_access_verified':False,'external_ground_connected':False,'physical_qualified':False,'rf_qualified':False,
        'parent_adopted':False,'scope':SCOPE}


class _Context:
    """Private single parent admission; all three driver20 outcomes are replayed."""
    def __init__(self,source,*,cases,readback,selected_rule_result,pdk_source,outputs,cancelled=None):
        self.source=output._Inputs.plain(source);self.rows=output._cases(cases,new=False)
        if self.source!=Path(self.rows[0]['source']):raise ValueError('Only actual positive20 may source a selector route')
        first=parent._yaml(self.source/'output-access.yaml')
        profile=parent._yaml(Path(self.rows[0]['native'])/'extraction-plan.yaml')['profile']
        self.batch=output._Batch(first['source_parent'],first['source_native_job'],first['source_readback'],first['source_rules'],
            pdk_source,profile,cancelled,outputs=outputs,existing_cases=self.rows,selected_result=selected_rule_result)
        inputs=self.batch.inputs;inputs.tree(readback);output._safe_outputs(inputs,outputs);self.batch.check()
        self.readback=output._Inputs.plain(readback);self.rules_path=output._Inputs.plain(selected_rule_result)
        observations=[];records=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
        for row in self.rows:
            self.batch.check();verified=self.batch.source(row['source']);output._case_identity(row,verified[0])
            native=inputs.read(Path(row['native'])/'extraction-plan.yaml')
            if not same(native['profile'],profile):raise ValueError('Driver20 profile differs from admitted parent')
            output._request_identity(native['request'],seen)
            report=output._inspect_native(row['native'],row['source'],pdk_source=pdk_source,verified=verified)
            if not same(report,inputs.read(self.readback/(row['name']+'-native-observation.json'))):
                raise ValueError('Driver20 full retained native observation differs')
            assessment=deepcopy(report['assessment'])
            if (assessment['expected_topology_observed'] is not True or assessment['all_original_native_partitions_preserved'] is not True
                or assessment['device_count']!=56):raise ValueError('Actual driver positive and both independent cut controls required')
            if row['omit_via1'] is None:
                r=verified[0]
                assessment['selected_process_result']=parent._collect_rule_result(self.rules_path,source_layout=self.source/'parent.gds',
                    top_cell=r['top_cell'],source_binding=dict(r['source_binding'],artifact_id=r['artifact_id'],component_id='ch_00'))
            if not same(assessment,inputs.read(self.readback/(row['name']+'-summary.yaml'))):
                raise ValueError('Driver20 exact retained source/rule assessment differs')
            observations.append(report);records.append(verified[0]);self.batch.check()
        self.original=observations[0];self.record=records[0];self.profile=profile
        if self.record['omit_via1'] is not None:raise ValueError('A missing-cut control cannot source a route')

    def check(self):self.batch.check()


def _shift_shape(shape,shift):
    result=deepcopy(shape)
    for ring in [result['outer_um'],*result.get('holes_um',[])]:
        for point in ring:
            for i in range(2):point[i]=round(point[i]+shift[i],12)
    return result


def _geometry(context,pdk_source):
    """Resolve full current faces from immutable20 and18c source ownership."""
    import pya
    source=pya.Layout();source.read(str(context.source/'parent.gds'));record=context.record
    top=source.cell(record['top_cell'])
    if source.dbu!=.001 or top is None or source.cell(CELL) is not None:raise ValueError('Exact unmodified source20 top/grid required')
    original=layout._observed(source,top,pya.Trans())
    original=({key:r.dup() for key,r in original[0].items()},original[1]);shapes=[]
    for (layer,datatype),region in sorted(original[0].items()):
        for polygon in region.merged().each():
            shapes.append(output._shape(f'old_{layer}_{datatype}_{len(shapes)}',f'gds:{layer}:{datatype}',pya.Region(polygon),.001))
    parent_record,parent_ob=context.batch.admission
    phase_occ=next(o for o in parent_record['occurrences'] if o['component_id']=='pc_ch_00')
    shift=phase_occ['translation_um']
    if [layout._units(v,.001) for v in shift]!=phase_occ['translation_dbu']:raise ValueError('Exact phase occurrence transform changed')
    candidate=context.batch.inputs.read(Path(parent_record['source_phase_root'])/'process-geometry.json')
    entry=next(e for e in candidate['components'] if e['component_id']=='pc_ch_00')
    manifest=candidate['masters'][entry['master_id']]['manifest'];tree=manifest[complement.KEY]
    if (tree['generator_version']!=complement.VERSION or tree['status']!='generated_sel_complement_tree'
        or tree['control'] is not None or tree['intended_net']!='SEL_N' or tree['terminal_ids']!=list(PHASE)):
        raise ValueError('Original admitted four-pin1 complementary tree required')
    pins={t['id']:t for t in manifest['terminals']}
    if any(pins[tid]['terminal']!='PLUS0' or pins[tid]['circuit_binding']['pin']!='1'
        or pins[tid]['circuit_binding']['net']!='SEL_N' for tid in PHASE):
        raise ValueError('Route cannot bypass a resistor through pin2 or gate')
    source_rules=complement.rules(pdk_source);wire_rule=source_rules['wire'];layer=wire_rule['source_masks']['metal2_drw']
    old_to_new=context.original['assessment']['original_conductor_support']['net_map']
    phase_net=old_to_new[parent_ob['phase_named_terminal_nets']['SEL_N']]
    pin_support=[]
    for tid in PHASE:
        face=_shift_shape(output._plain(tid,source_rules['lower']['masks']['metal1_drw'],pins[tid]['polygon_um']),shift)
        supported=access.full_polygon_support(output._poly(face,.001),context.original['native_regions'],symbol='metal1_con')
        if supported['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or supported['net_ids']!=[phase_net]:
            raise ValueError('Every complete resistor pin1 face must retain current SEL_N support')
        pin_support.append({'terminal_id':tid,'source_polygon':face,'native_support':supported})
    landing=next(l for l in record['plan']['landings'] if l['terminal_id']==DRIVER)
    native_landing=next(l for l in context.original['assessment']['landings'] if l['terminal_id']==DRIVER)
    driver_net=native_landing['current_lower_net']
    if native_landing['upper_support']['net_ids']!=[driver_net]:raise ValueError('Current positive driver20 complete landing required')
    bodies={t['net_id'] for d in context.original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    if driver_net in bodies or phase_net in bodies:raise ValueError('Selector endpoint aliases a body role')
    driver_face=output._plain('driver_sel_n_face',layer,landing['proposal']['metal2'])
    phase_face=_shift_shape(output._plain('phase_sel_n_face',layer,tree['plan']['landings'][0]['metal2']),shift)
    endpoints=[{'id':DRIVER,'native_net_id':driver_net,'shape':driver_face,'anchor_um':landing['proposal']['center_um']},
        {'id':'pc_ch_00.SEL_N','native_net_id':phase_net,'shape':phase_face,
         'resistor_pin1_support':pin_support,
         'anchor_um':[round(v+shift[i],12) for i,v in enumerate(tree['plan']['landings'][0]['center_um'])]}]
    bounds=[round(v+shift[i%2],12) for i,v in enumerate(parent_record['private_placement']['phase_reservation_local_um'])]
    return source,top,original,shapes,endpoints,wire_rule,bounds


def _preserved(old,new,top_name,installed,*,owned_cell=CELL):
    """Compare each original cell and occurrence, plus one finite owned cell."""
    import pya
    before={c.name:c for c in old.each_cell()};after={c.name:c for c in new.each_cell()}
    if set(after)!=set(before)|{owned_cell}:raise ValueError('Only one named selector routing cell may be added')
    def instances(kl,c):return sorted((kl.cell(i.cell_index).name,str(i.cplx_trans),i.na,i.nb,i.a.x,i.a.y,i.b.x,i.b.y) for i in c.each_inst())
    def direct(kl,c):
        masks={};labels=Counter()
        for index in kl.layer_indices():
            info=kl.get_info(index);region=pya.Region(c.shapes(index))
            if not region.is_empty():masks[(info.layer,info.datatype)]=region
            for shape in c.shapes(index).each():
                if shape.is_text():labels[(info.layer,info.datatype,shape.text.string,str(shape.text.trans))]+=1
        return masks,labels
    for name,cell in before.items():
        layout._equal(direct(old,cell),direct(new,after[name]))
        prior=instances(old,cell);current=instances(new,after[name])
        if name==top_name:
            added=[i for i in after[name].each_inst() if new.cell(i.cell_index).name==owned_cell]
            if len(added)!=1 or added[0].trans!=pya.Trans() or added[0].is_regular_array():raise ValueError('One untransformed selector occurrence required')
            current=[r for r in current if r[0]!=owned_cell]
        else:layout._equal(layout._observed(old,cell,pya.Trans()),layout._observed(new,after[name],pya.Trans()))
        if prior!=current:raise ValueError('Original occurrence transform/identity changed')
    if list(after[owned_cell].each_inst()):raise ValueError('Owned route must contain finite polygons only')
    expected={}
    for shape in installed:
        _,layer,datatype=shape['layer_id'].split(':');expected.setdefault((int(layer),int(datatype)),pya.Region()).insert(output._region(shape,.001))
    layout._equal(layout._observed(new,after[owned_cell],pya.Trans()),(expected,Counter()))
    output._delta(layout._observed(old,before[top_name],pya.Trans()),layout._observed(new,after[top_name],pya.Trans()),installed,.001)


def generate(source,destination,*,cases,readback,selected_rule_result,pdk_source,artifact_id,wire_gap=False,cancelled=None):
    """Fresh positive/control source only; no native reservation or execution."""
    import pya
    identifier(artifact_id,'selector artifact');_control(wire_gap);out=output._output_path(destination)
    if out.exists():raise FileExistsError('Selector candidate is immutable')
    ctx=_Context(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,outputs=[out],cancelled=cancelled)
    return _generate(ctx,out,pdk_source,artifact_id,wire_gap)


def _generate(ctx,out,pdk_source,artifact_id,wire_gap):
    import pya
    kl,top,original,shapes,endpoints,rule,bounds=_geometry(ctx,pdk_source)
    proposal=plan(endpoints,shapes,ctx.original['native_regions'],rule=rule,dbu=.001,bounds=bounds,wire_gap=wire_gap)
    record={'schema':SCHEMA,'version':VERSION,'artifact_id':artifact_id,'source_binding':deepcopy(ctx.record['source_binding']),
        'source_root':str(ctx.source),'source_cases':deepcopy(ctx.rows),'source_readback':str(ctx.readback),
        'source_rule_result':str(ctx.rules_path),'baseline_request_binding':deepcopy(ctx.original['request_binding']),
        'top_cell':top.name,'dbu_um':.001,'source_occurrences':deepcopy(ctx.record['source_occurrences']),
        'endpoints':endpoints,'phase_terminal_ids':list(PHASE),'intended_net':'SEL_N','rules':rule,'bounds_um':bounds,
        'plan':proposal,'wire_gap':wire_gap,'status':'blocked','native_extraction':'not_run','process_rules':'not_run',
        'physical_qualified':False,'rf_qualified':False,'body_access_verified':False,'external_ground_connected':False,'parent_adopted':False,'scope':SCOPE}
    ctx.check();out.mkdir(parents=True,exist_ok=False)
    if proposal['status']=='proposed':
        cell=kl.create_cell(CELL)
        for shape in proposal['installed']:
            _,layer,datatype=shape['layer_id'].split(':');cell.shapes(kl.layer(int(layer),int(datatype))).insert(output._region(shape,.001))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));kl.write(str(out/'parent.gds'))
        reopened=pya.Layout();reopened.read(str(out/'parent.gds'));old=pya.Layout();old.read(str(ctx.source/'parent.gds'))
        _preserved(old,reopened,top.name,proposal['installed'])
        for name in ('intended-parent.cir','project.json'):(out/name).write_bytes((ctx.source/name).read_bytes())
        record['status']='generated_selector_route'
    ctx.check();yaml_io.write_yaml(out/'selector-route.yaml',record,max_bytes=layout.LIMIT)
    return record


def _record(root):
    root=output._Inputs.plain(root);record=parent._yaml(root/'selector-route.yaml')
    if (record['schema']!=SCHEMA or record['version']!=VERSION or record['status']!='generated_selector_route'
        or record['scope']!=SCOPE or record['intended_net']!='SEL_N' or record['phase_terminal_ids']!=list(PHASE)
        or any(record[k] is not False for k in ('physical_qualified','rf_qualified','body_access_verified','external_ground_connected','parent_adopted'))
        or record['native_extraction']!='not_run' or record['process_rules']!='not_run'):
        raise ValueError('Exact unqualified selector source record required')
    identifier(record['artifact_id'],'selector artifact');_control(record['wire_gap'])
    return record


def verify(root,*,pdk_source,cancelled=None):
    """Recompute complete source admission and exact finite route from inputs."""
    record,_=_verify_operation(root,pdk_source=pdk_source,cancelled=cancelled)
    return deepcopy(record)


def _verify_operation(root,*,pdk_source,cancelled=None):
    """Keep the complete witness private to one owning operation."""
    root=output._Inputs.plain(root);record=_record(root)
    ctx=_Context(record['source_root'],cases=record['source_cases'],readback=record['source_readback'],
        selected_rule_result=record['source_rule_result'],pdk_source=pdk_source,outputs=[],cancelled=cancelled)
    return _verify(root,ctx,pdk_source)


def _verify(root,ctx,pdk_source):
    import pya
    root=output._Inputs.plain(root);record=_record(root)
    if (output._Inputs.plain(record['source_root'])!=ctx.source or not same(record['source_cases'],ctx.rows)
        or output._Inputs.plain(record['source_readback'])!=ctx.readback
        or output._Inputs.plain(record['source_rule_result'])!=ctx.rules_path):
        raise ValueError('Route source differs from this operation-local admitted baseline')
    ctx.batch.inputs.tree(root);ctx.check()
    kl,top,original,shapes,endpoints,rule,bounds=_geometry(ctx,pdk_source)
    proposal=plan(endpoints,shapes,ctx.original['native_regions'],rule=rule,dbu=.001,bounds=bounds,wire_gap=record['wire_gap'])
    if (not same(proposal,record['plan']) or proposal['status']!='proposed' or not same(record['endpoints'],endpoints)
        or not same(record['rules'],rule) or record['bounds_um']!=bounds or record['dbu_um']!=.001 or record['top_cell']!=top.name
        or record['source_binding']!=ctx.record['source_binding'] or record['source_occurrences']!=ctx.record['source_occurrences']
        or record['baseline_request_binding']!=ctx.original['request_binding']):raise ValueError('Source selector plan, recipe or identity changed')
    current=pya.Layout();current.read(str(root/'parent.gds'))
    if current.dbu!=.001:raise ValueError('Route grid changed')
    _preserved(kl,current,top.name,proposal['installed'])
    for name in ('intended-parent.cir','project.json'):
        if (root/name).read_bytes()!=(ctx.source/name).read_bytes():raise ValueError('Intended parent circuit/project changed')
    ctx.check()
    return record,ctx


def _context(record):
    if record.get('schema')==SEL_SCHEMA:
        return {'mode':'component_local_with_parent_obligations','parent_obligations':deepcopy(parent.OBLIGATIONS),
            'scope':SEL_SCOPE,'baseline_request_binding':record['baseline_request_binding'],
            'operation_kind':'sel_pin1_access','control':record['control'],'expected_device_count':56}
    return {'mode':'component_local_with_parent_obligations','parent_obligations':deepcopy(parent.OBLIGATIONS),
        'scope':SCOPE,'baseline_request_binding':record['baseline_request_binding'],'wire_gap':record['wire_gap'],'expected_device_count':56}


def prepare_native(root,*,profile,destination,pdk_source,cancelled=None):
    record,ctx=_verify_operation(root,pdk_source=pdk_source,cancelled=cancelled)
    if not same(profile,ctx.profile):raise ValueError('Complete originally admitted profile required')
    output._safe_outputs(ctx.batch.inputs,[destination]);ctx.check()
    result=_prepare_native(root,record,profile,destination);ctx.check();return result


def _prepare_native(root,record,profile,destination):
    request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=record['top_cell'],profile=profile,
        destination=destination,source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='ch_00',
        required_families=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos'],context=_context(record))
    return extraction_backend.prepare(request,destination,profile=profile)


def prepare_pair(source,*,cases,readback,selected_rule_result,pdk_source,profile,route_cases,receipt_path,cancelled=None):
    """One complete operation-local admission for positive and wire-gap plans."""
    if not isinstance(route_cases,list) or len(route_cases)!=2:raise ValueError('Exactly positive and wire-gap cases required')
    rows=deepcopy(route_cases);paths=[];identities=set()
    for row,name,gap in zip(rows,('positive','wire_gap'),(False,True)):
        if set(row)!={'name','wire_gap','source','native','artifact_id'} or row['name']!=name or _control(row['wire_gap'])!=gap:
            raise ValueError('Exact ordered selector positive/control cases required')
        identifier(row['artifact_id'],'selector artifact')
        if row['artifact_id'] in identities:raise ValueError('Distinct selector artifact IDs required')
        identities.add(row['artifact_id'])
        for key in ('source','native'):
            path=output._output_path(row[key])
            if path.exists():raise FileExistsError('Selector preparation never overwrites artifacts')
            paths.append(path);row[key]=str(path)
    receipt=output._output_path(receipt_path)
    if receipt.exists():raise FileExistsError('Selector pair receipt exists')
    ctx=_Context(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,
        outputs=[receipt,*paths],cancelled=cancelled)
    if not same(profile,ctx.profile):raise ValueError('Exact admitted original profile required')
    profile=deepcopy(ctx.profile)
    done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            ctx.check();root=Path(row['source'])
            record=_generate(ctx,root,pdk_source,row['artifact_id'],row['wire_gap'])
            ctx.batch.inputs.tree(root);ctx.check()
            if record['status']!='generated_selector_route':raise ValueError('Source route blocked; exact proposal retained')
            record,_=_verify(root,ctx,pdk_source)
            prepared=_prepare_native(root,record,profile,row['native'])
            ctx.batch.inputs.native(row['native']);ctx.check()
            frozen=ctx.batch.inputs.read(Path(row['native'])/'extraction-plan.yaml')
            if not same(frozen,prepared) or not same(frozen['profile'],profile):raise ValueError('Prepared selector plan changed')
            output._request_identity(frozen['request'],seen);done.append(row)
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(receipt,'prepare_selector_pair',done,error,inputs=ctx.batch.inputs)
        raise error
    output._batch_receipt(receipt,'prepare_selector_pair',done,inputs=ctx.batch.inputs)
    return done


def inspect_native(job_dir,source_root,*,pdk_source,cancelled=None):
    """Reopen actual stopped, imported native result and every complete polygon."""
    source=output._Inputs.plain(source_root);root=output._Inputs.plain(job_dir)
    record,ctx=_verify_operation(source,pdk_source=pdk_source,cancelled=cancelled)
    ctx.batch.inputs.native(root);ctx.check()
    return _inspect_native(root,source,record,ctx)


def _inspect_native(root,source,record,ctx):
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_reconciliation, channel_observations
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    request=parent._yaml(root/'request.yaml');extraction_request.validate_staged(request,root)
    if (request['context']!=_context(record) or request['geometry_artifact_id']!=record['artifact_id']
        or request['component_id']!='ch_00' or request['source_binding']!=record['source_binding']
        or request['source_revision_id']!=record['source_binding']['design_revision_id']
        or request['profile_id']!=ctx.profile['profile_id'] or request['top_cell']!=record['top_cell'] or request['dbu_um']!=.001
        or request['required_families']!=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos']
        or output._Inputs.plain(request['inputs']['layout']['source_path'])!=source/'parent.gds'
        or output._Inputs.plain(request['inputs']['intended']['source_path'])!=source/'intended-parent.cir'):
        raise ValueError('Exact current selector route request/source/control required')
    receipt=parent._yaml(root/'execution.yaml');tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY) or receipt.get('status')!='COLLECTED'
        or receipt.get('process_release')!='owned context closed' or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
        or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Actual stopped owned extraction receipt required')
    result=parent._yaml(root/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    if (result['recognition']['status']!='complete' or result['reduction_map']!=[]
        or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'}):
        raise ValueError('Unreduced recognition-only import required')
    profile=extraction_reconciliation._admitted_profile(root,request)
    if not same(profile,ctx.profile):raise ValueError('Exact original profile required')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text())
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat observation required')
    bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=record['top_cell'],dbu_um=.001,
        source_bindings=bindings,rule_locators=database.connection_rule_locators(root/'native/deck'),families=profile['families'])
    symbols={r['native_layer_symbol'] for r in ctx.original['native_regions']}|{'metal2_con'}
    if not symbols<=CONDUCTIVE_SYMBOLS:raise ValueError('Unknown source conductor symbol')
    regions,unavailable=channel_observations._regions(native,saved,bindings,symbols)
    report=(assess_sel if record.get('schema')==SEL_SCHEMA else assess)(record,ctx.original,saved,regions,unavailable=unavailable)
    extraction_request.validate_staged(request,root);ctx.check()
    return {'schema':('metahz.rfic-driver-selector-access-observation/1' if record.get('schema')==SEL_SCHEMA else 'metahz.rfic-driver-selector-route-observation/1'),'request_binding':{k:request[k] for k in database.IDENTITY},
        'source_root':str(source),'source_database':str(root/'native/result.l2n'),'saved_inventory':saved,
        'native_regions':regions,'unavailable_queries':unavailable,'assessment':report,'raw_saved_replay':database.compare(raw,saved),
        'raw_diagnostics':deepcopy(raw.get('diagnostics',[])),'normalized_diagnostics':deepcopy(result['diagnostics']),
        'physical_qualified':False,'rf_qualified':False,'parent_adopted':False}


def inspect_pair(route_cases,*,pdk_source,destination,selected_rule_result,cancelled=None,include_projection=False):
    if type(include_projection) is not bool:raise ValueError('Explicit projection boolean required')
    """Reopen both independent21 cases with one fresh complete20 admission."""
    rows=deepcopy(route_cases)
    if not isinstance(rows,list) or len(rows)!=2:raise ValueError('Exact positive/gap pair required')
    paths=[];ids=set()
    for row,name,gap in zip(rows,('positive','wire_gap'),(False,True)):
        if set(row)!={'name','wire_gap','source','native','artifact_id'} or row['name']!=name or _control(row['wire_gap'])!=gap:
            raise ValueError('Exact positive/gap readback identities required')
        identifier(row['artifact_id'],'selector artifact')
        if row['artifact_id'] in ids:raise ValueError('Distinct selector artifact IDs required')
        ids.add(row['artifact_id'])
        for key in ('source','native'):
            path=output._Inputs.plain(row[key])
            if any(path==p or path.is_relative_to(p) or p.is_relative_to(path) for p in paths):raise ValueError('Disjoint selector cases required')
            paths.append(path);row[key]=str(path)
    out=output._output_path(destination)
    if out.exists():raise FileExistsError('Readback cannot overwrite retained evidence')
    first=_record(rows[0]['source'])
    ctx=_Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],
        selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=[out],cancelled=cancelled)
    for row in rows:ctx.batch.inputs.tree(row['source']);ctx.batch.inputs.native(row['native'])
    ctx.batch.inputs.rules(selected_rule_result);output._safe_outputs(ctx.batch.inputs,[out]);ctx.check()
    out.mkdir(parents=True,exist_ok=False);done=[];positive=None;seen={k:set() for k in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            ctx.check();record,_=_verify(row['source'],ctx,pdk_source)
            if record['artifact_id']!=row['artifact_id'] or record['wire_gap']!=row['wire_gap']:raise ValueError('Source artifact/control changed')
            native=Path(row['native']);request=ctx.batch.inputs.read(native/'request.yaml');output._request_identity(request,seen)
            report=_inspect_native(native,Path(row['source']),record,ctx)
            summary=deepcopy(report['assessment'])
            if not row['wire_gap']:
                positive=record
                summary['selected_process_result']=parent._collect_rule_result(selected_rule_result,source_layout=Path(row['source'])/'parent.gds',
                    top_cell=record['top_cell'],source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
            observation=out/(row['name']+'-native-observation.json');assessment=out/(row['name']+'-summary.yaml')
            observation.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            yaml_io.write_yaml(assessment,summary,max_bytes=layout.LIMIT)
            ctx.batch.inputs.add(observation);ctx.batch.inputs.add(assessment);ctx.check()
            done.append({'name':row['name'],'request_binding':report['request_binding'],'assessment':summary})
            if summary['expected_topology_observed'] is not True:raise ValueError('Actual selector topology failed; evidence retained')
        if include_projection:
            from .parent_projection import _write_routed_projection
            _write_routed_projection(positive,ctx,out)
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(out/'batch-receipt.yaml','inspect_selector_pair',done,error,inputs=ctx.batch.inputs)
        raise error
    result={'cases':done,'physical_qualified':False,'rf_qualified':False,'parent_adopted':False}
    yaml_io.write_yaml(out/'summary.yaml',result,max_bytes=layout.LIMIT)
    output._batch_receipt(out/'batch-receipt.yaml','inspect_selector_pair',done,inputs=ctx.batch.inputs)
    return result


def _sel_control(value):
    if value is not None and (type(value) is not str or value not in ('missing_via1','wire_gap')):
        raise ValueError('Exact SEL positive, missing_via1 or wire_gap control required')
    return value


def plan_sel(driver,phase_pins,shapes,regions,*,rule,dbu,bounds,control=None):
    """Actual old faces; one proposed pin1 access without native fabrication."""
    import pya
    from . import phase_control_stem as stem
    _sel_control(control);tids=['pc_ch_00.'+r for r in stem.ROLES]
    if dbu!=.001 or driver['id']!=SEL_DRIVER or [p['id'] for p in phase_pins]!=tids:
        raise ValueError('Exact original SEL driver and four pin1 identities required')
    lower=rule['lower'];upper=rule['upper'];nets=[driver['native_net_id'],phase_pins[0]['native_net_id']]
    if any(not isinstance(n,str) or not n for n in nets) or len(set(nets))!=2:raise ValueError('Distinct SEL source nets required')
    if len({s['id'] for s in shapes})!=len(shapes):raise ValueError('Unique source shape IDs required')
    source_regions=[(s,output._region(s,dbu)) for s in shapes]
    for shape in shapes:output._poly(shape,dbu)
    driver_support=_support(driver['shape'],regions,dbu)
    if driver['shape']['layer_id']!=upper['source_masks']['metal2_drw'] or driver_support['net_ids']!=[nets[0]]:
        raise ValueError('Actual driver SEL Metal2 face support required')
    driver_group=pya.Region();allowed=set()
    for shape,r in source_regions:
        if shape['layer_id']==upper['source_masks']['metal2_drw'] and _support(shape,regions,dbu)['net_ids']==[nets[0]]:
            driver_group+=r;allowed.add(shape['id'])
    if not (output._region(driver['shape'],dbu)-driver_group).is_empty():raise ValueError('Driver face absent from source masks')
    phase_support=[];choices=[]
    for pin in phase_pins:
        if (pin['terminal']!='PLUS0' or pin['circuit_binding']['pin']!='1' or pin['circuit_binding']['net']!='SEL'
            or pin['native_net_id']!=nets[1]):raise ValueError('Only original resistor pin1 SEL is eligible')
        face=output._plain(pin['id'],lower['masks']['metal1_drw'],pin['polygon_um'])
        supported=access.full_polygon_support(output._poly(face,dbu),regions,symbol='metal1_con')
        if supported['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or supported['net_ids']!=[nets[1]]:
            raise ValueError('Every full SEL pin1 requires current native support')
        phase_support.append(supported)
        matches=[s for s,r in source_regions if s['layer_id']==lower['masks']['metal1_drw'] and (output._region(face,dbu)-r).is_empty()]
        if len(matches)!=1:raise ValueError('Unique whole actual SEL Metal1 island required')
        whole=access.full_polygon_support(output._poly(matches[0],dbu),regions,symbol='metal1_con')
        if whole['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or whole['net_ids']!=[nets[1]]:raise ValueError('Whole SEL island changed')
        choices.append((pin,matches[0]))
    rejected=[]
    obstacles=[s['outer_um'] for s in shapes if s['layer_id'] in (upper['source_masks']['metal2_drw'],upper['source_masks']['metal2_filler'])]
    for pin,source in choices:
        for landing in repair.resistor_escape_candidates(pin,rule['escape'],metal2_obstacles=obstacles,clearance_um=upper['wide_clearance_um']):
            errors=output._screen(landing,source,shapes,rule=rule,dbu=dbu,bounds=bounds)
            if errors:
                rejected.append({'terminal_id':pin['id'],'center_um':landing['center_um'],'errors':errors});continue
            # Only existing driver-group cuts may be excluded. The proposed cut
            # is not inserted into the observed source or its native regions.
            foreign=[];cuts=[]
            for s,r in source_regions:
                if s['id'] in allowed:continue
                if s['layer_id'] in (upper['source_masks']['via1_drw'],upper['source_masks']['via2_drw']) and (r-driver_group).is_empty():cuts.append(s['id']);continue
                foreign.append((s,r))
            face=output._plain('proposed_sel_upper',upper['source_masks']['metal2_drw'],landing['metal2'])
            proposed_group=output._region(face,dbu)
            forbidden=complement._metal2_obstacles(foreign,wire_rule=upper,dbu=dbu)
            if not (proposed_group&forbidden).is_empty():
                rejected.append({'terminal_id':pin['id'],'center_um':landing['center_um'],'errors':[{'code':'PROPOSED_UPPER_FOREIGN_OBSTACLE'}]});continue
            wire=_wire_plan([driver['anchor_um'],landing['center_um']],[driver_group,proposed_group],forbidden,
                rule=upper,dbu=dbu,bounds=bounds,wire_gap=control=='wire_gap',nets=nets,
                supports=[driver_support,{'status':'PROPOSED_ACCESS_NOT_NATIVE_OBSERVED','net_ids':[]}],allowed=allowed,allowed_cuts=cuts)
            if wire['status']!='proposed':
                rejected.append({'terminal_id':pin['id'],'center_um':landing['center_um'],'errors':[{'code':wire['reason']}]});continue
            installed=[]
            for kind,layer in [('metal1',lower['masks']['metal1_drw']),('via1',lower['masks']['via1_drw']),('metal2',upper['source_masks']['metal2_drw'])]:
                if control=='missing_via1' and kind=='via1':continue
                installed.append(output._plain('sel_access_'+kind,layer,landing[kind]))
            installed += [dict(s,id=s['id'].replace('sel_n_wire','sel_wire')) for s in wire['installed']]
            for shape in installed:database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=upper['grid_um'],native_dbu_um=dbu)
            return {'status':'proposed','control':control,'landing':landing,'landing_terminal_id':pin['id'],
                'source_metal1_island':source,'source_pin_support':phase_support,'upper_native_support':None,
                'wire':wire,'installed':installed,'expected_old_net_union':nets if control is None else [],'diagnostics':[]}
    return {'status':'blocked','reason':'NO_SOURCE_SCREENED_SEL_PIN1_ACCESS_AND_WIRE','rejected':rejected}


def assess_sel(record,original,saved,regions,*,unavailable=()):
    """Exact old native graph plus independently observed new access and wire."""
    control=_sel_control(record['control']);nets=[e['native_net_id'] for e in record['endpoints']]
    if (record['status']!='generated_selector_access_route' or saved['dbu_um']!=.001
        or original['saved_inventory']['dbu_um']!=.001 or len(nets)!=2 or len(set(nets))!=2
        or [e['id'] for e in record['endpoints']]!=[SEL_DRIVER,'pc_ch_00.SEL']):raise ValueError('Exact SEL source/control required')
    bodies={t['net_id'] for d in original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    if bodies&set(nets):raise ValueError('No body role may source a selector union')
    mapping=parent._map_conductors(original['native_regions'],regions,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    issues=[];accepted=[]
    for issue in mapping['diagnostics']:
        if control is None and issue['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED' and set(issue['source_nets'])==set(nets):accepted.append(issue)
        else:issues.append(issue)
    primitives=parent._primitive_correspondence({'source':{'devices':original['saved_inventory']['devices'],'net_map':mapping['net_map']}},saved)
    issues+=deepcopy(primitives['diagnostics'])+output._body_partition(primitives,mapping['net_map'])
    current=[mapping['net_map'].get(n) for n in nets];relation=parent._relation(*current)
    wanted='SAME_SAVED_NATIVE_NET' if control is None else 'DISTINCT_SAVED_NATIVE_NETS'
    if relation!=wanted:issues.append({'code':'SEL_ACCESS_RELATION_FAILED','expected':wanted,'observed':relation})
    rule=record['rules'];supports=[];upper=[];wire=[]
    for shape in record['plan']['installed']:
        if shape['layer_id']==rule['lower']['masks']['via1_drw']:continue # Device extraction has no direct cut-semantic claim.
        symbol='metal1_con' if shape['layer_id']==rule['lower']['masks']['metal1_drw'] else 'metal2_con'
        supported=access.full_polygon_support(output._poly(shape,.001),regions,symbol=symbol)
        supports.append({'shape_id':shape['id'],'symbol':symbol,'support':supported})
        if supported['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(supported['net_ids'])!=1:issues.append({'code':'SEL_ACCESS_FULL_POLYGON_UNAVAILABLE','shape_id':shape['id']});continue
        net=supported['net_ids'][0]
        if symbol=='metal1_con' and net!=current[1]:issues.append({'code':'SEL_LOWER_ACCESS_WRONG_NET'})
        if shape['id']=='sel_access_metal2':upper.append(net)
        if shape['id'].startswith('sel_wire_'):wire.append(net)
    expected_upper=current[0] if control=='missing_via1' else current[1]
    if upper!=[expected_upper]:issues.append({'code':'SEL_UPPER_ACCESS_WRONG_NET'})
    if not wire or set(wire)!=(set(current) if control=='wire_gap' else {current[0]}):issues.append({'code':'SEL_WIRE_PARTITION_WRONG'})
    if unavailable:issues.append({'code':'NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'})
    return {'schema':'metahz.rfic-driver-selector-access-assessment/1','control':control,'device_count':len(saved['devices']),
        'original_conductor_support':mapping,'accepted_declared_union':accepted,'primitive_correspondence':primitives,
        'endpoint_relation':relation,'access_and_wire_support':supports,'diagnostics':issues,'expected_topology_observed':not issues,
        'body_access_verified':False,'external_ground_connected':False,'physical_qualified':False,'rf_qualified':False,'parent_adopted':False,'scope':SEL_SCOPE}


def _route_rows(rows):
    if not isinstance(rows,list) or len(rows)!=2:raise ValueError('Actual SEL_N positive and wire-gap cases required')
    result=deepcopy(rows)
    for row,name,gap in zip(result,('positive','wire_gap'),(False,True)):
        if set(row)!={'name','wire_gap','source','native','artifact_id'} or row['name']!=name or _control(row['wire_gap'])!=gap:
            raise ValueError('Exact retained SEL_N case identities required')
        for key in ('source','native'):row[key]=str(output._Inputs.plain(row[key]))
    paths=[Path(r[k]) for r in result for k in ('source','native')]
    if len({r['artifact_id'] for r in result})!=2 or any(a==b or a.is_relative_to(b) or b.is_relative_to(a) for i,a in enumerate(paths) for b in paths[:i]):
        raise ValueError('Distinct SEL_N source/control identities required')
    return result


class _SelContext:
    """One parent admission, then independently replay both previous21 cases."""
    def __init__(self,source,*,cases,readback,selected_rule_result,pdk_source,outputs,cancelled=None):
        self.source=output._Inputs.plain(source);self.rows=_route_rows(cases)
        if self.source!=Path(self.rows[0]['source']):raise ValueError('SEL requires actual positive SEL_N source')
        first=_record(self.source)
        self.base=_Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],
            selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=outputs,cancelled=cancelled)
        self.batch=self.base.batch;self.profile=self.base.profile
        self.readback=output._Inputs.plain(readback);self.rules_path=output._Inputs.plain(selected_rule_result)
        inputs=self.batch.inputs;inputs.tree(self.readback);inputs.rules(self.rules_path)
        for row in self.rows:inputs.tree(row['source']);inputs.native(row['native'])
        output._safe_outputs(inputs,outputs);self.check();seen={k:set() for k in ('request_id','attempt_id','nonce')}
        for row in self.rows:
            record,_=_verify(row['source'],self.base,pdk_source)
            if record['artifact_id']!=row['artifact_id'] or record['wire_gap']!=row['wire_gap']:raise ValueError('SEL_N case changed')
            root=Path(row['native']);request=inputs.read(root/'request.yaml');output._request_identity(request,seen)
            report=_inspect_native(root,Path(row['source']),record,self.base)
            if not same(report,inputs.read(self.readback/(row['name']+'-native-observation.json'))):raise ValueError('Actual SEL_N observation differs')
            summary=deepcopy(report['assessment'])
            if summary['expected_topology_observed'] is not True:raise ValueError('Both actual SEL_N positive and cut must pass')
            if not row['wire_gap']:
                summary['selected_process_result']=parent._collect_rule_result(self.rules_path,source_layout=self.source/'parent.gds',top_cell=record['top_cell'],
                    source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
                self.original=report;self.record=record
            if not same(summary,inputs.read(self.readback/(row['name']+'-summary.yaml'))):raise ValueError('Actual SEL_N selected-rule summary differs')
            self.check()
    def check(self):self.batch.check()


def _sel_geometry(ctx,pdk_source):
    import pya
    from . import phase_control_stem as stem
    kl=pya.Layout();kl.read(str(ctx.source/'parent.gds'));top=kl.cell(ctx.record['top_cell'])
    if kl.dbu!=.001 or top is None or kl.cell(SEL_CELL) is not None:raise ValueError('Exact source21 top/grid required')
    observed=layout._observed(kl,top,pya.Trans());shapes=[]
    for (layer,datatype),region in sorted(observed[0].items()):
        for poly in region.merged().each():shapes.append(output._shape(f'old_{layer}_{datatype}_{len(shapes)}',f'gds:{layer}:{datatype}',pya.Region(poly),.001))
    parent_record=ctx.batch.admission[0];occ=next(o for o in parent_record['occurrences'] if o['component_id']=='pc_ch_00');shift=occ['translation_um']
    if [layout._units(v,.001) for v in shift]!=occ['translation_dbu']:raise ValueError('Original phase transform changed')
    candidate=ctx.batch.inputs.read(Path(parent_record['source_phase_root'])/'process-geometry.json')
    entry=next(e for e in candidate['components'] if e['component_id']=='pc_ch_00');manifest=candidate['masters'][entry['master_id']]['manifest']
    record=manifest[stem.KEY];ids=['pc_ch_00.'+r for r in stem.ROLES]
    if record['generator_version']!=stem.VERSION or record['status']!='generated_sel_pair_stem' or record['terminal_ids']!=ids:
        raise ValueError('Original complete SEL stem ownership required')
    rule=output.rules(pdk_source);pins=[]
    for tid in ids:
        pin=deepcopy(next(p for p in manifest['terminals'] if p['id']==tid))
        pin['polygon_um']=_shift_shape({'outer_um':pin['polygon_um']},shift)['outer_um']
        pin['position_m']=[round(v*1e6+shift[i],12)*1e-6 for i,v in enumerate(pin['position_m'][:2])]
        support=access.full_polygon_support(output._poly(output._plain(tid,rule['lower']['masks']['metal1_drw'],pin['polygon_um']),.001),ctx.original['native_regions'],symbol='metal1_con')
        if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(support['net_ids'])!=1:raise ValueError('Full current SEL pin1 support required')
        pin['native_net_id']=support['net_ids'][0];pins.append(pin)
    landing=next(l for l in ctx.base.record['plan']['landings'] if l['terminal_id']==SEL_DRIVER)
    face=output._plain('actual_driver_sel_m2',rule['upper']['source_masks']['metal2_drw'],landing['proposal']['metal2'])
    support=_support(face,ctx.original['native_regions'],.001)
    driver={'id':SEL_DRIVER,'shape':face,'anchor_um':landing['proposal']['center_um'],'native_net_id':support['net_ids'][0]}
    bodies={t['net_id'] for d in ctx.original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    if bodies&{driver['native_net_id'],*[p['native_net_id'] for p in pins]}:raise ValueError('Selector body alias refused')
    bounds=[round(v+shift[i%2],12) for i,v in enumerate(parent_record['private_placement']['phase_reservation_local_um'])]
    return kl,top,shapes,driver,pins,rule,bounds


def _generate_sel(ctx,out,pdk_source,artifact_id,control):
    import pya
    kl,top,shapes,driver,pins,rule,bounds=_sel_geometry(ctx,pdk_source)
    proposal=plan_sel(driver,pins,shapes,ctx.original['native_regions'],rule=rule,dbu=.001,bounds=bounds,control=control)
    record={'schema':SEL_SCHEMA,'version':SEL_VERSION,'operation_kind':'sel_pin1_access','artifact_id':artifact_id,
        'source_binding':deepcopy(ctx.record['source_binding']),'source_root':str(ctx.source),'source_cases':deepcopy(ctx.rows),
        'source_readback':str(ctx.readback),'source_rule_result':str(ctx.rules_path),'baseline_request_binding':deepcopy(ctx.original['request_binding']),
        'top_cell':top.name,'dbu_um':.001,'endpoints':[driver,{'id':'pc_ch_00.SEL','native_net_id':pins[0]['native_net_id']}],
        'phase_pins':pins,'rules':rule,'bounds_um':bounds,'plan':proposal,'control':control,'status':'blocked',
        'native_extraction':'not_run','process_rules':'not_run','physical_qualified':False,'rf_qualified':False,
        'body_access_verified':False,'external_ground_connected':False,'parent_adopted':False,'scope':SEL_SCOPE}
    ctx.check();out.mkdir(parents=True,exist_ok=False)
    if proposal['status']=='proposed':
        cell=kl.create_cell(SEL_CELL)
        for shape in proposal['installed']:
            _,layer,datatype=shape['layer_id'].split(':');cell.shapes(kl.layer(int(layer),int(datatype))).insert(output._region(shape,.001))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));kl.write(str(out/'parent.gds'))
        old=pya.Layout();old.read(str(ctx.source/'parent.gds'));new=pya.Layout();new.read(str(out/'parent.gds'))
        _preserved(old,new,top.name,proposal['installed'],owned_cell=SEL_CELL)
        for name in ('project.json','intended-parent.cir'):(out/name).write_bytes((ctx.source/name).read_bytes())
        record['status']='generated_selector_access_route'
    ctx.check();yaml_io.write_yaml(out/'selector-access.yaml',record,max_bytes=layout.LIMIT);return record


def _sel_record(root):
    root=output._Inputs.plain(root);record=parent._yaml(root/'selector-access.yaml')
    if (record['schema']!=SEL_SCHEMA or record['version']!=SEL_VERSION or record['operation_kind']!='sel_pin1_access'
        or record['status']!='generated_selector_access_route' or record['scope']!=SEL_SCOPE
        or record['native_extraction']!='not_run' or record['process_rules']!='not_run'
        or any(record[k] is not False for k in ('physical_qualified','rf_qualified','body_access_verified','external_ground_connected','parent_adopted'))):raise ValueError('Exact unqualified SEL access record required')
    _sel_control(record['control']);identifier(record['artifact_id'],'SEL artifact');return record


def _verify_sel(root,ctx,pdk_source):
    import pya
    root=output._Inputs.plain(root);ctx.batch.inputs.tree(root);ctx.check();record=_sel_record(root)
    if (output._Inputs.plain(record['source_root'])!=ctx.source or not same(record['source_cases'],ctx.rows)
        or output._Inputs.plain(record['source_readback'])!=ctx.readback or output._Inputs.plain(record['source_rule_result'])!=ctx.rules_path):raise ValueError('SEL source differs from complete owning operation')
    kl,top,shapes,driver,pins,rule,bounds=_sel_geometry(ctx,pdk_source)
    proposal=plan_sel(driver,pins,shapes,ctx.original['native_regions'],rule=rule,dbu=.001,bounds=bounds,control=record['control'])
    expected={'source_binding':ctx.record['source_binding'],'baseline_request_binding':ctx.original['request_binding'],'top_cell':top.name,'dbu_um':.001,
        'endpoints':[driver,{'id':'pc_ch_00.SEL','native_net_id':pins[0]['native_net_id']}],'phase_pins':pins,'rules':rule,'bounds_um':bounds,'plan':proposal}
    if proposal['status']!='proposed' or any(not same(record[k],v) for k,v in expected.items()):raise ValueError('Exact SEL source masks, pins, rules or plan changed')
    current=pya.Layout();current.read(str(root/'parent.gds'))
    if current.dbu!=.001:raise ValueError('SEL source grid changed')
    _preserved(kl,current,top.name,proposal['installed'],owned_cell=SEL_CELL)
    for name in ('project.json','intended-parent.cir'):
        if (root/name).read_bytes()!=(ctx.source/name).read_bytes():raise ValueError('Original source/project changed')
    ctx.check();return record


def _sel_rows(rows,*,new):
    if not isinstance(rows,list) or len(rows)!=3:raise ValueError('Positive and two independent SEL controls required')
    rows=deepcopy(rows);paths=[];ids=set()
    for row,name,control in zip(rows,('positive','missing_via1','wire_gap'),(None,'missing_via1','wire_gap')):
        if set(row)!={'name','control','source','native','artifact_id'} or row['name']!=name or _sel_control(row['control'])!=control:raise ValueError('Exact ordered SEL cases required')
        identifier(row['artifact_id'],'SEL artifact')
        if row['artifact_id'] in ids:raise ValueError('Distinct SEL artifacts required')
        ids.add(row['artifact_id'])
        for key in ('source','native'):
            path=output._output_path(row[key]) if new else output._Inputs.plain(row[key])
            if new and path.exists():raise FileExistsError('Retained SEL cases cannot be overwritten')
            if any(path==p or path.is_relative_to(p) or p.is_relative_to(path) for p in paths):raise ValueError('Disjoint SEL cases required')
            paths.append(path);row[key]=str(path)
    return rows,paths


def prepare_sel_cases(source,*,cases,readback,selected_rule_result,pdk_source,profile,route_cases,receipt_path,cancelled=None):
    """Admit actual21; prepare separate SEL positive/access-cut/wire-cut only."""
    rows,paths=_sel_rows(route_cases,new=True);receipt=output._output_path(receipt_path)
    if receipt.exists():raise FileExistsError('SEL receipt is immutable')
    ctx=_SelContext(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,outputs=[receipt,*paths],cancelled=cancelled)
    if not same(profile,ctx.profile):raise ValueError('Original admitted profile required')
    done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            ctx.check();root=Path(row['source']);record=_generate_sel(ctx,root,pdk_source,row['artifact_id'],row['control'])
            ctx.batch.inputs.tree(root);ctx.check()
            if record['status']!='generated_selector_access_route':raise ValueError('SEL route blocked; source proposal retained')
            record=_verify_sel(root,ctx,pdk_source);prepared=_prepare_native(root,record,ctx.profile,row['native'])
            ctx.batch.inputs.native(row['native']);ctx.check();frozen=ctx.batch.inputs.read(Path(row['native'])/'extraction-plan.yaml')
            if not same(frozen,prepared) or not same(frozen['profile'],ctx.profile):raise ValueError('SEL prepared plan changed')
            output._request_identity(frozen['request'],seen);done.append(row)
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(receipt,'prepare_sel_cases',done,error,inputs=ctx.batch.inputs);raise error
    output._batch_receipt(receipt,'prepare_sel_cases',done,inputs=ctx.batch.inputs);return done


def inspect_sel_cases(route_cases,*,pdk_source,destination,selected_rule_result,cancelled=None,include_projection=False):
    if type(include_projection) is not bool:raise ValueError('Explicit projection boolean required')
    """Actual saved-native SEL outcomes; no dispatcher or caller admission."""
    rows,paths=_sel_rows(route_cases,new=False);out=output._output_path(destination)
    if out.exists():raise FileExistsError('SEL readback is immutable')
    first=_sel_record(rows[0]['source'])
    ctx=_SelContext(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=[out],cancelled=cancelled)
    for row in rows:ctx.batch.inputs.tree(row['source']);ctx.batch.inputs.native(row['native'])
    ctx.batch.inputs.rules(selected_rule_result);output._safe_outputs(ctx.batch.inputs,[out]);ctx.check();out.mkdir(parents=True,exist_ok=False)
    done=[];positive=None;seen={k:set() for k in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            record=_verify_sel(row['source'],ctx,pdk_source)
            if record['artifact_id']!=row['artifact_id'] or record['control']!=row['control']:raise ValueError('Exact SEL control identity changed')
            native=Path(row['native']);output._request_identity(ctx.batch.inputs.read(native/'request.yaml'),seen)
            report=_inspect_native(native,Path(row['source']),record,ctx);summary=deepcopy(report['assessment'])
            if row['control'] is None:
                positive=record
                summary['selected_process_result']=parent._collect_rule_result(selected_rule_result,source_layout=Path(row['source'])/'parent.gds',top_cell=record['top_cell'],
                    source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
            observation=out/(row['name']+'-native-observation.json');assessment=out/(row['name']+'-summary.yaml')
            observation.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');yaml_io.write_yaml(assessment,summary,max_bytes=layout.LIMIT)
            ctx.batch.inputs.add(observation);ctx.batch.inputs.add(assessment);ctx.check();done.append({'name':row['name'],'request_binding':report['request_binding'],'assessment':summary})
            if summary['expected_topology_observed'] is not True:raise ValueError('SEL actual topology failed; evidence retained')
        if include_projection:
            from .parent_projection import _write_routed_projection
            _write_routed_projection(positive,ctx,out)
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(out/'batch-receipt.yaml','inspect_sel_cases',done,error,inputs=ctx.batch.inputs);raise error
    result={'cases':done,'physical_qualified':False,'rf_qualified':False,'parent_adopted':False}
    yaml_io.write_yaml(out/'summary.yaml',result,max_bytes=layout.LIMIT);output._batch_receipt(out/'batch-receipt.yaml','inspect_sel_cases',done,inputs=ctx.batch.inputs)
    return result
