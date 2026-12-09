"""One finite feedback-resistor to existing BASE-island Metal1 connection.

Opt-in source-copy operation. No collector/capacitor connection, new body tie,
RF model, authority, dispatcher or canonical adoption is introduced here.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import math

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same
from . import amplifier_feedback_topology as topology
from . import physical_design, process_repair, process_routing, process_routing_egress
from . import phase_delay_branch as partition, phase_return_join as metal_rules
from . import physical_rf_access, extraction_database, extraction_reconciliation

VERSION='ihp-pa-feedback-base-metal1-20261004-v1'
KEY='pa_feedback_base_route'
CELL='pa_feedback_base_route_v1'
ROLES=('R1.MINUS0','R_FB.MINUS0')


def _local(candidate,cid):
    rows=[r for r in candidate['components'] if r['component_id']==cid]
    if len(rows)!=1:raise ValueError('Exactly one PA source occurrence required')
    row=rows[0];master=candidate['masters'][row['master_id']]
    if (not cid.startswith('pa_ch_') or master['source_component_id']!=cid
            or master['kind']!='amplifier' or row.get('rotation_deg')!=0 or row.get('scale')!=1):
        raise ValueError('Exact unscaled PA master source required')
    local=deepcopy(candidate);component=deepcopy(row)
    component['reserved_bounds_um']=[row['reserved_bounds_um'][i]-row['translation_um'][i%2] for i in range(4)]
    component['translation_um']=[0.,0.];local['components']=[component]
    return local,master


def _inventory(scene):
    dbu=scene['source']['precision_m']*1e6
    return sorted([[s['layer_id'],[list(p) for p in partition._ring(s['outer_um'],dbu)],
                    [[list(p) for p in partition._ring(h,dbu)] for h in s.get('holes_um',[])],
                    s['cell_path'],s.get('instance_id'),s.get('ownership'),s.get('external_em_included')]
                   for s in scene['flattened_shapes']],key=repr)


def plan_connection(candidate,component_id,*,pdk_source,conductor_open=False):
    """Same-layer finite source proposal; actual masks and independent cut."""
    import pya
    if type(conductor_open) is not bool:raise ValueError('Explicit boolean conductor control required')
    local,master=_local(candidate,component_id);manifest=master['manifest'];scene=master['scene']
    if KEY in manifest:raise ValueError('BASE feedback route already present')
    expected=topology.recipe(pdk_source,topology.FEEDBACK)
    if not same(manifest.get('pa_feedback_recipe'),expected):
        raise ValueError('Complete positive feedback recipe required; omission control is not a routing baseline')
    projection=physical_design.geometry_projection(local,artifact_id='pa_feedback_route_source',z_translation_m=0.)
    topology.validate_projection(projection,component_id,topology.FEEDBACK,expected_recipe=expected)
    audit=process_routing.audit_component(local,component_id)
    contacts={p['id']:p for p in audit['terminal_contacts']};pins={p['id']:p for p in manifest['terminals']}
    tids=[component_id+'.'+r for r in ROLES];hbt=component_id+'.npn13G3.B'
    for tid in tids:
        pin=pins[tid];contact=contacts[tid]
        if (pin['terminal']!='MINUS0' or pin['layer']!='Metal1'
                or pin['circuit_binding']['pin']!='2' or pin['circuit_binding']['net']!='BASE'
                or contact['contact_status']!='resolved' or contact['net']!='BASE'):
            raise ValueError('Actual finite Metal1 rhigh pin2 BASE endpoints required')
    a,b=[contacts[t]['conductive_group_id'] for t in tids]
    if (a is None or b is None or a==b or contacts[hbt]['conductive_group_id']!=a
            or {t for t,p in contacts.items() if p.get('conductive_group_id')==a}!={tids[0],hbt}
            or {t for t,p in contacts.items() if p.get('conductive_group_id')==b}!={tids[1]}):
        raise ValueError('Existing HBT/R1 BASE pair and separate R_FB pin required')
    rule=metal_rules.rules(pdk_source);dbu=scene['source']['precision_m']*1e6
    points=[[round(v*1e6,9) for v in pins[t]['position_m'][:2]] for t in tids]
    if points[0][1]!=points[1][1] or points[0][0]>=points[1][0]:
        raise ValueError('This recipe admits only source-ordered horizontal resistor MINUS endpoints')
    request={'id':component_id+'.'+CELL,'terminal_ids':tids,'centerline_um':points,
             'width_um':rule['width_um'],'return_terminal_id':None}
    proposal=process_routing_egress.propose(local,component_id,request,pdk_source=Path(pdk_source).resolve().parents[4])
    if not proposal['geometric_screen_passed'] or not proposal['endpoints_geometrically_connected']:
        raise ValueError('Source planar BASE route blocked: '+repr(proposal['geometry_diagnostics']))
    installed,cut=controlled_route(proposal['proposed_shapes'],rule=rule,dbu=dbu,conductor_open=conductor_open)
    before_shapes=list(physical_design.component_shapes(local,component_id))
    allowed_ids={sid for island in audit['conductive_islands'] if island['conductive_group_id'] in (a,b)
                 for sid in island['source_shape_ids']}
    wire=pya.Region();whole=pya.Region()
    for s in installed:wire+=partition._region(s,dbu)
    for s in before_shapes:
        r=partition._region(s,dbu)
        if s['id'] in allowed_ids and s['layer_id']==rule['masks']['metal1_drw']:whole+=r
        elif s['layer_id']==rule['masks']['metal1_filler'] and not (wire.sized(round(rule['clearance_um']/dbu))&r).is_empty():
            raise ValueError('BASE route violates actual Metal1 filler clearance')
        if cut and not (partition._region(cut,dbu)&r).is_empty() and s['layer_id']==rule['masks']['metal1_drw']:
            raise ValueError('Negative gap would remove original source Metal1')
    combined=(whole+wire).merged()
    added=wire-whole
    for s in before_shapes:
        if (s['layer_id'] in (rule['masks']['cont_drw'],rule['masks']['via1_drw'])
                and not (added&partition._region(s,dbu)).is_empty()):
            raise ValueError('New BASE metal intersects an unowned source contact or Via1')
    if (not combined.width_check(round(rule['width_um']/dbu)).is_empty()
            or not combined.notch_check(round(rule['values']['M1_b']/dbu)).is_empty()):
        raise ValueError('BASE connection whole-union width/notch screen failed')
    after=process_routing.audit_geometry(local['process_stack'],before_shapes+installed,
        audit['lowering']['device_terminals'],geometry_precision_m=scene['source']['precision_m'],
        continuous_elements=audit['lowering']['continuous_distributed_elements'],identity_prefix=component_id+'.')
    if after['unexpected_multinet_groups']:raise ValueError('BASE route creates a foreign net join')
    partition.check_partition({p['id']:p.get('conductive_group_id') for p in audit['terminal_contacts']},
        {p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']},[] if conductor_open else [tids])
    return {'version':VERSION,'terminal_ids':tids,'intended_net':'BASE','diagnostic_open':conductor_open,
        'rules':rule,'proposal':proposal,'installed':installed,'gap':cut,
        'source_binding':{k:deepcopy(candidate[k]) for k in ('design_id','design_revision_id','architecture','source_input')},
        'original_shape_inventory':_inventory(scene),'original_terminals':deepcopy(manifest['terminals']),
        'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'adopted':False,'native_extraction':'not_run','scope':'Only resistor feedback pin2 to existing BASE island; feedback circuit physically incomplete'}


def controlled_route(shapes,*,rule,dbu,conductor_open):
    """One new horizontal rectangle, or two pieces with an actual central gap."""
    import pya
    if (type(conductor_open) is not bool or len(shapes)!=1 or isinstance(dbu,bool)
            or not isinstance(dbu,(int,float)) or not math.isfinite(dbu) or dbu<=0):
        raise ValueError('One finite route and explicit control required')
    for key in ('grid_um','width_um','control_gap_um','minimum_area_um2'):
        v=rule[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:
            raise ValueError('Finite positive source rule required')
    if shapes[0]['layer_id']!=rule['masks']['metal1_drw'] or shapes[0].get('holes_um'):
        raise ValueError('Solid actual Metal1 route required')
    if any(abs(v/rule['grid_um']-round(v/rule['grid_um']))>1e-7 for p in shapes[0]['outer_um'] for v in p):
        raise ValueError('Route is off source fabrication grid')
    region=partition._region(shapes[0],dbu);box=region.bbox()
    if region.area()!=box.area() or box.width()<=box.height():raise ValueError('One horizontal rectangular source route required')
    if box.height()*dbu<rule['width_um']-1e-12:raise ValueError('Route below source width')
    gap=None
    if conductor_open:
        grid=round(rule['grid_um']/dbu);width=round(rule['control_gap_um']/dbu)
        if grid<1 or abs(grid*dbu-rule['grid_um'])>1e-9 or width<=0 or width%2:
            raise ValueError('Gap must be exact even source-grid width')
        center=round((box.left+box.right)/(2*grid))*grid
        cutter=pya.Region(pya.Box(center-width//2,box.bottom-1,center+width//2,box.top+1))
        region=(region-cutter).merged()
        gap={'outer_um':[[v.x*dbu,v.y*dbu] for v in next(iter(cutter.each())).each_point_hull()],'holes_um':[]}
        if region.count()!=2:raise ValueError('Gap must produce exactly two new conductor pieces')
    if any(p.area()*dbu**2<rule['minimum_area_um2'] for p in region.each()):
        raise ValueError('Route/control piece below source minimum area')
    result=[]
    for i,p in enumerate(region.each()):
        result.append({'id':CELL+'.'+str(i),'layer_id':shapes[0]['layer_id'],
            'outer_um':[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hull()],
            'holes_um':[],'ownership':'passive_em_pending','external_em_included':False})
    return result,gap


def inspect(job_dir,geometry_root,*,component_id='pa_ch_00'):
    """Actual source/receipt-bound saved DB readback; no recognition launch."""
    root=Path(job_dir).resolve(strict=True);source=Path(geometry_root).resolve(strict=True)
    request=yaml_io.read_yaml(root/'request.yaml',max_bytes=32*1024**2)
    candidate=json.loads((source/'process-geometry.json').read_text(encoding='utf-8'))
    audit=process_routing.audit_candidate(candidate,artifact_id=request['geometry_artifact_id'])
    observed=extraction_reconciliation.inspect_component(root,source,audit,
        component_id=component_id,profile_semantics=True)
    observed['source_binding']=deepcopy(request['source_binding'])
    observed['source_input']=deepcopy(candidate['source_input'])
    return observed


def _require_native(observed,candidate,cid):
    binding=observed['request_binding'];source=observed['source_binding']
    if (observed.get('physical_qualified') is not False or binding['component_id']!=cid
            or binding['source_revision_id']!=candidate['design_revision_id']
            or any(source[k]!=candidate[k] for k in ('design_id','architecture'))
            or not same(observed['source_input'],candidate['source_input'])
            or observed.get('unavailable_layers') or not observed.get('contact_regions')):
        raise ValueError('Exact complete feedback native source observation required')
    families=Counter(d['family'] for d in observed['saved_inventory']['devices'])
    if families!=Counter({'npn13G2':1,'cap_cmim':3,'rhigh':2,'inductor':1}):
        raise ValueError('Actual seven-device feedback native roster required')
    return binding


def join_base(candidate,component_id,gds_path,*,pdk_source,source_observation,conductor_open=False):
    """Edit only an owned byte-identical source copy; no default generation hook."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    binding=_require_native(source_observation,candidate,component_id)
    local,master=_local(candidate,component_id);scene=master['scene'];manifest=master['manifest']
    target=Path(gds_path).resolve(strict=True);original=Path(source_observation['source_master']).resolve(strict=True)
    if (target==original or target.read_bytes()!=original.read_bytes()
            or extraction_reconciliation._scene_source_path(scene['source']['path'])!=target):
        raise ValueError('Separate unchanged feedback source GDS copy required')
    plan=plan_connection(candidate,component_id,pdk_source=pdk_source,conductor_open=conductor_open)
    oldpins={p['terminal_id']:p for p in source_observation['terminal_observations']}
    tids=plan['terminal_ids'];base=component_id+'.npn13G3.B'
    if any(oldpins[t]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(oldpins[t]['net_ids'])!=1 for t in [*tids,base]):
        raise ValueError('Actual source BASE/rhigh native anchors unavailable')
    if oldpins[tids[0]]['net_ids']!=oldpins[base]['net_ids'] or oldpins[tids[0]]['net_ids']==oldpins[tids[1]]['net_ids']:
        raise ValueError('Native baseline must contain existing BASE pair and separate feedback endpoint')
    for t in [*tids,base]:
        terminal=next(p for p in manifest['terminals'] if p['id']==t)
        support=_support(terminal['polygon_um'],source_observation,scene)
        if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=oldpins[t]['net_ids']:
            raise ValueError('Complete native source Metal1 endpoint support required')
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if top is None or kl.cell(CELL) is not None:raise ValueError('Source top/route identity collision')
    route=kl.create_cell(CELL);mask=plan['rules']['masks']['metal1_drw'].split(':')
    for s in plan['installed']:route.shapes(kl.layer(int(mask[1]),int(mask[2]))).insert(process_routing._polygon(s['outer_um'],[],kl.dbu))
    top.insert(pya.CellInstArray(route.cell_index(),pya.Trans()))
    output=target.with_name('amplifier-feedback-base-candidate.gds')
    if output.exists():raise FileExistsError(output)
    kl.write(str(output));updated=layout.import_gds(output,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    for key in ('parameters','component_id'):
        if key in scene:updated[key]=deepcopy(scene[key])
    process_repair.preserve_route_ownership(scene,updated,new_route_cell=CELL,component_id=component_id)
    out=deepcopy(manifest);out[KEY]=deepcopy(plan);out[KEY]['baseline_request_binding']=deepcopy(binding)
    out[KEY]['status']='generated_unverified_base_connection'
    validate_geometry(updated,out,candidate=candidate,pdk_source=pdk_source)
    backup=target.with_name('amplifier-before-feedback-base.gds')
    if backup.exists():raise FileExistsError(backup)
    backup.write_bytes(target.read_bytes());target.write_bytes(output.read_bytes());updated['source']['path']=str(target)
    return updated,out


def validate_geometry(scene,manifest,*,candidate,pdk_source):
    record=manifest[KEY];cid=manifest['component_id'];base=deepcopy(scene)
    base['flattened_shapes']=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=CELL]
    if _inventory(base)!=record['original_shape_inventory'] or manifest['terminals']!=record['original_terminals']:
        raise ValueError('Original PA masks/ownership/terminals changed')
    local,original=_local(candidate,cid)
    before_manifest=deepcopy(manifest);before_manifest.pop(KEY)
    local['masters'][local['components'][0]['master_id']].update(scene=base,manifest=before_manifest)
    expected=plan_connection(local,cid,pdk_source=pdk_source,conductor_open=record['diagnostic_open'])
    if (record.get('status')!='generated_unverified_base_connection'
            or not same({k:record[k] for k in expected},expected)):
        raise ValueError('BASE route plan/source rules/protected claims changed')
    actual=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==CELL]
    dbu=scene['source']['precision_m']*1e6
    if (partition._inventory(actual,dbu)!=partition._inventory(expected['installed'],dbu)
            or any(s.get('ownership')!='passive_em_pending' or s.get('external_em_included') is not False for s in actual)):
        raise ValueError('Actual BASE route/control/ownership differs from source proposal')
    before=process_routing.audit_component(local,cid)
    local['masters'][local['components'][0]['master_id']].update(scene=scene,manifest=manifest)
    after=process_routing.audit_component(local,cid)
    partition.check_partition({p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']},
        {p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']},
        [] if record['diagnostic_open'] else [record['terminal_ids']])
    if after['unexpected_multinet_groups']:raise ValueError('Reopened BASE route shorts distinct circuit nets')
    return {'source_geometry_consistent':True,'physical_qualified':False}


def _support(polygon,observed,scene):
    native=extraction_database.source_polygon_dbu(polygon,[],source_dbu_um=scene['source']['precision_m']*1e6,
        native_dbu_um=observed['request_binding']['dbu_um'])
    return physical_rf_access.full_polygon_support(native,observed['contact_regions'],symbol='metal1_con')


def assess(observed,manifest,scene,*,candidate,baseline_observation,pdk_source):
    """Saved-stage local connectivity; strict replay status remains separate."""
    validate_geometry(scene,manifest,candidate=candidate,pdk_source=pdk_source)
    cid=manifest['component_id'];record=manifest[KEY];base=baseline_observation
    _require_native(base,candidate,cid);_require_native(observed,candidate,cid)
    if (base['request_binding']!=record['baseline_request_binding']
            or observed['request_binding']['geometry_artifact_id']==base['request_binding']['geometry_artifact_id']
            or observed['request_binding']['attempt_id']==base['request_binding']['attempt_id']
            or any(not same(observed['request_binding'][k],base['request_binding'][k])
                   for k in ('dbu_um','profile_id','top_cell','component_id','source_revision_id'))):
        raise ValueError('Exact independent baseline/current native bindings required')
    def values(value):
        rows=value['terminal_observations'];out={r['terminal_id']:r['net_ids'][0] if len(r['net_ids'])==1 else None for r in rows}
        if len(out)!=len(rows):raise ValueError('Duplicate terminal observation')
        inventory=[]
        for d in value['saved_inventory']['devices']:
            inventory.append({k:deepcopy(d[k]) for k in ('id','name','family','parameters','raw_locator')})
            for pin in d['terminals']:
                key='device:'+d['id']+':'+pin['role']
                if key in out:raise ValueError('Duplicate primitive terminal role')
                out[key]=pin['net_id']
        return out,inventory
    old,oi=values(base);new,ni=values(observed);diagnostics=[]
    statuses={r['terminal_id']:r['status'] for r in base['terminal_observations']}=={r['terminal_id']:r['status'] for r in observed['terminal_observations']}
    for i,row in enumerate(base['contact_regions']):
        for j,polygon in enumerate(row['polygons']):
            support=physical_rf_access.full_polygon_support(polygon,observed['contact_regions'],symbol=row['native_layer_symbol'])
            key=f'old_query:{i}:{j}';old[key]=row['net_id'];new[key]=support['net_ids'][0] if support['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' else None
            if new[key] is None:diagnostics.append({'code':'ORIGINAL_QUERY_POLYGON_LOST','key':key})
    try:partition.check_partition(old,new,[] if record['diagnostic_open'] else [record['terminal_ids']]);partitions=True
    except ValueError as error:partitions=False;diagnostics.append({'code':'UNEXPECTED_PARTITION','detail':str(error)})
    pins=[next(t for t in manifest['terminals'] if t['id']==tid) for tid in record['terminal_ids']]
    support=[_support(p['polygon_um'],observed,scene) for p in pins]
    wires=[_support(s['outer_um'],observed,scene) for s in record['installed']]
    complete=(all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for s in [*support,*wires])
        and all(s['net_ids']==[new.get(t)] for s,t in zip(support,record['terminal_ids'])))
    nets={new.get(t) for t in record['terminal_ids']}
    joined=complete and len(nets)==1 and None not in nets
    wire_ok=complete and {s['net_ids'][0] for s in wires}==nets
    good=all((same(oi,ni),statuses,partitions,complete,wire_ok,joined!=record['diagnostic_open'])) and not diagnostics
    return {'schema':'metahz.pa-feedback-base-route-observation/1','request_binding':deepcopy(observed['request_binding']),
        'baseline_request_binding':deepcopy(base['request_binding']),'diagnostic_open':record['diagnostic_open'],
        'primitive_inventory_preserved':same(oi,ni),'terminal_statuses_preserved':statuses,'expected_partition_observed':partitions,
        'full_original_query_polygons_preserved':not any(d['code']=='ORIGINAL_QUERY_POLYGON_LOST' for d in diagnostics),
        'endpoint_support':support,'new_wire_support':wires,'feedback_resistor_to_base_joined':joined,
        'expected_topology_observed':good,'diagnostics':diagnostics,'strict_replay':deepcopy(observed['replay_comparison']),
        'physical_qualified':False,'body_access_verified':False,'feedback_complete':False,'adopted':False,
        'scope':'One Metal1 feedback-resistor to BASE connection only; collector/capacitor access and body/RF remain unresolved'}
