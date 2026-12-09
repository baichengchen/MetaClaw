"""Atomic process-backed delay branch; finite geometry, never RF qualification.

Original device/line/return geometry is immutable. One owned cell contains
all additions, and controls remove one cut/section from that same plan.
"""
from copy import deepcopy
from pathlib import Path
from collections import Counter
import math
from . import physical_rf_access as access,process_repair,process_routing,process_stack,physical_design,process_terminals,technology

VERSION='ihp-phase-delay-branch-20261004-v1'
CELL='delay_branch_routes_v1'
CONTROLS=(None,'input_pair_open','input_stack_via4','output_stack_via4',
    'input_access_open','output_access_open','input_return_via1','output_return_via1')


def _region(shape,dbu):
    import pya
    return pya.Region(process_routing._polygon(shape['outer_um'],shape.get('holes_um',[]),dbu))


def _shape(identity,layer,points,holes=()):
    return {'id':identity,'layer_id':layer,'outer_um':deepcopy(points),'holes_um':deepcopy(list(holes)),
        'cell_path':CELL,'instance_id':None,'ownership':'passive_em_pending','external_em_included':False}


def _candidate(scene,manifest,stack):
    cid=manifest['component_id']
    return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
        'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
        'masters':{'local':{'source_component_id':cid,'kind':'phase_cell','scene':scene,'manifest':manifest}},
        'components':[{'component_id':cid,'master_id':'local','translation_um':[0.,0.],
            'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}


def delay_ports(manifest,stack,scene):
    """Exact current U geometry and full3D south-facing ports, not point admission."""
    cid=manifest['component_id'];line=next(l for l in manifest['lines'] if l['id']==cid+'.tl_dly')
    points=[[round(v*1e6,9) for v in p] for p in line['centerline_m']]
    if (len(points)!=4 or line['ownership']!='passive_em' or line['branch']!='delay'
            or line['layer_id']!='layer.TopMetal2' or line['return_layer_id']!='layer.Metal1'
            or not (points[0][0]==points[1][0]<points[2][0]==points[3][0]
                and points[0][1]==points[3][1]<points[1][1]==points[2][1])
            or abs(sum(math.dist(a,b) for a,b in zip(points,points[1:]))-line['length_m']*1e6)>1e-8):
        raise ValueError('Exact positive U-shaped delay source required')
    width=line['width_m']*1e6;half=width/2;x0,y0=points[0];x1,y1=points[2]
    expected=[ [x0-half,y0],[x0+half,y0],[x0+half,y1-half],[x1-half,y1-half],
        [x1-half,y0],[x1+half,y0],[x1+half,y1+half],[x0-half,y1+half] ]
    layers={p['name']:p for p in stack['layers']};signal=layers['TopMetal2'];ret=layers['Metal1']
    dbu=scene['source']['precision_m']*1e6
    candidates=[s for s in scene['flattened_shapes'] if s['layer_id']==f"gds:{signal['gds_layer']}:0"
        and s.get('ownership')=='passive_em' and (_region(s,dbu)^_region(_shape('x','x',expected),dbu)).is_empty()]
    if len(candidates)!=1:raise ValueError('One full exact original U conductor required')
    ports={}
    for end,index in (('a',0),('b',-1)):
        port=next(p for p in manifest['ports'] if p['id']==line['id']+'.'+end);x,y=line['centerline_m'][index]
        if (port['signal_terminal_id']!=line['id']+'.signal_'+end or port['return_terminal_id']!=line['id']+'.return_'+end
                or port['signal_layer_id']!=signal['id'] or port['return_layer_id']!=ret['id']
                or port['integration_path_m']!=[[x,y,ret['z_min_m']+ret['thickness_m']],[x,y,signal['z_min_m']]]
                or port['reference_plane']!={'origin_m':[x,y,signal['z_min_m']],'normal':[0.,-1.,0.],
                    'normal_meaning':'outward geometric boundary normal'}
                or port['reference_impedance_ohm']!=50. or port['reference_impedance_origin']!='characterization convention, not inferred line impedance'
                or port['stack_id']!=stack['stack_id'] or port['positive_voltage']!='signal minus physical Metal1 return'
                or port['current_direction']!='into_component' or port['phasor_convention']!='exp(+jωt)'
                or port['wave_definition']!='rms_real_reference_power'):
            raise ValueError('Original delay signal/return3D plane or wave convention differs')
        ports[end]=deepcopy(port)
    return {'line':deepcopy(line),'signal_shape':deepcopy(candidates[0]),'ports':ports}


def plan_south_access(source,line,port,shapes,*,rule,dbu,bounds,fixed_plan=None):
    """Reversible integer-grid local frame; screen the entire original U."""
    x0,y0=[round(v*1e6,9) for v in port['reference_plane']['origin_m'][:2]]
    if port['reference_plane']['normal']!=[0.,-1.,0.]:raise ValueError('South-facing source plane required')
    def local(p):return [round(p[1]-y0,9),round(p[0]-x0,9)]
    def world(p):return [round(p[1]+x0,9),round(p[0]+y0,9)]
    def transform(s):return {**s,'outer_um':[local(p) for p in s['outer_um']],
        'holes_um':[[local(p) for p in h] for h in s.get('holes_um',[])]}
    converted=[transform(s) for s in shapes];src=transform(source);signal=transform(line)
    width=rule['metals']['TopMetal2']['width'];half=width/2
    endpoint={'target_um':[half,0.],'contact_polygon_um':[[0.,-half],[width,-half],[width,half],[0.,half]],
        'line_polygon_um':signal['outer_um']}
    if signal['holes_um']:raise ValueError('Current generated U must have no holes')
    corners=[local(p) for p in [[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[2],bounds[3]],[bounds[0],bounds[3]]]]
    transformed_bounds=[min(p[0] for p in corners),min(p[1] for p in corners),max(p[0] for p in corners),max(p[1] for p in corners)]
    frozen=None if fixed_plan is None else {**fixed_plan,'centerline_um':[local(p) for p in fixed_plan['centerline_um']]}
    result=access.plan_reference_input(source_polygon=src['outer_um'],endpoint=endpoint,
        shape_regions=[(s,_region(s,dbu)) for s in converted],source_id=src['id'],line_id=signal['id'],rule=rule,
        dbu=dbu,bounds=transformed_bounds,fixed_plan=frozen)
    result={**result,'centerline_um':[world(p) for p in result.get('centerline_um',[])],
        'polygons_um':[[world(p) for p in r] for r in result['polygons_um']],
        'contact_polygon_um':[world(p) for p in endpoint['contact_polygon_um']],
        'target_um':world(endpoint['target_um']),'original_port':deepcopy(port)}
    if result['status']=='proposed':
        import pya
        wire=pya.Region()
        for p in result['polygons_um']:wire+=_region(_shape('wire','x',p),dbu)
        contact=_region(_shape('window','x',result['contact_polygon_um']),dbu)
        if not ((wire&_region(line,dbu))-contact).is_empty() or not (contact-wire).is_empty():
            raise ValueError('World-coordinate finite delay contact window changed')
    return result


def _support(shape,symbol,observed,*,dbu,contact=False):
    from . import extraction_database as database
    query=database.source_polygon_dbu(shape['outer_um'],shape.get('holes_um',[]),source_dbu_um=dbu,
        native_dbu_um=observed['request_binding']['dbu_um'])
    rows=observed['phase']['observation']['contact_regions'] if contact else observed['native_regions']
    result=access.full_polygon_support(query,rows,symbol=symbol)
    if result['status']!='FULL_POLYGON_SINGLE_NATIVE_NET':raise ValueError('Complete native '+symbol+' source support unavailable')
    return result


def _require_source(scene,manifest,gds,observed,assessment,process):
    binding=observed['request_binding'];drc=process.get('source_binding',{})
    if (assessment.get('schema')!='metahz.rfic-output-delay-shunt-observation/1' or assessment.get('request_binding')!=binding
            or assessment.get('diagnostic_open') is not False or assessment.get('expected_topology_observed') is not True
            or assessment.get('primitive_inventory_and_terminal_partition_preserved') is not True
            or binding['component_id']!=manifest['component_id'] or binding['source_revision_id']!=manifest['design_revision_id']
            or Path(observed['phase']['observation']['source_master']).read_bytes()!=Path(gds).read_bytes()
            or process.get('schema')!='metahz.ihp-process-rule-result/1' or process.get('rule_set')!='main_core'
            or process.get('execution_status')!='PROCESS_COMPLETED' or process.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            or type(process.get('violation_count')) is not int or process['violation_count']!=0
            or drc.get('artifact_id')!=binding['geometry_artifact_id'] or drc.get('component_id')!=binding['component_id']
            or drc.get('design_revision_id')!=binding['source_revision_id'] or drc.get('architecture')!=manifest['architecture']):
        raise ValueError('Exact positive10 native/main_core prerequisites required')
    if manifest.get('delay_branch_routes'):raise ValueError('Delay branch source is immutable')
    return binding


def prepare_plan(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment):
    """Plan all operations once; no file edits and no solver calls."""
    import pya
    observed=source_observation;binding=_require_source(scene,manifest,gds_path,observed,prior_assessment,process_assessment)
    cid=manifest['component_id'];stack=process_stack.manifest(pdk_source);rule=access.rules(pdk_source)
    m3=process_repair.gate_metal3_rules(pdk_source);lower=access.local_return_rules(pdk_source);dbu=scene['source']['precision_m']*1e6
    if process_terminals.line_characterization_ports(manifest,stack,gds_file=gds_path)!=manifest['ports']:
        raise ValueError('Actual GDS original port inventory changed')
    ports=delay_ports(manifest,stack,scene);candidate=_candidate(scene,manifest,stack)
    audit=process_routing.audit_component(candidate,cid)
    if audit['unexpected_multinet_groups']:raise ValueError('Existing source has unclassified joins')
    pins={p['id']:p for p in audit['terminal_contacts']};native={p['terminal_id']:p for p in observed['phase']['observation']['terminal_observations']}
    shapes=list(physical_design.component_shapes(candidate,cid));operations=[]
    def regions():return [(s,_region(s,dbu)) for s in shapes]
    def rail(device,pin,net):
        tid=cid+'.'+device+'.'+pin;p=pins[tid]
        if p['net']!=net or p['contact_status']!='resolved' or native[tid]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET':
            raise ValueError('Exact delay device role/contact missing: '+tid)
        allowed={s for row in audit['conductive_islands'] if row['conductive_group_id']==p['conductive_group_id'] for s in row['source_shape_ids']}
        matches=[s for s in shapes if s['id'] in allowed and s['layer_id']==m3['source_masks']['metal3_drw'] and s.get('instance_id')==cid+'.'+device]
        if len(matches)!=1:raise ValueError('One full device-owned M3 rail required: '+tid)
        support=_support(matches[0],'metal3_con',observed,dbu=dbu)
        if support['net_ids']!=native[tid]['net_ids']:raise ValueError('Native full rail and declared pin differ')
        return matches[0],tid
    a,ta=rail('m_in_dly_ser','S','DLY_A');b,tb=rail('m_in_dly_sh','D','DLY_A')
    z,tz=rail('m_out_dly_ser','D','DLY_B');ri,tri=rail('m_in_dly_sh','S','0');ro,tro=rail('m_out_dly_sh','S','0')
    line=next(s for s in shapes if s['id']==cid+'.process.'+ports['signal_shape']['id'])
    _support(line,'topmetal2_con',observed,dbu=dbu)
    returns=[s for s in shapes if s['layer_id']==lower['masks']['metal1_drw'] and s.get('ownership')=='passive_em'
        and all(any(poly.inside(pya.Point(round(p['integration_path_m'][0][0]*1e6/dbu),
            round(p['integration_path_m'][0][1]*1e6/dbu))) for poly in _region(s,dbu).each()) for p in ports['ports'].values())]
    if len(returns)!=1:raise ValueError('One full original delay M1 return sheet required')
    sheet=returns[0];sheet_native=_support(sheet,'metal1_con',observed,dbu=dbu,contact=True)
    if any(sheet_native['net_ids']==native[t]['net_ids'] for t in (ta,tb,tz,tri,tro)):
        raise ValueError('Delay sheet must be distinct from existing selected device groups')
    def add(identity,kind,polygons,**fields):
        rows=[_shape(identity+'.'+str(i),mask,p,h) for i,(mask,p,h) in enumerate(polygons)]
        operations.append({'id':identity,'kind':kind,'shapes':deepcopy(rows),**fields});shapes.extend(rows);return rows
    # Reserve all finite landing masks before longer routes can occupy them.
    landings={}
    for name,source,tid in [('input',a,ta),('output',z,tz)]:
        box=_region(source,dbu).bbox();center=[(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2]
        value=access.proposal(center,rule)
        group=pins[tid]['conductive_group_id']
        allowed={sid for island in audit['conductive_islands'] if island['conductive_group_id']==group for sid in island['source_shape_ids']}
        allowed=[s['id'] for s in shapes if s['id'] in allowed and s['layer_id']==rule['masks']['Metal3']]
        errors=access.screen(value,source_metal3=_region(source,dbu),allowed_source_ids=allowed,
            shape_regions=regions(),rule=rule,dbu=dbu,bounds=scene['bounds_um'])
        if errors:return _blocked(binding,operations,name+'_stack',errors)
        rows=add(name+'_stack','stack',[(rule['masks'][symbol],p,[]) for symbol,p in value['polygons_um'].items()],
            source_terminal=tid,source_shape=deepcopy(source),proposal=value)
        landings[name]=next(s for s in rows if s['layer_id']==rule['masks']['TopMetal2'])
    return_pads={}
    for name,source,tid in [('input',ri,tri),('output',ro,tro)]:
        box=_region(source,dbu).bbox();center=[(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2];attempts=[]
        for point in access.return_landing_centres(sheet['outer_um'],center,rule=lower,dbu=dbu):
            value=access.local_return_stack(point,lower)
            errors=access.screen_local_return_stack(value,return_shape_id=sheet['id'],shape_regions=regions(),rule=lower,dbu=dbu,bounds=scene['bounds_um'])
            attempts.append({'center_um':point,'diagnostics':errors})
            if not errors:break
        else:return _blocked(binding,operations,name+'_return_stack',attempts)
        rows=add(name+'_return_stack','return_stack',[(lower['masks'][symbol],p,[]) for symbol,p in value['polygons_um'].items()],
            source_terminal=tid,source_shape=deepcopy(source),proposal=value,attempts=attempts)
        return_pads[name]=next(s for s in rows if s['layer_id']==lower['masks']['metal3_drw'])
    for identity,source,destination,tids in [('input_pair',a,b,[ta,tb]),
            ('input_return',ri,return_pads['input'],[tri,cid+'.tl_dly.return_a']),
            ('output_return',ro,return_pads['output'],[tro,cid+'.tl_dly.return_b'])]:
        plan=access.plan_reference_shunt(regions(),endpoint_ids=[source['id'],destination['id']],rule=m3,dbu=dbu,bounds=scene['bounds_um'])
        if plan['status']!='proposed':return _blocked(binding,operations,identity,plan)
        add(identity,'metal3',[(m3['source_masks']['metal3_drw'],p,[]) for p in plan['polygons_um']],
            terminals=tids,source_shapes=[deepcopy(source),deepcopy(destination)],plan=plan)
    for name,end,tid in [('input','a',ta),('output','b',tz)]:
        plan=plan_south_access(landings[name],line,ports['ports'][end],shapes,rule=rule,dbu=dbu,bounds=scene['bounds_um'])
        if plan['status']!='proposed':return _blocked(binding,operations,name+'_access',plan)
        add(name+'_access','access',[(rule['masks']['TopMetal2'],p,[]) for p in plan['polygons_um']],
            terminals=[tid,cid+'.tl_dly.signal_'+end],source_shape=deepcopy(landings[name]),line_shape=deepcopy(line),plan=plan)
    return {'schema':'metahz.phase-delay-branch-plan/1','generator_version':VERSION,'status':'proposed',
        'pdk_source':str(Path(pdk_source).resolve()),
        'source_observation_binding':deepcopy(binding),'component_id':cid,'operations':operations,'ports':ports,
        'return_sheet':deepcopy(sheet),'rules':rule,'metal3_rules':m3,'return_rules':lower,'source_dbu_um':dbu,
        'original_ports':deepcopy(manifest['ports']),
        'preserved_passive_shapes':[deepcopy(s) for s in physical_design.component_shapes(candidate,cid)
            if s.get('ownership')=='passive_em' and s['layer_id'] in (rule['masks']['TopMetal2'],lower['masks']['metal1_drw'])],
        'physical_qualified':False,'external_ground_connected':False,
        'body_access_verified':False,'rf_node_merge':False}


def _blocked(binding,operations,operation,diagnostics):
    return {'schema':'metahz.phase-delay-branch-plan/1','generator_version':VERSION,'status':'blocked',
        'source_observation_binding':deepcopy(binding),'operations':operations,'blocked_operation':operation,
        'diagnostics':diagnostics,'source_geometry_modified':False,'physical_qualified':False}


def controlled_shapes(plan,control=None):
    """One diagnostic defect in the exact same positive plan; no source edits."""
    if control not in CONTROLS or plan.get('status')!='proposed':raise ValueError('Known control and complete plan required')
    result=[];defect=None;dbu=plan['source_dbu_um']
    for operation in plan['operations']:
        rows=deepcopy(operation['shapes']);identity=operation['id']
        if control==identity+'_via4' and operation['kind']=='stack':
            mask=plan['rules']['masks']['Via4'];removed=[s for s in rows if s['layer_id']==mask]
            if len(removed)!=1:raise ValueError('One frozen Via4 cut required')
            rows=[s for s in rows if s['layer_id']!=mask];defect={'operation':identity,'removed_shapes':removed}
        elif control==identity.replace('_stack','')+'_via1' and operation['kind']=='return_stack':
            mask=plan['return_rules']['masks']['via1_drw'];removed=[s for s in rows if s['layer_id']==mask]
            if len(removed)!=1:raise ValueError('One frozen Via1 cut required')
            rows=[s for s in rows if s['layer_id']!=mask];defect={'operation':identity,'removed_shapes':removed}
        elif control==identity+'_open':
            if identity=='input_pair':
                value=access.shunt_route_polygons(operation['plan'],rule=plan['metal3_rules'],dbu=dbu,
                    source_shapes=operation['source_shapes'],conductor_open=True)
            elif operation['kind']=='access':
                value=access.output_route_polygons(operation['plan'],rule=plan['rules'],dbu=dbu,conductor_open=True,
                    source_polygon=operation['source_shape']['outer_um'],endpoint={'line_polygon_um':operation['line_shape']['outer_um']})
            else:raise ValueError('Unsupported conductor control')
            mask=rows[0]['layer_id'];rows=[_shape(identity+'.control.'+str(i),mask,s['outer_um'],s['holes_um']) for i,s in enumerate(value['polygons'])]
            defect={'operation':identity,'gap':value['gap']}
        result.append({'id':identity,'shapes':rows})
    if (defect is None)!=(control is None):raise ValueError('Selected control did not remove exactly one feature')
    return {'operations':result,'control':control,'defect':defect}


def declared_edges(cid,control):
    if control not in CONTROLS:raise ValueError('Known single branch control required')
    edges=[]
    if control!='input_pair_open':edges.append(('m_in_dly_ser.S','m_in_dly_sh.D'))
    if control not in ('input_stack_via4','input_access_open'):edges.append(('m_in_dly_ser.S','tl_dly.signal_a'))
    if control not in ('output_stack_via4','output_access_open'):edges.append(('m_out_dly_ser.D','tl_dly.signal_b'))
    if control!='input_return_via1':edges.append(('m_in_dly_sh.S','tl_dly.return_a'))
    if control!='output_return_via1':edges.append(('m_out_dly_sh.S','tl_dly.return_b'))
    return [(cid+'.'+a,cid+'.'+b) for a,b in edges]


def partition_map(groups,edges):
    """Only observed non-null original groups may be deliberately joined."""
    parent={v:v for v in groups.values() if v is not None}
    def find(x):
        while parent[x]!=x:x=parent[x]
        return x
    for a,b in edges:
        if not groups.get(a) or not groups.get(b):raise ValueError('Declared union lacks an observed endpoint')
        parent[find(groups[b])]=find(groups[a])
    return {key:None if value is None else find(value) for key,value in groups.items()}


def check_partition(before,after,edges):
    expected=partition_map(before,edges)
    if set(expected)!=set(after):raise ValueError('Branch changed terminal inventory')
    for a in expected:
        if (expected[a] is None)!=(after[a] is None):raise ValueError('Branch changed unresolved terminal support')
        for b in expected:
            if bool(expected[a] and expected[a]==expected[b])!=bool(after[a] and after[a]==after[b]):
                raise ValueError('Branch partition differs outside declared unions: '+str(a)+' / '+str(b))
    return expected


def _ring(points,dbu):
    process_routing._polygon(points,[],dbu)
    values=[tuple(round(v/dbu) for v in point) for point in points]
    if values[0]==values[-1]:values.pop()
    def rotate(v):
        index=min(range(len(v)),key=v.__getitem__);return tuple(v[index:]+v[:index])
    return min(rotate(values),rotate(list(reversed(values))))


def _inventory(shapes,dbu):
    return Counter((s['layer_id'],_ring(s['outer_um'],dbu),tuple(sorted(_ring(h,dbu) for h in s.get('holes_um',[])))) for s in shapes)


def _same_shape(a,b,dbu):
    return (_inventory([a],dbu)==_inventory([b],dbu) and all(a.get(k)==b.get(k) for k in
        ('cell_path','instance_id','ownership','external_em_included')))


class _ShapeOccurrences:
    """Index this replay's owned shapes only; never an admission/cache token.

    Geometry buckets retain every occurrence, including equal polygons. The
    existing exact comparator still selects occurrences within each bucket.
    Full passive/operation inventories and all physical screens remain separate.
    """
    def __init__(self,shapes,dbu):
        self.dbu=dbu;self.buckets={};self.snapshots=[]
        self.extend(shapes)

    def extend(self,shapes):
        for shape in shapes:
            # A singleton inventory has exactly one geometry key with count1.
            # Retain the exact _ring validation/normalization, without union,
            # tolerance changes, dropping holes or collapsing duplicates.
            key=next(iter(_inventory([shape],self.dbu)))
            self.buckets.setdefault(key,[]).append(shape)
            metadata=deepcopy(tuple(shape.get(k) for k in
                ('cell_path','instance_id','ownership','external_em_included')))
            self.snapshots.append((shape,key,metadata))

    def resolve(self,saved):
        key=next(iter(_inventory([saved],self.dbu)))
        matches=[s for s in self.buckets.get(key,[]) if _same_shape(s,saved,self.dbu)]
        if len(matches)!=1:
            raise ValueError('Exact original/provisional source occurrence missing or ambiguous')
        return matches[0]

    def verify_current(self,shapes=None):
        # Full O(N) end-of-operation recheck catches an injected/future screen
        # moving a different bucket into a queried one after index construction.
        # The snapshots are semantic exact keys, not merged polygons or hashes.
        if shapes is not None and Counter(map(id,shapes))!=Counter(id(row[0]) for row in self.snapshots):
            raise ValueError('Frozen branch source occurrence population changed during validation')
        for shape,key,metadata in self.snapshots:
            if (next(iter(_inventory([shape],self.dbu)))!=key
                or tuple(shape.get(k) for k in
                    ('cell_path','instance_id','ownership','external_em_included'))!=metadata):
                raise ValueError('Frozen branch source occurrence changed during validation')


def _base_scene(scene):
    result=deepcopy(scene);result['flattened_shapes']=[s for s in result['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=CELL]
    return result


def _validate_frozen_plan(plan,base,manifest,stack):
    """Replay exact fixed paths and all foreign screens, never trust metadata."""
    import pya
    cid=manifest['component_id'];dbu=base['source']['precision_m']*1e6;pdk=Path(plan['pdk_source'])
    current_ports=delay_ports(manifest,stack,base)
    if (plan['generator_version']!=VERSION or plan['status']!='proposed' or plan['component_id']!=cid
            or plan['source_observation_binding']['component_id']!=cid
            or plan['source_observation_binding']['source_revision_id']!=manifest['design_revision_id']
            or plan['source_dbu_um']!=dbu or plan['rules']!=access.rules(pdk)
            or plan['metal3_rules']!=process_repair.gate_metal3_rules(pdk) or plan['return_rules']!=access.local_return_rules(pdk)
            or plan['original_ports']!=manifest['ports'] or plan['ports']['ports']!=current_ports['ports']
            or plan['ports']['line']!=current_ports['line']
            or not _same_shape(plan['ports']['signal_shape'],current_ports['signal_shape'],dbu)):
        raise ValueError('Delay source rules, planes or original U geometry changed')
    expected=['input_stack','output_stack','input_return_stack','output_return_stack','input_pair','input_return','output_return','input_access','output_access']
    if [o['id'] for o in plan['operations']]!=expected:raise ValueError('Complete fixed branch operation order required')
    candidate=_candidate(base,manifest,stack);audit=process_routing.audit_component(candidate,cid)
    if audit['unexpected_multinet_groups'] or any(v['status']=='rejected' for v in audit['distributed_access_validation']):
        raise ValueError('Original reference/source relations no longer admitted')
    pins={p['id']:p for p in audit['terminal_contacts']};shapes=list(physical_design.component_shapes(candidate,cid))
    rule=plan['rules'];lower=plan['return_rules'];m3=plan['metal3_rules']
    passive=[s for s in shapes if s.get('ownership')=='passive_em' and s['layer_id'] in
        (rule['masks']['TopMetal2'],lower['masks']['metal1_drw'])]
    if _inventory(passive,dbu)!=_inventory(plan['preserved_passive_shapes'],dbu):raise ValueError('Original finite passive inventory changed')
    occurrences=_ShapeOccurrences(shapes,dbu)
    resolve=occurrences.resolve
    sheet=resolve(plan['return_sheet']);layer=lower['masks']['metal1_drw']
    if sheet['layer_id']!=layer or sheet['ownership']!='passive_em':raise ValueError('Actual passive Metal1 return required')
    for port in plan['ports']['ports'].values():
        point=pya.Point(round(port['integration_path_m'][0][0]*1e6/dbu),round(port['integration_path_m'][0][1]*1e6/dbu))
        if not any(poly.inside(point) for poly in _region(sheet,dbu).each()):raise ValueError('Return plane outside source sheet')
    roles={'input_stack':('m_in_dly_ser.S','DLY_A'),'output_stack':('m_out_dly_ser.D','DLY_B'),
        'input_return_stack':('m_in_dly_sh.S','0'),'output_return_stack':('m_out_dly_sh.S','0')}
    def rail(tid):
        pin=pins[tid]
        ids={sid for island in audit['conductive_islands'] if island['conductive_group_id']==pin.get('conductive_group_id') for sid in island['source_shape_ids']}
        matches=[s for s in shapes if s['id'] in ids and s['layer_id']==m3['source_masks']['metal3_drw'] and s.get('instance_id')==tid.rsplit('.',1)[0]]
        if pin['contact_status']!='resolved' or len(matches)!=1:raise ValueError('One exact original terminal-owned rail required')
        return matches[0]
    by_operation={o['id']:o for o in plan['operations']}
    for op in plan['operations']:
        lookup={s['id']:s for s in shapes};regions=[(s,_region(s,dbu)) for s in shapes];kind=op['kind'];identity=op['id']
        if kind in ('stack','return_stack'):
            tid=cid+'.'+roles[identity][0];pin=pins[tid];source=resolve(op['source_shape'])
            if op['source_terminal']!=tid or pin['net']!=roles[identity][1]:
                raise ValueError('Delay stack source pin or original rail changed')
            ids={sid for island in audit['conductive_islands'] if island['conductive_group_id']==pin['conductive_group_id'] for sid in island['source_shape_ids']}
            if source['id'] not in ids or not _same_shape(source,rail(tid),dbu):raise ValueError('Stack rail lacks exact original device ownership/contact')
            if kind=='stack':
                box=_region(source,dbu).bbox();center=[(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2]
                value=access.proposal(center,rule)
                errors=access.screen(value,source_metal3=_region(source,dbu),allowed_source_ids=ids,shape_regions=regions,
                    rule=rule,dbu=dbu,bounds=base['bounds_um']);masks=rule['masks']
            else:
                value=access.local_return_stack(op['proposal']['center_um'],lower)
                errors=access.screen_local_return_stack(value,return_shape_id=sheet['id'],shape_regions=regions,rule=lower,dbu=dbu,bounds=base['bounds_um']);masks=lower['masks']
            if errors or value!=op['proposal']:raise ValueError('Frozen stack source screen failed: '+identity+' '+str(errors))
            expected_shapes=[_shape('x',masks[k],p) for k,p in value['polygons_um'].items()]
        elif kind=='metal3':
            endpoints=[resolve(s) for s in op['source_shapes']]
            expected_tids={'input_pair':[cid+'.m_in_dly_ser.S',cid+'.m_in_dly_sh.D'],
                'input_return':[cid+'.m_in_dly_sh.S',cid+'.tl_dly.return_a'],
                'output_return':[cid+'.m_out_dly_sh.S',cid+'.tl_dly.return_b']}[identity]
            if op['terminals']!=expected_tids:raise ValueError('Frozen M3 route roles changed')
            destination=rail(expected_tids[1]) if identity=='input_pair' else next(s for s in
                by_operation[identity+'_stack']['shapes'] if s['layer_id']==m3['source_masks']['metal3_drw'])
            if any(not _same_shape(a,b,dbu) for a,b in zip(endpoints,[rail(expected_tids[0]),destination])):
                raise ValueError('Frozen M3 actual endpoint differs from declared device/landing')
            value=access.plan_reference_shunt(regions,endpoint_ids=[s['id'] for s in endpoints],rule=m3,dbu=dbu,bounds=base['bounds_um'],fixed_plan=op['plan'])
            if value['status']!='proposed':raise ValueError('Frozen Metal3 route fails actual foreign screens')
            expected_shapes=[_shape('x',m3['source_masks']['metal3_drw'],p) for p in value['polygons_um']]
        elif kind=='access':
            source,line=[resolve(s) for s in (op['source_shape'],op['line_shape'])]
            end='a' if identity=='input_access' else 'b';tid=cid+('.m_in_dly_ser.S' if end=='a' else '.m_out_dly_ser.D')
            if op['terminals']!=[tid,cid+'.tl_dly.signal_'+end]:raise ValueError('Frozen finite delay access roles changed')
            landing=next(s for s in by_operation[identity.replace('_access','_stack')]['shapes'] if s['layer_id']==rule['masks']['TopMetal2'])
            if not _same_shape(source,landing,dbu) or not (_region(line,dbu)^_region(current_ports['signal_shape'],dbu)).is_empty():
                raise ValueError('Frozen access differs from exact stack and original U')
            value=plan_south_access(source,line,plan['ports']['ports'][end],shapes,
                rule=rule,dbu=dbu,bounds=base['bounds_um'],fixed_plan=op['plan'])
            if value['status']!='proposed':raise ValueError('Frozen TM2 path fails full original U screen')
            expected_shapes=[_shape('x',rule['masks']['TopMetal2'],p) for p in value['polygons_um']]
        else:raise ValueError('Unknown branch operation')
        if _inventory(expected_shapes,dbu)!=_inventory(op['shapes'],dbu):raise ValueError('Frozen operation mask inventory differs')
        added=deepcopy(op['shapes'])
        shapes.extend(added);occurrences.extend(added)
    occurrences.verify_current(shapes)
    return audit


def classify_delay_branch(scene,manifest,audit,*,component_id):
    """Retain raw DLY_A/B finding; classify only exact finite distributed path."""
    record=manifest['delay_branch_routes'];plan=record['plan'];cid=manifest['component_id'];control=record['control']
    if record['status']!='generated_delay_branch' or record['generator_version']!=VERSION:raise ValueError('Generated branch record required')
    base=_base_scene(scene);mf=deepcopy(manifest);mf.pop('delay_branch_routes');stack=process_stack.manifest(plan['pdk_source'])
    before=_validate_frozen_plan(plan,base,mf,stack);installed=controlled_shapes(plan,control)
    actual=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==CELL]
    expected=[s for op in installed['operations'] for s in op['shapes']]
    if (record['installed']!=installed or _inventory(actual,plan['source_dbu_um'])!=_inventory(expected,plan['source_dbu_um'])
            or any(s.get('ownership')!='passive_em_pending' or s.get('external_em_included') is not False for s in actual)):
        raise ValueError('Actual delay branch masks, control or external ownership changed')
    # Translate canonical instance IDs only; geometry remains master-local.
    old={p['id'].replace(cid,component_id,1):p.get('conductive_group_id') for p in before['terminal_contacts']}
    new={p['id']:p.get('conductive_group_id') for p in audit['terminal_contacts']}
    expected_groups=check_partition(old,new,declared_edges(component_id,control))
    line_id=component_id+'.tl_dly.signal_a';members={t for t,g in expected_groups.items() if g==expected_groups[line_id]}
    found=[r for r in audit['raw_unexpected_multinet_groups'] if set(r['terminal_ids'])==members and set(r['net_labels'])=={'DLY_A','DLY_B'}]
    if len(found)!=1:raise ValueError('Exact scoped delay distributed multinet finding required')
    return {'id':component_id+'.delay_branch_dc_path','kind':'finite_access_to_distributed_delay',
        'group_id':found[0]['group_id'],'terminal_ids':sorted(members),'line_id':component_id+'.tl_dly',
        'raw_unexpected_multinet_groups':deepcopy(found),'control':control,'original_3d_ports_preserved':True,
        'rf_node_merge':False,'distributed_line_bypass':False,'physical_qualified':False}


def complete_delay_branch(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,control=None,plan=None):
    """Atomic copy-on-write assembly, reopened screens and exact partitions."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    _require_source(scene,manifest,gds_path,source_observation,prior_assessment,process_assessment)
    if control not in CONTROLS:raise ValueError('Known single branch control required')
    if plan is None:plan=prepare_plan(scene,manifest,gds_path,pdk_source=pdk_source,source_observation=source_observation,
        prior_assessment=prior_assessment,process_assessment=process_assessment)
    out=deepcopy(manifest);current=deepcopy(scene);cid=manifest['component_id'];stack=process_stack.manifest(pdk_source)
    record={'generator_version':VERSION,'status':'blocked','source_geometry_modified':False,'plan':deepcopy(plan),'control':control,
        'ownership':'external_access_partition_pending','rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,
        'external_ground_connected':False,'native_extraction':'not_run','adoptable':False}
    out['delay_branch_routes']=record
    if plan['status']!='proposed':return current,out
    if plan['pdk_source']!=str(Path(pdk_source).resolve()) or plan['source_observation_binding']!=source_observation['request_binding']:
        raise ValueError('Frozen plan source differs from current admitted observation')
    before=_validate_frozen_plan(plan,current,manifest,stack);installed=controlled_shapes(plan,control);record['installed']=installed
    target=Path(gds_path);kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(CELL) is not None:raise ValueError('Branch route cell exists')
    cell=kl.create_cell(CELL)
    for op in installed['operations']:
        for shape in op['shapes']:
            _,layer,datatype=shape['layer_id'].split(':');cell.shapes(kl.layer(int(layer),int(datatype))).insert(
                process_routing._polygon(shape['outer_um'],shape['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(CELL+'.gds')
    if path.exists():raise FileExistsError('Branch candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=CELL,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==CELL:shape['mapping']='finite_delay_branch_external_parasitics_pending'
    record['status']='generated_delay_branch';after=process_routing.audit_component(_candidate(updated,out,stack),cid)
    try:
        if after['unexpected_multinet_groups'] or any(v['status']=='rejected' for v in after['distributed_access_validation']):
            raise ValueError('Reopened branch distributed classification failed')
        if process_terminals.line_characterization_ports(manifest,stack,gds_file=path)!=manifest['ports']:raise ValueError('Original actual3D ports changed')
        old_shapes=list(physical_design.component_shapes(_candidate(current,manifest,stack),cid))
        new_shapes=list(physical_design.component_shapes(_candidate(updated,out,stack),cid))
        new_ids={s['id'] for s in new_shapes if s['cell_path'].rsplit(':',1)[-1]==CELL}
        additions=[v for v in after['via_continuity'] if v['id'] in new_ids]
        if any(v['continuity']!='both_faces_covered' or not v['conductive_union_admitted'] or
                {f['face'] for f in v['contacts']}!={'lower','upper'} or any(not f['cut_fully_covered'] for f in v['contacts']) for v in additions):
            raise ValueError('New branch via lacks two covered admitted faces')
        original=deepcopy(after);original['via_continuity']=[v for v in after['via_continuity'] if v['id'] not in new_ids]
        preserved=access.validate_reference_vias(before,original,before_shapes=old_shapes,after_shapes=new_shapes,dbu=plan['source_dbu_um'])
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_BRANCH_REJECTED',detail=str(error),rejected_candidate_gds=str(path))
        return current,out
    baseline=target.with_name('phase-cell-before-delay-branch.gds')
    if baseline.exists():raise FileExistsError('Branch baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),
        original_polygons_preserved=True,original_ports_preserved=True,via_preservation=preserved,
        prior_partitions_preserved_except_declared_unions=True)
    return updated,out


def assess(observed,manifest,*,baseline_observation):
    """Full saved primitive and finite-polygon observations, not RF validity."""
    record=manifest['delay_branch_routes'];plan=record['plan'];baseline=baseline_observation
    cid=manifest['component_id'];control=record['control'];dbu=plan['source_dbu_um'];binding=observed['request_binding']
    if (record['status']!='generated_delay_branch' or record['generator_version']!=VERSION or control not in CONTROLS
            or plan['source_observation_binding']!=baseline['request_binding'] or binding['component_id']!=cid
            or binding['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or binding['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']
            or record['installed']!=controlled_shapes(plan,control)):
        raise ValueError('Exact distinct branch native evidence and frozen positive10 baseline required')
    def terminals(value):
        source=value['phase']['observation']['terminal_observations'];rows={p['terminal_id']:p for p in source}
        if len(rows)!=len(source):raise ValueError('Duplicate native terminal')
        return rows
    old=terminals(baseline);new=terminals(observed)
    if set(old)!=set(new):raise ValueError('Native source terminal inventory changed')
    def scalar(row):
        if len(row['net_ids'])>1:raise ValueError('Ambiguous native source support')
        return row['net_ids'][0] if row['net_ids'] else None
    old_groups={k:scalar(v) for k,v in old.items()};new_groups={k:scalar(v) for k,v in new.items()}
    supports=[];diagnostics=[]
    def support(shape,symbol,value=observed,contact=False):
        from . import extraction_database as database
        polygon=database.source_polygon_dbu(shape['outer_um'],shape.get('holes_um',[]),source_dbu_um=dbu,
            native_dbu_um=value['request_binding']['dbu_um'])
        result=access.full_polygon_support(polygon,value['phase']['observation']['contact_regions'] if contact else value['native_regions'],symbol=symbol)
        if result['status']!='FULL_POLYGON_SINGLE_NATIVE_NET':diagnostics.append({'reason':'FULL_NATIVE_POLYGON_SUPPORT_MISSING','object_id':shape['id'],'symbol':symbol,'result':result})
        return result
    for index,shape in enumerate(plan['preserved_passive_shapes']):
        contact=shape['layer_id']==plan['return_rules']['masks']['metal1_drw'];symbol='metal1_con' if contact else 'topmetal2_con'
        a=support(shape,symbol,baseline,contact);b=support(shape,symbol,contact=contact);key='passive:'+str(index)
        old_groups[key]=scalar(a);new_groups[key]=scalar(b);supports.append({'object_id':shape['id'],'before':a,'after':b})
    line=plan['ports']['signal_shape'];sheet=plan['return_sheet']
    for suffix,shape,symbol,contact in [('signal',line,'topmetal2_con',False),('return',sheet,'metal1_con',True)]:
        a=support(shape,symbol,baseline,contact);b=support(shape,symbol,contact=contact)
        for end in ('a','b'):
            key=cid+'.tl_dly.'+suffix+'_'+end;old_groups[key]=scalar(a);new_groups[key]=scalar(b)
    def primitive(value):
        identities=set();pins={}
        for device in value['phase']['observation']['saved_inventory']['devices']:
            key=(device['id'],device['name'],device['family'],device['raw_locator']['device_id'],device['raw_locator']['transform'],
                tuple(sorted((p['name'],p['value'],p['unit']) for p in device['parameters'])))
            if key in identities:raise ValueError('Duplicate native primitive identity')
            identities.add(key)
            for terminal in device['terminals']:
                pk=(key,terminal['role'])
                if pk in pins:raise ValueError('Duplicate native primitive terminal')
                pins[pk]=terminal['net_id']
        return identities,pins
    oi,op=primitive(baseline);ni,np=primitive(observed);primitive_ok=oi==ni and len(oi)==48
    statuses=all(old[k]['status']==new[k]['status'] for k in old)
    try:
        check_partition({**old_groups,**op},{**new_groups,**np},declared_edges(cid,control))
        partitions=True
    except ValueError as error:
        partitions=False;diagnostics.append({'reason':'NATIVE_PARTITION_CHANGED','detail':str(error)})
    operations={o['id']:o for o in plan['operations']};finite=True
    for installed in record['installed']['operations']:
        operation=operations[installed['id']];kind=operation['kind'];identity=operation['id']
        if kind=='stack':
            shape=next(s for s in installed['shapes'] if s['layer_id']==plan['rules']['masks']['TopMetal2'])
            upper=support(shape,'topmetal2_con');source=new_groups[operation['source_terminal']]
            same=scalar(upper)==source;expected=control!=identity+'_via4'
            finite=finite and source is not None and scalar(upper) is not None and same==expected
            supports.append({'operation':identity,'upper':upper,'source_same_native_net':same,'expected':expected})
        elif kind=='return_stack':
            shape=next(s for s in installed['shapes'] if s['layer_id']==plan['return_rules']['masks']['metal3_drw'])
            pad=support(shape,'metal3_con');source=new_groups[operation['source_terminal']]
            same=scalar(pad)==new_groups[cid+'.tl_dly.return_a'];expected=control!=identity.replace('_stack','')+'_via1'
            finite=finite and scalar(pad) is not None and scalar(pad)==source and same==expected
            supports.append({'operation':identity,'pad':pad,'sheet_same_native_net':same,'expected':expected})
        else:
            symbol='topmetal2_con' if kind=='access' else 'metal3_con'
            permitted={new_groups[t] for t in operation['terminals']}
            # A missing Via4 leaves the finite access on the line side of the
            # cut, never on an inferred low-level semiconductor connection.
            rows=[support(s,symbol) for s in installed['shapes']]
            finite=finite and all(scalar(r) is not None and scalar(r) in permitted for r in rows)
            supports.append({'operation':identity,'polygons':rows})
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in
        ('parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified','gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    good=not diagnostics and primitive_ok and statuses and partitions and finite and prior
    return {'schema':'metahz.phase-delay-branch-observation/1','request_binding':deepcopy(binding),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'control':control,'device_count':len(ni),
        'primitive_inventory_preserved':primitive_ok,'terminal_statuses_preserved':statuses,'expected_partition_observed':partitions,
        'finite_original_and_new_polygon_support':finite and not any(d['reason']=='FULL_NATIVE_POLYGON_SUPPORT_MISSING' for d in diagnostics),
        'prior_gate_body_finger_relations_preserved':prior,'expected_topology_observed':good,'supports':supports,'diagnostics':diagnostics,
        'rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'scope':'Finite delay branch and local Metal1 sheet only; external return, RF, PEX/LVS and body domain remain unqualified'}
