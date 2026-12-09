"""Exact BEOL connectivity audit and blocked circuit/EM export lowering.

This reads existing polygons. It never invents a route, bulk contact, via,
material, zero-ohm bridge, compact-device exclusion volume or RF result.
"""
from __future__ import annotations
from copy import deepcopy
import math
from . import phase_cell, physical_design

SCHEMA='metahz.rfic-process-routing/1'
CHECKER_REVISION='beol-geometric-connectivity-20261004-v4'


def _polygon(points,holes,dbu):
    import pya
    def ring(values):
        if len(values)<3 or any(len(p)!=2 or not all(math.isfinite(float(x)) for x in p) for p in values):
            raise ValueError('Finite polygon coordinates required')
        if any(abs(x/dbu-round(x/dbu))>1e-5 for p in values for x in p):
            raise ValueError('Geometry coordinate differs from the declared source GDS precision')
        return [pya.Point(round(p[0]/dbu),round(p[1]/dbu)) for p in values]
    polygon=pya.Polygon(ring(points))
    for hole in holes:polygon.insert_hole(ring(hole))
    if polygon.area()<=0:raise ValueError('Zero-area drawing polygon')
    return polygon


def audit_geometry(stack,shapes,terminals,*,geometry_precision_m,continuous_elements=(),identity_prefix=''):
    """Resolve actual conductor islands, via contacts and pin ownership.

    Geometric touching is not a zero-impedance RF equation. A distributed line
    or inductor can connect distinct circuit cuts at DC without shorting its
    modeled RF impedance; continuous_elements declares those exact exceptions.
    """
    import pya
    dbu=geometry_precision_m*1e6
    if not math.isfinite(dbu) or dbu<=0:raise ValueError('Positive process grid required')
    layers={row['id']:row for row in stack['layers']}
    by_mask={}
    for row in layers.values():
        if row['role']=='conductor' or row['role']=='via' and row['name']!='Cont':
            by_mask.setdefault(row['gds_layer'],[]).append(row)
    regions={};source_shapes={};via_shapes=[];excluded=[]
    for shape in shapes:
        fields=shape['layer_id'].split(':')
        if len(fields)!=3 or fields[0]!='gds':raise ValueError('Exact source GDS layer identity required')
        layer,datatype=map(int,fields[1:]);matches=by_mask.get(layer,[]) if datatype==0 else []
        if not matches:excluded.append(shape['id']);continue
        polygon=_polygon(shape['outer_um'],shape.get('holes_um',[]),dbu)
        for meta in matches:
            if meta['role']=='via':via_shapes.append((shape['id'],meta,polygon))
            else:
                regions.setdefault(meta['id'],pya.Region()).insert(polygon)
                source_shapes.setdefault(meta['id'],[]).append((shape['id'],polygon))
    islands=[];by_layer={}
    for layer_id in sorted(regions):
        # Both arguments are intentional: merged(True) selects the integer
        # overlap overload in the pinned API and does not enable min_coherence.
        merged=regions[layer_id].merged(True,1)
        polygons=sorted(list(merged.each()),key=lambda p:(p.bbox().left,p.bbox().bottom,p.bbox().right,p.bbox().top,str(p)))
        for index,polygon in enumerate(polygons):
            region=pya.Region(polygon);identity=f'{identity_prefix}{layer_id}.island{index:04d}'
            sources=[identity for identity,p in source_shapes[layer_id] if not (region&pya.Region(p)).is_empty()]
            entry={'id':identity,'layer_id':layer_id,'source_shape_ids':sources,'region':region,'polygon':polygon}
            islands.append(entry);by_layer.setdefault(layer_id,[]).append(entry)
    parent={row['id']:row['id'] for row in islands}
    def find(key):
        while parent[key]!=key:
            parent[key]=parent[parent[key]];key=parent[key]
        return key
    def union(a,b):
        x,y=sorted((find(a),find(b)));parent[y]=x
    via_records=[]
    for identity,via,polygon in via_shapes:
        low=via['z_min_m'];high=low+via['thickness_m'];cut=pya.Region(polygon)
        contacts=[];endpoints={'lower':False,'upper':False}
        for layer_id,items in by_layer.items():
            metal=layers[layer_id];bottom=metal['z_min_m'];top=bottom+metal['thickness_m']
            if bottom>high+1e-12 or top<low-1e-12:continue
            for item in items:
                overlap=cut&item['region']
                if overlap.is_empty() or overlap.area()<=0:continue
                full=(cut-item['region']).is_empty()
                side='lower' if abs(top-low)<=1e-12 else 'upper' if abs(bottom-high)<=1e-12 else 'interior'
                contacts.append({'island_id':item['id'],'layer_id':layer_id,'face':side,'cut_fully_covered':full})
                if side in endpoints and full:endpoints[side]=True
        # A positive-area intersection alone is not an admitted vertical
        # transition. Preserve all observations, but do not join islands until
        # both end faces fully cover the cut and no unmodeled interior contact
        # is present. This is geometric screening, not process via enclosure.
        interior=any(c['face']=='interior' for c in contacts)
        admitted=all(endpoints.values()) and not interior
        if admitted:
            full_faces=[c for c in contacts if c['face'] in endpoints and c['cut_fully_covered']]
            for contact in full_faces[1:]:union(full_faces[0]['island_id'],contact['island_id'])
        via_records.append({'id':identity,'via_layer_id':via['id'],'contacts':contacts,
            'continuity':'unresolved_interior_intersection' if interior else 'both_faces_covered' if admitted else 'incomplete_face_coverage',
            'conductive_union_admitted':admitted,
            'design_rule_enclosure_checked':False})
    pins=[]
    for terminal in terminals:
        layer_id=terminal['physical_layer_id'];matches=[]
        if 'polygon_um' in terminal:
            cut=pya.Region(_polygon(terminal['polygon_um'],[],dbu))
            matches=[row for row in by_layer.get(layer_id,[]) if (cut-row['region']).is_empty()]
            method='exact_declared_pin_polygon_subset'
        else:
            x,y=terminal['position_m'][:2];point=pya.Point(round(x*1e6/dbu),round(y*1e6/dbu))
            matches=[row for row in by_layer.get(layer_id,[]) if row['polygon'].inside(point)]
            method='declared_line_endpoint_on_conductor; not a device pin or wave-port face'
        pin={'id':terminal['id'],'net':terminal['circuit_binding']['net'],'layer_id':layer_id,
             'contact_method':method,'island_id':matches[0]['id'] if len(matches)==1 else None,
             'contact_status':'resolved' if len(matches)==1 else 'missing_or_ambiguous',
             'device_id':terminal.get('device_id')}
        if pin['island_id']:pin['conductive_group_id']=find(pin['island_id'])
        pins.append(pin)
    groups={}
    for pin in pins:
        if pin.get('conductive_group_id'):groups.setdefault(pin['conductive_group_id'],[]).append(pin)
    exceptions=[set(row['terminal_ids']) for row in continuous_elements]
    conflicts=[];dc_paths=[]
    for group,items in groups.items():
        nets=sorted({item['net'] for item in items});ids={item['id'] for item in items}
        if len(nets)>1:
            # Only the explicitly named distributed component terminals may
            # explain a connected multinet group. Extra return/signal pins fail.
            if any(ids<=entry for entry in exceptions):dc_paths.append({'group_id':group,'net_labels':nets,'terminal_ids':sorted(ids)})
            else:conflicts.append({'group_id':group,'net_labels':nets,'terminal_ids':sorted(ids)})
    nets=[]
    for net in sorted({pin['net'] for pin in pins}):
        selected=[p for p in pins if p['net']==net]
        group_ids=sorted({p['conductive_group_id'] for p in selected if p.get('conductive_group_id')})
        nets.append({'net':net,'terminal_ids':[p['id'] for p in selected],'conductive_group_ids':group_ids,
            'status':'open' if len(group_ids)>1 or any(not p.get('conductive_group_id') for p in selected)
                else 'single_declared_terminal' if len(selected)==1 else 'geometrically_connected',
            'physical_route_rf_qualified':False})
    source_ownership={shape['id']:shape.get('ownership') for shape in shapes}
    unassigned=sorted({find(row['id']) for row in islands if find(row['id']) not in groups
        and any(source_ownership[identity]!='compact_model' for identity in row['source_shape_ids'])})
    possible_via_joins=[]
    for via in via_records:
        if via['conductive_union_admitted']:continue
        observed={c['island_id'] for c in via['contacts']}
        touched=[p for p in pins if p.get('island_id') in observed]
        names=sorted({p['net'] for p in touched})
        if len(names)>1:
            possible_via_joins.append({'via_id':via['id'],'net_labels':names,
                'terminal_ids':sorted(p['id'] for p in touched),
                'status':'possible_join_on_unadmitted_via; requires actual process extraction'})
    return {'schema':SCHEMA,'checker_revision':CHECKER_REVISION,'stack_id':stack['stack_id'],'source_precision_um':dbu,
        'fabrication_grid_m':stack['fabrication_grid_m'],'terminal_contacts':pins,
        'nets':nets,'unexpected_multinet_groups':conflicts,'distributed_element_dc_paths':dc_paths,
        'unassigned_external_group_ids':unassigned,
        'via_continuity':via_records,'possible_unadmitted_via_joins':possible_via_joins,
        'conductive_islands':[{'id':r['id'],'layer_id':r['layer_id'],
            'source_shape_ids':r['source_shape_ids'],'conductive_group_id':find(r['id'])} for r in islands],
        'excluded_object_ids':excluded,'excluded_scope':'Annotations, dielectric and device/semiconductor/Cont regions outside this BEOL audit',
        'qualification':{'geometric_connectivity_only':True,'foundry_drc':False,'lvs':False,'rf':False,
            'device_aware_extractor':'NOT_EXECUTED','process_deck_admission':'UNQUALIFIED'}}


def audit_component(candidate,component_id):
    """Lower retained canonical process geometry into inspectable routing gaps."""
    component=next((row for row in candidate['components'] if row['component_id']==component_id),None)
    if component is None:raise ValueError('Unknown canonical component')
    if component.get('rotation_deg',0)!=0 or component.get('scale',1)!=1:
        raise ValueError('Only the admitted unscaled translated process instance is supported')
    master=candidate['masters'][component['master_id']];manifest=master['manifest'];source=master['source_component_id']
    stack=candidate['process_stack'];terminals=list(physical_design.component_terminals(candidate,component_id))
    ports=list(physical_design.component_ports(candidate,component_id));continuous=[];port_records=[]
    if master['kind']=='phase_cell':
        nets={line_id:(a,b) for line_id,_,a,b in phase_cell.LINES}
        widths={line['id'].replace(source,component_id,1):line['width_m'] for line in manifest['lines']}
        for port in ports:
            line_id,end=port['id'].rsplit('.',1);logical=line_id.rsplit('.',1)[1];net=nets[logical][end=='b']
            for kind,layer,key,point,binding in [('signal',port['signal_layer_id'],'signal_terminal_id',port['integration_path_m'][1],net),
                 ('return',port['return_layer_id'],'return_terminal_id',port['integration_path_m'][0],'0')]:
                terminals.append({'id':port[key],'physical_layer_id':layer,'position_m':point,
                    'circuit_binding':{'net':binding},'evidence':'Actual generated line endpoint and named conductor'})
            nx,ny,_=port['reference_plane']['normal'];width=widths[line_id]
            edges=[]
            for point in port['integration_path_m']:
                edges.append([[point[0]-ny*width/2,point[1]+nx*width/2,point[2]],
                              [point[0]+ny*width/2,point[1]-nx*width/2,point[2]]])
            port_records.append({**port,'proposed_sheet_vertices_m':[edges[0][0],edges[0][1],edges[1][1],edges[1][0]],
                'sheet_status':'requires finite-face contact/native port-lowering validation','solver_admission':'blocked'})
        for line_id in widths:
            continuous.append({'id':line_id,'terminal_ids':[line_id+'.signal_a',line_id+'.signal_b']})
    else:
        continuous.append({'id':component_id+'.LQ1','terminal_ids':[component_id+'.LQ1.LA',component_id+'.LQ1.LB']})
    shapes=list(physical_design.component_shapes(candidate,component_id))
    audit=audit_geometry(stack,shapes,terminals,continuous_elements=continuous,
                         geometry_precision_m=master['scene']['source']['precision_m'],identity_prefix=component_id+'.')
    audit['raw_unexpected_multinet_groups']=deepcopy(audit['unexpected_multinet_groups'])
    audit['distributed_access_validation']=[]
    if master['kind']=='phase_cell' and manifest.get('reference_input_route'):
        from .physical_rf_access import classify_reference_access
        try:
            relation=classify_reference_access(master['scene'],manifest,audit,component_id=component_id)
        except (ValueError,KeyError,TypeError,StopIteration,OSError) as error:
            audit['distributed_access_validation'].append({'status':'rejected','reason':str(error),
                'physical_qualified':False})
        else:
            audit['unexpected_multinet_groups']=[r for r in audit['unexpected_multinet_groups']
                if r['group_id']!=relation['group_id']]
            audit['distributed_element_dc_paths'].append(relation)
            audit['distributed_access_validation'].append({'status':'geometrically_classified','relation':relation,
                'physical_qualified':False})
    if master['kind']=='phase_cell' and manifest.get('delay_branch_routes'):
        from .phase_delay_branch import classify_delay_branch
        try:
            relation=classify_delay_branch(master['scene'],manifest,audit,component_id=component_id)
        except (ValueError,KeyError,TypeError,StopIteration,OSError) as error:
            audit['distributed_access_validation'].append({'status':'rejected','reason':str(error),'physical_qualified':False})
        else:
            audit['unexpected_multinet_groups']=[r for r in audit['unexpected_multinet_groups'] if r['group_id']!=relation['group_id']]
            audit['distributed_element_dc_paths'].append(relation)
            audit['distributed_access_validation'].append({'status':'geometrically_classified','relation':relation,'physical_qualified':False})
    blockers=[]
    def blocked(code,detail,objects=()):blockers.append({'code':code,'detail':detail,'object_ids':list(objects)})
    for validation in audit['distributed_access_validation']:
        if validation['status']=='rejected':
            blocked('DISTRIBUTED_ACCESS_GEOMETRY_INVALID',validation['reason'])
    for net in audit['nets']:
        if net['status']=='open':blocked('PHYSICAL_NET_OPEN',net['net'],net['terminal_ids'])
    for conflict in audit['unexpected_multinet_groups']:
        blocked('UNEXPECTED_CONDUCTIVE_NET_JOIN',','.join(conflict['net_labels']),conflict['terminal_ids'])
    for conflict in audit['possible_unadmitted_via_joins']:
        blocked('POSSIBLE_JOIN_ON_UNADMITTED_VIA',','.join(conflict['net_labels']),conflict['terminal_ids'])
    for pin in audit['terminal_contacts']:
        if pin['contact_status']!='resolved':blocked('TERMINAL_CONTACT_UNRESOLVED',pin['net'],[pin['id']])
    incomplete=[v['id'] for v in audit['via_continuity'] if v['continuity']=='incomplete_face_coverage']
    if incomplete:blocked('VIA_FACE_COVERAGE_INCOMPLETE','At least one drawing via lacks two fully covered metal faces',incomplete)
    interior=[v['id'] for v in audit['via_continuity'] if v['continuity']=='unresolved_interior_intersection']
    if interior:blocked('VIA_INTERIOR_CONTACT_UNRESOLVED','Via intersects metal outside its declared end faces',interior)
    if audit['unassigned_external_group_ids']:
        blocked('EXTERNAL_CONDUCTOR_NET_UNASSIGNED','An external BEOL island has no admitted terminal/net binding',audit['unassigned_external_group_ids'])
    for item in manifest.get('unresolved_terminals',[]):
        blocked('DEVICE_TERMINAL_GEOMETRY_MISSING',item['reason'],[item['device_id'].replace(source,component_id,1)+'.'+item['terminal']])
    blocked('DEVICE_AWARE_EXTRACTOR_UNQUALIFIED','This is a BEOL polygon graph; no admitted device-aware process deck has extracted and compared these devices or root nets')
    blocked('COMPACT_ACCESS_PARTITION_UNVALIDATED','Exact pin masks do not define admitted 3D compact exclusion volumes or RF cut faces')
    blocked('SHARED_RF_STACK_UNQUALIFIED','BEOL geometry alone does not establish substrate/EPI/backside or dielectric loss data')
    blocked('CONTROL_POWER_RETURN_BOUNDARY_UNROUTED','No admitted physical external power/control/return port and connected route')
    blocked('RF_INTERFACE_LOWERING_UNVALIDATED','No complete component input/output native excitation boundary is admitted')
    if master['kind']!='phase_cell':
        blocked('PA_AUXILIARY_MATCHING_BOUNDARY_MISSING','R1/C13, bias isolation, DC block and fixed CQ/LQ loss replacement lack a complete physical/net partition')
    ownership=[]
    for shape in shapes:
        outcome='compact_device' if shape.get('ownership')=='compact_model' else 'pending_em_partition'
        ownership.append({'object_id':shape['id'],'outcome':outcome,
            'reason':'Source device access ownership retained; not an admitted exclusion volume' if outcome=='compact_device'
                else 'Exact physical geometry retained; route/net/model boundary still incomplete'})
    return {**audit,'component_id':component_id,'architecture':candidate['architecture'],
        'design_id':candidate['design_id'],'design_revision_id':candidate['design_revision_id'],
        'master_id':component['master_id'],'admission':'blocked','blockers':blockers,
        'lowering':{'schema':'metahz.rfic-process-extraction-lowering/1','device_terminals':terminals,
            'line_characterization_ports':port_records,'object_ownership':ownership,
            'continuous_distributed_elements':continuous,'network_order':[p['id'] for p in port_records],
            'model_composition':'Retain finite line/inductor impedance between cuts; a DC island is not an RF ideal wire',
            'native_spec':None,'solver_dispatch_permitted':False,
            'reused_source':'rfic_inverse.partition native_spec and validate_object_coverage principles; incompatible access-child circuit is not transplanted'},
        'new_conductors_generated':0,'fabrication_ready':False}


def audit_candidate(candidate,*,artifact_id):
    """One local-coordinate audit per geometry master, with exact instance map."""
    import time
    started=time.monotonic();components=candidate['components']
    if not 1<=len(components)<=32 or len({c['component_id'] for c in components})!=len(components):
        raise ValueError('Routing audit requires one to32 distinct canonical instances')
    used={c['master_id'] for c in components}
    if not used<=set(candidate['masters']) or not 1<=len(used)<=32:
        raise ValueError('Every routing instance requires an owned geometry master')
    reports={};instances=[]
    counts={'terminal_contact_count':0,'missing_contact_count':0,'open_net_count':0,
        'unexpected_join_count':0,'incomplete_via_count':0,'unassigned_external_group_count':0,
        'missing_device_terminal_count':0,'blocked_component_count':0,'raw_multinet_group_count':0,
        'classified_distributed_access_count':0}
    codes=set()
    for master_id in sorted(used):
        master=candidate['masters'][master_id]
        selected=[row for row in components if row['master_id']==master_id]
        first=selected[0];source_id=master['source_component_id']
        local_component={**first,'component_id':source_id,'translation_um':[0.,0.]}
        local_candidate={**candidate,'components':[local_component]}
        report=audit_component(local_candidate,source_id)
        per_master={'terminal_contact_count':len(report['terminal_contacts']),
            'missing_contact_count':sum(p['contact_status']!='resolved' for p in report['terminal_contacts']),
            'open_net_count':sum(net['status']=='open' for net in report['nets']),
            'unexpected_join_count':len(report['unexpected_multinet_groups']),
            'raw_multinet_group_count':len(report['raw_unexpected_multinet_groups']),
            'classified_distributed_access_count':sum(r['status']=='geometrically_classified' for r in report['distributed_access_validation']),
            'incomplete_via_count':sum(v['continuity']!='both_faces_covered' for v in report['via_continuity']),
            'unassigned_external_group_count':len(report['unassigned_external_group_ids']),
            'missing_device_terminal_count':sum(b['code']=='DEVICE_TERMINAL_GEOMETRY_MISSING' for b in report['blockers']),
            'blocked_component_count':int(report['admission']=='blocked')}
        reports[master_id]={'representative_component_id':source_id,'coordinate_frame':'master_local_xy_um; source_relative_z_m',
            'instance_count':len(selected),'counts_per_master':per_master,'report':report}
        for key,value in per_master.items():counts[key]+=value*len(selected)
        codes.update(b['code'] for b in report['blockers'])
        for instance in selected:
            if instance.get('rotation_deg',0)!=0 or instance.get('scale',1)!=1:
                raise ValueError('Routing map supports only admitted unscaled translations')
            instances.append({key:deepcopy(instance[key]) for key in ('component_id','master_id','translation_um','rotation_deg','scale')}|
                {'source_component_id':source_id,'identity_mapping':'replace leading source_component_id + dot with component_id + dot',
                 'xy_mapping':'master-local micrometres plus translation_um; SI points add translation_um * 1e-6',
                 'z_mapping':'source-relative stack coordinates; display alignment belongs to geometry projection'})
    summary={'counts_scope':'instance_weighted; each repeated master counts once per canonical instance',
        'component_count':len(components),'master_count':len(reports),**counts,'blocker_codes':sorted(codes),
        'solver_dispatch_permitted':False,'physical_qualified':False,
        'scope':'BEOL geometric connectivity only; via face coverage does not establish correct nets, DRC, LVS or RF performance'}
    return {'schema':'metahz.rfic-process-routing-audit/1','artifact_id':artifact_id,
        'design_id':candidate['design_id'],'design_revision_id':candidate['design_revision_id'],
        'architecture':candidate['architecture'],'stack_id':candidate['process_stack']['stack_id'],
        'masters':reports,'instances':sorted(instances,key=lambda x:x['component_id']),
        'summary':summary,'elapsed_seconds':time.monotonic()-started,
        'native_rf_launches':0,'new_conductors_generated':0,'fabrication_ready':False}


def main(argv=None):
    """Read-only audit/export; no solver, generator or runtime service."""
    import argparse
    import json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--component-id',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.candidate.stat().st_size>64*1024**2:raise ValueError('Candidate exceeds retained process artifact limit')
    result=audit_component(json.loads(args.candidate.read_text(encoding='utf-8')),args.component_id)
    result['source_candidate']=str(args.candidate.resolve())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(f'{args.component_id}: audit completed; solver admission {result["admission"]}; {len(result["blockers"])} blockers')
    return 0


if __name__=='__main__':raise SystemExit(main())
