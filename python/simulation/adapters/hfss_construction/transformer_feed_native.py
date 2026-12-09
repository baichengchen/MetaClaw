"""Exact transformer ground decomposition and independent native shape proof.

The caller owns Desktop/license/process lifetime. These helpers never launch,
save, solve, close or attach. Native property absence always fails closed.
"""
from copy import deepcopy
from itertools import product
import math
import re

from . import background_union as topology
from . import transformer_feed as feed

SCHEMA='metaclaw.transformer-vacuum-feed-native/1'
STAGE_SCHEMA='metaclaw.transformer-vacuum-feed-native-stage/1'


def require(ok,message):
    if ok is not True:raise ValueError('Transformer native: '+message)


def inside(point,box):return all(box[i]<point[i]<box[i+3] for i in range(3))


def validate_plan(plan):
    """Independent finite-cell proof of the source-preserving ground decomposition."""
    require(isinstance(plan,dict) and set(plan)=={'schema','source_id','source_identity','units',
        'original_boxes_mm','corrected_boxes_mm','port_corners_mm','line','ground_members','retained_proxy',
        'signal','reference','port_node','native_node_names','mesh_operations'},'closed plan shape required')
    require(plan['schema']==feed.SCHEMA and plan['source_id'] in feed.PROFILES
        and plan['source_identity']==feed.PROFILES[plan['source_id']]['source_identity'] and plan['units']=='mm'
        and plan['ground_members']==feed.GROUND and plan['retained_proxy']=='pd_source_proxy'
        and plan['signal']=='uhf_probe' and plan['reference']=='tank_floor' and plan['port_node']=='port1_sheet',
        'exact three-source ground/feed identity required')
    profile=feed.PROFILES[plan['source_id']]
    original_scene={**deepcopy(profile['source_fields']),'metadata':{'id':profile['simir_id']}}
    _,registered=feed.derive(original_scene,profile['source_identity'])
    require(feed.same(plan,registered['plan']),'plan differs from exact retained source dimensions or RF controls')
    original,changed=plan['original_boxes_mm'],plan['corrected_boxes_mm']
    require(set(original)==set(changed)==set(feed.SOLIDS),'whole original source conductor roster required')
    for boxes in (original,changed):
        require(all(len(b)==6 and all(type(x) in (int,float) and math.isfinite(x) for x in b)
            and all(b[i]<b[i+3] for i in range(3)) for b in boxes.values()),'finite positive boxes required')
    require(all(original[n]==changed[n] for n in feed.SOLIDS if n!='uhf_probe'),'unaffected cavity/proxy changed')
    p,old,f=changed['uhf_probe'],original['uhf_probe'],changed['tank_floor'];line=plan['line']
    require(all(abs(p[i]-old[i])<=1e-12 for i in (0,1,3,4,5)) and p[2]>f[5]>old[2]
        and line['start']==[(p[0]+p[3])/2,(p[1]+p[4])/2,f[5]]
        and all(abs(x-y)<=1e-12 for x,y in zip(line['end'],[(p[0]+p[3])/2,(p[1]+p[4])/2,p[2]])),
        'probe gap or exact original line contact differs')
    expected=[[p[0],line['start'][1],f[5]],[p[0],line['start'][1],p[2]],
        [p[3],line['start'][1],p[2]],[p[3],line['start'][1],f[5]]]
    require(all(all(abs(x-y)<=1e-12 for x,y in zip(a,b)) for a,b in zip(plan['port_corners_mm'],expected))
        and len(plan['port_corners_mm'])==4,'exact vertical gap sheet required')
    original_overlap=[min(old[i+3],f[i+3])-max(old[i],f[i]) for i in range(3)]
    require(all(v>0 for v in original_overlap)
        and all(all(old[i]<=point[i]<=old[i+3] for i in range(3)) for point in line.values()),
        'original shorted probe and interior integration-line diagnosis differs')
    require(f[0]<=p[0]<p[3]<=f[3] and f[1]<line['start'][1]<f[4]
        and p[1]<line['end'][1]<p[4], 'full port contact edges must lie on floor and probe faces')
    for name,box in changed.items():
        intersects_sheet_interior=(box[1]<line['start'][1]<box[4]
            and min(p[3],box[3])>max(p[0],box[0])
            and min(p[2],box[5])>max(f[5],box[2]))
        require(not intersects_sheet_interior,'gap sheet interior intersects source conductor '+name)
    require(all(not all(min(p[i+3],b[i+3])>max(p[i],b[i]) for i in range(3))
        for n,b in changed.items() if n!='uhf_probe'),'signal still intersects another conductor')
    names={n:n for n in feed.SOLIDS};names['port1_sheet']=feed.PORT_NAME
    require(plan['native_node_names']==names,'exact native name roster required')
    mesh=plan['mesh_operations'];require(set(mesh)=={'mesh_uhf_probe','mesh_pd_source_proxy'},'both source mesh refinements required')
    for key,target in [('mesh_uhf_probe','uhf_probe'),('mesh_pd_source_proxy','pd_source_proxy')]:
        row=mesh[key]
        require(set(row)=={'target_node','max_cell_size_mm','inside_selection','maximum_elements'}
            and row['target_node']==target and type(row['max_cell_size_mm']) in (int,float)
            and math.isfinite(row['max_cell_size_mm']) and row['max_cell_size_mm']>0
            and row['inside_selection'] is True and row['maximum_elements'] is None,'original local mesh policy required')
    ground=[changed[n] for n in feed.GROUND];proxy=changed['pd_source_proxy']
    axes=[sorted({b[i] for b in ground+[proxy]}|{b[i+3] for b in ground+[proxy]}) for i in range(3)]
    require(math.prod(len(a)-1 for a in axes)<=10000,'bounded analytical source arrangement required')
    remain=[];equal=True;overlap=False;volume=0.;original_volume=0.
    for cell in product(*(range(len(a)-1) for a in axes)):
        lo=[axes[i][cell[i]] for i in range(3)];hi=[axes[i][cell[i]+1] for i in range(3)]
        point=[(a+b)/2 for a,b in zip(lo,hi)];g=any(inside(point,b) for b in ground);q=inside(point,proxy)
        r=g and not q;equal=equal and ((g or q)==(r or q));overlap=overlap or (r and q)
        v=math.prod(b-a for a,b in zip(lo,hi))
        if g or q:original_volume+=v
        if r or q:volume+=v
        if r:remain.append(lo+hi)
    require(equal and not overlap and remain and volume==original_volume,'occupied PEC set conservation failed')
    def connected(a,b):
        extents=[min(a[i+3],b[i+3])-max(a[i],b[i]) for i in range(3)]
        return all(v>=0 for v in extents) and sum(v>0 for v in extents)>=2
    reached={0}
    while True:
        more={j for i in reached for j,b in enumerate(ground) if connected(ground[i],b)}
        if more<=reached:break
        reached.update(more)
    require(len(reached)==len(ground),'only connected source ground boxes may be united')
    contact_area=0.0
    for b in remain:
        for axis in range(3):
            if b[axis+3]==proxy[axis] or proxy[axis+3]==b[axis]:
                extents=[min(b[i+3],proxy[i+3])-max(b[i],proxy[i]) for i in range(3) if i!=axis]
                if all(v>0 for v in extents):contact_area+=math.prod(extents)
    require(contact_area>0,'retained proxy must touch the decomposed ground over positive face area')
    return {'ground_remainder_boxes_mm':remain,'ground_original_boxes_mm':ground,
        'ground_plus_proxy_occupied_set_equal':True,'ground_proxy_positive_volume_overlap':False,
        'ground_plus_proxy_volume_mm3':volume,'arrangement_cell_count':math.prod(len(a)-1 for a in axes),
        'original_probe_floor_overlap_mm3':math.prod(original_overlap),
        'original_integration_line_inside_probe':True,'corrected_signal_reference_overlap_mm3':0.0,
        'full_port_edge_contacts_floor_and_probe':True,'port_sheet_interior_conductor_free':True,
        'original_four_ground_boxes_connected':True,'ground_proxy_contact_area_mm2':contact_area}


def observe_mm(hfss,name):
    ed=hfss.modeler.oeditor
    require(ed.GetModelUnits()=='mm','native model must report millimetres')
    faces=[];edges={};vertices={}
    for fid in ed.GetFaceIDs(name):
        edge_ids=[str(e) for e in ed.GetEdgeIDsFromFace(int(fid))]
        for eid in edge_ids:
            if eid not in edges:
                vids=[str(v) for v in ed.GetVertexIDsFromEdge(int(eid))]
                edges[eid]={'vertex_ids':vids,'length_mm':float(ed.GetEdgeLength(int(eid)))}
                for vid in vids:vertices[vid]=[float(v) for v in ed.GetVertexPosition(int(vid))]
        faces.append({'face_id':str(fid),'edge_ids':edge_ids,'center_mm':[float(v) for v in ed.GetFaceCenter(int(fid))],
            'area_mm2':float(ed.GetFaceArea(int(fid)))})
    return {'name':name,'id':int(ed.GetObjectIDByName(name)),'units':'mm','faces':faces,'edges':edges,
        'vertices_mm':vertices,'volume_mm3':float(ed.GetObjectVolume(name)),'wrapper_cache_used':False}


def proof_units(raw):
    require(raw.get('units')=='mm' and raw.get('wrapper_cache_used') is False,'raw uncached millimetre topology required')
    return {'native_object_name':raw['name'],'native_object_id':raw['id'],
        'faces':[{'face_id':f['face_id'],'edge_ids':f['edge_ids'],'planar_center_um':[v*1000 for v in f['center_mm']],
            'area_um2':f['area_mm2']*1e6} for f in raw['faces']],
        'edges':{k:{'vertex_ids':e['vertex_ids'],'length_um':e['length_mm']*1000} for k,e in raw['edges'].items()},
        'vertices_um':{k:[v*1000 for v in p] for k,p in raw['vertices_mm'].items()},
        'native_volume_um3':raw['volume_mm3']*1e9,'wrapper_cache_used':False}


def verify_shape(raw,boxes,*,membership=None):
    observed=proof_units(raw)
    if membership is None:observed['cell_membership']=raw['cell_membership_um']
    result=topology.verify_topology([[v*1000 for v in b] for b in boxes],observed,point_membership=membership)
    return result


def physics(hfss,names):
    ed=hfss.modeler.oeditor;result={}
    for name in names:
        props=list(ed.GetProperties('Geometry3DAttributeTab',name))
        require(all(p in props for p in ('Material','Solve Inside','Model')),'required native physics getter missing')
        values={p:ed.GetPropertyValue('Geometry3DAttributeTab',name,p) for p in ('Material','Solve Inside','Model')}
        require(str(values['Material']).strip('"').lower()=='pec'
            and (values['Solve Inside'] is False or type(values['Solve Inside']) is str and values['Solve Inside']=='false')
            and (values['Model'] is True or type(values['Model']) is str and values['Model']=='true'),
            'native source PEC/material/model participation differs')
        result[name]=values
    return result


def mesh_membership(hfss,plan):
    module=hfss.odesign.GetModule('MeshSetup');ed=hfss.modeler.oeditor
    require(set(module.GetOperationNames('Length Based'))==set(plan['mesh_operations']),'both and only source mesh operations required')
    rows={}
    for name,spec in plan['mesh_operations'].items():
        target=plan['native_node_names'][spec['target_node']];identity=int(ed.GetObjectIDByName(target))
        observed=[str(v) for v in module.GetMeshOpAssignment(name)]
        require(identity>0 and observed==[str(identity)],'local mesh must name the unchanged proxy/probe object, not an entity list or tank')
        rows[name]={'target':target,'object_id':identity,'native_assignment_ids':observed,'expected_policy':deepcopy(spec)}
    return rows


def sheet_observation(hfss,plan):
    ed=hfss.modeler.oeditor;name=plan['native_node_names']['port1_sheet']
    faces=list(ed.GetFaceIDs(name));require(len(faces)==1,'one planar port face required')
    edges=list(ed.GetEdgeIDsFromFace(int(faces[0])));require(len(edges)==4 and len(set(map(str,edges)))==4,'four exact port edges required')
    vertices={};segments=[]
    for edge in edges:
        vids=list(ed.GetVertexIDsFromEdge(int(edge)));require(len(vids)==2,'straight sheet edges required')
        for vid in vids:vertices[str(vid)]=[float(v) for v in ed.GetVertexPosition(int(vid))]
        a,b=[vertices[str(v)] for v in vids];length=float(ed.GetEdgeLength(int(edge)))
        require(abs(length-math.dist(a,b))<=1e-10,'curved port sheet edge rejected')
        segments.append(sorted([a,b]))
    corners=plan['port_corners_mm'];actual=sorted(vertices.values())
    require(len(actual)==4 and all(all(abs(x-y)<=1e-10 for x,y in zip(a,b)) for a,b in zip(actual,sorted(corners))),
        'port corners differ from exact gap contacts')
    expected=sorted(sorted([corners[i],corners[(i+1)%4]]) for i in range(4))
    require(all(all(all(abs(x-y)<=1e-10 for x,y in zip(p,q)) for p,q in zip(a,b))
        for a,b in zip(sorted(segments),expected)),'port edge topology differs')
    area=float(ed.GetFaceArea(int(faces[0])));expected_area=(corners[2][0]-corners[0][0])*(corners[1][2]-corners[0][2])
    require(abs(area-expected_area)<=1e-6*expected_area,'port native area differs')
    return {'name':name,'id':int(ed.GetObjectIDByName(name)),'face_ids':list(map(str,faces)),
        'vertices_mm':vertices,'segments_mm':segments,'area_mm2':area,'contact_edges_verified':True,
        'source_ordered_normal':[0,1,0],'native_ordered_normal_verified':False}


def observe_stage(hfss,plan,*,before,sink=None):
    derived=validate_plan(plan);ed=hfss.modeler.oeditor
    source=plan['corrected_boxes_mm'];boxes={n:[source[n]] for n in feed.SOLIDS} if before else {
        'tank_floor':derived['ground_remainder_boxes_mm'],'uhf_probe':[source['uhf_probe']],
        'pd_source_proxy':[source['pd_source_proxy']]}
    actual=set(ed.GetObjectsInGroup('Solids'))
    require(actual in (set(boxes),set(boxes)|{'RadiatingSurface'}),'unexpected/missing native conductor solids')
    require(set(ed.GetObjectsInGroup('Sheets'))=={feed.PORT_NAME} and not list(ed.GetObjectsInGroup('Lines'))
        and not list(ed.GetObjectsInGroup('Unclassified')),'exact port sheet and no unknown bodies required')
    stage={} if sink is None else sink
    stage.update(schema=STAGE_SCHEMA,before_ground_decomposition=before,shapes={})
    shapes=stage['shapes']
    for name,expected in boxes.items():
        raw=observe_mm(hfss,name)
        shapes[name]={'raw_native_mm':raw}
        def contains(point):
            args=['NAME:Parameters']
            for key,v in zip(('XPosition:=','YPosition:=','ZPosition:='),point):args.extend((key,format(v,'.17g')+'um'))
            return name in list(ed.GetBodyNamesByPosition(args))
        proof=verify_shape(raw,expected,membership=contains);raw['cell_membership_um']=proof['cell_membership']
        shapes[name]['proof_um']=proof
    stage['physics']=physics(hfss,sorted(boxes));stage['mesh']=mesh_membership(hfss,plan)
    stage['sheet']=sheet_observation(hfss,plan)
    return stage


def verify_retained(plan,receipt):
    derived=validate_plan(plan)
    require(receipt.get('schema')==SCHEMA and feed.same(receipt.get('plan'),plan)
        and receipt.get('actions')==[{'operation':'unite','objects':feed.GROUND,'purge':False,'keep_originals':False},
            {'operation':'subtract','blank':'tank_floor','tool':'pd_source_proxy','keep_originals':True}],
        'closed native decomposition receipt required')
    for key,before in [('before',True),('after',False)]:
        stage=receipt[key];require(stage['schema']==STAGE_SCHEMA and stage['before_ground_decomposition'] is before,'stage provenance differs')
        expected={n:[plan['corrected_boxes_mm'][n]] for n in feed.SOLIDS} if before else {
            'tank_floor':derived['ground_remainder_boxes_mm'],'uhf_probe':[plan['corrected_boxes_mm']['uhf_probe']],
            'pd_source_proxy':[plan['corrected_boxes_mm']['pd_source_proxy']]}
        require(set(stage['shapes'])==set(expected),'complete native shape roster required')
        for name,boxes in expected.items():
            value=stage['shapes'][name];raw=value['raw_native_mm']
            require(raw['name']==name and type(raw['id']) is int and raw['id']>0
                and verify_shape(raw,boxes)==value['proof_um'],'raw full boundary/cell/volume proof differs')
        require(set(stage['physics'])==set(expected),'whole native PEC physics roster required')
        for values in stage['physics'].values():
            require(set(values)=={'Material','Solve Inside','Model'} and str(values['Material']).strip('"').lower()=='pec'
                and (values['Solve Inside'] is False or type(values['Solve Inside']) is str and values['Solve Inside']=='false')
                and (values['Model'] is True or type(values['Model']) is str and values['Model']=='true'),
                'retained native physics differs')
        require(set(stage['mesh'])==set(plan['mesh_operations']),'both local mesh assignments required')
        for name,spec in plan['mesh_operations'].items():
            mesh=stage['mesh'][name];target=plan['native_node_names'][spec['target_node']]
            require(mesh=={'target':target,'object_id':stage['shapes'][target]['raw_native_mm']['id'],
                'native_assignment_ids':[str(stage['shapes'][target]['raw_native_mm']['id'])],
                'expected_policy':spec},'local proxy/probe mesh assignment or retained policy differs')
        sheet=stage['sheet'];actual=sorted(sheet['vertices_mm'].values());corners=plan['port_corners_mm']
        require(sheet['name']==feed.PORT_NAME and type(sheet['id']) is int and sheet['id']>0
            and len(sheet['face_ids'])==1 and len(actual)==4 and len(sheet['segments_mm'])==4
            and all(all(abs(x-y)<=1e-10 for x,y in zip(a,b)) for a,b in zip(actual,sorted(corners)))
            and abs(sheet['area_mm2']-(corners[2][0]-corners[0][0])*(corners[1][2]-corners[0][2]))<=1e-6*sheet['area_mm2']
            and sheet['contact_edges_verified'] is True
            and sheet['source_ordered_normal']==[0,1,0] and sheet['native_ordered_normal_verified'] is False,
            'retained native sheet geometry/normal scope differs')
        expected=sorted(sorted([corners[i],corners[(i+1)%4]]) for i in range(4))
        require(all(len(a)==2 and all(len(p)==3 and all(abs(x-y)<=1e-10 for x,y in zip(p,q))
            for p,q in zip(a,b)) for a,b in zip(sorted(sheet['segments_mm']),expected)),
            'retained native sheet edges do not span the exact conductor contacts')
    for name in ('uhf_probe','pd_source_proxy'):
        require(receipt['before']['shapes'][name]==receipt['after']['shapes'][name],
            'signal or passive proxy geometry/identity changed during ground decomposition')
    require(receipt['before']['mesh']==receipt['after']['mesh'] and receipt['before']['sheet']==receipt['after']['sheet'],
        'source mesh locality or port sheet changed during ground decomposition')
    return derived


def construct(hfss,plan,objects_by_node_id):
    validate_plan(plan)
    require(set(objects_by_node_id)==set(plan['native_node_names']),'whole source object map required')
    receipt={'schema':SCHEMA,'plan':deepcopy(plan),'before':{},'after':{},'actions':[],
        'native_validation_passed':False,'solve_called':False,'scientific_validation_passed':False}
    try:
        observe_stage(hfss,plan,before=True,sink=receipt['before'])
        receipt['actions'].append({'operation':'unite','objects':deepcopy(feed.GROUND),'purge':False,'keep_originals':False})
        result=hfss.modeler.unite(feed.GROUND,purge=False,keep_originals=False)
        require(result=='tank_floor','native ground Unite must preserve its named survivor')
        receipt['actions'].append({'operation':'subtract','blank':'tank_floor','tool':'pd_source_proxy','keep_originals':True})
        require(hfss.modeler.subtract('tank_floor','pd_source_proxy',keep_originals=True) is True,
            'native ground subtraction must retain the original proxy')
        for name in feed.GROUND[1:]:objects_by_node_id.pop(name)
        objects_by_node_id['tank_floor']=hfss.modeler['tank_floor']
        observe_stage(hfss,plan,before=False,sink=receipt['after'])
        verify_retained(plan,receipt);return receipt
    except Exception as error:
        receipt['failure']={'type':type(error).__name__,'message':str(error)}
        error.native_source_diagnostic={'transformer_feed_native':receipt}
        raise


def verify_native(hfss,plan,prior,*,phase):
    current={};port={}
    try:
        verify_retained(plan,prior);observe_stage(hfss,plan,before=False,sink=current)
        comparison=verify_reopened_stage(plan,prior,current)
        return {'schema':'metaclaw.transformer-vacuum-feed-native-reopen/1','phase':phase,
            'verified':True,'stage':current,'port':port_observation(hfss,plan,current['sheet'],sink=port),
            'comparison':comparison,'solve_called':False,'native_validation_passed':False}
    except Exception as error:
        error.native_source_diagnostic={'transformer_feed_reopen':{'phase':phase,
            'prior':deepcopy(prior),'current':current,'port':port,
            'failure':{'type':type(error).__name__,'message':str(error)},
            'solve_called':False,'native_validation_passed':False}}
        raise


def reviewed_stage_reports(old,current):
    """Exact observed save reports; no scalar tolerance or geometry waiver.

    Line-edge endpoint enumeration is unordered; directed port contacts remain
    independently checked. Only the six recorded scalar pairs below may differ.
    All occupied-cell proofs, coordinates, face identities, normals, edge
    lengths, material participation, mesh and every other field remain exact.
    """
    candidate=deepcopy(current);changes=[];reordered=[]
    volumes={'uhf_probe':(208.94075943290488,208.94075943290485),
        'pd_source_proxy':(187.11112784849954,187.1111278484995)}
    faces={'uhf_probe':{'123','124'},'pd_source_proxy':{'152','153'}}
    require(set(old['shapes'])==set(candidate['shapes'])=={'tank_floor','uhf_probe','pd_source_proxy'},
        'exact source ground/probe/proxy shape roster required')
    for name,value in candidate['shapes'].items():
        before=old['shapes'][name]['raw_native_mm'];raw=value['raw_native_mm']
        require(set(raw['edges'])==set(before['edges']),'native edge identities changed')
        for edge,record in raw['edges'].items():
            prior_ids=before['edges'][edge]['vertex_ids'];ids=record['vertex_ids']
            require(all(isinstance(v,list) and len(v)==2 and len(set(v))==2
                and all(type(n)is str and re.fullmatch(r'[1-9][0-9]*',n)for n in v)for v in (ids,prior_ids)),
                'two distinct native line-edge endpoint identities required')
            if ids!=prior_ids:
                require(set(ids)==set(prior_ids),'native edge endpoints changed')
                reordered.append({'object':name,'edge_id':edge,'before':deepcopy(prior_ids),'after':deepcopy(ids)})
                record['vertex_ids']=deepcopy(prior_ids)
        if name in volumes and raw['volume_mm3']!=before['volume_mm3']:
            require((before['volume_mm3'],raw['volume_mm3'])==volumes[name],'unreviewed native volume report')
            changes.append({'object':name,'field':'volume_mm3','before':before['volume_mm3'],'after':raw['volume_mm3']})
            raw['volume_mm3']=before['volume_mm3']
        require(len(raw['faces'])==len(before['faces']),'native face count changed')
        for a,b in zip(before['faces'],raw['faces']):
            if a['area_mm2']!=b['area_mm2']:
                require(name in faces and a['face_id']==b['face_id'] and a['face_id']in faces[name]
                    and (a['area_mm2'],b['area_mm2'])==(6.24135540622905,6.241355406229049),
                    'unreviewed native face-area report')
                changes.append({'object':name,'field':'area_mm2','face_id':a['face_id'],
                    'before':a['area_mm2'],'after':b['area_mm2']});b['area_mm2']=a['area_mm2']
    return candidate,{'schema':'metaclaw.transformer-saved-reporting/1','scalar_changes':changes,
        'unordered_edge_endpoint_changes':reordered,'numerical_tolerance_used':False,
        'raw_records_preserved':True,'all_other_fields_must_match':True}


def verify_reopened_stage(plan,prior,current):
    """Replay the existing sheet bound without demanding bit-identical coordinates.

    AEDT's saved assigned-edge vertices can differ from creation readback by
    ~6.5e-16 mm. Keep both raw records. Only the already bounded port coordinates,
    segment ordering and area are compared to their exact source contacts; all
    solid readbacks, entity identities, material and mesh remain exact.
    """
    verify_retained(plan,prior)
    old=prior['after'];require(isinstance(current,dict) and set(current)==set(old),
        'fresh native stage fields changed')
    candidate,reporting=reviewed_stage_reports(old,current);sheet=candidate.get('sheet',{});previous=old['sheet']
    require(isinstance(sheet,dict) and set(sheet)==set(previous)
        and set(sheet.get('vertices_mm',{}))==set(previous['vertices_mm']),
        'fresh native sheet fields or vertex identities changed')
    corners=plan['port_corners_mm']
    def corner(point):
        require(isinstance(point,list) and len(point)==3 and all(type(v) in (float,int) and math.isfinite(v) for v in point),
            'finite fresh port coordinates required')
        matches=[i for i,p in enumerate(corners) if all(abs(a-b)<=1e-10 for a,b in zip(point,p))]
        require(len(matches)==1,'fresh port vertex outside original contact bound')
        return matches[0]
    def vertices(value):return {key:corner(point) for key,point in value.items()}
    def segments(value):
        require(isinstance(value,list) and len(value)==4 and all(isinstance(pair,list) and len(pair)==2 for pair in value),
            'four fresh port contact edges required')
        return sorted(sorted(corner(point) for point in pair) for pair in value)
    require(vertices(sheet['vertices_mm'])==vertices(previous['vertices_mm'])
        and segments(sheet['segments_mm'])==segments(previous['segments_mm']),
        'fresh native sheet vertex/edge topology changed')
    area=(corners[2][0]-corners[0][0])*(corners[1][2]-corners[0][2])
    require(type(sheet['area_mm2']) in (float,int) and math.isfinite(sheet['area_mm2'])
        and abs(sheet['area_mm2']-area)<=1e-6*area,'fresh native sheet area differs')
    for key in ('vertices_mm','segments_mm','area_mm2'):sheet[key]=deepcopy(previous[key])
    require(feed.same(candidate,old),'fresh native ground/feed/proxy/mesh geometry or properties changed')
    return {'verified':True,'solid_and_physics_records_exact':not reporting['scalar_changes'] and not reporting['unordered_edge_endpoint_changes'],
        'reviewed_reporting':reporting,'qualified_solid_and_physics_fields_preserved':True,
        'sheet_contact_tolerance_mm':1e-10,'sheet_relative_area_tolerance':1e-6,
        'raw_records_preserved':True}


def literal(value,unit):
    """Only concrete saved native scalar quantities; no expression evaluation."""
    require(isinstance(value,str) and re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'+unit,value) is not None,
        'concrete saved native '+unit+' quantity required')
    from .quantities import parse_quantity
    result=parse_quantity(value[:-len(unit)])
    require(result is not None,'finite native quantity without representational underflow required');return result[0]


def _native_port_flags(hfss):
    """Advertised v252 OO values; an absent saved flag is never a default.

    Matches antenna_ports/retained_field_native's modal getter contract and the
    official v252 ObjectOrientedPropertyScripting API. No property setters.
    """
    require(callable(getattr(hfss.odesign,'GetChildObject',None)),'native modal property API is unavailable')
    root=hfss.odesign.GetChildObject('Excitations')
    names=list(root.GetChildNames());require(names==['port1'],'one exact native port object required')
    node=root.GetChildObject('port1');advertised=list(node.GetPropNames())
    require(0<len(advertised)<=64 and all(type(n)is str for n in advertised)
        and len(set(advertised))==len(advertised),'bounded unique native port properties required')
    selected=('Name','Type','Deembed','Renorm All Modes','Renorm Imped')
    require(set(selected)<=set(advertised),'native modal flags are unavailable')
    values={name:node.GetPropValue(name)for name in selected}
    require(all(type(v)in (str,bool,int,float)for v in values.values()),'native modal flags must be scalar')
    return {'origin':'native OO GetPropNames/GetPropValue','path':['Excitations','port1'],
        'advertised':advertised,'values':values}


def _attached_line(hfss,plan,sheet,line):
    """Resolve each saved EdgeCenter to an actual edge of the measured sheet."""
    require(type(line)is dict and set(line)=={'GeometryPosition'},'exact attached integration-line grammar required')
    positions=line['GeometryPosition'];require(type(positions)is list and len(positions)==2,'two ordered attached endpoints required')
    editor=hfss.modeler.oeditor;require(editor.GetModelUnits()=='mm','attached endpoint model units differ')
    edges=[int(v)for v in editor.GetEdgeIDsFromFace(int(sheet['face_ids'][0]))]
    require(len(edges)==len(set(edges))==4,'four unique native sheet edges required')
    records=[]
    for index,(position,key)in enumerate(zip(positions,('start','end'))):
        wanted={'IsAttachedToEntity','EntityID','FacetedBodyTriangleIndex','TriangleVertexIndex','hasXYZ',
            'PositionType','UParam','VParam','XPosition','YPosition','ZPosition'}
        require(type(position)is dict and set(position)==wanted and position['IsAttachedToEntity']is True
            and position['hasXYZ']is True and position['PositionType']=='EdgeCenter'
            and type(position['EntityID'])is int and position['EntityID']in edges
            and all(type(position[k])is int and position[k]==-1 for k in ('FacetedBodyTriangleIndex','TriangleVertexIndex'))
            and all(type(position[k])in (int,float) and position[k]==0 for k in ('UParam','VParam')),
            'saved endpoint must attach to an exact measured straight sheet edge')
        edge=position['EntityID'];ids=list(editor.GetVertexIDsFromEdge(edge))
        require(len(ids)==2 and str(ids[0])!=str(ids[1]),'two distinct native edge vertices required')
        points=[[float(v)for v in editor.GetVertexPosition(int(i))]for i in ids]
        require(all(len(p)==3 and all(math.isfinite(x)for x in p)for p in points),'finite native endpoint vertices required')
        length=float(editor.GetEdgeLength(edge));require(math.isfinite(length) and abs(length-math.dist(*points))<=1e-10,
            'curved integration-line attachment is not supported')
        midpoint=[(points[0][i]+points[1][i])/2 for i in range(3)]
        saved=[float(position[a+'Position'])for a in 'XYZ']
        require(all(math.isfinite(x) and abs(x-y)<=1e-10 for values in (saved,midpoint)
            for x,y in zip(values,plan['line'][key])),'ordered saved/native endpoint differs from source contact')
        records.append({'index':index,'edge_id':edge,'vertex_ids':list(map(str,ids)),
            'vertices_mm':points,'native_edge_length_mm':length,'native_midpoint_mm':midpoint,
            'saved_coordinates_mm':saved,'source_coordinates_mm':deepcopy(plan['line'][key])})
    require(records[0]['edge_id']!=records[1]['edge_id'],'integration line uses the same edge twice')
    return {'schema':'metaclaw.transformer-attached-line/1','model_units':'mm','sheet_edge_ids':edges,'endpoints':records}


def _verify_attached_line(plan,sheet,line,proof):
    require(type(line)is dict and set(line)=={'GeometryPosition'} and type(line['GeometryPosition'])is list
        and len(line['GeometryPosition'])==2 and proof.get('schema')=='metaclaw.transformer-attached-line/1'
        and proof.get('model_units')=='mm' and len(proof.get('endpoints',[]))==2,'two saved/native attached endpoints required')
    edges=proof['sheet_edge_ids'];require(len(edges)==len(set(edges))==4 and all(type(e)is int and e>0 for e in edges),
        'exact native sheet edge inventory required')
    expected_keys={'IsAttachedToEntity','EntityID','FacetedBodyTriangleIndex','TriangleVertexIndex','hasXYZ',
        'PositionType','UParam','VParam','XPosition','YPosition','ZPosition'}
    def near(a,b):return len(a)==len(b)==3 and all(type(x)in (float,int) and math.isfinite(x) and abs(x-y)<=1e-10 for x,y in zip(a,b))
    for index,(point,key,observed)in enumerate(zip(line['GeometryPosition'],('start','end'),proof['endpoints'])):
        require(set(point)==expected_keys and point['IsAttachedToEntity']is True and point['hasXYZ']is True
            and point['PositionType']=='EdgeCenter' and type(point['EntityID'])is int
            and all(type(point[k])is int and point[k]==-1 for k in ('FacetedBodyTriangleIndex','TriangleVertexIndex'))
            and all(type(point[k])in (int,float) and point[k]==0 for k in ('UParam','VParam')),
            'saved attached endpoint grammar differs')
        vertices=observed['vertices_mm'];ids=observed['vertex_ids'];midpoint=observed['native_midpoint_mm']
        require(len(vertices)==len(ids)==2 and len(set(ids))==2 and all(i in sheet['vertices_mm']for i in ids)
            and all(near(p,sheet['vertices_mm'][i])for p,i in zip(vertices,ids))
            and near(midpoint,[(vertices[0][i]+vertices[1][i])/2 for i in range(3)])
            and type(observed['native_edge_length_mm'])in (int,float) and math.isfinite(observed['native_edge_length_mm'])
            and abs(observed['native_edge_length_mm']-math.dist(*vertices))<=1e-10,
            'attached native vertices/midpoint/straight edge differ')
        require(type(observed['index'])is int and observed['index']==index and observed['edge_id']==point['EntityID']
            and observed['edge_id']in edges and observed['source_coordinates_mm']==plan['line'][key]
            and observed['saved_coordinates_mm']==[float(point[a+'Position'])for a in 'XYZ']
            and near(observed['saved_coordinates_mm'],plan['line'][key]) and near(midpoint,plan['line'][key]),
            'saved attached endpoint proof differs from native/source observations')
    require(proof['endpoints'][0]['edge_id']!=proof['endpoints'][1]['edge_id'],'distinct ordered endpoint edges required')


def verify_port_record(plan,sheet,record):
    """Saved native declarations corroborate an independent live assignment query.

    PyAEDT's design_properties reads the saved project; it is not an uncached
    native property getter. The source is explicit rather than calling cached
    creation arguments independent native evidence.
    """
    require(record.get('schema')=='metaclaw.transformer-vacuum-feed-port/1'
        and record.get('property_origin')=='fresh_reopened_wrapper_saved_native_project'
        and record.get('assignment_origin')=='BoundarySetup.GetBoundaryAssignment'
        and record.get('solution_type')=='HFSS Modal Network'
        and record.get('excitations') in (['port1','Lumped Port'],['port1:1','Lumped Port']),
        'one fresh reopened modal lumped port required')
    ids=record.get('assignment_ids')
    require(isinstance(ids,list) and len(ids)==1 and type(ids[0]) is int
        and ids[0] in [sheet['id'],int(sheet['face_ids'][0])],
        'live port assignment does not identify the exact measured gap sheet')
    props=record.get('saved_properties',{});wave=feed.PROFILES[plan['source_id']]['source_fields']['excitations'][0]['waveform']
    flags=record.get('native_modal_flags')
    if flags is not None:
        require(flags.get('origin')=='native OO GetPropNames/GetPropValue' and flags.get('path')==['Excitations','port1'],
            'native modal property provenance differs')
        values=flags.get('values',{})
        require(set(values)=={'Name','Type','Deembed','Renorm All Modes','Renorm Imped'}
            and set(values)<=set(flags.get('advertised',[])) and values['Name']=='port1' and values['Type']=='Lumped Port'
            and values['Deembed']is wave['deembed'] and values['Renorm All Modes']is wave['renormalize']
            and literal(values['Renorm Imped'],'ohm')==wave['impedance']['value'],'fresh native modal flags differ')
    require(props.get('BoundType')=='Lumped Port' and props.get('DoDeembed') is wave['deembed']
        and (props.get('RenormalizeAllTerminals')is wave['renormalize']
             or 'RenormalizeAllTerminals'not in props and flags is not None)
        and literal(props.get('Impedance'),'ohm')==wave['impedance']['value'],
        'saved modal impedance, renormalization or deembedding differs')
    assignment_ok=(props.get('Objects')in ([feed.PORT_NAME],[sheet['id']]) and 'Faces' not in props
        or props.get('Faces')==[int(sheet['face_ids'][0])] and 'Objects' not in props)
    require(assignment_ok,'saved port sheet assignment differs from independently measured sheet')
    modes=props.get('Modes',{});require(set(modes)=={'Mode1'},'one saved modal excitation required')
    mode=modes['Mode1'];line=mode.get('IntLine',{})
    require(mode.get('ModeNum')==1 and mode.get('UseIntLine') is True
        and mode.get('AlignmentGroup')==0 and mode.get('CharImp')=='Zpi'
        and literal(mode.get('RenormImp'),'ohm')==wave['impedance']['value'],
        'saved mode and original integration line required')
    if set(line)=={'GeometryPosition'}:
        proof=record.get('native_attached_line',{})
        require(flags is not None,'attached native line requires advertised modal flags')
        _verify_attached_line(plan,sheet,line,proof)
        return
    require(set(line)=={'Start','End'},'unsupported saved integration-line encoding')
    for key,source_key in [('Start','start'),('End','end')]:
        values=line[key];require(isinstance(values,list) and len(values)==3
            and all(abs(literal(v,'mm')-expected)<=1e-10 for v,expected in zip(values,plan['line'][source_key])),
            'saved integration-line endpoint differs from the original source contact')


def port_observation(hfss,plan,sheet,*,sink=None):
    # Fill the failure receipt before comparison so a saved-schema mismatch
    # cannot discard the independently read assignment and raw declarations.
    record={} if sink is None else sink
    record.update(schema='metaclaw.transformer-vacuum-feed-port/1',
        property_origin='fresh_reopened_wrapper_saved_native_project',
        assignment_origin='BoundarySetup.GetBoundaryAssignment')
    module=hfss.odesign.GetModule('BoundarySetup')
    record['saved_properties']=deepcopy(hfss.design_properties['BoundarySetup']['Boundaries']['port1'])
    record['solution_type']=str(hfss.odesign.GetSolutionType())
    record['excitations']=list(module.GetExcitations())
    record['assignment_ids']=[int(v) for v in module.GetBoundaryAssignment('port1')]
    props=record['saved_properties'];line=props.get('Modes',{}).get('Mode1',{}).get('IntLine',{})
    if 'RenormalizeAllTerminals'not in props or 'GeometryPosition'in line:
        record['native_modal_flags']=_native_port_flags(hfss)
    if 'GeometryPosition'in line:
        record['native_attached_line']=_attached_line(hfss,plan,sheet,line)
    verify_port_record(plan,sheet,record);return record
