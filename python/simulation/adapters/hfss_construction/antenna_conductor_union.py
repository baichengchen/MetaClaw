"""Exact rectilinear native union of face-connected equal-law antenna copper.

The canonical physical boxes remain unchanged. Their original assignments and
identities are journalled, while native mesh/skin/loss work uses each survivor
once. Full native boundary and arrangement-cell proof reuses the existing
rectilinear verifier with an explicit native-mm to micrometre conversion.
"""
from __future__ import annotations
from copy import deepcopy
import math

from . import background_union as topology

SCHEMA = 'metaclaw.hfss-antenna-conductor-union/1'


def require(ok, message):
    if not ok: raise ValueError('Antenna copper union: '+message)


def plan(simir):
    meta = simir.get('metadata', {})
    if meta.get('canonical_design', {}).get('kind') != 'antenna_scene' or 'antenna_finite_conductivity' not in meta:
        return None
    mode=meta['canonical_design']['request'].get('hfss_numerics',{}).get('copper_union')
    if mode is None:return None
    require(mode=='face_connected_v1','unknown explicit copper union realization')
    from .material_assignment import antenna_finite_volume_policy
    bindings = antenna_finite_volume_policy(simir)
    request = meta['canonical_design']['request']; scene = request['scene']
    require(simir['units']['length'] == 'mm' and not simir.get('relations'), 'millimetre box route without other Booleans required')
    physical = {c['id']: c for c in scene['conductors']}; materials = {m['id']: m for m in scene['materials']}
    nodes = {n['id']: n for n in simir['nodes']}
    mesh = {r['target']: r for r in simir['studies'][0]['mesh']['local_refinements']}
    boxes = []
    for node, binding in bindings.items():
        body = physical[binding['canonical_object_id']]; b = body['bounds_m']
        material = {k:v for k,v in materials[body['material_id']].items() if k != 'id'}
        boxes.append({'node_id': node, 'binding': deepcopy(binding),
            'source_material_id': nodes[node]['material_slots'][0]['material_id'], 'material_law': material,
            'bounds_um': [b[2*a]*1e6 for a in range(3)]+[b[2*a+1]*1e6 for a in range(3)],
            'mesh': deepcopy(mesh[node])})
    # Canonical manifests can express the same decimal interface through two
    # binary arithmetic paths. Collapse only machine-roundoff equivalents in
    # the proof, retaining exact source coordinates; no native shape is edited.
    for row in boxes: row['raw_source_bounds_um'] = list(row['bounds_um'])
    for axis in range(3):
        values = sorted({r['bounds_um'][k] for r in boxes for k in (axis,axis+3)})
        representatives = {}; previous = None
        for v in values:
            if previous is None or abs(v-previous)>8*max(math.ulp(v),math.ulp(previous)):
                previous=v
            representatives[v]=previous
        for row in boxes:
            for k in (axis,axis+3):row['bounds_um'][k]=representatives[row['bounds_um'][k]]
    edge_contacts=[]
    for i, a in enumerate(boxes):
        for b in boxes[i+1:]:
            overlap = [min(a['bounds_um'][k+3], b['bounds_um'][k+3])-max(a['bounds_um'][k], b['bounds_um'][k]) for k in range(3)]
            require(not all(v>0 for v in overlap), 'positive-volume copper overlap')
            if all(v>=0 for v in overlap) and sum(v==0 for v in overlap)>1:
                edge_contacts.append((a['node_id'],b['node_id']))
    pending = list(boxes); groups = []; components=[]
    while pending:
        component = [pending.pop(0)]; changed = True
        while changed:
            changed = False
            for row in list(pending):
                if any(topology._touch(row['bounds_um'], other['bounds_um']) for other in component):
                    require(row['material_law'] == component[0]['material_law'], 'touching copper material laws differ')
                    component.append(row); pending.remove(row); changed = True
        components.append({r['node_id'] for r in component})
        if len(component)>1:
            component.sort(key=lambda row:list(bindings).index(row['node_id']))
            restrictions = [r['mesh']['max_cell_size'] for r in component]
            require(all(r['unit']=='mm' and type(r['value']) in (int,float) and math.isfinite(r['value']) and r['value']>0
                        for r in restrictions), 'explicit compatible length restrictions required')
            groups.append({'survivor_node_id':component[0]['node_id'], 'members':component,
                'effective_max_length_mm':min(r['value'] for r in restrictions),
                'mesh_rule':'minimum original length; never weakens a member restriction'})
    require(all(any(a in c and b in c for c in components) for a,b in edge_contacts),
            'edge/point-only connection between separate conductor components is not admitted')
    return {'schema':SCHEMA,'candidate_id':request['candidate']['id'],'groups':groups,
            'proof_coordinate_policy':'collapse at most eight binary ULPs; exact source coordinates retained; native geometry unchanged'} if groups else None


def member_map(value):
    return {r['node_id']:g['survivor_node_id'] for g in (value or {}).get('groups',[]) for r in g['members']}


def mesh_document(simir):
    value=plan(simir)
    if value is None:return simir
    result=deepcopy(simir); mapping=member_map(value)
    levels={g['survivor_node_id']:g['effective_max_length_mm'] for g in value['groups']}
    rows=[]
    for row in result['studies'][0]['mesh']['local_refinements']:
        if row['target'] in mapping:
            if mapping[row['target']]!=row['target']:continue
            row['max_cell_size']={'value':levels[row['target']],'unit':'mm'}
        rows.append(row)
    result['studies'][0]['mesh']['local_refinements']=rows
    return result


def observe_um(hfss, name):
    require(hfss.oeditor.GetModelUnits()=='mm','native union model must remain millimetres')
    raw=topology.observe_native(hfss,name); converted=deepcopy(raw)
    converted['vertices_um']={k:[v*1000 for v in p] for k,p in raw['vertices_um'].items()}
    for row in converted['edges'].values():row['length_um']*=1000
    for row in converted['faces']:
        row['planar_center_um']=[v*1000 for v in row['planar_center_um']];row['area_um2']*=1e6
    converted['native_volume_um3']*=1e9
    return converted, raw


def verify_retained(simir, receipt):
    value=plan(simir)
    require(value is not None and isinstance(receipt,dict) and receipt.get('schema')==SCHEMA
            and receipt.get('plan')==value and receipt.get('verified') is True,'original source-bound union proof required')
    require(len(receipt['groups'])==len(value['groups']),'union group evidence incomplete')
    for group,row in zip(value['groups'],receipt['groups']):
        origins=row['original_members']; members=group['members']
        require([r['node_id'] for r in origins]==[m['node_id'] for m in members], 'logical-member journal differs')
        require(row['survivor_node_id']==group['survivor_node_id'] and row['survivor_name']==origins[0]['native_name']
                and row['survivor_id']==origins[0]['native_id'], 'survivor identity differs')
        require(row['consumed_names']==[r['native_name'] for r in origins[1:]],'consumed member roster differs')
        require(len({r['native_name'] for r in origins})==len(origins) and len({r['native_id'] for r in origins})==len(origins),
                'original native identities collide')
        for origin,member in zip(origins,members):
            material=origin['material_receipt']
            require(material['verified'] is True and material['assignment']==origin['native_name']
                    and material.get('finite_volume_binding')==member['binding'],'original finite-copper assignment differs')
        require(row['topology']['native_object_name']==row['survivor_name']
                and row['topology']['native_object_id']==row['survivor_id'],'topology native owner differs')
        proof=topology.verify_topology([r['bounds_um'] for r in members],row['topology'])
        require(proof==row['proof'],'retained topology proof summary differs')
    return value


def verify_native(hfss,simir,receipt,*,phase):
    value=verify_retained(simir,receipt); solids=set(hfss.oeditor.GetObjectsInGroup('Solids')); rows=[]
    for group,old in zip(value['groups'],receipt['groups']):
        name=old['survivor_name']
        require(name in solids and not solids.intersection(old['consumed_names']),'native survivor/consumed roster differs')
        observed,raw=observe_um(hfss,name)
        require(observed['native_object_id']==old['survivor_id'],'native survivor identity changed')
        def inside(point):
            args=['NAME:Parameters']
            for key,v in zip(('XPosition:=','YPosition:=','ZPosition:='),point):args.extend((key,format(v,'.17g')+'um'))
            return name in list(hfss.oeditor.GetBodyNamesByPosition(args))
        proof=topology.verify_topology([r['bounds_um'] for r in group['members']],observed,point_membership=inside)
        observed['cell_membership']=proof['cell_membership']
        rows.append({**old,'topology':observed,'proof':proof,'raw_native_mm':raw})
    result={**receipt,'phase':phase,'groups':rows,'verified':True};verify_retained(simir,result);return result


def construct(hfss,simir,objects,backend,native_assigner,registry,material_receipts):
    value=plan(simir);require(value is not None,'union group required')
    originals=deepcopy(material_receipts);groups=[]; expected=set(hfss.oeditor.GetObjectsInGroup('Solids'))
    for group in value['groups']:
        origins=[]
        for member in group['members']:
            names=backend.assignment_names(objects[member['node_id']]);require(len(names)==1,'original must be one solid')
            matches=[r for r in originals if r['assignment']==names[0]];require(len(matches)==1,'original assignment journal missing')
            origins.append({'node_id':member['node_id'],'native_name':names[0],
                'native_id':int(hfss.oeditor.GetObjectIDByName(names[0])),'material_receipt':matches[0]})
        names=[r['native_name'] for r in origins];name=names[0]
        require(hfss.modeler.unite(names,purge=False,keep_originals=False) not in (None,False),'native Unite failed')
        expected.difference_update(names[1:]);require(set(hfss.oeditor.GetObjectsInGroup('Solids'))==expected,'native Unite changed unrelated solids')
        require(int(hfss.oeditor.GetObjectIDByName(name))==origins[0]['native_id'],'native Unite changed survivor identity')
        material=group['members'][0]['source_material_id']
        require(native_assigner(hfss,hfss.modeler[name],registry[material]['native_name']) is True,'finite survivor assignment failed')
        for member in group['members']:objects[member['node_id']]=hfss.modeler[name]
        observed,raw=observe_um(hfss,name)
        def inside(point):
            args=['NAME:Parameters']
            for key,v in zip(('XPosition:=','YPosition:=','ZPosition:='),point):args.extend((key,format(v,'.17g')+'um'))
            return name in list(hfss.oeditor.GetBodyNamesByPosition(args))
        proof=topology.verify_topology([r['bounds_um'] for r in group['members']],observed,point_membership=inside)
        observed['cell_membership']=proof['cell_membership']
        groups.append({'survivor_node_id':group['survivor_node_id'],'survivor_name':name,'survivor_id':origins[0]['native_id'],
            'original_members':origins,'consumed_names':names[1:],'topology':observed,'raw_native_mm':raw,'proof':proof})
    receipt={'schema':SCHEMA,'plan':value,'phase':'construction','groups':groups,'verified':True,
        'geometry_changed_from_canonical_union':False,'original_material_receipts':originals,
        'normalization':'native mm coordinates/lengths x1000, area x1e6, volume x1e9 for existing micrometre topology proof'}
    verify_retained(simir,receipt);return receipt


def unique_copper_names(simir,built):
    value=plan(simir);mapping=member_map(value)
    if value:verify_retained(simir,built.get('antenna_conductor_union'))
    names=[]; seen={}
    for row in simir['metadata']['antenna_finite_conductivity']['objects']:
        node=row['node_id'];actual=built['node_object_map'][node];require(len(actual)==1,'one native mapping required')
        owner=mapping.get(node,node);name=actual[0]
        require(name not in seen or seen[name]==owner,'unproved logical copper alias')
        seen[name]=owner
        if name not in names:names.append(name)
    return names


def measurement_aliases(simir, node_object_map, receipt):
    """Proved logical aliases omitted from a unique native geometry inventory.

    The logical map remains complete for source/material attribution. Only an
    exact source-bound union permits two source nodes to name one native body.
    """
    value = plan(simir)
    if value is None:
        return {}
    verify_retained(simir, receipt)
    aliases = {}
    for group, proof in zip(value['groups'], receipt['groups']):
        owner = group['survivor_node_id']
        expected = [proof['survivor_name']]
        for member in group['members']:
            node = member['node_id']
            require(node_object_map.get(node) == expected, 'Native measurement alias differs from proved union')
            if node != owner:
                aliases[node] = owner
    return aliases
