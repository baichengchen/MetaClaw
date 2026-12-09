"""Exact source-bound insulating-gap RF derivative; no sessions or native calls."""
from copy import deepcopy
from decimal import Decimal
import math

from .transformer_feed_profiles import PROFILES

SCHEMA='metaclaw.transformer-vacuum-feed-plan/1'
CORRECTION='metaclaw.transformer-vacuum-feed-correction/1'
MARKER='transformer_vacuum_feed'
GROUND=['tank_floor','tank_left','tank_right','tank_back']
SOLIDS=GROUND+['uhf_probe','pd_source_proxy']
PORT_NAME='port1_positive_area_screening_sheet'
SCOPE={'kind':'source_bound_transformer_vacuum_gap_rf_derivative','source_geometry_unchanged':False,
    'source_physics_changed':True,'original_simir_file_modified':False,'probe_volume_removed':True,
    'port_sheet_geometry_changed':True,'port_sheet_normal_preserved':False,'new_port_sheet_normal':[0,1,0],
    'ground_body_identity_and_topology_preserved':False,'ground_occupied_PEC_region_preserved_required':True,
    'proxy_geometry_and_local_mesh_preserved_required':True,'original_frequency_and_impedance_preserved':True,
    'physical_coax_connector_modeled':False,'paper_or_manufacturer_fidelity_verified':False,
    'native_validation_passed':False,'electromagnetic_equivalence_verified':False,'scientific_validation_passed':False,
    'assumption':'Use the original integration-line length as an ideal vacuum feed gap. Raise only the probe bottom, keeping its tip and XY cross-section. '
        'Replace the horizontal port with a vertical ZX sheet across the gap. Unite the four connected tank PEC boxes and subtract the unchanged passive proxy with KeepOriginals=True; '
        'the retained proxy fills that subtraction and keeps its original local mesh. This changes RF coupling, probe length and source topology.'}


def require(ok,message):
    if ok is not True:raise ValueError('Transformer feed: '+message)


def same(a,b):
    if type(a) is not type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def bounds(scene):
    frames={f['id']:f for f in scene['frames']};result={}
    require(len(frames)==len(scene['frames']),'unique source frames required')
    for node in scene['nodes']:
        if node['id'] not in SOLIDS:continue
        frame=frames[node['frame']];t=frame['transform']
        require(node['geometry']['kind']=='box' and frame['parent']=='world'
            and t['rotation']=={'kind':'euler_xyz','value':[0.0,0.0,0.0]} and t['scale']==[1.0,1.0,1.0],
            'rectilinear unrotated source boxes required')
        center=[Decimal(str(v)) for v in t['translation']]
        size=[Decimal(str(v)) for v in node['geometry']['parameters']['size']]
        require(all(v.is_finite() and v>0 for v in size),'positive finite source box required')
        result[node['id']]=[float(center[i]-size[i]/2) for i in range(3)]+[float(center[i]+size[i]/2) for i in range(3)]
    require(set(result)==set(SOLIDS),'exact six-conductor roster required')
    return result


def validate_original(scene,source_identity):
    require(isinstance(source_identity,str) and source_identity[:12] in PROFILES,'exact source identity required')
    profile=PROFILES[source_identity[:12]]
    require(source_identity==profile['source_identity'] and scene.get('metadata',{}).get('id')==profile['simir_id']
        and MARKER not in scene['metadata'],'original identity or prior derivative differs')
    require(all(same(scene.get(k),v) for k,v in profile['source_fields'].items()),
        'source geometry, material, excitation or study differs from the retained declarations')
    return profile


def derive(scene,source_identity):
    """Change the reviewed five geometry declarations plus one explicit provenance marker."""
    validate_original(scene,source_identity);result=deepcopy(scene)
    old=bounds(scene);nodes={n['id']:n for n in result['nodes']};frames={f['id']:f for f in result['frames']}
    wave=result['excitations'][0]['waveform'];line=wave['integration_line']
    d=lambda v:Decimal(str(v))
    probe=nodes['uhf_probe'];pframe=frames[probe['frame']]['transform']
    center=[d(v) for v in pframe['translation']];size=[d(v) for v in probe['geometry']['parameters']['size']]
    lower,upper=d(line['start'][2]),d(line['end'][2]);tip=center[2]+size[2]/2
    gap=upper-lower;width=size[0]
    require(gap>0 and tip>upper and abs(gap-width)<=Decimal('0.000000002')
        and line['start'][:2]==line['end'][:2]==[float(center[0]),float(center[1])]
        and abs(float(lower)-old['tank_floor'][5])<=1e-9,'original line and dimensions do not define the reviewed gap')
    probe['geometry']['parameters']['size'][2]=float(tip-upper)
    pframe['translation'][2]=float((tip+upper)/2)
    sheet=nodes['port1_sheet'];sheet['geometry']['parameters']={'orientation':'ZX','size':[float(gap),float(width)]}
    frames[sheet['frame']]['transform']['translation'][2]=float((lower+upper)/2)
    corrected=bounds(result)
    corners=[[float(center[0]-width/2),float(center[1]),float(lower)],
        [float(center[0]-width/2),float(center[1]),float(upper)],
        [float(center[0]+width/2),float(center[1]),float(upper)],
        [float(center[0]+width/2),float(center[1]),float(lower)]]
    mesh={r['id']:{'target_node':r['target'],'max_cell_size_mm':r['max_cell_size']['value'],
        'inside_selection':r['inside_selection'],'maximum_elements':r['maximum_elements']}
        for r in scene['studies'][0]['mesh']['local_refinements']}
    plan={'schema':SCHEMA,'source_id':source_identity[:12],'source_identity':source_identity,'units':'mm',
        'original_boxes_mm':old,'corrected_boxes_mm':corrected,'port_corners_mm':corners,'line':deepcopy(line),
        'ground_members':deepcopy(GROUND),'retained_proxy':'pd_source_proxy','signal':'uhf_probe','reference':'tank_floor',
        'port_node':'port1_sheet','native_node_names':{n['id']:PORT_NAME if n['id']=='port1_sheet' else n['id'] for n in scene['nodes']},
        'mesh_operations':mesh}
    require(all(same(old[n],corrected[n]) for n in SOLIDS if n!='uhf_probe'),'unaffected solid changed')
    require(all(abs(corrected['uhf_probe'][i]-old['uhf_probe'][i])<=1e-12 for i in (0,1,3,4,5)),
        'probe XY or tip changed')
    result['metadata'][MARKER]=deepcopy(plan)
    removed=(old['uhf_probe'][3]-old['uhf_probe'][0])*(old['uhf_probe'][4]-old['uhf_probe'][1])*(corrected['uhf_probe'][2]-old['uhf_probe'][2])
    require(math.isfinite(removed) and removed>0,'explicit positive probe volume removal required')
    receipt={'schema':'metaclaw.source-normalization-receipt/3','kind':'transformer_vacuum_gap_rf_derivative',
        'source_identity':source_identity,'source_geometry_unchanged':False,'source_physics_changed':True,
        'probe_removed_volume_mm3':removed,'plan':deepcopy(plan),'qualification_scope':deepcopy(SCOPE)}
    return result,receipt


def review_record(scene,source_identity):
    lowered,receipt=derive(scene,source_identity)
    return {'accepted':True,'correction_kind':CORRECTION,'qualification_scope':deepcopy(SCOPE),'receipt':receipt,
        'source_geometry_unchanged':False,'source_physics_changed':True}


def plan(scene):
    value=scene.get('metadata',{}).get(MARKER)
    if MARKER not in scene.get('metadata',{}):return None
    identity=value.get('source_id') if isinstance(value,dict) else None
    require(identity in PROFILES,'unregistered derivative marker')
    profile=PROFILES[identity]
    original={**deepcopy(profile['source_fields']),'metadata':{'id':profile['simir_id']}}
    expected,receipt=derive(original,profile['source_identity'])
    require(scene.get('metadata',{}).get('id')==profile['simir_id']
        and same(value,receipt['plan']) and all(same(scene.get(k),expected[k]) for k in profile['source_fields']),
        'lowered source or derivative plan changed')
    return deepcopy(value)


def apply_review(scene,source_identity,design):
    """Delegate after the common normalization layer validates its existing source binding."""
    require(set(design)=={'source_binding_encoding','source_sha256','source_semantic_sha256','nodes',MARKER}
        and design['nodes']=={} and same(design[MARKER],review_record(scene,source_identity)),
        'closed exact derivative review required')
    result,receipt=derive(scene,source_identity)
    from . import data_protocol
    receipt.update(encoding=data_protocol.ENCODING,source_binding_encoding=data_protocol.ENCODING)
    return result,[receipt]
