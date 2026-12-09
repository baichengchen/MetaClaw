"""Apply explicitly current source-bound corrections; originals are inspect-only."""
from __future__ import annotations
import copy
import ast
import re
from . import data_protocol

SCHEMA = 'metaclaw.source-bound-plane-normalization/2'
ORIGINAL_SCHEMA = 'metaclaw.source-bound-plane-normalization/1'
METAGRASP_CORRECTION = 'metaclaw.metagrasp-original-script-face/1'


def metagrasp_source_geometry(script, facts):
    """Static original-source proof for one declared 24 x 24 x .15 cm box.

    Parse only. Neither the source script nor a native application is executed.
    The complete non-diagnostic shell statements must match the retained source.
    """
    if not isinstance(script, str) or len(script.encode('utf-8')) > 128*1024:
        raise ValueError('Bounded MetaGrasp original script required')
    tree = ast.parse(script)
    constants = {n.targets[0].id: ast.unparse(n.value) for n in tree.body
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    if (constants.get('GAP_CM') != '0.15' or constants.get('ZPLANE_CM') != 'GAP_CM / 2.0'
            or any(sum(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name
                       for n in ast.walk(tree)) != 1 for name in ('GAP_CM','ZPLANE_CM'))):
        raise ValueError('Original MetaGrasp gap constants differ')
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build_shell']
    if (len(functions) != 1 or functions[0].decorator_list
            or ast.unparse(functions[0].args) != 'hfss, window_half_x, window_half_y, log'
            or any(isinstance(n, ast.NamedExpr) for n in ast.walk(functions[0]))):
        raise ValueError('Original MetaGrasp shell is ambiguous')
    actual = []
    for node in functions[0].body:
        if isinstance(node, ast.Expr) and (isinstance(node.value, ast.Constant)
                or isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'log'):
            continue
        if isinstance(node, ast.Assert):
            continue
        actual.append(ast.dump(node, include_attributes=False))
    expected = ast.parse('''md = hfss.modeler
md.model_units = "cm"
wx0, wx1 = -window_half_x[0], window_half_x[1]
wy0, wy1 = -window_half_y[0], window_half_y[1]
sx = wx1 - wx0
sy = wy1 - wy0
margin = 1.0
airbox = md.create_box([wx0, wy0, 0.0], [sx, sy, GAP_CM], name="airbox", material="air")
zbot = [f for f in airbox.faces if abs(f.center[2] - 0.0) < 1e-4]
ztop = [f for f in airbox.faces if abs(f.center[2] - GAP_CM) < 1e-4]
hfss.assign_perfecte_to_sheets([f.id for f in zbot], name="PEC_bottom")
hfss.assign_perfecte_to_sheets([f.id for f in ztop], name="PEC_top")
side_faces = [f for f in airbox.faces if abs(f.center[2] - ZPLANE_CM) < 1e-4]
rad_ids = [f.id for f in side_faces]
hfss.assign_radiation_boundary_to_faces(rad_ids, name="Rad_sides")
return md, airbox''').body
    allowed = {'log','abs','len','md.create_box','hfss.assign_perfecte_to_sheets','hfss.assign_radiation_boundary_to_faces'}
    if actual != [ast.dump(n, include_attributes=False) for n in expected] or any(
            ast.unparse(n.func) not in allowed for n in ast.walk(functions[0]) if isinstance(n, ast.Call)):
        raise ValueError('Original MetaGrasp shell geometry or boundary selection differs')
    for option in ('--halfx', '--halfy'):
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == 'add_argument' and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == option]
        if len(calls) != 1 or next((ast.literal_eval(k.value) for k in calls[0].keywords if k.arg == 'default'), None) != [12.0,12.0]:
            raise ValueError('Original MetaGrasp default domain differs')
    domain = {'origin':[-12.0,-12.0,0.0], 'size':[24.0,24.0,0.15],
        'pec_faces':['z=0','z=0.15'], 'radiation_faces':['x=-12','x=12','y=-12','y=12']}
    if (not isinstance(facts, dict) or facts.get('schema') != 'metaclaw.hfss-metagrasp-source-facts/1.0'
            or facts.get('case_id') != 'hfss_rig_scene095_default'
            or facts.get('facts',{}).get('domain_cm') != domain):
        raise ValueError('Retained MetaGrasp source facts differ from the original script')
    return {'source_script_parsed_not_executed':True, 'domain_cm':domain,
            'original_script_face_geometry_proven':True, 'electromagnetic_equivalence_verified':False}


def _metagrasp_receipt(simir, identity, design, node, record):
    names = {'side_ymin','side_ymax'}
    if (identity != '9b354a2a1dce820117362946252bdc1e1ebeafe68abba767ad25e6ef4fc638d3'
            or set(design['nodes']) != names or node['id'] not in names
            or simir.get('units',{}).get('length') != 'cm'
            or simir.get('metadata',{}).get('id') != 'hfss_metagrasp_hfss_rig_scene095_default_translation_v1'
            or record.get('correction_kind') != METAGRASP_CORRECTION
            or record.get('original_parameters') != {'orientation':'XZ','size':[0.15,24.0]}
            or record.get('canonical_parameters') != {'orientation':'ZX','size':[0.15,24.0]}
            or record.get('source_geometry_unchanged') is not False):
        raise ValueError('MetaGrasp correction is outside its exact source and two face carriers')
    proof = metagrasp_source_geometry(record.get('original_script'), record.get('source_facts'))
    world = [f for f in simir.get('frames',[]) if f.get('id') == 'world']
    airbox = [n for n in simir.get('nodes',[]) if n.get('id') == 'airbox']
    airbox_frame = [f for f in simir.get('frames',[]) if f.get('id') == 'frame_airbox']
    if (simir.get('units',{}).get('coordinate_system') != 'right_handed_z_up'
            or len(airbox) != 1 or airbox[0].get('geometry') != {'kind':'box','parameters':{'size':[24.0,24.0,0.15]}}
            or airbox[0].get('frame') != 'frame_airbox'
            or world != [{'id':'world','parent':None,'transform':{'rotation':{'kind':'euler_xyz','value':[0.0,0.0,0.0]},
                'scale':[1.0,1.0,1.0],'translation':[0.0,0.0,0.0]}}]
            or airbox_frame != [{'id':'frame_airbox','parent':'world','transform':{'rotation':{'kind':'euler_xyz','value':[0.0,0.0,0.0]},
                'scale':[1.0,1.0,1.0],'translation':[0.0,0.0,0.075]}}]
            or [b for b in simir.get('boundaries',[]) if b.get('target') == node['id']] != [
                {'id':'boundary_'+node['id'],'kind':'radiation','properties':{'assignment':'object'},'target':node['id']}]
            or any(e.get('target_node') == node['id'] for e in simir.get('excitations',[]))):
        raise ValueError('MetaGrasp original source airbox, global frame or radiation face differs')
    y = -12.0 if node['id'] == 'side_ymin' else 12.0
    frames = [f for f in simir.get('frames',[]) if f.get('id') == 'frame_'+node['id']]
    if (node.get('kind') != 'object' or node.get('frame') != 'frame_'+node['id'] or node.get('material_slots') != []
            or len(frames) != 1 or frames[0] != {'id':'frame_'+node['id'],'parent':'world','transform':{
                'rotation':{'kind':'euler_xyz','value':[0.0,0.0,0.0]},'scale':[1.0,1.0,1.0],'translation':[0.0,y,0.075]}}):
        raise ValueError('MetaGrasp face carrier frame or assignment differs')
    return {'schema':'metaclaw.source-normalization-receipt/3','kind':'original_script_face_restoration',
        'source_geometry_unchanged':False, 'original_script_face_geometry_proven':True,
        'ordered_axis_normal_preserved':False,'electromagnetic_equivalence_verified':False,'source_static_proof':proof}


def validate_map(value):
    if (not isinstance(value,dict) or set(value)!={'schema','encoding','designs'}
            or value.get('schema')!=SCHEMA or value.get('encoding')!=data_protocol.ENCODING
            or not isinstance(value.get('designs'),dict)):
        raise ValueError('Current normalization map schema/encoding/shape differs')
    for identity,design in value['designs'].items():
        if (not isinstance(identity,str) or not identity or not isinstance(design,dict)
                or design.get('source_binding_encoding')!=data_protocol.ENCODING
                or not isinstance(design.get('nodes'),dict)):
            raise ValueError('Current normalization design binding differs')
        for key in ('source_sha256','source_semantic_sha256'):
            if not isinstance(design.get(key),str) or re.fullmatch('[0-9a-f]{64}',design[key]) is None:
                raise ValueError('Normalization requires exact source bindings')
    data_protocol.document_bytes(value)
    return value


def new_map(designs=None):
    """Construct a current map without accepting/reviewing any correction."""
    return validate_map({'schema':SCHEMA,'encoding':data_protocol.ENCODING,
                         'designs':copy.deepcopy({} if designs is None else designs)})


def bind_design(simir, source_sha256, nodes):
    """Bind caller-supplied review records; preserve every accepted flag verbatim."""
    value={'source_binding_encoding':data_protocol.ENCODING,'source_sha256':source_sha256,
           'source_semantic_sha256':data_protocol.canonical_sha256(simir),'nodes':copy.deepcopy(nodes)}
    new_map({'binding-check':value})
    return value


def select_designs(reviewed, source_identities):
    validate_map(reviewed)
    selected={identity:reviewed['designs'][identity] for identity in source_identities if identity in reviewed['designs']}
    return new_map(selected)


def inspect_original_map(simir, source_identity, source_sha256, normalization_map):
    """Verify original authority without applying it or producing current approval."""
    import hashlib
    import json
    if (not isinstance(normalization_map,dict) or normalization_map.get('schema')!=ORIGINAL_SCHEMA
            or 'encoding' in normalization_map):
        raise ValueError('Expected original normalization map')
    design=normalization_map['designs'].get(source_identity)
    if not isinstance(design,dict) or 'source_binding_encoding' in design:
        raise ValueError('Expected original source normalization binding')
    digest=hashlib.sha256(json.dumps(simir,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    if design.get('source_sha256')!=source_sha256 or design.get('source_semantic_sha256')!=digest:
        raise ValueError('Original normalization source binding mismatch')
    nodes={node['id']:node for node in simir.get('nodes',[])}
    for identity,record in design['nodes'].items():
        if identity not in nodes or nodes[identity]['geometry']['parameters']!=record['original_parameters']:
            raise ValueError('Original normalization source geometry mismatch')
    return {'schema':'metaclaw.original-normalization-inspection/2','encoding':data_protocol.ENCODING,
            'source_identity':source_identity,'original_source_semantic_sha256':digest,
            'correction_count':len(design['nodes']),'source_changes_applied':False,
            'current_authorization_granted':False,'native_calls_performed':False}


def apply_normalizations(simir, source_identity, source_sha256, normalization_map):
    validate_map(normalization_map)
    result = copy.deepcopy(simir)
    design = normalization_map['designs'].get(source_identity)
    receipts = []
    if design:
        digest = data_protocol.canonical_sha256(simir)
        if design['source_sha256'] != source_sha256 or digest != design['source_semantic_sha256']:
            raise ValueError('Normalization source binding mismatch')
        from . import transformer_feed
        if transformer_feed.MARKER in design:
            return transformer_feed.apply_review(simir, source_identity, design)
        seen = set()
        for node in result['nodes']:
            record = design['nodes'].get(node['id'])
            if not record:
                continue
            if record.get('accepted') is not True or node['geometry']['parameters'] != record['original_parameters']:
                raise ValueError('Unaccepted normalization or changed original geometry')
            special = None
            if 'correction_kind' in record:
                special = _metagrasp_receipt(simir, source_identity, design, node, record)
            node['geometry']['parameters'] = copy.deepcopy(record['canonical_parameters'])
            seen.add(node['id'])
            receipt = {'schema':'metaclaw.source-normalization-receipt/2','encoding':data_protocol.ENCODING,
                             'source_binding_encoding':data_protocol.ENCODING,'node_id':node['id'],'kind':'source_axis_order_preservation',
                             'action':record['action'],'original_parameters':record['original_parameters'],
                             'lowered_parameters':record['canonical_parameters'],
                             'source_geometry_unchanged':True,'source_evidence':record.get('evidence',[])}
            if special:
                receipt.update(special)
            receipts.append(receipt)
        if seen != set(design['nodes']):
            raise ValueError('Normalization references a missing source node')
    for node in result.get('nodes', []):
        if str(node.get('geometry', {}).get('parameters', {}).get('orientation', '')).upper() in {'XZ', 'YX', 'ZY'}:
            raise ValueError('Reversed plane axis alias needs an explicit source-bound correction')
    return result, receipts
