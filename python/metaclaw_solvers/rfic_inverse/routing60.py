"""Closed distributed-access/return candidate; no native or physical admission.

The original S1 compiler is unchanged. All data are reconstructed from an
independently admitted S1 parent and a separately frozen prospective protocol.
"""
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import re

from .conditional_interface60 import _admit_tree, _exact
from .contract60 import validate_layout_identities, validate_scene
from .design60 import _bounds, _identity, _rectangle, geometric_routing_check
from .family60 import validate_matching_member
from .technology60 import PDK_ROOT

FAMILY = 'ce-nx10-distributed-access-return-v1'
REVISION = 'ihp-sg13g2-distributed-access-return-compiler-v1'
FAMILY_V2 = 'ce-nx10-distributed-access-return-v2'
REVISION_V2 = 'ihp-sg13g2-distributed-access-return-compiler-v2'
PARENT_ID = 'sft_replay60_local_access'
PARAMETERS = dict(input_meander_height_um=30., output_meander_height_um=30.,
                  input_line_width_um=2.5, output_line_width_um=2.)
_RULES = dict(V1_a=.19,V1_b=.22,V1_b1=.29,V1_b1_nr=3,V1_c=.01,V1_c1=.05,
    Vn_a=.19,Vn_b=.22,Vn_b1=.29,Vn_b1_nr=3,Vn_c=.005,Vn_c1=.05,
    Mn_a=.2,Mn_c=.005,Mn_c1=.05,M1_a=.16,
    TV1_a=.42,TV1_b=.42,TV1_c=.1,TV1_d=.42,TM1_a=1.64,
    TV2_a=.9,TV2_b=1.06,TV2_c=.5,TV2_d=.5,TM2_a=2.)
_LAYERS = [('Metal1',8),('Metal2',10),('Metal3',30),('Metal4',50),
           ('Metal5',67),('TopMetal1',126),('TopMetal2',134)]
_VIA_LAYERS = [19,29,49,66,125,133]
_ACCESS = {
    'B': dict(id='ROUTING_BASE_ACCESS',layer=8,net='BASE',pin='Q1.B',side='left',
              bounds=[128.,84.5,138.515,85.5],position=[138.515,85.]),
    'C': dict(id='ROUTING_COLLECTOR_ACCESS',layer=8,net='COLLECTOR',pin='Q1.C',side='right',
              bounds=[141.235,76.75,146.,93.25],position=[141.235,85.]),
    'E': dict(id='ROUTING_EMITTER_ACCESS',layer=10,net='RETURN',pin='Q1.E',side='left',
              bounds=[134.,76.75,138.99,93.25],position=[138.99,85.]),
}


def frozen_protocol(*, created_at, geometry_revision=REVISION):
    """One geometry, bounded future bias, five samples; never a run allocation."""
    if not isinstance(created_at,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3,6}(?:Z|[+-]\d{2}:\d{2})',created_at):
        raise ValueError('Timestamp requires milliseconds and explicit timezone')
    try: stamp=datetime.fromisoformat(created_at)
    except ValueError as exc: raise ValueError('ISO protocol timestamp required') from exc
    if stamp.tzinfo is None:
        raise ValueError('Timestamp requires milliseconds and explicit timezone')
    if geometry_revision not in (REVISION,REVISION_V2):raise ValueError('Closed routing geometry revision required')
    result=dict(schema='metahz.rfic60-routing-protocol/1',created_at=created_at,
        family=FAMILY,status='frozen_prospective_source_only',parent_candidate_id=PARENT_ID,
        one_geometry=True,Nx=10,Ny=1,selft=1,collector_supply_V=1.2,ambient_temperature_C=27.,
        collector_target_A=.008,target_tolerance_A=.0001,collector_max_A=.0105,
        emitter_absolute_max_A=.011,base_absolute_max_A=.0002,current_margin=1.5,
        base_supply_bracket_V=[.70,1.10],maximum_coupled_DC_evaluations=12,
        require_forward_active_VBC_nonpositive=True,maximum_reference_temperature_C=105.,
        RF_frequencies_hz=[58e9,59e9,60e9,61e9,62e9],maximum_RF_samples=5,
        rebias_after_RF=False,old_DC_or_AC_inherited=False,physical_qualification=False,
        native_execution_authorized_by_protocol=False)
    if geometry_revision==REVISION_V2:
        result.update(family=FAMILY_V2,geometry_revision=REVISION_V2,
            collector_TM2_bridge_width_um=4.,correction_parent_candidate_id='routing_loss60_prospective_001',
            correction='Remove native TM2.b notch by widening only collector TM2 bridge from3to4um',
            failed_parent_proof='routing-checks/native-001/result/drc/result.lyrdb')
    return result


def validate_protocol(protocol):
    if not isinstance(protocol,dict) or not _exact(protocol,frozen_protocol(created_at=protocol.get('created_at'),
        geometry_revision=protocol.get('geometry_revision',REVISION))):
        raise ValueError('Exact frozen prospective routing protocol required')
    return protocol


def _rules(pdk_root):
    path=Path(pdk_root)/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json'
    if path.stat().st_size>1024*1024: raise ValueError('PDK parameter file exceeds bound')
    actual=json.loads(path.read_text(encoding='utf-8'))['techParams']
    if any(type(actual.get(k)) not in (int,float) or actual[k]!=v for k,v in _RULES.items()):
        raise ValueError('Pinned PDK via/landing rules differ')
    return actual


def _rect(identity,layer,net,bounds):
    x0,y0,x1,y1=bounds
    row=_rectangle(identity,layer,net,[x0,(y0+y1)/2],[x1,(y0+y1)/2],y1-y0)
    row['cell_path']='rfic60/distributed_access'
    return row


def _via_array(rules,index):
    prefix='V1' if index==0 else 'Vn' if index<4 else 'TV1' if index==4 else 'TV2'
    nx,ny=(2,40) if index<4 else (2,20) if index==4 else (2,2)
    w=rules[prefix+'_a'];space=rules[prefix+'_b']
    sx=rules[prefix+'_b1'] if index<4 and nx>rules[prefix+'_b1_nr'] and ny>rules[prefix+'_b1_nr'] else space
    size=[nx*w+(nx-1)*sx,ny*w+(ny-1)*space]
    if index<4:
        bot=[rules[prefix+'_c'],rules[prefix+'_c1']]
        top=[rules['Mn_c'],rules['Mn_c1']]
    else: bot=[rules[prefix+'_c']]*2;top=[rules[prefix+'_d']]*2
    if nx>=ny: bot.reverse();top.reverse()
    bottom=[size[k]+2*bot[k] for k in range(2)]
    upper=[size[k]+2*top[k] for k in range(2)]
    cuts=[]
    for x in range(nx):
        for y in range(ny):
            a=x*(w+sx)-size[0]/2;b=y*(w+space)-size[1]/2
            cuts.append([a,b,a+w,b+w])
    return dict(columns=nx,rows=ny,cut_width_um=w,spacing_um=[sx,space],
                bottom_um=bottom,top_um=upper,cuts=cuts)


def _stack(identity,center,net,first,rules):
    shapes=[];records=[];previous=None
    def metal(index,size):
        minimum=rules['M1_a'] if index==0 else rules['Mn_a'] if index<5 else rules['TM1_a'] if index==5 else rules['TM2_a']
        size=[max(v,minimum) for v in size]
        x,y=center;w,h=size
        return _rect(identity+'/'+_LAYERS[index][0],_LAYERS[index][1],net,[x-w/2,y-h/2,x+w/2,y+h/2])
    for i in range(first,6):
        spec=_via_array(rules,i)
        bottom=spec['bottom_um'] if previous is None else [max(spec['bottom_um'][k],previous[k]) for k in range(2)]
        shapes.append(metal(i,bottom))
        for n,b in enumerate(spec['cuts']):
            translated=[b[0]+center[0],b[1]+center[1],b[2]+center[0],b[3]+center[1]]
            shapes.append(_rect(identity+'/via'+str(i+1)+'/'+str(n),_VIA_LAYERS[i],net,translated))
        records.append(dict(level=i+1,layer=_VIA_LAYERS[i],columns=spec['columns'],rows=spec['rows'],
            cuts=len(spec['cuts']),cut_width_um=spec['cut_width_um'],spacing_um=spec['spacing_um']))
        previous=spec['top_um']
    shapes.append(metal(6,previous))
    for s in shapes:s['instance_id']=identity
    return shapes,records


def _compile(parent,protocol,candidate_id,rules):
    child=deepcopy(parent)
    revision=protocol.get('geometry_revision',REVISION)
    bridge_width=3. if revision==REVISION else 4.
    for key in ('results','fields','verification','native_receipts','coupled_results',
                'operating_point','native_point','response','accepted_bias'):
        child.pop(key,None)
    shapes=child['layout']['flattened_shapes']
    removed=[s['id'] for s in shapes if s['id'] in ('BASE_CONTACT_0','COLLECTOR_CONTACT_0')
        or s['id'].startswith(('COLLECTOR_ESCAPE/','EMITTER_RETURN_'))]
    shapes[:]=[s for s in shapes if s['id'] not in removed]
    added=[_rect(a['id'],a['layer'],a['net'],a['bounds']) for a in _ACCESS.values()]
    stack_roster={}
    for name,center,net,first in [('ROUTING_COLLECTOR_STACK',[146.,85.],'COLLECTOR',0),
                                  ('ROUTING_EMITTER_STACK',[134.,85.],'RETURN',1)]:
        new,record=_stack(name,center,net,first,rules);added+=new;stack_roster[name]=record
    added += [_rectangle('ROUTING_COLLECTOR_TM2',134,'COLLECTOR',[146.,85.],[155.,85.],bridge_width),
              _rectangle('ROUTING_EMITTER_TM2',134,'RETURN',[134.,20.],[134.,85.],3.),
              _rectangle('ROUTING_RETURN_BACKBONE',134,'RETURN',[4.,20.],[236.,20.],6.)]
    shapes+=added
    layers={x['id']:x for x in child['layout']['layers']}
    child['numerical_geometry']['conductors']=[dict(object_id=s['id'],layer_id=s['layer_id'],
        outer_um=deepcopy(s['outer_um']),holes_um=deepcopy(s['holes_um']),
        z_min_um=layers[s['layer_id']]['z_min_um'],thickness_um=layers[s['layer_id']]['thickness_um'],
        conductivity_S_m=layers[s['layer_id']]['conductivity_S_m'],relative_permittivity=1.,net_id=s['net_id'])
        for s in shapes if s['ownership']=='em']
    replacement={'BASE_CONTACT_0':_ACCESS['B']['id'],'COLLECTOR_CONTACT_0':_ACCESS['C']['id'],
                 'EMITTER_RETURN_0':_ACCESS['E']['id']}
    pending=[]
    for port in child['ports']:
        changed=False
        for side in ('positive','negative'):
            old=port[side+'_object_ids'];new=[replacement.get(x,x) for x in old]
            changed|=old!=new;port[side+'_object_ids']=new
        if changed:
            port.update(aperture_um=None,integration_line_um=None,reference_plane=None)
            pending.append(port['id'])
        port['qualification']=dict(status='pending',evidence=[])
    for node,a in _ACCESS.items():
        child['partition']['contacts'][node].update(position_um=a['position'],side=a['side'],
            qualification='new_distributed_face_geometry_only')
    child.update(candidate_id=candidate_id,parent_candidate_id=parent['candidate_id'],
        family_id=protocol['family'],revision=revision,search_space=[],
        lineage=dict(kind='deterministic_routing_loss_correction',parent_candidate_id=parent['candidate_id'],
            parent_revision=parent['revision'],geometry_changed=True,evidence_inherited=False,
            S1_proposal=False,removed_shape_ids=removed,added_shape_ids=[s['id'] for s in added]),
        routing_protocol=deepcopy(protocol),routing_arrays=stack_roster,
        contact_rebinding=dict(status='pending_new_source_charts_and_caps',source_ids=pending,
            old_caps_inherited=False,physical_interface_qualified=False))
    child['bias']=dict(collector_supply_V=1.2,base_bias_supply_V=1.05,temperature_C=27.,
                      selft=1,operating_point_status='pending_fresh_coupled_DC')
    child['geometry_status']='compiled_source_only'
    if revision==REVISION_V2:
        child['lineage']['correction_parent_candidate_id']=protocol['correction_parent_candidate_id']
        child['lineage']['failed_parent_DRC_retained']=True
    child['layout']['source']['revision_id']=revision
    child['layout']['bounds_um']=_bounds(shapes)
    child['layout']['coverage'].update(drc='not_run',lvs='not_run',passive_em='not_extracted')
    child['partition']['reference_port_status']='changed Q1 access sources require new charts and cap binding'
    child['qualification']=dict(status='unqualified',blockers=[
        'New routing family requires official full DRC and independently extracted LVS',
        'Distributed Q1 access needs new cap/source binding and interface calibration',
        'Fresh coupled finite-conductor DC, every cut/neck current and bias admission absent',
        'New native AC, Maxwell responses, convergence and independent HFSS absent'])
    child['construction_check']=geometric_routing_check(child)
    child['local_port_clearance']=dict(status='pending_new_source_charts',inherited=False)
    child['routing_structure']=check_access_structure(child)
    validate_layout_identities(child);validate_scene(child)
    return child


def compile_routing_candidate(parent,protocol,*,candidate_id,pdk_root=PDK_ROOT,memory_budget_bytes=256*2**20):
    _admit_tree(parent,memory_budget_bytes);validate_matching_member(parent,memory_budget_bytes=memory_budget_bytes)
    validate_protocol(protocol);_identity(candidate_id,'candidate_id')
    if parent['candidate_id']!=PARENT_ID or parent['parameters']!=PARAMETERS or candidate_id==PARENT_ID:
        raise ValueError('Closed routing candidate requires exact original S1 parent and distinct identity')
    return _compile(parent,protocol,candidate_id,_rules(pdk_root))


def validate_routing_candidate(scene,parent,protocol,*,pdk_root=PDK_ROOT,memory_budget_bytes=256*2**20):
    _admit_tree(scene,memory_budget_bytes)
    expected=compile_routing_candidate(parent,protocol,candidate_id=scene.get('candidate_id'),pdk_root=pdk_root,
                                       memory_budget_bytes=memory_budget_bytes)
    if not _exact(scene,expected): raise ValueError('Routing candidate differs from complete closed reconstruction')
    return scene


def compile_bias_trial(routing_scene,parent,protocol,*,trial_id,base_supply_V,
                       pdk_root=PDK_ROOT,memory_budget_bytes=256*2**20):
    """Same exact geometry, one prospective base-supply change, no DC execution.

    The stage coordinator owns the aggregate twelve-evaluation ledger and must
    freeze the actually admitted point before AC. This constructor grants no
    static-result reuse by itself and does not select an accepted bias.
    """
    validate_routing_candidate(routing_scene,parent,protocol,pdk_root=pdk_root,
                              memory_budget_bytes=memory_budget_bytes)
    _identity(trial_id,'trial_id')
    if trial_id in (routing_scene['candidate_id'],parent['candidate_id']):
        raise ValueError('A bias trial requires a distinct identity')
    if type(base_supply_V) not in (int,float) or not math.isfinite(base_supply_V) or not .70<=base_supply_V<=1.10:
        raise ValueError('Only the frozen finite base-supply bracket is editable')
    trial=deepcopy(routing_scene)
    trial.update(candidate_id=trial_id,parent_candidate_id=routing_scene['candidate_id'])
    trial['bias']['base_bias_supply_V']=float(base_supply_V)
    trial['bias']['operating_point_status']='pending_fresh_coupled_DC_trial'
    trial['lineage']=dict(kind='canonical_base_supply_trial',parent_candidate_id=routing_scene['candidate_id'],
        original_S1_parent=parent['candidate_id'],geometry_changed=False,evidence_inherited=False,
        base_supply_V=float(base_supply_V),removed_shape_ids=[],added_shape_ids=[])
    trial['bias_trial']=dict(trial_id=trial_id,geometry_candidate_id=routing_scene['candidate_id'],
        base_supply_V=float(base_supply_V),static_geometry_equal=True,static_results_reopened=False,
        native_DC_executed=False,accepted_bias=False,AC_authorized=False)
    validate_scene(trial)
    return trial


def validate_bias_trial(trial,routing_scene,parent,protocol,*,pdk_root=PDK_ROOT,memory_budget_bytes=256*2**20):
    _admit_tree(trial,memory_budget_bytes)
    expected=compile_bias_trial(routing_scene,parent,protocol,trial_id=trial.get('candidate_id'),
        base_supply_V=trial.get('bias',{}).get('base_bias_supply_V'),pdk_root=pdk_root,
        memory_budget_bytes=memory_budget_bytes)
    if not _exact(trial,expected):raise ValueError('Bias trial differs from exact geometry/base-supply reconstruction')
    return trial


def validate_routing_source(scene,*,pdk_root=PDK_ROOT,memory_budget_bytes=256*2**20):
    """Reconstruct the geometry family without trusting an embedded parent.

    Original proof metadata is excluded by the existing matching validator;
    the complete geometry/material/model input still passes that validator.
    Bias trials use their explicit constructor/parent and are not admitted here.
    """
    from .design60 import compile_local_access_candidate60
    _admit_tree(scene,memory_budget_bytes)
    if (scene.get('family_id'),scene.get('revision')) not in ((FAMILY,REVISION),(FAMILY_V2,REVISION_V2)) or 'bias_trial' in scene:
        raise ValueError('Exact routing source family required')
    parent=compile_local_access_candidate60(PARAMETERS,candidate_id=PARENT_ID,
        source_candidate_id='compiler60_unique',original_candidate_id='compiler60_seed')
    parent['technology']=deepcopy(scene['technology'])
    return validate_routing_candidate(scene,parent,scene.get('routing_protocol'),pdk_root=pdk_root,
                                      memory_budget_bytes=memory_budget_bytes)


def validate_routing_bias_source(trial,*,pdk_root=PDK_ROOT,memory_budget_bytes=256*2**20):
    """Canonical trial admission without trusting a caller-supplied parent.

    This verifies geometry equality, not reuse of a static solution. A retained
    reduction must independently reopen against that exact geometry candidate.
    """
    from .design60 import compile_local_access_candidate60
    _admit_tree(trial,memory_budget_bytes)
    if not isinstance(trial.get('bias_trial'),dict):raise ValueError('Explicit canonical bias trial required')
    parent=compile_local_access_candidate60(PARAMETERS,candidate_id=PARENT_ID,
        source_candidate_id='compiler60_unique',original_candidate_id='compiler60_seed')
    parent['technology']=deepcopy(trial['technology'])
    protocol=trial.get('routing_protocol');validate_protocol(protocol)
    root_id=trial['bias_trial'].get('geometry_candidate_id');_identity(root_id,'geometry_candidate_id')
    root=compile_routing_candidate(parent,protocol,candidate_id=root_id,pdk_root=pdk_root,
                                  memory_budget_bytes=memory_budget_bytes)
    return validate_bias_trial(trial,root,parent,protocol,pdk_root=pdk_root,
                               memory_budget_bytes=memory_budget_bytes)


def _rectangle_bounds(s):
    points=s['outer_um'];b=_bounds([s])
    if s['holes_um'] or len(points)!=4 or set(map(tuple,points))!={(x,y) for x in (b[0],b[2]) for y in (b[1],b[3])}:
        raise ValueError('Exact rectangular source geometry required: '+s['id'])
    return b


def check_access_structure(scene):
    """Actual flare/face/metal checks. This is not full DRC or cap calibration."""
    shapes=scene['layout']['flattened_shapes'];by_id={x['id']:x for x in shapes}
    pins={x['id']:x for x in scene['layout']['physical_pins']};records=[]
    for node,a in _ACCESS.items():
        shape=by_id[a['id']];b=_rectangle_bounds(shape);pin=pins[a['pin']];p=pin['bounds_um']
        if shape['layer_id']!=f"gds:{pin['layer']}:0" or b!=a['bounds']:
            raise ValueError('Exact same-layer distributed flare changed')
        face=p[0] if a['side']=='left' else p[2]
        edge=b[2] if a['side']=='left' else b[0]
        if face!=edge or not p[1]<=b[1]<b[3]<=p[3]:
            raise ValueError('Distributed flare does not terminate on the original complete pin side')
        compact_hits=[];minimum_other=math.inf;others=[]
        for other in shapes:
            if other['id']==shape['id'] or other['layer_id']!=shape['layer_id']:continue
            if other['ownership']=='em' and other.get('net_id')==shape['net_id']:continue
            q=_bounds([other]);dx=max(q[0]-b[2],b[0]-q[2],0.);dy=max(q[1]-b[3],b[1]-q[3],0.)
            overlap=[min(b[k+2],q[k+2])-max(b[k],q[k]) for k in (0,1)]
            if min(overlap)>1e-10:
                compact_hits.append(other['id']);continue
            # A compact target pin may touch exactly at the named face. Bounds
            # conservatively separate all remaining same-layer polygons; an
            # independent polygon/DRC review is still required.
            target=(other['ownership']=='compact_device' and other.get('instance_id')=='Q1'
                    and q[0]<=p[0] and q[2]>=p[2] and q[1]<=p[1] and q[3]>=p[3])
            if dx==0 and dy==0 and target:continue
            distance=math.hypot(dx,dy)
            if distance<minimum_other:minimum_other=distance;others=[other['id']]
        if compact_hits:raise ValueError('Flare overlaps compact or foreign-net metal: '+','.join(compact_hits))
        # Relevant narrow/wide parallel-run reference floor; full official DRC
        # (unions, long wide routes, fillers/slits/etc.) remains a separate gate.
        floor=.22 if a['layer']==8 else .24
        if minimum_other<floor-1e-9:raise ValueError('New flare violates same-layer foreign-metal clearance')
        records.append(dict(node=node,pin_id=a['pin'],side=a['side'],face_x_um=face,
            transverse_interval_um=[b[1],b[3]],contact_width_um=b[3]-b[1],
            compact_positive_area_overlap=False,minimum_other_metal_bounds_clearance_um=minimum_other,
            checked_clearance_floor_um=floor,nearest_other_ids=others,
            actual_source_cap_constructed=False,physical_interface_qualified=False))
    compact=[x for x in shapes if x['ownership']=='compact_device']
    added=[by_id[x] for x in scene['lineage']['added_shape_ids']]
    grid=all(abs(v/.005-round(v/.005))<1e-7 for s in added for p in s['outer_um'] for v in p)
    if not grid:raise ValueError('New array/access geometry leaves the 5nm grid')
    minimums={};floors={8:.22,10:.24,30:.24,50:.24,67:.24,126:1.64,134:2.,
                       19:.22,29:.22,49:.22,66:.22,125:.42,133:1.06}
    for a in added:
        ab=_rectangle_bounds(a);layer=int(a['layer_id'].split(':')[1])
        for b in shapes:
            if b['ownership']!='em' or b['layer_id']!=a['layer_id'] or b['net_id']==a['net_id']:continue
            bb=_rectangle_bounds(b)
            distance=math.hypot(max(bb[0]-ab[2],ab[0]-bb[2],0.),max(bb[1]-ab[3],ab[1]-bb[3],0.))
            if distance<floors[layer]-1e-9:
                raise ValueError('New same-layer foreign-net clearance: '+a['id']+' / '+b['id'])
            if layer not in minimums or distance<minimums[layer]['minimum_um']:
                minimums[layer]=dict(minimum_um=distance,reference_floor_um=floors[layer],objects=[a['id'],b['id']])
        for b in compact:
            if b['layer_id']!=a['layer_id']:continue
            bb=_bounds([b])
            if all(min(ab[k+2],bb[k+2])-max(ab[k],bb[k])>1e-10 for k in (0,1)):
                raise ValueError('New routing enters compact-owned metal: '+a['id']+' / '+b['id'])
    return dict(status='source_geometry_checks_passed',flare_faces=records,new_shapes=len(added),
        compact_shape_count=len(compact),new_shapes_on_5nm_grid=True,
        new_to_existing_foreign_net_clearances_by_GDS_layer={str(k):v for k,v in minimums.items()},
        all_new_same_layer_compact_metal_positive_area_overlap=False,
        full_official_DRC=False,independent_LVS=False,conditional_halo_ownership_qualified=False,
        native_execution=False,physical_qualification=False)
