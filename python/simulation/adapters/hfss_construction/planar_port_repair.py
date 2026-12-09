"""Propose explicit planar-gap lumped-port repairs in a derived description.

No native calls or file writes. The narrow contract requires coplanar PEC
source polygons, an empty gap between a declared pair's facing edges, and XY
port sheets. A proposal is not native contact, solved-mode, or training evidence.
"""
from copy import deepcopy
from decimal import Decimal,localcontext
from .planar_native import _plan
from . import planar_protocol


def _require(condition,message):
    if not condition:raise ValueError(message)


def _hash(value):
    return planar_protocol.digest(value)


def _identity(frame):
    transform=frame.get('transform',{})
    return (transform.get('rotation',{'kind':'euler_xyz','value':[0,0,0]})=={'kind':'euler_xyz','value':[0,0,0]}
        and transform.get('scale',[1,1,1])==[1,1,1])


def _boundary_spans(plan,y):
    spans=[]
    outer=plan['loops'][plan['outer_loop_index']]
    points=[[Decimal(str(v)) for v in p] for p in outer['points_model_decimal']]
    for a,b in zip(points,points[1:]+points[:1]):
        if a[1]==b[1]==y and a[0]!=b[0]:spans.append(tuple(sorted((a[0],b[0]))))
    merged=[]
    for lo,hi in sorted(spans):
        if merged and lo<=merged[-1][1]:merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:merged.append((lo,hi))
    return merged


def propose(source,plans):
    """Keep imported geometry/setup and correct full-width reference-to-signal contacts."""
    _require(source['units']['length']=='mm','Only explicit millimetre scenes are supported')
    nodes={n['id']:n for n in source['nodes']};frames={f['id']:f for f in source['frames']}
    _require(len(nodes)==len(source['nodes']) and len(frames)==len(source['frames']),'Duplicate source identities')
    imported={n['id'] for n in source['nodes'] if n['geometry']['kind']=='imported_asset'}
    _require(len(imported)>=2 and set(plans)==imported,'Every imported conductor polygon requires a bound source plan')
    world=frames['world']
    _require(world.get('parent') is None and _identity(world) and world.get('transform',{}).get('translation',[0,0,0])==[0,0,0],
        'World frame must be identity')
    for node_id in imported:
        node=nodes[node_id];plan=plans[node_id]
        with localcontext() as context:
            context.prec=256
            _plan(plan)
        _require(node['frame']=='world' and plan['model_unit']=='mm' and plan['asset_sha256']==node['geometry']['asset_sha256'],
            'Source polygon frame/unit/hash differs')
        assigned=[b for b in source['boundaries'] if b.get('target')==node_id]
        _require(len(assigned)==1 and assigned[0]['kind']=='pec' and assigned[0]['properties'].get('assignment')=='object',
            'Each source conductor must be object-assigned PEC')
        _require(plan.get('curves_approximated') is False and plan.get('geometry_healed') is False and plan.get('original_source_modified') is False,
            'Source polygon must be parsed without geometry changes')
    derived=deepcopy(source);new_nodes={n['id']:n for n in derived['nodes']};new_frames={f['id']:f for f in derived['frames']}
    changes=[];seen_targets=set();seen_frames=set()
    _require(bool(source['excitations']),'Explicit lumped ports are required')
    for original,excitation in zip(source['excitations'],derived['excitations']):
        _require(original['kind']=='lumped_port' and original['frame']=='world','Only world-frame lumped ports are supported')
        wave=original['waveform'];reference=wave['reference_node'];signal=wave['signal_node']
        _require(reference!=signal and {reference,signal}<=imported,'Port conductor pair differs from declared source polygons')
        ref=plans[reference];sig=plans[signal]
        rb=[Decimal(str(v)) for v in ref['bounds_model_decimal']];sb=[Decimal(str(v)) for v in sig['bounds_model_decimal']]
        _require(rb[2]==rb[5]==sb[2]==sb[5],'Conductors must lie in one XY plane')
        ref_y=rb[1];signal_y=sb[4];gap=ref_y-signal_y
        _require(gap>0,'Reference must lie strictly above the signal with a positive empty gap')
        target=original['target_node'];node=nodes[target];frame=frames[node['frame']]
        _require(target not in seen_targets and node['frame'] not in seen_frames,'Ports cannot share mutable sheets or frames')
        seen_targets.add(target);seen_frames.add(node['frame'])
        _require(node['geometry']['kind']=='plane' and node['geometry']['parameters']['orientation']=='XY' and frame.get('parent')=='world'
            and _identity(frame),'Port requires its own unrotated/unscaled XY sheet frame')
        _require(sum(n.get('frame')==node['frame'] for n in source['nodes'])==1,'Port frame cannot move another object')
        width=Decimal(str(node['geometry']['parameters']['size'][0]));_require(width>0,'Port width must be positive')
        overlaps=[(max(a,c),min(b,d)) for a,b in _boundary_spans(ref,ref_y) for c,d in _boundary_spans(sig,signal_y)
            if min(b,d)-max(a,c)>=width]
        _require(bool(overlaps),'Facing source edges do not support the complete port width')
        old_x=Decimal(str(frame['transform']['translation'][0]))
        candidates=[max(lo+width/2,min(old_x,hi-width/2)) for lo,hi in overlaps]
        x=min(candidates,key=lambda v:(abs(v-old_x),v));z=rb[2];middle=(ref_y+signal_y)/2
        budget=min(Decimal(ref['source_uncertainty_model_decimal']),Decimal(sig['source_uncertainty_model_decimal']))
        _require(all(abs(Decimal(str(float(v)))-v)<=budget for v in [x,z,middle,ref_y,signal_y,gap]),
            'Serialized port coordinates exceed the original source uncertainty')
        for other in imported-{reference,signal}:
            bounds=[Decimal(str(v)) for v in plans[other]['bounds_model_decimal']]
            _require(bounds[2]==bounds[5]==z,'All imported source conductors must share the XY plane')
            _require(bounds[3]<x-width/2 or bounds[0]>x+width/2 or bounds[4]<signal_y or bounds[1]>ref_y,
                'Another source conductor touches or overlaps the proposed port footprint')
        line={'start':[float(x),float(ref_y),float(z)],'end':[float(x),float(signal_y),float(z)]}
        new_frames[node['frame']]['transform']['translation']=[float(x),float(middle),float(z)]
        new_nodes[target]['geometry']['parameters']['size'][1]=float(gap)
        excitation['waveform']['integration_line']=line
        changes.append({'port':original['id'],'sheet':target,'frame':node['frame'],
            'old_integration_line':wave['integration_line'],'new_integration_line':line,
            'old_sheet_translation':frame['transform']['translation'],'new_sheet_translation':new_frames[node['frame']]['transform']['translation'],
            'old_sheet_size':node['geometry']['parameters']['size'],'new_sheet_size':new_nodes[target]['geometry']['parameters']['size'],
            'full_width':str(width),'gap':str(gap),'facing_edge_overlaps':[[str(lo),str(hi)] for lo,hi in overlaps],
            'reference_node':reference,'signal_node':signal,'reference_plan_sha256':_hash(ref),'signal_plan_sha256':_hash(sig)})
    _require(len({(tuple(c['new_sheet_translation']),tuple(c['new_sheet_size'])) for c in changes})==len(changes),'Repair would collapse distinct ports onto the same sheet')
    return derived,{'schema':'metaclaw.planar-gap-port-repair/2','encoding':planar_protocol.ENCODING,'source_binding_encoding':planar_protocol.ENCODING,'source_sha256':_hash(source),'derived_sha256':_hash(derived),'changes':changes,
        'imported_geometry_changed':False,'materials_changed':False,'setups_changed':False,'port_fixtures_changed':True,
        'source_intent_newly_inferred':False,'native_contact_verified':False,'solve_performed':False,'training_admitted':False}
