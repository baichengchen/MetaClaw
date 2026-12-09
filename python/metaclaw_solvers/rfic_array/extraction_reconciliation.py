"""Read-only retained-finding contact observations from a saved native database.

Only exact source-master pin anchors strictly inside actual net polygons are
associated. No closest-net queries, placement transforms, invented device maps,
body domains, finding closure, or physical qualification are performed.
Invoke in a campaign-bounded software worker, never as an unbounded UI read.
"""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import json
import math

from metaclaw_core import yaml_io
from . import extraction_database as database
from . import extraction_request, finding_reconciliation
from .extraction_queries import _read

SCHEMA = 'metahz.rfic-native-finding-observations/1'
METALS = {'Metal1':'metal1_con','Metal2':'metal2_con','Metal3':'metal3_con',
          'Metal4':'metal4_con','Metal5':'metal5_con',
          'TopMetal1':'topmetal1_con','TopMetal2':'topmetal2_con'}


def _fraction(value):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('Finite numeric coordinate required')
    return Fraction(str(value))


def _ring_location(point, ring):
    """-1 outside, 0 boundary, 1 inside; exact rational ray crossing."""
    if len(ring)<3:raise ValueError('Polygon ring needs three vertices')
    x,y=point;inside=False
    for a,b in zip(ring,ring[1:]+ring[:1]):
        ax,ay=a;bx,by=b
        cross=(x-ax)*(by-ay)-(y-ay)*(bx-ax)
        if cross==0 and min(ax,bx)<=x<=max(ax,bx) and min(ay,by)<=y<=max(ay,by):return 0
        if (ay>y)!=(by>y) and x < ax+(y-ay)*(bx-ax)/(by-ay):inside=not inside
    return 1 if inside else -1


def strictly_inside(point_dbu, polygon):
    """Holes and boundaries never count as interior contact support."""
    def ring(points):
        if any(len(p)!=2 or any(type(v) is not int for v in p) for p in points):
            raise ValueError('Native polygons must retain exact integer DBU vertices')
        return [tuple(map(Fraction,p)) for p in points]
    if _ring_location(point_dbu,ring(polygon['outer_dbu']))!=1:return False
    return all(_ring_location(point_dbu,ring(hole))==-1 for hole in polygon['holes_dbu'])


def observe_anchor(terminal, regions, *, dbu_um, native_symbols=None):
    """Pure association over actual queried polygons; no net-name inference."""
    anchor=terminal['anchor_um'];pin=terminal['polygon_um']
    if len(anchor)!=2 or any(len(p)!=2 for p in pin):raise ValueError('Source XY pin geometry required')
    exact=tuple(_fraction(v) for v in anchor)
    result={'terminal_id':terminal['id'],'source_device_id':terminal['device_id'],
        'source_anchor_um':deepcopy(anchor),'source_polygon_um':deepcopy(pin),
        'source_frame':'MASTER_LOCAL_XY_UM','placement_applied':False,
        'source_layer':terminal['layer'],'native_layer_symbol':METALS.get(terminal['layer']),
        'net_ids':[],'region_ids':[],'body_access_verified':False,'physical_qualified':False}
    symbols=[result['native_layer_symbol']] if native_symbols is None else list(native_symbols)
    if native_symbols is not None:
        if not symbols or len(set(symbols))!=len(symbols) or not set(symbols)<={'ind2_ports','ind_pin'}:
            raise ValueError('Reviewed inductor query symbols required')
        result.update(native_layer_symbol=None,native_layer_symbols=symbols,
            physical_open_inferred=False,hard_conductor_access_verified=False,
            support_scope='Source pin and semantic port share a strict interior point; not full pin coverage')
    if _ring_location(exact,[tuple(_fraction(v) for v in p) for p in pin])!=1:
        return dict(result,status='SOURCE_ANCHOR_NOT_STRICTLY_INSIDE_PIN')
    step=_fraction(dbu_um)
    if step<=0:raise ValueError('Positive native DBU required')
    point=tuple(v/step for v in exact)
    for region in regions:
        if region['native_layer_symbol'] not in symbols:continue
        if region['dbu_um']!=dbu_um or region['coordinate_frame']!='NATIVE_NET_CIRCUIT_LOCAL':
            raise ValueError('Native contact region coordinate frame differs')
        if any(strictly_inside(point,p) for p in region['polygons']):
            result['net_ids'].append(region['net_id']);result['region_ids'].append(region['id'])
    result['net_ids']=sorted(set(result['net_ids']))
    result['status']=('STRICT_INTERIOR_ONE_NATIVE_NET' if len(result['net_ids'])==1 else
        'AMBIGUOUS_MULTIPLE_NATIVE_NETS' if result['net_ids'] else 'NO_STRICT_INTERIOR_NATIVE_SUPPORT')
    return result


def _admitted_profile(root,request):
    """Read-only validation of the exact plan, source closure and request."""
    from . import extraction_backend, extraction_profile
    plan=yaml_io.read_yaml(database._bounded(root/'extraction-plan.yaml',database.MAX_JSON_BYTES))
    if plan.get('request')!=request or Path(plan['job_dir']).resolve()!=root:
        raise ValueError('Readback profile plan differs from the actual job')
    extraction_backend._validate_staging(plan)
    profile=extraction_profile.validate_profile(plan['profile'])
    if (profile['profile_id']!=request['profile_id'] or
            profile.get('layer_declarations')!=request.get('native_layer_declarations')):
        raise ValueError('Readback profile identity/declarations differ from request')
    return profile


def inductor_port_plan(manifest,bindings,saved_layers,deck_root,*,families):
    """Exact LQ1/inductor2 source rules, never a metal-name proximity fallback.

    Caller first validates the plan/profile and source-master geometry. Merely
    naming an annotation layer is insufficient: reviewed extraction, derivation
    and connection statements must exist in that job's captured native deck.
    """
    from .extraction_profile import INDUCTOR_FAMILY
    from .extraction_inductor_fixtures import validate_sizing_dimensions
    if families.get('inductor')!=INDUCTOR_FAMILY:return {}
    component=manifest['component_id'];did=component+'.LQ1'
    cells=[r for r in manifest.get('matching_cells',[]) if r['id']==did]
    if not cells:return {}
    if len(cells)!=1:raise ValueError('One source LQ1 required')
    cell=cells[0]
    if (cell.get('source_generator')!='inductor2' or cell.get('circuit_instance_id')!='LQ1'
            or cell['parameters'].get('model')!='inductor2'):
        raise ValueError('Only reviewed LQ1 inductor2 source is admitted')
    validate_sizing_dimensions(cell['parameters'])
    terms=[t for t in manifest['terminals'] if t['device_id']==did]
    if (len(terms)!=2 or {t['id'] for t in terms}!={did+'.LA',did+'.LB'} or
            any(t.get('terminal')!=t['id'].rsplit('.',1)[1] or t['layer']!='TopMetal2' for t in terms)):
        raise ValueError('Exact source LQ1 LA/LB pins required')
    support=inductor_port_support(bindings,saved_layers,deck_root,families=families)
    return {t['id']:{**deepcopy(support),'source_device_id':did,
        'scope':'inductor2 LQ1 port association only; no body or RF qualification'} for t in terms}


def inductor_port_support(bindings,saved_layers,deck_root,*,families):
    """Available saved semantic ports, backed by captured extraction rules.

    Source-device admission remains the caller's responsibility. Missing derived
    layers are recorded explicitly; unnamed database layers never substitute.
    """
    from .extraction_profile import INDUCTOR_FAMILY, contained
    if families.get('inductor')!=INDUCTOR_FAMILY:
        raise ValueError('Reviewed inductor family semantics required')
    expected={
        'rule_decks/ind_derivations.lvs':[
            'ind_ports_ = ind_pin.and(ind_core_).interacting(ind_edges)',
            'ind_port_la = ind_ports_.interacting(ind_text.texts(la_patt))',
            'ind_port_lb = ind_ports_.interacting(ind_text.texts(lb_patt))',
            'ind2_ports = ind_port_la.join(ind_port_lb)'],
        'rule_decks/ind_connections.lvs':['connect(ind2_ports, ind_pin)','connect(ind_pin, ind_text)'],
        'rule_decks/ind_extraction.lvs':["extract_devices(GeneralNTerminalExtractor.new('inductor', 2), {",
            "'ports' => ind2_ports,"]}
    locators=[]
    for path,statements in expected.items():
        lines=contained(Path(deck_root),path).read_text(encoding='utf-8').splitlines()
        for statement in statements:
            hits=[i for i,line in enumerate(lines,1) if line.strip()==statement]
            if len(hits)!=1:raise ValueError('Reviewed inductor port rule changed: '+statement)
            locators.append({'path':path,'line':hits[0],'statement':statement})
    symbols=[];unavailable=[]
    for symbol,expression,path,role,gds in (
            ('ind2_ports','ind_port_la.join(ind_port_lb)','rule_decks/ind_derivations.lvs','recognition_region',None),
            ('ind_pin','get_polygons(27, 2)','rule_decks/layers_definitions.lvs','terminal_annotation',{'layer':27,'datatype':2})):
        binding=bindings.get(symbol);layers=[l for l in saved_layers if l['name']==symbol]
        if binding is None or len(layers)!=1:
            unavailable.append({'symbol':symbol,'reason':'SOURCE_BOUND_PERSISTED_LAYER_UNAVAILABLE'});continue
        if (binding['derived_expression']!=expression or binding['source_locator']['path']!=path
                or binding['semantic_role']!=role or binding.get('original_gds')!=gds
                or (gds is not None and layers[0].get('original_gds')!=gds)):
            raise ValueError('Inductor port layer source semantics differ')
        symbols.append(symbol)
    return {'symbols':symbols,'unavailable':unavailable,'source_rules':locators}


def observe_inductor_port(terminal,regions,plan,*,dbu_um,unavailable=()):
    if terminal['device_id']!=plan['source_device_id']:
        raise ValueError('Semantic port belongs to another source device')
    row=observe_anchor(terminal,regions if plan['symbols'] else [],dbu_um=dbu_um,
        native_symbols=plan['symbols'] or ['ind2_ports','ind_pin'])
    row['semantic_port_plan']=deepcopy(plan)
    if any(u['symbol'] in plan['symbols'] for u in unavailable):
        row['status']='SEMANTIC_PORT_QUERY_PARTIALLY_UNAVAILABLE'
    elif not plan['symbols'] or row['status']=='NO_STRICT_INTERIOR_NATIVE_SUPPORT':
        row['status']='SEMANTIC_PORT_SUPPORT_UNAVAILABLE'
    return row


def escape_landing_terminals(manifest,scene,*,dbu_um,kind='gate'):
    """Admit declared M2 landings only against the validated source scene.

    Scene geometry has already been compared with the actual source GDS by
    inspect_component. Coordinates must reproduce integer source/native DBU;
    the tiny conversion allowance removes binary float serialization noise only.
    """
    if kind not in ('gate','body'):raise ValueError('Reviewed gate or body escape kind required')
    role='G' if kind=='gate' else 'TIE'
    escape=manifest.get(kind+'_escapes')
    if escape is None:return []
    records=escape['records'];cid=manifest['component_id']
    if not isinstance(records,list) or len(records)>8:raise ValueError('At most eight gate escape records required')
    source_step=_fraction(scene['source']['precision_m'])*1000000
    native_step=_fraction(dbu_um)
    if source_step<=0 or native_step<=0:raise ValueError('Positive source/native DBU required')
    def integer(value,step):
        scaled=_fraction(value)/step;rounded=round(scaled)
        if abs(scaled-rounded)>Fraction(1,1000000):raise ValueError('Escape geometry is off source/native DBU')
        return rounded
    def ring(poly):
        if any(len(p)!=2 for p in poly):raise ValueError('Escape XY polygon required')
        values=[]
        for point in poly:
            for v in point:integer(v,source_step)
            values.append([integer(v,native_step) for v in point])
        return database._ring(values)
    pins={t['id']:t for t in manifest['terminals']}
    devices={d['id']:d for d in manifest['devices']}
    layers=[l for l in scene['layers'] if l.get('name')=='Metal2' and l.get('datatype')==0]
    if len(layers)!=1:raise ValueError('One actual source Metal2 drawing layer required')
    layer=layers[0];seen=set();landings=set();out=[]
    for record in records:
        tid=record['terminal_id']
        if tid in seen:raise ValueError('Duplicate gate escape terminal')
        seen.add(tid)
        if record['status']=='blocked':continue
        if record['status']!='generated_'+kind+'_to_metal2_escape':raise ValueError('Unknown escape status')
        did=tid.rsplit('.',1)[0];device=devices.get(did);pin=pins.get(tid)
        if (device is None or pin is None or tid!=did+'.'+role or pin['device_id']!=did
                or did!=cid+'.'+device['name'] or record['intended_net']!=device['terminal_nets'][role]):
            raise ValueError('Escape does not bind an original MOS source pin')
        if kind=='body' and (record['intended_net']!='SUBSTRATE'
                or pin.get('circuit_binding',{}).get('pin')!='b'
                or pin['circuit_binding'].get('net')!='SUBSTRATE'):
            raise ValueError('Body escape requires explicit compact body/Substrate intent')
        name='escape_'+device['name']+'_'+role;landing=record['landing'];lid=cid+'.'+name+'.M2'
        if (landing['id']!=lid or lid in landings or lid in pins
                or landing['physical_layer_id']!='process:Metal2'
                or landing['intended_net']!=record['intended_net']
                or landing['ownership']!='external_access_partition_pending'
                or Path(record['candidate_gds']).name!=name+'.gds'):
            raise ValueError('Escape landing identity/layer/intent differs')
        landings.add(lid);expected=ring(landing['polygon_um'])
        shapes=[s for s in scene['flattened_shapes']
            if s.get('instance_id')==cid+'.'+name and s['cell_path'].rsplit(':',1)[-1]==name
            and s['layer_id']==layer['id']]
        if (len(shapes)!=1 or shapes[0].get('holes_um') or ring(shapes[0]['outer_um'])!=expected
                or shapes[0].get('ownership')!='passive_em_pending'
                or shapes[0].get('mapping')!='source_'+kind+'_via1_escape_pending_extraction'):
            raise ValueError('Escape landing lacks its exact actual Metal2 source polygon')
        anchor=landing['anchor_um']
        if len(anchor)!=2:raise ValueError('Escape XY anchor required')
        for v in anchor:integer(v,source_step);integer(v,native_step)
        if _ring_location(tuple(_fraction(v) for v in anchor),
                [tuple(_fraction(v) for v in p) for p in landing['polygon_um']])!=1:
            raise ValueError('Escape anchor is outside actual pad interior')
        out.append({'id':lid,'device_id':cid+'.'+name,'terminal':'M2','layer':'Metal2',
            'polygon_um':deepcopy(landing['polygon_um']),'anchor_um':deepcopy(anchor),
            'original_'+kind+'_terminal_id':tid,'intended_net':record['intended_net'],
            'source_geometry_binding':{'shape_id':shapes[0]['id'],'cell_path':shapes[0]['cell_path'],
                'layer_id':layer['id'],'source_dbu_um':float(source_step),'native_dbu_um':dbu_um,
                'comparison':'exact_integer_dbu_polygon','ownership':landing['ownership']}})
    return out


def mos_tie_region_observations(manifest,scene,saved,bindings):
    """Full source-pin/guard intersection, independent of a possibly hollow anchor.

    Consumes a validated source scene and saved database inventory. It observes
    geometry on extracted nets; no body domain or complete access path is inferred.
    """
    from .extraction_regions import _polygon_region
    cid=manifest['component_id'];devices=manifest.get('devices',[])
    if not cid.startswith('pc_ch_') or len(devices)!=8:raise ValueError('Reviewed eight-switch phase source required')
    by_device={d['id']:d for d in devices}
    if len(by_device)!=8:raise ValueError('Unique source MOS occurrences required')
    ties=[t for t in manifest['terminals'] if t['id'].endswith('.TIE')]
    if len(ties)!=8 or {t['device_id'] for t in ties}!=set(by_device):raise ValueError('Eight exact MOS TIE pins required')
    dbu=saved['dbu_um'];source_dbu=scene['source']['precision_m']*1e6
    shapes=scene['flattened_shapes']
    if len(shapes)>database.MAX_POLYGONS:raise ValueError('Source scene exceeds body-readback bound')
    layers={l['id']:l for l in scene['layers']}
    if len(layers)!=len(scene['layers']):raise ValueError('Unique scene layers required')
    def convert(shape):
        return database.source_polygon_dbu(shape['outer_um'],shape.get('holes_um',[]),
            source_dbu_um=source_dbu,native_dbu_um=dbu)
    def union(polygons):
        import pya
        return _polygon_region(polygons) if polygons else pya.Region()
    required={'metal1_con':('hard_conductor',None),'cont_drw':('cut_contact',{'layer':6,'datatype':0}),
              'ptap':('tap_region',None),'pwell':('body_region',None)}
    source_paths={'metal1_con':'rule_decks/general_derivations.lvs','ptap':'rule_decks/general_derivations.lvs',
                  'pwell':'rule_decks/general_derivations.lvs','cont_drw':'rule_decks/layers_definitions.lvs'}
    missing=[]
    for symbol,(role,gds) in required.items():
        b=bindings.get(symbol)
        if b is None:missing.append(symbol);continue
        if b['semantic_role']!=role or b.get('original_gds')!=gds or b['source_locator']['path']!=source_paths[symbol]:
            raise ValueError('MOS body-region source semantics differ')
    rows=saved.get('body_net_regions',[]);by_net={};seen=set()
    if len(rows)>database.MAX_NETS:raise ValueError('Body-region query count exceeds bound')
    for row in rows:
        symbol=row['symbol']
        if symbol not in required:continue
        key=(row['native_net_id'],symbol)
        if key in seen:raise ValueError('Duplicate saved net/layer body query')
        seen.add(key)
        if (row['database_id']!=saved['database_id'] or row['dbu_um']!=dbu
                or row['coordinate_frame']!='NATIVE_NET_CIRCUIT_LOCAL'
                or row.get('additional_transform')!='IDENTITY' or row['occurrence_path']!=saved['top_cell']):
            raise ValueError('Saved body region frame/database differs')
        if symbol not in missing and row.get('source_binding')!=bindings[symbol]:
            raise ValueError('Saved body region source binding differs')
        by_net.setdefault(row['native_net_id'],{})[symbol]=row
    # Parse each saved net/layer once, then reuse it across the eight source pins.
    cached={}
    for net,queries in by_net.items():
        for symbol,q in queries.items():
            if symbol not in missing and q['query_status'] in ('OBSERVED','EMPTY_NATIVE_QUERY'):
                if (q['query_status']=='OBSERVED')!=bool(q['polygons']):
                    raise ValueError('Saved native query status/polygon availability differs')
                cached[(net,symbol)]=union(q['polygons'])
    result=[]
    for pin in ties:
        device=by_device[pin['device_id']];name=device['name'];did=cid+'.'+name
        if (pin['id']!=did+'.TIE' or pin['device_id']!=did or pin['layer']!='Metal1'
                or device['parameters'].get('model')!='sg13_lv_nmos'
                or device['parameters'].get('rfmode')!=1):raise ValueError('Original RF-MOS TIE source required')
        owned=[s for s in shapes if s.get('instance_id')==did and s['cell_path'].rsplit(':',1)[-1]==name]
        def on(s,gds):
            layer=layers[s['layer_id']]
            return (layer['gds_layer'],layer['datatype'])==gds
        pin_poly=database.source_polygon_dbu(pin['polygon_um'],[],source_dbu_um=source_dbu,native_dbu_um=dbu)
        pin_shapes=[s for s in owned if on(s,(8,2)) and database._polygon(convert(s))==database._polygon(pin_poly)]
        if not pin_shapes:raise ValueError('TIE annotation lacks exact source-occurrence pin polygon')
        drawing=[s for s in owned if on(s,(8,0))];contacts=[s for s in owned if on(s,(6,0))]
        pin_region=union([pin_poly]);guard=union([convert(s) for s in drawing]);cuts=union([convert(s) for s in contacts])
        support=pin_region & guard;cut_support=support & cuts
        observations=[];matched=[];partial=[];unavailable=[]
        for net,queries in by_net.items():
            regions={}
            for symbol in required:
                q=queries.get(symbol)
                if symbol in missing or q is None or q['query_status'] not in ('OBSERVED','EMPTY_NATIVE_QUERY'):
                    unavailable.append({'net_id':net,'symbol':symbol,'status':None if q is None else q['query_status']});continue
                regions[symbol]=cached[(net,symbol)]
            metal=regions.get('metal1_con')
            overlap=0 if metal is None else (support & metal).area()
            if overlap>0:
                matched.append(net)
                if (support-metal).area()>0:partial.append(net)
            common=cut_support
            for symbol in required:
                if symbol not in regions:common=union([]);break
                common=common & regions[symbol]
            observations.append({'net_id':net,'source_guard_metal_overlap_dbu2':overlap,
                'source_guard_support_covered':metal is not None and support.area()>0 and (support-metal).area()==0,
                'same_net_guard_contact_tap_well_overlap_dbu2':common.area(),
                'source_region_ids':[q['id'] for q in queries.values()],
                'body_path_verified':False})
        status=('SOURCE_PIN_GUARD_INTERSECTION_UNAVAILABLE' if support.area()==0 else
            'SOURCE_BOUND_NATIVE_LAYERS_UNAVAILABLE' if missing else
            'AMBIGUOUS_MULTIPLE_NATIVE_NETS' if len(matched)>1 else
            'NATIVE_QUERY_PARTIALLY_UNAVAILABLE' if unavailable else
            'SOURCE_GUARD_NATIVE_SUPPORT_UNAVAILABLE' if not matched else
            'PARTIAL_SOURCE_GUARD_SUPPORT' if partial else 'SOURCE_GUARD_ON_ONE_SAVED_NET')
        result.append({'terminal_id':pin['id'],'source_device_id':did,'status':status,
            'source_pin_polygon_dbu':pin_poly,'source_pin_shape_ids':[s['id'] for s in pin_shapes],
            'source_guard_shape_ids':[s['id'] for s in drawing],'source_contact_shape_ids':[s['id'] for s in contacts],
            'source_pin_area_dbu2':pin_region.area(),'source_pin_guard_overlap_dbu2':support.area(),
            'source_pin_guard_contact_overlap_dbu2':cut_support.area(),'net_ids':matched,
            'net_region_observations':observations,'unavailable_queries':unavailable,'unavailable_layers':missing,
            'database_id':saved['database_id'],'dbu_um':dbu,'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL',
            'native_domain_id':None,'physical_open_inferred':False,'body_access_verified':False,
            'physical_qualified':False,'scope':'Exact source pin/guard and same-net geometric overlap only; no enclosure, body-domain or external return proof'})
    return result


def inspect_component(job_dir, geometry_root, audit, *, component_id, profile_semantics=False,body_pin_regions=False):
    """Reopen saved layout-side DB and observe original master-local anchors."""
    root=Path(job_dir).resolve(strict=True);source=Path(geometry_root).resolve(strict=True)
    request=yaml_io.read_yaml(database._bounded(root/'request.yaml',database.MAX_JSON_BYTES))
    extraction_request.validate_staged(request,root)
    if type(profile_semantics) is not bool or type(body_pin_regions) is not bool:
        raise ValueError('Explicit readback semantics switches required')
    profile=_admitted_profile(root,request) if profile_semantics or body_pin_regions else None
    receipt=yaml_io.read_yaml(database._bounded(root/'execution.yaml',database.MAX_JSON_BYTES))
    tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY)
            or receipt.get('status')!='COLLECTED' or receipt.get('process_release')!='owned context closed'
            or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
            or tree.get('scope')!='windows_job_including_descendants'
            or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Completed released native attempt required for readback')
    if request['component_id']!=component_id or request['context']['mode']!='component_local_with_parent_obligations':
        raise ValueError('Exact unchanged component-local request required')
    geometry=json.loads(database._bounded(source/'process-geometry.json',database.MAX_JSON_BYTES).read_text())
    instances=[i for i in audit['instances'] if i['component_id']==component_id]
    if len(instances)!=1:raise ValueError('One original finding component required')
    instance=instances[0];mid=instance['master_id'];master=geometry['masters'][mid]
    if (master['source_component_id']!=component_id or instance['source_component_id']!=component_id
            or instance['rotation_deg']!=0 or instance['scale']!=1
            or audit['masters'][mid]['coordinate_frame']!='master_local_xy_um; source_relative_z_m'
            or request['geometry_artifact_id']!=audit['artifact_id']
            or any(request['source_binding'][k]!=audit[k] for k in ('design_id','architecture'))
            or request['source_revision_id']!=audit['design_revision_id']
            or any(geometry[k]!=audit[k] for k in ('design_id','design_revision_id','architecture'))):
        raise ValueError('Historical finding/source/master binding mismatch')
    original=Path(request['inputs']['layout']['source_path']).resolve(strict=True)
    if (_scene_source_path(master['scene']['source']['path'])!=original
            or master['scene']['source']['top_cell']!=request['top_cell']):
        raise ValueError('Finding master and actual extraction source differ')
    projection=json.loads(database._bounded(source/'geometry-projection.json',database.MAX_JSON_BYTES).read_text())
    if projection['artifact_id']!=request['geometry_artifact_id']:
        raise ValueError('Retained projection artifact differs from native source')
    geometry_check=extraction_request.verify_master_geometry(source,projection,mid)
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text())
    if raw.get('schema')!='metahz.rfic-native-device-extraction/2' or any(raw.get(k)!=request[k] for k in database.IDENTITY):
        raise ValueError('Raw observation does not bind this extraction request')
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Only flat native query scope is reviewed')
    bindings=database.source_layer_bindings(request,raw)
    import pya
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    dbid=request['attempt_id']+'.saved_readback'
    saved=database.inventory(native,database_id=dbid,top_cell=request['top_cell'],dbu_um=request['dbu_um'],
        source_bindings=bindings,rule_locators=database.connection_rule_locators(root/'native/deck'),
        families=None if profile is None else profile['families'])
    escape_terminals=sum((escape_landing_terminals(master['manifest'],master['scene'],
        dbu_um=request['dbu_um'],kind=kind) for kind in ('gate','body')),[])
    terminals=master['manifest']['terminals']+escape_terminals
    if len(terminals)>256 or len({t['id'] for t in terminals})!=len(terminals):raise ValueError('Bounded unique source pins required')
    if any(not t['id'].startswith(component_id+'.') or not t['device_id'].startswith(component_id+'.') for t in terminals):
        raise ValueError('Source terminal belongs to another master')
    regions=[];unavailable=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
    port_plan={} if profile is None else inductor_port_plan(master['manifest'],bindings,saved['layers'],
        root/'native/deck',families=profile['families'])
    symbols=sorted({METALS[t['layer']] for t in terminals if t['layer'] in METALS}
        | {s for p in port_plan.values() for s in p['symbols']})
    for symbol in symbols:
        if symbol not in bindings or sum(r['name']==symbol for r in saved['layers'])!=1:
            unavailable.append({'symbol':symbol,'reason':'SOURCE_BOUND_PERSISTED_LAYER_UNAVAILABLE'});continue
        try:layer=_read(native,'polygons_by_name',symbol)
        except Exception as error:
            unavailable.append({'symbol':symbol,'reason':'QUERY_ERROR',
                'error':{'type':type(error).__name__,'message':str(error)}});continue
        if layer is None:
            unavailable.append({'symbol':symbol,'reason':'QUERY_UNAVAILABLE'});continue
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Non-root circuit queries are not supported')
            for net in _read(circuit,'each_net'):
                nid=f'saved.c{ci}.n{_read(net,"cluster_id")}'
                try:shapes=_read(native,'shapes_of_net',net,layer,False)
                except Exception as error:
                    unavailable.append({'symbol':symbol,'net_id':nid,'reason':'QUERY_ERROR',
                        'error':{'type':type(error).__name__,'message':str(error)}});continue
                if shapes is None:
                    unavailable.append({'symbol':symbol,'net_id':nid,'reason':'QUERY_UNAVAILABLE'});continue
                polygons=database._region_polygons(shapes,budget)
                if polygons:regions.append({'id':f'contact_region_{len(regions)}','database_id':dbid,
                    'net_id':nid,'native_layer_symbol':symbol,'source_binding':deepcopy(bindings[symbol]),
                    'circuit_name':request['top_cell'],'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL',
                    'dbu_um':request['dbu_um'],'polygons':polygons,'native_domain_id':None})
    observations=[]
    for terminal in terminals:
        plan=port_plan.get(terminal['id'])
        if plan is None:row=observe_anchor(terminal,regions,dbu_um=request['dbu_um'])
        else:
            row=observe_inductor_port(terminal,regions,plan,dbu_um=request['dbu_um'],unavailable=unavailable)
        if 'source_geometry_binding' in terminal:
            row.update(source_geometry_binding=deepcopy(terminal['source_geometry_binding']),
                intended_net=terminal['intended_net'],physical_open_inferred=False)
            for key in ('original_gate_terminal_id','original_body_terminal_id'):
                if key in terminal:row[key]=terminal[key]
            if any(u['symbol']=='metal2_con' for u in unavailable):
                row['status']='ESCAPE_LANDING_QUERY_UNAVAILABLE'
        observations.append(row)
    return {'component_id':component_id,'request_binding':{k:request[k] for k in database.IDENTITY},
        'source_database':str(root/'native/result.l2n'),'source_master':str(original),
        'source_geometry_check':geometry_check,'source_frame':'MASTER_LOCAL_XY_UM',
        'saved_inventory':saved,'replay_comparison':database.compare(raw,saved),
        'raw_diagnostics':deepcopy(raw.get('diagnostics',[])),
        'profile_semantics':profile_semantics,
        'mos_tie_region_observations':mos_tie_region_observations(master['manifest'],master['scene'],saved,bindings)
            if body_pin_regions else [],
        'contact_regions':regions,'terminal_observations':observations,'unavailable_layers':unavailable,
        'scope':'Point contact observations only; not terminal-to-device mapping, full pin coverage or qualified LVS',
        'physical_qualified':False}


def _scene_source_path(value):
    """Match layout._source_path's repository-relative contract, never the job cwd."""
    path=Path(value)
    if path.is_absolute():return path.resolve(strict=True)
    repo=Path(__file__).resolve().parents[3]
    result=(repo/path).resolve(strict=True)
    if not result.is_relative_to(repo):raise ValueError('Scene source escapes repository root')
    return result


def reconcile(audit, observations, *, source_ref):
    result=finding_reconciliation.from_routing_audit(audit,source_ref=source_ref)
    by_component={row['component_id']:row for row in observations}
    if len(by_component)!=len(observations):raise ValueError('Duplicate component observations')
    for row in observations:
        binding=row['request_binding']
        if (binding['component_id']!=row['component_id'] or binding['geometry_artifact_id']!=audit['artifact_id']
                or binding['source_revision_id']!=audit['design_revision_id']):
            raise ValueError('Native component observation differs from original finding revision')
    result['current_extraction']={'status':'OBSERVED_COMPONENT_LOCAL_ONLY' if observations else 'NOT_EXECUTED',
        'result_refs':[row['source_database'] for row in observations],
        'physical_qualified':False,'lvs_qualified':False}
    for finding in result['findings']:
        component=by_component.get(finding['component_id'])
        lookup={} if component is None else {t['terminal_id']:t for t in component['terminal_observations']}
        if component is not None and len(lookup)!=len(component['terminal_observations']):
            raise ValueError('Duplicate source terminal observations')
        contacts=[lookup.get(t) for t in finding['source_terminal_ids']]
        observed=[c for c in contacts if c is not None]
        missing=[tid for tid,c in zip(finding['source_terminal_ids'],contacts) if c is None]
        if component is None:reason='COMPONENT_NATIVE_OBSERVATION_UNAVAILABLE'
        elif missing:reason='SOURCE_METAL_PIN_GEOMETRY_UNAVAILABLE; BODY_REGION_AND_ACCESS_NOT_INFERRED'
        elif any(c['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' for c in observed):reason='INCOMPLETE_OR_AMBIGUOUS_STRICT_INTERIOR_SUPPORT'
        else:reason=('ANCHORS_ON_DISTINCT_SAVED_NETS' if len({c['net_ids'][0] for c in observed})>1 else
                     'ANCHORS_ON_ONE_SAVED_NET; SOURCE_DEVICE_CORRESPONDENCE_AND_LVS_NOT_ESTABLISHED')
        finding['native_observation']={'reason':reason,'terminal_observations':deepcopy(observed),
            'missing_source_terminal_ids':missing,'finding_closed':False,'physical_qualified':False}
    return {'schema':SCHEMA,'baseline':result,'components':observations,
        'original_populations_preserved':True,'population_overlap':'unknown',
        'unique_physical_defect_count':None,'closed_finding_count':0,
        'body_access_verified':False,'physical_qualified':False}


def assess_phase_component(observation, manifest):
    """Assess source occurrence anchors against saved-stage native finger nets.

    Pure postprocessing, not a substitute for inspect_component's source/receipt
    checks. S/D symmetry is intentional; body/tap connectivity is not inferred.
    Raw rfnmos and saved sg13_lv_nmos identities are never silently equated.
    """
    component=observation['component_id'];binding=observation['request_binding']
    if (manifest['component_id']!=component or binding['component_id']!=component
            or manifest['design_revision_id']!=binding['source_revision_id']):
        raise ValueError('Phase assessment source revision/component mismatch')
    devices=manifest['devices'];resistors=manifest['gate_resistors']
    if len(devices)!=8 or len(resistors)!=8:
        raise ValueError('This assessment requires the complete eight-switch phase source')
    def keyed(rows,key):
        result={row[key]:row for row in rows}
        if len(result)!=len(rows):raise ValueError('Duplicate assessment identity')
        return result
    source=keyed(devices,'id');gates=keyed(resistors,'id')
    contacts=keyed(observation['terminal_observations'],'terminal_id')
    native=keyed(observation['saved_inventory']['devices'],'id')
    nets=keyed(observation['saved_inventory']['nets'],'id')
    def contact(tid):
        row=contacts.get(tid)
        if row is None:return None
        if row.get('source_device_id')!=tid.rsplit('.',1)[0]:
            raise ValueError('Contact belongs to another source occurrence')
        if row['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(row['net_ids'])!=1:return None
        net=row['net_ids'][0]
        if net not in nets:raise ValueError('Contact references absent saved net')
        return net
    def micron(value):
        if not isinstance(value,str) or not value.endswith('u'):
            raise ValueError('Reviewed source dimensions require explicit micrometre suffix')
        result=Fraction(value[:-1])
        if result<=0:raise ValueError('Positive source dimension required')
        return result
    fingers={}
    for did,device in native.items():
        if device['family']!='sg13_lv_nmos':continue
        terms=keyed(device['terminals'],'role');params=keyed(device['parameters'],'name')
        if not {'G','D','S','B'}<=set(terms):raise ValueError('Saved MOS terminal inventory incomplete')
        if any(t['net_id'] is not None and t['net_id'] not in nets for t in terms.values()):
            raise ValueError('Saved device references absent net')
        fingers[did]=(terms,params)
    rows=[];used={};gate_rows=[]
    for sid,device in source.items():
        if sid!=component+'.'+device['name']:raise ValueError('Source occurrence identity mismatch')
        p=device['parameters'];ng=p['ng'];width=micron(p['ws']);length=micron(p['l'])
        if (type(ng) is not int or ng not in (2,8) or width!=5 or length!=Fraction(13,100)
                or micron(p['w'])!=ng*width or p['model']!='sg13_lv_nmos' or type(p['rfmode']) is not int or p['rfmode']!=1):
            raise ValueError('Source differs from reviewed exact phase finger contract')
        anchors={role:contact(sid+'.'+role) for role in ('G','D','S')}
        supported=all(anchors.values());distinct=supported and len(set(anchors.values()))==3
        matches=[];bad_parameters=[]
        if distinct:
            for did,(terms,params) in fingers.items():
                if (terms['G']['net_id']!=anchors['G'] or
                        {terms['D']['net_id'],terms['S']['net_id']}!={anchors['D'],anchors['S']}):continue
                matches.append(did);used.setdefault(did,[]).append(sid)
                for name,expected in [('W',width),('L',length),('rfmode',Fraction(1))]:
                    value=params.get(name)
                    if (value is None or type(value['value']) not in (int,float)
                            or not math.isfinite(value['value']) or Fraction(str(value['value']))!=expected
                            or (name in ('W','L') and value['unit']!='um')):
                        bad_parameters.append({'device_id':did,'parameter':name})
        status=('INCOMPLETE_ANCHOR_SUPPORT' if not supported else 'SHORTED_SOURCE_ROLES' if not distinct
            else 'FINGER_PARTITION_OR_COUNT_MISMATCH' if len(matches)!=ng else
            'FINGER_PARAMETER_MISMATCH' if bad_parameters else 'MATCHED_SAVED_FINGER_GROUP')
        rows.append({'source_occurrence_id':sid,'expected_finger_count':ng,'width_per_finger_um':float(width),
            'length_um':float(length),'anchor_net_ids':anchors,'saved_device_ids':matches,
            'source_terminal_observations':[deepcopy(contacts.get(sid+'.'+r)) for r in ('G','D','S')],
            'parameter_mismatches':bad_parameters,'status':status,'body_access_verified':False})
        rid=sid+'_gate';resistor=gates.get(rid)
        if resistor is None or resistor['terminal_nets']['MINUS0']!=device['terminal_nets']['G']:
            raise ValueError('Gate resistor source intent differs from source MOS gate')
        endpoint=contact(rid+'.MINUS0');gate=anchors['G']
        gate_rows.append({'source_occurrence_id':sid,'resistor_occurrence_id':rid,
            'intended_net':device['terminal_nets']['G'],'gate_terminal_id':sid+'.G',
            'resistor_terminal_id':rid+'.MINUS0','gate_native_net_id':gate,'resistor_native_net_id':endpoint,
            'gate_observation':deepcopy(contacts.get(sid+'.G')),
            'resistor_observation':deepcopy(contacts.get(rid+'.MINUS0')),
            'status':'INCOMPLETE_ANCHOR_SUPPORT' if gate is None or endpoint is None else
                'SAME_SAVED_NATIVE_NET' if gate==endpoint else 'DISTINCT_SAVED_NATIVE_NETS'})
    reused={did:sids for did,sids in used.items() if len(sids)>1}
    unmatched=sorted(set(fingers)-set(used))
    unexpected=[did for did,d in native.items() if d['family'] not in ('sg13_lv_nmos','rhigh')]
    all_groups=(all(r['status']=='MATCHED_SAVED_FINGER_GROUP' for r in rows)
        and not reused and not unmatched and not unexpected)
    escape_rows=[];escape_records=manifest.get('gate_escapes',{}).get('records',[])
    if len(escape_records)>8 or len({r['terminal_id'] for r in escape_records})!=len(escape_records):
        raise ValueError('Bounded unique gate escape records required')
    for record in escape_records:
        if record['status']=='blocked':continue
        if record['status']!='generated_gate_to_metal2_escape':raise ValueError('Unknown escape status')
        tid=record['terminal_id'];landing=record['landing'];lid=landing['id'];row=contacts.get(lid)
        device=source.get(tid.rsplit('.',1)[0])
        if (device is None or tid!=device['id']+'.G' or landing['intended_net']!=device['terminal_nets']['G']):
            raise ValueError('Escape assessment differs from original gate intent')
        admitted=row is not None and row.get('source_geometry_binding',{}).get('comparison')=='exact_integer_dbu_polygon'
        if admitted and (row.get('original_gate_terminal_id')!=tid or row.get('intended_net')!=landing['intended_net']):
            raise ValueError('Escape observation source binding differs')
        gate_net=contact(tid);landing_net=contact(lid) if admitted else None
        escape_rows.append({'gate_terminal_id':tid,'landing_terminal_id':lid,
            'gate_native_net_id':gate_net,'landing_native_net_id':landing_net,
            'landing_observation':deepcopy(row),'status':'INCOMPLETE_ANCHOR_SUPPORT'
                if gate_net is None or landing_net is None else 'SAME_SAVED_NATIVE_NET'
                if gate_net==landing_net else 'DISTINCT_SAVED_NATIVE_NETS',
            'full_gate_route_verified':False,'body_access_verified':False,'physical_qualified':False})
    body_rows=[];body_records=manifest.get('body_escapes',{}).get('records',[])
    if len(body_records)>8 or len({r['terminal_id'] for r in body_records})!=len(body_records):
        raise ValueError('Bounded unique body escape records required')
    guards=keyed(observation.get('mos_tie_region_observations',[]),'terminal_id')
    for record in body_records:
        if record['status']=='blocked':continue
        if record['status']!='generated_body_to_metal2_escape':raise ValueError('Unknown body escape status')
        tid=record['terminal_id'];landing=record['landing'];lid=landing['id'];row=contacts.get(lid)
        sid=tid.rsplit('.',1)[0];device=source.get(sid)
        if (device is None or tid!=sid+'.TIE' or device['terminal_nets'].get('TIE')!='SUBSTRATE'
                or record['intended_net']!='SUBSTRATE' or landing['intended_net']!='SUBSTRATE'):
            raise ValueError('Body escape assessment differs from original explicit body intent')
        admitted=row is not None and row.get('source_geometry_binding',{}).get('comparison')=='exact_integer_dbu_polygon'
        if admitted and (row.get('original_body_terminal_id')!=tid or row.get('intended_net')!='SUBSTRATE'):
            raise ValueError('Body escape observation source binding differs')
        guard=guards.get(tid);guard_net=None
        if guard is not None:
            if guard.get('source_device_id')!=sid:raise ValueError('Body guard belongs to another source occurrence')
            support=[r for r in guard.get('net_region_observations',[]) if r['net_id'] in guard['net_ids']]
            if (guard['status']=='SOURCE_GUARD_ON_ONE_SAVED_NET' and len(guard['net_ids'])==1
                    and len(support)==1 and support[0]['net_id']==guard['net_ids'][0]
                    and support[0]['source_guard_support_covered'] is True):
                guard_net=guard['net_ids'][0]
                if guard_net not in nets:raise ValueError('Body guard references absent saved net')
        landing_net=contact(lid) if admitted else None
        body_rows.append({'body_terminal_id':tid,'landing_terminal_id':lid,
            'source_guard_native_net_id':guard_net,'landing_native_net_id':landing_net,
            'source_guard_observation':deepcopy(guard),'landing_observation':deepcopy(row),
            'status':'INCOMPLETE_SOURCE_GUARD_OR_LANDING_SUPPORT' if guard_net is None or landing_net is None
                else 'SAME_SAVED_NATIVE_NET' if guard_net==landing_net else 'DISTINCT_SAVED_NATIVE_NETS',
            'native_domain_id':None,'parent_return_verified':False,'body_access_verified':False,
            'physical_qualified':False})
    return {'schema':'metahz.rfic-phase-native-assessment/1','component_id':component,
        'request_binding':deepcopy(binding),'source_database':observation.get('source_database'),
        'source_geometry_check':deepcopy(observation.get('source_geometry_check')),
        'finger_groups':rows,'reused_native_fingers':reused,'unmatched_native_fingers':unmatched,
        'unexpected_native_devices':unexpected,'parallel_finger_grouping_verified':all_groups,
        'gate_resistor_connections':gate_rows,
        'gate_resistor_anchor_connections_verified':all(r['status']=='SAME_SAVED_NATIVE_NET' for r in gate_rows),
        'gate_escape_connections':escape_rows,
        'gate_escape_anchor_connections_verified':bool(escape_rows) and len(escape_rows)==len(escape_records)
            and all(r['status']=='SAME_SAVED_NATIVE_NET' for r in escape_rows),
        'body_escape_connections':body_rows,
        'body_escape_guard_connections_verified':bool(body_rows) and len(body_rows)==len(body_records)
            and all(r['status']=='SAME_SAVED_NATIVE_NET' for r in body_rows),
        'raw_saved_replay':deepcopy(observation.get('replay_comparison')),
        'native_stage':'saved_database_after_RF_alias_mapping',
        'raw_stage':'raw_device_capture_before_RF_alias_mapping; raw identities retained separately',
        'historical_findings':{'original_open_count':19,'original_missing_body_access_count':10,
            'population_overlap':'unknown','closed_finding_count':0,'not_used_as_current_candidate_audit':True},
        'body_access_verified':False,'lvs_qualified':False,'physical_qualified':False,
        'limitations':['Strict source-anchor net association and exact finger grouping only; no full pin-area coverage.',
            'Gate endpoint equality does not establish resistor body access or complete circuit LVS.',
            'No MOS bulk-to-tap proof, DRC, parasitic extraction or physical RF qualification.']}


def inspect_phase_candidate(job_dir, geometry_root, *, component_id='pc_ch_00',body_pin_regions=False):
    """Owned software-worker readback with a fresh audit of this exact candidate."""
    from . import process_routing
    root=Path(job_dir).resolve(strict=True);source=Path(geometry_root).resolve(strict=True)
    request=yaml_io.read_yaml(database._bounded(root/'request.yaml',database.MAX_JSON_BYTES))
    geometry=json.loads(database._bounded(source/'process-geometry.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    audit=process_routing.audit_candidate(geometry,artifact_id=request['geometry_artifact_id'])
    observation=inspect_component(root,source,audit,component_id=component_id,body_pin_regions=body_pin_regions)
    instance=next(row for row in audit['instances'] if row['component_id']==component_id)
    manifest=geometry['masters'][instance['master_id']]['manifest']
    return {'current_candidate_audit':audit,'observation':observation,
        'assessment':assess_phase_component(observation,manifest)}
