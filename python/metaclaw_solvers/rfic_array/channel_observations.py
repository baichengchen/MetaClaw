"""Read the actual placed-parent native database; never infer completed routing.

Invoke through the existing owned software campaign. Original local masks are
translated once into the verified parent frame. Native observations retain their
actual parent database identity; component views are explicitly derived slices.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from metaclaw_core import yaml_io
from . import channel_layout,extraction_database as database,extraction_request
from . import extraction_reconciliation as reconciliation
from .extraction_queries import _read

SCHEMA='metahz.rfic-parent-native-observations/1'


def placed_source(row,*,native_dbu_um=None):
    """Translate grid-bound masks and unsnapped observation points separately."""
    scene=deepcopy(row['master']['scene']);manifest=deepcopy(row['master']['manifest'])
    entry=row['entry'];cid=entry['component_id']
    if (entry['rotation_deg']!=0 or entry['scale']!=1 or entry.get('mirror',False) is not False
            or manifest['component_id']!=cid or row['master']['source_component_id']!=cid):
        raise ValueError('Reviewed unchanged local occurrence and translation required')
    if scene.get('parent_transform_applied') is not None:raise ValueError('Source placement was already applied')
    dbu=scene['source']['precision_m']*1e6
    shift=[channel_layout._units(v,dbu) for v in entry['translation_um']]
    def point(p):
        if len(p)!=2:raise ValueError('Exact source XY point required')
        return [round((channel_layout._units(v,dbu)+shift[i])*dbu,12) for i,v in enumerate(p)]
    def observation_point(p,*,units_per_um=1):
        if len(p)!=2:raise ValueError('Finite observation XY point required')
        # A legal pin with an odd number of DBU across its extent has a
        # half-grid centroid. This is a query location, never a mask vertex.
        # Preserve its rational location; neither source nor native grid may
        # round an observation into/out of a contact polygon or hole.
        return [float((reconciliation._fraction(v)/units_per_um
            + shift[i]*reconciliation._fraction(dbu))*units_per_um) for i,v in enumerate(p)]
    extras=[]
    for kind in ('gate','body'):
        extras+=reconciliation.escape_landing_terminals(manifest,scene,
            dbu_um=dbu if native_dbu_um is None else native_dbu_um,kind=kind)
    for terminal in manifest['terminals']+extras:
        terminal['source_local_polygon_um']=deepcopy(terminal['polygon_um'])
        terminal['polygon_um']=[point(p) for p in terminal['polygon_um']]
        if 'anchor_um' in terminal:
            terminal['source_local_anchor_um']=deepcopy(terminal['anchor_um'])
            terminal['anchor_um']=observation_point(terminal['anchor_um'])
        if 'position_m' in terminal:
            terminal['position_m']=observation_point(terminal['position_m'][:2],units_per_um=reconciliation._fraction(1e-6))+terminal['position_m'][2:]
        if 'position_3d_m' in terminal:
            terminal['position_3d_m']=observation_point(terminal['position_3d_m'][:2],units_per_um=reconciliation._fraction(1e-6))+terminal['position_3d_m'][2:]
    for shape in scene['flattened_shapes']:
        shape['outer_um']=[point(p) for p in shape['outer_um']]
        shape['holes_um']=[[point(p) for p in ring] for ring in shape.get('holes_um',[])]
    transform={'component_id':cid,'translation_dbu':shift,'source_dbu_um':dbu,
        'rotation_deg':0,'mirror':False,'application_count':1,
        'mask_translation':'integer_source_dbu','observation_points':'unsnapped_rational_translation',
        'source_frame':'MASTER_LOCAL_XY_UM','observed_frame':'CANONICAL_PARENT_XY_UM'}
    scene['parent_transform_applied']=transform
    return manifest,scene,extras,transform


def body_relations(saved):
    """Group actual recognized body roles by observed net, without domain aliases."""
    nets={row['id'] for row in saved['nets']};groups={};unbound=[]
    for device in saved['devices']:
        plan=database.BODY_PLANS.get(device['family'])
        if plan is None:continue
        terms=[t for t in device['terminals'] if t['role']==plan['role']]
        if len(terms)!=1:raise ValueError('Unique actual class body terminal required')
        nid=terms[0]['net_id'];row={'device_id':device['id'],'family':device['family'],'body_role':plan['role']}
        if nid is None:unbound.append(row);continue
        if nid not in nets:raise ValueError('Body terminal references an absent parent native net')
        groups.setdefault(nid,[]).append(row)
    queries=saved.get('body_net_regions',[])
    return {'groups':[{'native_net_id':nid,'body_terminals':rows,
            'pwell_observations':[deepcopy(q) for q in queries if q['native_net_id']==nid and q['symbol']=='pwell'],
            'native_domain_id':None,'hard_ground_path_verified':False,'body_access_verified':False}
        for nid,rows in sorted(groups.items())],
        'unbound_body_terminals':unbound,'native_domain_identity':'UNAVAILABLE',
        'same_net_meaning':'Recognized body terminals share this actual extracted net in the selected parent context only',
        'finite_substrate_impedance':None,'physical_qualified':False}


def _regions(native,saved,bindings,symbols):
    regions=[];unavailable=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
    for symbol in sorted(symbols):
        if symbol not in bindings or sum(r['name']==symbol for r in saved['layers'])!=1:
            unavailable.append({'symbol':symbol,'reason':'SOURCE_BOUND_PERSISTED_LAYER_UNAVAILABLE'});continue
        try:layer=_read(native,'polygons_by_name',symbol)
        except Exception as error:
            unavailable.append({'symbol':symbol,'reason':'QUERY_ERROR','error':str(error)});continue
        if layer is None:
            unavailable.append({'symbol':symbol,'reason':'QUERY_UNAVAILABLE'});continue
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=saved['top_cell']:raise ValueError('Only actual flat parent queries are supported')
            for net in _read(circuit,'each_net'):
                nid=f'saved.c{ci}.n{_read(net,"cluster_id")}'
                try:shapes=_read(native,'shapes_of_net',net,layer,False)
                except Exception as error:
                    unavailable.append({'symbol':symbol,'net_id':nid,'reason':'QUERY_ERROR','error':str(error)});continue
                if shapes is None:
                    unavailable.append({'symbol':symbol,'net_id':nid,'reason':'QUERY_UNAVAILABLE'});continue
                polygons=database._region_polygons(shapes,budget)
                if polygons:regions.append({'id':f'parent_contact_region_{len(regions)}','database_id':saved['database_id'],
                    'net_id':nid,'native_layer_symbol':symbol,'source_binding':deepcopy(bindings[symbol]),
                    'circuit_name':saved['top_cell'],'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL',
                    'dbu_um':saved['dbu_um'],'polygons':polygons,'native_domain_id':None})
    return regions,unavailable


def inspect_parent(job_dir,parent_root):
    """Source/receipt-bound native readback of the current actual two-component parent."""
    import pya
    root=Path(job_dir).resolve(strict=True);parent_root=Path(parent_root).resolve(strict=True)
    report,rows=channel_layout.verify(parent_root)
    if set(rows)!={'pa_ch_00','pc_ch_00'}:raise ValueError('Current reviewed parent population is channel00')
    request=yaml_io.read_yaml(database._bounded(root/'request.yaml',database.MAX_JSON_BYTES))
    extraction_request.validate_staged(request,root)
    if (request['component_id']!='ch_00' or request['geometry_artifact_id']!=report['artifact_id']
            or request['source_binding']!=report['source_binding'] or request['top_cell']!=report['top_cell']
            or Path(request['inputs']['layout']['source_path']).resolve(strict=True)!=(parent_root/report['path']).resolve()
            or request['context']['source_occurrences']!=report['occurrences']
            or request['context']['parent_obligations']!=report['parent_obligations']
            or request['context']['mode']!='component_local_with_parent_obligations'):
        raise ValueError('Native parent/source occurrence binding differs')
    receipt=yaml_io.read_yaml(database._bounded(root/'execution.yaml',database.MAX_JSON_BYTES));tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY)
            or receipt.get('status')!='COLLECTED' or receipt.get('process_release')!='owned context closed'
            or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
            or tree.get('scope')!='windows_job_including_descendants'
            or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Completed and actually released native parent attempt required')
    profile=reconciliation._admitted_profile(root,request)
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text())
    if (raw.get('schema')!='metahz.rfic-native-device-extraction/2' or any(raw.get(k)!=request[k] for k in database.IDENTITY)
            or raw['observation_scope']['run_mode']!='flat'):
        raise ValueError('Exact raw flat parent observation required')
    bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],
        dbu_um=request['dbu_um'],source_bindings=bindings,rule_locators=database.connection_rule_locators(root/'native/deck'),
        families=profile['families'])
    views={cid:placed_source(row,native_dbu_um=request['dbu_um']) for cid,row in rows.items()};plans={};symbols=set()
    for cid,(manifest,scene,extras,transform) in views.items():
        plan=reconciliation.inductor_port_plan(manifest,bindings,saved['layers'],root/'native/deck',families=profile['families'])
        plans.update(plan)
        symbols.update(reconciliation.METALS[t['layer']] for t in manifest['terminals']+extras if t['layer'] in reconciliation.METALS)
        symbols.update(symbol for item in plan.values() for symbol in item['symbols'])
    regions,unavailable=_regions(native,saved,bindings,symbols);components={}
    for cid,(manifest,scene,extras,transform) in views.items():
        contacts=[]
        for terminal in manifest['terminals']+extras:
            plan=plans.get(terminal['id'])
            if plan is None:observed=reconciliation.observe_anchor(terminal,regions,dbu_um=request['dbu_um'])
            else:observed=reconciliation.observe_inductor_port(terminal,regions,plan,dbu_um=request['dbu_um'],unavailable=unavailable)
            observed.update(source_frame='CANONICAL_PARENT_XY_UM',placement_applied=True,
                source_local_anchor_um=deepcopy(terminal.get('source_local_anchor_um')),parent_transform=deepcopy(transform))
            if 'source_geometry_binding' in terminal:
                observed.update(source_geometry_binding=deepcopy(terminal['source_geometry_binding']),
                    intended_net=terminal['intended_net'],physical_open_inferred=False)
                for key in ('original_gate_terminal_id','original_body_terminal_id'):
                    if key in terminal:observed[key]=terminal[key]
            if any(u['symbol']==observed.get('native_layer_symbol') for u in unavailable):
                observed['status']='PARENT_NATIVE_QUERY_PARTIALLY_UNAVAILABLE'
            contacts.append(observed)
        guards=reconciliation.mos_tie_region_observations(manifest,scene,saved,bindings) if cid=='pc_ch_00' else []
        components[cid]={'source_occurrence':next(deepcopy(o) for o in report['occurrences'] if o['component_id']==cid),
            'parent_transform':transform,'terminal_observations':contacts,'mos_tie_region_observations':guards,
            'body_access_verified':False,'physical_qualified':False}
    phase=components['pc_ch_00'];manifest=views['pc_ch_00'][0]
    # The pure component assessor receives a declared source-occurrence slice,
    # not a fabricated native request with its component identity overwritten.
    subset={**saved,'devices':[d for d in saved['devices'] if d['family'] in ('sg13_lv_nmos','rhigh')]}
    assessed=reconciliation.assess_phase_component({'component_id':'pc_ch_00',
        'request_binding':{'component_id':'pc_ch_00','source_revision_id':request['source_revision_id']},
        'terminal_observations':phase['terminal_observations'],'mos_tie_region_observations':phase['mos_tie_region_observations'],
        'saved_inventory':subset,'source_database':str(root/'native/result.l2n')},manifest)
    assessed['source_occurrence_binding']=assessed.pop('request_binding')
    assessed['parent_request_binding']={k:request[k] for k in database.IDENTITY}
    assessed['native_population_selection']='All saved MOS/rhigh for source-anchored phase grouping; complete parent inventory retained separately'
    return {'schema':SCHEMA,'request_binding':{k:request[k] for k in database.IDENTITY},
        'source_parent':str(parent_root),'source_database':str(root/'native/result.l2n'),
        'parent_layout':report,'saved_inventory':saved,'raw_diagnostics':deepcopy(raw.get('diagnostics',[])),
        'raw_family_counts':dict(Counter(d['family'] for d in raw['devices'])),
        'saved_family_counts':dict(Counter(d['family'] for d in saved['devices'])),
        'saved_device_count':len(saved['devices']),'raw_saved_replay':database.compare(raw,saved),
        'components':components,'phase_assessment':assessed,'body_net_relations':body_relations(saved),
        'contact_regions':regions,'unavailable_queries':unavailable,'parent_obligations':report['parent_obligations'],
        'scope':'Selected placed process parent; not full die substrate/backside/environment or hard-route closure',
        'native_domain_id':None,'body_access_verified':False,'physical_qualified':False,'rf_qualified':False}
