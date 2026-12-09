"""Process geometry import candidate for a frozen canonical RF design revision.

Actual PCells are never scaled into educational placeholders. This adapter
retains native layer coordinates, source identities, missing routes, and fit
failures. A core-owned explicit import transaction must admit this candidate.
"""
from __future__ import annotations
from copy import deepcopy
import importlib
import json
from pathlib import Path
from metaclaw_core import rfdesign,yaml_io
from metaclaw_solvers.rfic_amplifier import layout
from . import component_mapping,physical_components,phase_cell,records,technology,process_stack,process_terminals

SCHEMA='metahz.rfic-array-process-geometry/1'
VARIANT='ihp_sg13g2_process_candidate'
MAX_RETAINED_GEOMETRY_BYTES=64*1024**2


def copy_master(master,source_root,destination_root,*,relative_output=None):
    """Copy immutable GDS bytes and relocate its exact source record together.

    This is provenance-preserving file preparation, not geometry evaluation.
    A scene referring to a different original file is rejected before copying.
    """
    old=Path(source_root).resolve(strict=True);new=Path(destination_root).resolve(strict=True)
    source=(old/master['gds_path']).resolve(strict=True)
    if not source.is_relative_to(old) or not source.is_file():
        raise ValueError('Master GDS escapes its declared source root')
    if Path(master['scene']['source']['path']).resolve(strict=True)!=source:
        raise ValueError('Master scene and actual GDS source differ before copying')
    relative=relative_output or master['gds_path']
    target=(new/relative).resolve()
    if not target.is_relative_to(new) or target==new:
        raise ValueError('Copied master GDS escapes its destination')
    target.parent.mkdir(parents=True,exist_ok=True)
    data=source.read_bytes()
    with target.open('xb') as stream:stream.write(data)
    if target.read_bytes()!=data:raise ValueError('Copied master GDS bytes differ')
    result=deepcopy(master)
    result['gds_path']=str(target.relative_to(new)).replace('\\','/')
    result['scene']['source']['path']=str(target)
    return result


def _amplifier(request,destination,source,stack,*,recipe_variant=None):
    """Generate the local primitive HBT plus source-sized matching PCells.

    No amplifier macro or academy GDS is imported. The primitive generator
    provides C/B/E pins; its bulk name is metadata, not a physical bn contact.
    """
    from . import amplifier_feedback_topology as feedback
    feedback.validate_variant(recipe_variant)
    feedback_recipe=feedback.recipe(source,recipe_variant) if recipe_variant else None
    import pya
    target=Path(destination);target.mkdir(parents=True,exist_ok=False)
    package=physical_components._pdk(source)
    utility=importlib.import_module(package+'.ihp.utility_functions')
    kl=pya.Layout();kl.dbu=.005
    top=kl.create_cell('array_amplifier_process')
    hbt_cell,hbt_parameters=physical_components._make_cell(kl,source,package,'npn13G2','npn13G3',
        {'Nx':10,'Ny':1,'le':'0.9u','we':'0.07u','bn':'SUBSTRATE'})
    box=hbt_cell.bbox();offset=[-box.left*kl.dbu,-box.bottom*kl.dbu]
    top.insert(pya.CellInstArray(hbt_cell.cell_index(),pya.Trans(-box.left,-box.bottom)))
    terminals=[]
    for pin in process_terminals.annotated_device_pins(kl,hbt_cell,{'C':'Metal1','B':'Metal1','E':'Metal2'},stack):
        logical={'C':('c','COLLECTOR'),'B':('b','BASE'),'E':('e','EMITTER')}[pin['terminal']]
        terminals.append(process_terminals.transform_terminal(pin,component_id=request['component_id'],device_id='npn13G3',
            offset_um=offset,circuit_binding={'device':'XQ','pin':logical[0],
            'net':logical[1],'binding_scope':'formal compact-model terminal correspondence; external circuit nets unrouted'}))
    c=request['parameters']['cq_ff']*1e-15;l=request['parameters']['lq_ph']*1e-12
    dimension=round(utility.CbCapCalc('lw',c,0,0,'cmim')/5e-9)*5e-9
    if dimension<1.14e-6:raise ValueError('CQ sizing below PDK minimum')
    estimate=utility.CbCapCalc('C',0,dimension,dimension,'cmim')
    lsize=layout.source_estimated_inductor_parameters(source,l)
    defs=[('CQ1','cmim',{'w':f'{dimension*1e6:.6f}u','l':f'{dimension*1e6:.6f}u','Calculate':'C','C':str(estimate)},c,estimate,'F'),
          ('LQ1','inductor2',lsize['parameters'],l,lsize['estimate_H'],'H')]
    # Missing internal stabilization/bias primitives are generated from the
    # same local source calculators, never copied from an amplifier macro.
    rsize=physical_components.resistor_parameters(source,5000.)
    c13dim=round(utility.CbCapCalc('lw',100e-15,0,0,'cmim')/5e-9)*5e-9
    c13estimate=utility.CbCapCalc('C',0,c13dim,c13dim,'cmim')
    defs += [('R1','rhigh',rsize['parameters'],5000.,rsize['estimated_ohm'],'ohm'),
        ('C13','cmim',{'w':f'{c13dim*1e6:.6f}u','l':f'{c13dim*1e6:.6f}u',
            'Calculate':'C','C':str(c13estimate)},100e-15,c13estimate,'F')]
    if feedback_recipe:
        defs += [(p['id'],p['generator'],p['pcell_parameters'],p['requested_value'],p['source_estimate'],p['unit'])
                 for p in feedback_recipe['parts']]
    cells=[];placements={};x=box.width()*kl.dbu+20
    for ident,kind,params,desired,estimated,unit in defs:
        cell,resolved,pins=process_terminals.generate_pcell(kl,source,package,kind,ident,params,stack)
        bbox=cell.bbox();xy=[x-bbox.left*kl.dbu,-bbox.bottom*kl.dbu]
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans(round(xy[0]/kl.dbu),round(xy[1]/kl.dbu))))
        placements[ident]=xy;x+=bbox.width()*kl.dbu+20
        for pin in pins:
            # These are intended circuit node correspondences, not claims that
            # the absent physical RCQ/RLQ/access routing already exists.
            element,bindings={
                'CQ1':('CQ',{'PLUS':('PLUS','RF_IN'),'MINUS':('MINUS','MATCH')}),
                'LQ1':('LQ',{'LA':('p','LIN'),'LB':('n','VBIAS')}),
                'R1':('R1',{'PLUS0':('1','MATCH'),'MINUS0':('2','BASE')}),
                'C13':('C13',{'PLUS':('PLUS','MATCH'),'MINUS':('MINUS','BASE')}),
                'C_FB':('C_FB',{'PLUS':('PLUS','COLLECTOR'),'MINUS':('MINUS','FB_MID')}),
                'R_FB':('R_FB',{'PLUS0':('1','FB_MID'),'MINUS0':('2','BASE')})}[ident]
            if pin['terminal'] not in bindings:raise ValueError('Unexpected actual passive terminal')
            terminal,node=bindings[pin['terminal']]
            terminals.append(process_terminals.transform_terminal(pin,component_id=request['component_id'],device_id=ident,
                offset_um=xy,circuit_binding={'device':element,'pin':terminal,'net':node,
                'binding_scope':'intended fixture interface; replace loss fixtures after extraction, never double count'}))
        cells.append({'id':request['component_id']+'.'+ident,'circuit_instance_id':ident,
            'source_generator':kind,'parameters':resolved,'desired_value':desired,'source_dimension_estimate':estimated,
            'unit':unit,'offset_um':xy,'physical_rf_qualified':False,'extracted_value':None})
    kl.write(str(target/'amplifier.gds'))
    scene=layout.import_gds(target/'amplifier.gds',layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision='ihp-array-local-pa-20261002-v5')
    scene['parameters']=request['parameters'];scene['component_id']=request['component_id']
    for shape in scene['flattened_shapes']:
        path=shape['cell_path'];device=path.endswith(':npn13G3')
        shape['ownership']='compact_model' if device else 'passive_em_pending'
        shape['external_em_included']=False # Access boundary/net partition still unvalidated.
        local_id=path.rsplit(':',1)[-1]
        allowed={'npn13G3','CQ1','LQ1','R1','C13'}|({p['id'] for p in feedback_recipe['parts']} if feedback_recipe else set())
        if local_id not in allowed:raise ValueError('Unknown locally generated primitive hierarchy')
        shape['instance_id']=request['component_id']+'.'+local_id
        shape['mapping']='source_parameter_identity_only' if device else 'generated_unrouted'
    manifest={'component_id':request['component_id'],'parameters':request['parameters'],'generator_revision':'ihp-array-local-pa-20261002-v5',
        'device':{'id':request['component_id']+'.npn13G3','model':'npn13G2','Nx':10,'Ny':1,
                  'le_m':.9e-6,'we_m':.07e-6,'parameter_identity':'locally_generated_primitive',
                  'source_generator':str(source/'ihp/npn13G2_code.py'),'pcell_parameters':hbt_parameters,
                  'offset_um':offset,'cell_name':'npn13G3','imported_macro':False,
                  'body_interface':physical_components.body_interface(source,'npn13G2'),
                  'net_correspondence':'provisional_not_lvs'},'matching_cells':cells,
        'terminals':terminals,'ports':[],
        'unresolved_terminals':[{'device_id':request['component_id']+'.npn13G3','terminal':'bn',
            'reason':'Actual source HBT cell has no uniquely annotated substrate contact; do not substitute a ground plane'},
            {'device_id':request['component_id']+'.R1','terminal':'bn','reason':'Local rhigh model has third bulk terminal; generated resistor exposes PLUS0/MINUS0 only, physical substrate tie unresolved'}],
        'unresolved_terminal_reason':'No PA input/output signal-return port is admitted before physical matching/bias/returns are connected',
        'connectivity':{'status':'incomplete','missing':['CQ/LQ routing','Full physical bias and return network',
            'Matching R/C auxiliary part routing','RF device and circuit-EM reference-plane binding']},
        'qualification':{'generated_geometry':True,'physical_rf':False,'drc':'not_run','lvs':'not_run','em':'not_extracted'}}
    if feedback_recipe:
        manifest['pa_feedback_recipe']=deepcopy(feedback_recipe)
        manifest['generator_revision']+='.'+feedback.VERSION+'.'+recipe_variant
        manifest['unresolved_terminals'].append({'device_id':request['component_id']+'.R_FB','terminal':'bn',
            'reason':'Feedback rhigh bulk has no generated physical terminal/tie; SUBSTRATE is circuit intent only'})
        manifest['connectivity']['missing'].append('Collector-base feedback branch interconnect and resistor body access')
        scene['source']['revision_id']=manifest['generator_revision']
    from .process_repair import route_pa_base_bias
    scene,manifest=route_pa_base_bias(scene,manifest,target/'amplifier.gds',stack,pdk_source=source,
        component_id=request['component_id'],design_revision_id=request['design_revision_id'],architecture=request['architecture'])
    return scene,manifest,target/'amplifier.gds'


def _intersects(a,b):
    return all(min(a[i+2],b[i+2])-max(a[i],b[i])>1e-8 for i in (0,1))


def build(project,destination,*,pdk_source,component_ids=None,phase_access_variant=None,pa_recipe_variant=None,
          phase_gate_bias_routes=False,phase_gate_escapes=False,phase_gate_metal2_routes=False,phase_gate_metal3_bridge=False,
          phase_body_variant=None,phase_body_escapes=False,phase_body_metal2_trunk=False,phase_body_metal3_bridge=False):
    """Produce an immutable import candidate; does not mutate canonical projects."""
    from .amplifier_feedback_topology import validate_variant
    validate_variant(pa_recipe_variant)
    physical_components.validate_body_repair_options(body_variant=phase_body_variant,access_variant=phase_access_variant,
        gate_metal3_bridge=phase_gate_metal3_bridge,body_escapes=phase_body_escapes,
        body_metal2_trunk=phase_body_metal2_trunk,body_metal3_bridge=phase_body_metal3_bridge)
    if phase_access_variant not in (None,'parallel_fingers_v1'):
        raise ValueError('Unknown physical device access variant')
    if phase_body_variant not in (None,physical_components.COMMON_BODY_VARIANT):
        raise ValueError('Unknown body-domain variant')
    if type(phase_gate_bias_routes) is not bool:
        raise ValueError('Explicit boolean gate route option required')
    if type(phase_gate_escapes) is not bool or phase_gate_escapes and phase_gate_bias_routes:
        raise ValueError('Gate escape must be an explicit, separate routing candidate')
    if type(phase_gate_metal2_routes) is not bool or phase_gate_metal2_routes and not phase_gate_escapes:
        raise ValueError('Metal2 gate routing requires explicit gate escapes')
    if type(phase_gate_metal3_bridge) is not bool or phase_gate_metal3_bridge and not phase_gate_metal2_routes:
        raise ValueError('Residual Metal3 bridge requires explicit Metal2 gate routing')
    rfdesign.validate_project(project)
    physical=rfdesign.generate_physical(project)
    footprints={s['component_id']:s for s in physical['shapes'] if s['kind']=='device_placeholder_footprint'}
    ids=sorted(footprints if component_ids is None else component_ids)
    if not ids or len(ids)>32 or len(ids)!=len(set(ids)) or not set(ids)<=set(footprints):
        raise ValueError('Select unique canonical amplifier/phase component IDs')
    # Resolve all bindings before any partial geometry is emitted.
    requests={cid:component_mapping.native_request(project,cid,[60e9],state=0 if cid.startswith('pc_') else None) for cid in ids}
    target=Path(destination).resolve();target.mkdir(parents=True,exist_ok=False)
    source=Path(pdk_source).resolve();stack=process_stack.manifest(source);masters={};cache={};components=[];issues=[]
    die_bounds=[v*1e6 for v in physical['derived']['die_outline_m']]
    for cid in ids:
        request=requests[cid];kind='phase_cell' if cid.startswith('pc_') else 'amplifier'
        geometric_names=(set(phase_cell.GEOMETRY)|set(phase_cell.LENGTHS)|{'gate_resistance_ohm'}) if kind=='phase_cell' else {'cq_ff','lq_ph'}
        geometric_parameters={name:request['parameters'][name] for name in sorted(geometric_names)}
        # Bias/control voltages are operating inputs, not fabricated geometry.
        # Preserve them per instance without duplicating identical PCell masters.
        key=(kind,json.dumps(geometric_parameters,sort_keys=True),pa_recipe_variant if kind=='amplifier' else None)
        if key not in cache:
            mid=f'process_master_{len(masters):03d}';folder=target/mid
            if kind=='phase_cell':
                params={name:request['parameters'][name] for name in set(phase_cell.GEOMETRY)|set(phase_cell.LENGTHS)}
                phase_request=dict(schema=records.REQUEST_SCHEMA,component='phase_cell',architecture=project['architecture'],
                    design_revision_id=project['revision']['design_revision_id'],component_id=cid,channel_id=cid[3:],
                    parameters=params,analysis={'kind':'geometry_only','frequencies_hz':[60e9]})
                manifest=physical_components.build_phase_cell(phase_request,folder,pdk_source=source,
                    gate_resistance_ohm=request['parameters']['gate_resistance_ohm'],access_variant=phase_access_variant,
                    gate_bias_routes=phase_gate_bias_routes,gate_escapes=phase_gate_escapes,
                    gate_metal2_routes=phase_gate_metal2_routes,gate_metal3_bridge=phase_gate_metal3_bridge,
                    body_variant=phase_body_variant,body_escapes=phase_body_escapes,
                    body_metal2_trunk=phase_body_metal2_trunk,body_metal3_bridge=phase_body_metal3_bridge)
                scene=yaml_io.read_yaml(folder/'phase-cell-scene.yaml',max_bytes=32*1024**2)
                gds=folder/'phase-cell.gds'
                manifest['terminals']=process_terminals.phase_terminals(manifest,gds,stack)
                manifest['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=gds)
            else:scene,manifest,gds=_amplifier(request,folder,source,stack,recipe_variant=pa_recipe_variant)
            masters[mid]={'id':mid,'source_component_id':cid,'kind':kind,'geometry_parameters':geometric_parameters,'scene':scene,
                'manifest':manifest,'gds_path':str(gds.relative_to(target))}
            cache[key]=mid
        mid=cache[key];master=masters[mid];box=master['scene']['bounds_um']
        reserved=[v*1e6 for v in (footprints[cid]['bbox_m'][0],footprints[cid]['bbox_m'][1],
                                 footprints[cid]['bbox_m'][3],footprints[cid]['bbox_m'][4])]
        shift=[(reserved[i]+reserved[i+2]-box[i]-box[i+2])/2 for i in (0,1)]
        # Match the actual 5nm fabrication grid, not the educational 10nm grid.
        shift=[round(v/.005)*.005 for v in shift]
        placed=[box[i]+shift[i%2] for i in range(4)]
        fits=all(placed[i]>=reserved[i]-1e-8 and placed[i+2]<=reserved[i+2]+1e-8 for i in (0,1))
        if not fits:issues.append({'code':'PROCESS_COMPONENT_EXCEEDS_RESERVATION','component_id':cid,
                                  'actual_size_um':[box[2]-box[0],box[3]-box[1]],'reserved_bounds_um':reserved})
        if not all(placed[i]>=die_bounds[i]-1e-8 and placed[i+2]<=die_bounds[i+2]+1e-8 for i in (0,1)):
            issues.append({'code':'PROCESS_COMPONENT_OUTSIDE_DIE','component_id':cid,'die_bounds_um':die_bounds})
        components.append({'component_id':cid,'body_id':'die','channel_id':cid[3:],
            'master_id':mid,'translation_um':shift,'rotation_deg':0,'scale':1,
            'bounds_um':placed,'reserved_bounds_um':reserved,'fits_reserved_footprint':fits,
            'realization':'generated_process_geometry_unrouted',
            'replaces_shape_id':footprints[cid]['id'],'parameter_binding':request['parameters']})
    for i,left in enumerate(components):
        for right in components[i+1:]:
            if _intersects(left['bounds_um'],right['bounds_um']):issues.append({
                'code':'PROCESS_COMPONENT_COLLISION','component_ids':[left['component_id'],right['component_id']]})
    result={'schema':SCHEMA,'technology_variant':VARIANT,'technology_ref':technology.TECHNOLOGY_ID,
        'architecture':project['architecture'],'design_id':project['design_id'],
        'design_revision_id':project['revision']['design_revision_id'],'active_die_count':1,
        'source_stack':layout.read_technology(layout.ASSETS/'SG13G2.xml'),
        'process_stack':stack,'phase_access_variant':phase_access_variant,'phase_gate_bias_routes':phase_gate_bias_routes,
        'phase_gate_escapes':phase_gate_escapes,
        'phase_gate_metal2_routes':phase_gate_metal2_routes,
        'phase_gate_metal3_bridge':phase_gate_metal3_bridge,
        'phase_body_variant':phase_body_variant,
        'phase_body_escapes':phase_body_escapes,'phase_body_metal2_trunk':phase_body_metal2_trunk,
        'phase_body_metal3_bridge':phase_body_metal3_bridge,
        'canonical_stack_action':'retain educational geometry separately until explicit core process import transaction',
        'z_reference':'source XML relative to EPI top; physical import must explicitly map source stack to host die',
        'source_project_snapshot':'project.json','source_input':rfdesign.process_geometry.source_input(project),'masters':masters,'components':components,'fit_issues':issues,
        'admission':'blocked' if issues else 'requires_explicit_canonical_process_import',
        'physical_qualified':False,'fabrication_ready':False,
        'limitations':['No PCell is scaled to fit a reservation','Actual source stack is not the educational host stack',
            'Package body and radiators retain their separate architecture for single_die_aip',
            'Inter-component RF, power and control routing remain unresolved',
            'Physical matching estimates do not inherit ideal fixture results','No EM launch or extraction occurred']}
    if pa_recipe_variant is not None:
        result['pa_recipe_variant']=pa_recipe_variant
    (target/'project.json').write_text(json.dumps(project,indent=2),encoding='utf-8')
    # The retained engineering record includes source scenes, pin provenance and
    # fit evidence. It is not the bounded display projection sent to the browser.
    serialized=json.dumps(result,separators=(',',':'))
    if len(serialized.encode('utf-8'))>MAX_RETAINED_GEOMETRY_BYTES:
        raise ValueError('Retained process geometry exceeds the64MiB local artifact ceiling')
    (target/'process-geometry.json').write_text(serialized,encoding='utf-8')
    return result


def geometry_projection(candidate,*,artifact_id,z_translation_m):
    """Small shared-master SI projection for a separate process-candidate layer.

    The caller must choose and label its source-z alignment explicitly. Unknown
    mask elevations are reported, never fabricated as 3D thicknesses.
    """
    import math
    from .phase_control_bus import KEY as selector_pair_key, OUTPUT_KEY as selector_output_pair_key
    if not isinstance(z_translation_m,(int,float)) or not math.isfinite(z_translation_m):
        raise ValueError('Explicit finite source-z translation required')
    masters={};layers={};missing=[]
    for mid,master in candidate['masters'].items():
        lookup={layer['id']:layer for layer in master['scene']['layers']};polygons=[];mask_polygons=[]
        for shape in master['scene']['flattened_shapes']:
            layer=lookup[shape['layer_id']]
            if candidate.get('process_stack'):
                physical_layers=process_stack.drawing_layers(candidate['process_stack'],layer['gds_layer'],layer['datatype'])
            elif layer['z_min_um'] is not None and layer['thickness_um'] is not None:
                physical_layers=[{'id':layer['id'],'name':layer['name'],'role':layer['role'],
                    'material':layer['material'],'color':layer.get('color'),'gds_layer':layer['gds_layer'],
                    'datatype':layer['datatype'],'z_min_m':layer['z_min_um']*1e-6,'thickness_m':layer['thickness_um']*1e-6}]
            else:physical_layers=[]
            if not physical_layers:
                missing.append({'master_id':mid,'shape_id':shape['id'],'layer_id':layer['id']})
                # Exact 2D source masks remain inspectable even when no z model
                # is admitted. They are never extruded or used as passive metal.
                lid='mask:'+str(layer['gds_layer'])+':'+str(layer['datatype'])
                layers.setdefault(lid,{'id':lid,'name':layer['name'],'role':'source_mask_2d',
                    'gds_layer':layer['gds_layer'],'datatype':layer['datatype'],
                    'z_min_m':None,'thickness_m':None,'material':None,'color':layer.get('color') or '#8997aa'})
                mask_polygons.append({'id':shape['id'],'source_shape_id':shape['id'],'layer_id':lid,
                    'outer_m':[[v*1e-6 for v in p] for p in shape['outer_um']],
                    'holes_m':[[[v*1e-6 for v in p] for p in ring] for ring in shape['holes_um']],
                    'z_min_m':None,'thickness_m':None,'source_cell_path':shape['cell_path'],
                    'ownership':shape.get('ownership','unresolved'),'source_instance_id':shape.get('instance_id'),
                    'external_em_included':False,'render_scope':'top_view_only'})
                continue
            for physical_layer in physical_layers:
                layers[physical_layer['id']]=physical_layer
                polygons.append({'id':shape['id']+('.'+physical_layer['name'] if len(physical_layers)>1 else ''),
                    'source_shape_id':shape['id'],'layer_id':physical_layer['id'],
                    'outer_m':[[v*1e-6 for v in p] for p in shape['outer_um']],
                    'holes_m':[[[v*1e-6 for v in p] for p in ring] for ring in shape['holes_um']],
                    'z_min_m':physical_layer['z_min_m'],'thickness_m':physical_layer['thickness_m'],
                    'ownership':shape.get('ownership','unresolved'),'source_instance_id':shape.get('instance_id'),
                    'external_em_included':False})
        masters[mid]={'id':mid,'source_component_id':master['source_component_id'],'kind':master['kind'],
            'polygons':polygons,'mask_polygons_2d':mask_polygons,'gds_path':master['gds_path'],'source_top_cell':master['scene']['source']['top_cell'],
            'qualification':master['manifest']['qualification']}
        if 'devices' in master['manifest']:
            # Copy only recorded source inputs. Neither a cell name nor native
            # finger inventory establishes a generator or extracted parameter.
            from metaclaw_core.rfdesign.process_geometry import validate_source_devices
            devices = []
            for device in master['manifest']['devices']:
                row = {'id': device['id'], 'model': device.get('model'),
                       'cell_name': device.get('cell_name'), 'parameters': deepcopy(device.get('parameters', {}))}
                if 'source_generator' in device:
                    row['generator'] = device['source_generator']
                devices.append(row)
            masters[mid]['source_devices'] = validate_source_devices(devices, master['source_component_id'])
        if master['manifest'].get('pa_feedback_recipe'):
            masters[mid]['pa_feedback_recipe']=deepcopy(master['manifest']['pa_feedback_recipe'])
        if master['manifest'].get('access_variant'):
            masters[mid]['access_variant']=master['manifest']['access_variant']
            masters[mid]['device_access']=[{'device_id':d['id'],'variant':d['access_variant'],
                'revision':d['parallel_access']['revision'],'added_via2_count':d['parallel_access']['via_count'],
                'ownership':'external_access_partition_pending','physical_qualified':False}
                for d in master['manifest']['devices']]
        if master['manifest'].get('gate_bias_routes'):
            masters[mid]['gate_bias_routes']=deepcopy(master['manifest']['gate_bias_routes'])
        if master['manifest'].get('gate_escapes'):
            masters[mid]['gate_escapes']=deepcopy(master['manifest']['gate_escapes'])
        if master['manifest'].get('gate_metal2_routes'):
            masters[mid]['gate_metal2_routes']=deepcopy(master['manifest']['gate_metal2_routes'])
        if master['manifest'].get('gate_metal3_bridge'):
            masters[mid]['gate_metal3_bridge']=deepcopy(master['manifest']['gate_metal3_bridge'])
        if master['manifest'].get('body_contract'):
            masters[mid]['body_contract']=deepcopy(master['manifest']['body_contract'])
        if master['manifest'].get('body_escapes'):
            masters[mid]['body_escapes']=deepcopy(master['manifest']['body_escapes'])
        if master['manifest'].get('body_metal2_trunk'):
            masters[mid]['body_metal2_trunk']=deepcopy(master['manifest']['body_metal2_trunk'])
        if master['manifest'].get('body_metal3_bridge'):
            masters[mid]['body_metal3_bridge']=deepcopy(master['manifest']['body_metal3_bridge'])
        if master['manifest'].get('source_topmetal_access'):
            masters[mid]['source_topmetal_access']=deepcopy(master['manifest']['source_topmetal_access'])
        if master['manifest'].get('reference_input_route'):
            masters[mid]['reference_input_route']=deepcopy(master['manifest']['reference_input_route'])
        if master['manifest'].get('reference_shunt_route'):
            masters[mid]['reference_shunt_route']=deepcopy(master['manifest']['reference_shunt_route'])
        if master['manifest'].get('local_reference_return'):
            masters[mid]['local_reference_return']=deepcopy(master['manifest']['local_reference_return'])
        if master['manifest'].get('output_local_reference_return'):
            masters[mid]['output_local_reference_return']=deepcopy(master['manifest']['output_local_reference_return'])
        if master['manifest'].get('output_delay_shunt_route'):
            masters[mid]['output_delay_shunt_route']=deepcopy(master['manifest']['output_delay_shunt_route'])
        if master['manifest'].get('delay_branch_routes'):
            masters[mid]['delay_branch_routes']=deepcopy(master['manifest']['delay_branch_routes'])
        if master['manifest'].get('local_return_sheet_join'):
            masters[mid]['local_return_sheet_join']=deepcopy(master['manifest']['local_return_sheet_join'])
        if master['manifest'].get('common_rf_input_bus'):
            masters[mid]['common_rf_input_bus']=deepcopy(master['manifest']['common_rf_input_bus'])
        if master['manifest'].get('common_rf_output_bus'):
            masters[mid]['common_rf_output_bus']=deepcopy(master['manifest']['common_rf_output_bus'])
        if master['manifest'].get(selector_pair_key):
            masters[mid][selector_pair_key]=deepcopy(master['manifest'][selector_pair_key])
        if master['manifest'].get(selector_output_pair_key):
            masters[mid][selector_output_pair_key]=deepcopy(master['manifest'][selector_output_pair_key])
        if master['manifest'].get('selector_pair_stem'):
            # The retained source manifest owns the complete baseline inventory.
            # Display already carries every current polygon; duplicating all old
            # masks here inflates portable inspection without adding geometry.
            masters[mid]['selector_pair_stem']=deepcopy({
                k:v for k,v in master['manifest']['selector_pair_stem'].items()
                if k!='original_shape_inventory'})
        if master['manifest'].get('selector_complement_tree'):
            masters[mid]['selector_complement_tree']=deepcopy({
                k:v for k,v in master['manifest']['selector_complement_tree'].items()
                if k!='original_shape_inventory'})
        if master['manifest'].get('output_reference_shunt_route'):
            masters[mid]['output_reference_shunt_route']=deepcopy(master['manifest']['output_reference_shunt_route'])
        if master['manifest'].get('output_drain_topmetal_access'):
            masters[mid]['output_drain_topmetal_access']=deepcopy(master['manifest']['output_drain_topmetal_access'])
        if master['manifest'].get('reference_output_route'):
            masters[mid]['reference_output_route']=deepcopy(master['manifest']['reference_output_route'])
    instances=[{'component_id':e['component_id'],'master_id':e['master_id'],'body_id':'die','channel_id':e['channel_id'],
        'translation_m':[v*1e-6 for v in e['translation_um']]+[z_translation_m],
        'rotation_rad':0,'scale':1,'parameter_binding':e['parameter_binding'],
        'bounds_xy_m':[v*1e-6 for v in e['bounds_um']],
        'replaces_shape_id':e['replaces_shape_id'], 'fits_reserved_footprint':e['fits_reserved_footprint'],
        'terminals':list(component_terminals(candidate,e['component_id'])),
        'ports':list(component_ports(candidate,e['component_id']))} for e in candidate['components']]
    for instance in instances:
        for terminal in instance['terminals']:
            if 'position_3d_m' in terminal:terminal['position_3d_m'][2]+=z_translation_m
        for port in instance['ports']:
            for point in port['integration_path_m']:point[2]+=z_translation_m
            port['reference_plane']['origin_m'][2]+=z_translation_m
    return {'schema':'metahz.rfic-array-process-projection/1','artifact_id':artifact_id,
        'source_revision_id':candidate['design_revision_id'],'source_input':candidate.get('source_input'),'architecture':candidate['architecture'],
        'technology_ref':candidate['technology_ref'],'units':'m','source_layers':list(layers.values()),
        'process_stack':candidate.get('process_stack'),'phase_access_variant':candidate.get('phase_access_variant'),
        'phase_gate_bias_routes':candidate.get('phase_gate_bias_routes',False),
        'phase_gate_escapes':candidate.get('phase_gate_escapes',False),
        'phase_gate_metal2_routes':candidate.get('phase_gate_metal2_routes',False),
        'phase_gate_metal3_bridge':candidate.get('phase_gate_metal3_bridge',False),
        'phase_body_variant':candidate.get('phase_body_variant'),
        'phase_body_escapes':candidate.get('phase_body_escapes',False),
        'phase_body_metal2_trunk':candidate.get('phase_body_metal2_trunk',False),
        'phase_body_metal3_bridge':candidate.get('phase_body_metal3_bridge',False),
        'source_z_reference':candidate['z_reference'],'z_translation_m':z_translation_m,
        'z_alignment_scope':'explicit display alignment; shared stack unresolved; not an EM input',
        'masters':masters,'instances':instances,'fit_passed':not candidate['fit_issues'],
        'fit_issues':candidate['fit_issues'],'omitted_unknown_elevation_shapes':missing,
        'physical_qualified':False,'fabrication_ready':False,'solver_admission':'blocked',
        'connectivity':'incomplete; no routes are inferred from component placement'}


def component_shapes(candidate,component_id):
    """Iterate exact polygon regions with stable per-component identities in um."""
    entry=next((e for e in candidate['components'] if e['component_id']==component_id),None)
    if entry is None:raise ValueError('Component not in process candidate')
    scene=candidate['masters'][entry['master_id']]['scene'];shift=entry['translation_um']
    for shape in scene['flattened_shapes']:
        out=deepcopy(shape);out['source_shape_id']=shape['id'];out['id']=component_id+'.process.'+shape['id']
        out['component_id']=component_id;out['body_id']='die';out['technology_ref']=candidate['technology_ref']
        out['outer_um']=[[p[i]+shift[i] for i in (0,1)] for p in shape['outer_um']]
        out['holes_um']=[[[p[i]+shift[i] for i in (0,1)] for p in ring] for ring in shape['holes_um']]
        source=candidate['masters'][entry['master_id']]['source_component_id']
        if out.get('instance_id'):out['instance_id']=out['instance_id'].replace(source,component_id,1)
        yield out


def component_terminals(candidate,component_id):
    """Exact PCell terminals transformed to the instance frame, never guessed."""
    entry=next((e for e in candidate['components'] if e['component_id']==component_id),None)
    if entry is None:raise ValueError('Component not in process candidate')
    master=candidate['masters'][entry['master_id']];source=master['source_component_id']
    for terminal in master['manifest'].get('terminals',[]):
        out=deepcopy(terminal)
        out['id']=out['id'].replace(source,component_id,1)
        out['component_id']=component_id;out['body_id']='die'
        if 'device_id' in out:out['device_id']=out['device_id'].replace(source,component_id,1)
        out['position_m']=[terminal['position_m'][i]+entry['translation_um'][i]*1e-6 for i in (0,1)]
        if 'anchor_um' in terminal:
            out['source_anchor_um']=list(terminal['anchor_um'])
            out['anchor_um']=[terminal['anchor_um'][i]+entry['translation_um'][i] for i in (0,1)]
        if 'position_3d_m' in terminal:out['position_3d_m']=out['position_m']+[terminal['position_3d_m'][2]]
        out['polygon_um']=[[p[i]+entry['translation_um'][i] for i in (0,1)] for p in terminal['polygon_um']]
        out['external_routing']='unresolved'
        yield out


def component_ports(candidate,component_id):
    entry=next((e for e in candidate['components'] if e['component_id']==component_id),None)
    if entry is None:raise ValueError('Component not in process candidate')
    master=candidate['masters'][entry['master_id']];source=master['source_component_id']
    for port in master['manifest'].get('ports',[]):
        out=deepcopy(port)
        for key in ('id','signal_terminal_id','return_terminal_id'):out[key]=out[key].replace(source,component_id,1)
        out['component_id']=component_id
        for point in out['integration_path_m']+[out['reference_plane']['origin_m']]:
            for i in (0,1):point[i]+=entry['translation_um'][i]*1e-6
        yield out



