"""Actual SG13G2 PCell and conductor generation, separate from development boxes.

This builds inspectable process geometry and exact native pin sidecars. It
does not equate generated geometry with DRC/LVS or RF extraction. Local
selector escapes and control routing are explicitly unresolved connections.
"""
from __future__ import annotations

from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import sys
import types

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import layout as existing_layout
from . import phase_cell, records, technology

REVISION = 'ihp-array-physical-components-20261002-v5'
COMMON_BODY_VARIANT = 'common_substrate_finite_return_v1'


def common_body_contract(source):
    """Source-supported unisolated substrate intent, never an access witness.

    The LVS semiconductor graph is topological. Its common pwell node is not
    permission to replace the finite substrate network by a metal short.
    """
    source=Path(source).resolve()
    decks=source.parents[2]/'klayout/tech/lvs/rule_decks'
    required={
        'mos_extraction.lvs':["mos4('sg13_lv_nmos')", "'W' => pwell"],
        'res_connections.lvs':['connect(rhigh_sub, pwell)'],
        'general_derivations.lvs':['pwell = pwell_allowed.not(nwell_drw).not(digisub_gap)',
            'pwell_sub = pwell_allowed.not(digisub_drw).not(nbulay_drw.interacting(nwell_holes))',
            'ptap_all = pactiv.and(pwell).not(recog_diode).not(gatpoly)',
            'ptap = ptap_all.not(ptap1_mk)'],
        'general_connections.lvs':['connect(pwell_sub, pwell)','connect(pwell, ptap)',
            'connect(ptap, cont_drw)','connect(cont_drw, metal1_con)']}
    evidence=[]
    for filename,tokens in required.items():
        path=decks/filename;text=path.read_text(encoding='utf-8')
        if any(token not in text for token in tokens):
            raise ValueError('Common substrate source semantics differ: '+str(path))
        evidence.append({'path':str(path),'declarations':tokens})
    return {'variant':COMMON_BODY_VARIANT,'intent':'unisolated_common_substrate',
        'body_net':'SUBSTRATE','hard_return_net':'0',
        'mos_compact_terminal':'b','mos_physical_terminal':'TIE',
        'resistor_compact_terminal':'bn','resistor_native_terminal':'rhigh_sub',
        'native_domain_id':None,'physical_access_verified':False,
        'implicit_net_merge_enabled':False,'rf_zero_impedance_assumed':False,
        'source_evidence':evidence,'geometry_changed':False,
        'rf_partition':{'status':'unextracted','owner':'external_substrate_network',
            'historical_pa_RSUB_ohm':10.,'historical_pa_RSUB_scope':'schematic diagnostic fixture only'},
        'blockers':['INSTANCE_BODY_DOMAIN_WITNESS_REQUIRED','HARD_TAP_PARENT_ROUTE_REQUIRED',
            'FINITE_SUBSTRATE_EXTRACTION_REQUIRED','COMPACT_EXTERNAL_SUBSTRATE_PARTITION_REQUIRED']}


def bind_common_phase_body(manifest, *, pdk_source):
    """Copy-on-write intent correction; all masks and route receipts stay intact.

    Validates actual eight-device pin identities before changing declarations.
    No terminal position, shape, native net, access or qualification is created.
    """
    result=deepcopy(manifest);contract=common_body_contract(pdk_source)
    expected={row[0] for row in phase_cell.DEVICES}
    devices=result['devices'];terminals=result['terminals']
    if len(devices)!=8 or {d['name'] for d in devices}!=expected:
        raise ValueError('Common body binding requires the exact eight phase MOS devices')
    for device in devices:
        if device['model']!='sg13_lv_nmos' or device['terminal_nets'].get('TIE')!='0':
            raise ValueError('Common body binding requires unchanged historical MOS body intent')
        pins=[p for p in terminals if p['device_id']==device['id'] and p['terminal']=='TIE']
        if len(pins)!=1 or {k:pins[0]['circuit_binding'].get(k) for k in ('device','pin','net')}!={'device':device['name'],'pin':'b','net':'0'}:
            raise ValueError('Exact original MOS body terminal binding is missing or changed')
        if pins[0]['circuit_binding'].get('physical_net_verified',False) is not False:
            raise ValueError('Historical body qualification cannot be transferred to a new intent')
        device['terminal_nets']['TIE']='SUBSTRATE'
        pins[0]['circuit_binding']['net']='SUBSTRATE'
    for row in result.get('connectivity',{}).get('unresolved_connections',[]):
        if row['terminal_id'] in {p['id'] for p in terminals if p['terminal']=='TIE'}:
            row['net']='SUBSTRATE'
    result['body_contract']=contract
    result['variant']+='_'+COMMON_BODY_VARIANT
    result['generator_revision']=result['generator_revision']+'+'+COMMON_BODY_VARIANT
    return result


def body_interface(source, kind, intended_node='SUBSTRATE'):
    """Static local-deck interface, not a run of device recognition or LVS.

    A semiconductor terminal is distinct from a metal access pin. Naming the
    PCell's bn parameter aligns circuit intent; it never creates a substrate
    contact or authorizes KLayout's optional implicit-net merge.
    """
    source=Path(source).resolve();decks=source.parents[2]/'klayout/tech/lvs/rule_decks'
    if kind=='npn13G2':
        terminal,region='S','npn_sub'
        requirements={'bjt_extraction.lvs':["'S' => npn_sub","'tS' => npn_sub"],
            'custom_bjt_extractor.lvs':["terminal_id('S')"],
            'bjt_derivations.lvs':['npn_sub = npn_mk.not(npn_exclude)'],
            'bjt_connections.lvs':['connect(npn_sub, pwell)']}
    elif kind=='rhigh':
        terminal,region='rhigh_sub','rhigh_sub'
        requirements={'res_extraction.lvs':["GeneralNTerminalExtractor.new('rhigh', 2)","'sub_mk' => rhigh_sub"],
            'custom_extractor.lvs':['terminal_id("#{name}_sub")'],
            'res_derivations.lvs':['rhigh_sub = rhigh_res.sized(5.nm)'],
            'res_connections.lvs':['connect(rhigh_sub, pwell)','connect(rhigh_sub, iso_pwell)','connect(rhigh_sub, nwell_drw)']}
    else:raise ValueError('Unsupported implicit semiconductor body interface')
    evidence=[]
    for filename,required in requirements.items():
        path=decks/filename;text=path.read_text(encoding='utf-8')
        for token in required:
            if token not in text:raise ValueError('Local body recognition source differs: '+str(path))
        evidence.append({'path':str(path),'declarations':required})
    # Inspect the default without running the generator; bn is declaration
    # metadata, not one of the geometrically emitted CNI pins.
    import re
    pcell=source/'ihp'/f'{kind}_code.py'
    if not re.search(r"specs\(['\"]bn['\"]\s*,\s*['\"]sub!['\"]",pcell.read_text()):
        raise ValueError('Local PCell bulk-node default differs')
    return dict(compact_terminal='bn',pcell_parameter='bn',pcell_default_node='sub!',
        intended_node=intended_node,extraction_terminal=terminal,recognition_region=region,
        recognition_scope='local deck declarations only; instance recognition not executed',
        physical_metal_pin=None,physical_access_verified=False,extraction_executed=False,
        implicit_net_merge_enabled=False,evidence=evidence,
        remaining='Recognize instance substrate region, trace well/tap/contact to metal and intended net with device-aware extraction')


def mos_parameter_agreement(source,total_width_um,length_um,fingers):
    """Reject source GridFix silently changing model w/ng, before any PCell work."""
    from decimal import Decimal,ROUND_FLOOR
    tech=json.loads((Path(source)/'sg13g2_tech.json').read_text())['techParams']
    if isinstance(fingers,bool) or not isinstance(fingers,int) or not 1<=fingers<=int(tech['rfnmos_maxNG']):
        raise ValueError('Integer RF MOS finger count outside local PDK domain')
    if any(isinstance(v,bool) or not math.isfinite(v) or v<=0 for v in (total_width_um,length_um)):
        raise ValueError('Finite positive RF MOS dimensions required')
    grid=Decimal(str(tech['grid']));width=Decimal(str(total_width_um));length=Decimal(str(length_um))
    eps=Decimal(str(tech['epsilon1']));per=width/Decimal(fingers)
    drawn=((per/grid+eps).to_integral_value(rounding=ROUND_FLOOR))*grid
    if drawn*Decimal(fingers)!=width:
        raise ValueError(f'RF MOS model/PCell width mismatch: requested {width} um, source GridFix draws {drawn*fingers} um total; edit canonical width or fingers explicitly')
    if length%grid:
        raise ValueError('RF MOS length is not representable on selected layout DBU grid')
    def microns(key):
        value=str(tech[key])
        if not value.endswith('u'):raise ValueError('Unsupported local dimension notation')
        return Decimal(value[:-1])
    if not microns('rfnmos_minW')<=per<=microns('rfnmos_maxW') or not microns('rfnmos_minL')<=length<=microns('rfnmos_maxL'):
        raise ValueError('RF MOS per-finger width or length outside local PDK domain')
    return dict(drawn_finger_width_um=float(drawn),drawn_total_width_um=float(drawn*fingers),
        gate_length_um=float(length),fingers=fingers,grid_um=float(grid),geometry_executed=False)


def _pdk(source):
    """Reuse the existing admitted PCell loader identity and unchanged sources."""
    source=Path(source).resolve()
    if not (source/'sg13g2_tech.json').is_file():
        raise FileNotFoundError('Selected IHP PCell technology data is unavailable')
    name='_metaclaw_rfic_admitted_pdk'
    if name in sys.modules:
        if getattr(sys.modules[name],'__path__',None) != [str(source)]:
            raise ValueError('Another PDK already owns this interpreter')
    else:
        package=types.ModuleType(name); package.__path__=[str(source)]; sys.modules[name]=package
    importlib.import_module(name+'.sg13_tech')
    return name


def _make_cell(library, source, module_name, kind, identity, overrides):
    from cni.tech import Tech
    from cni.dlo import PCellWrapper
    module=importlib.import_module(module_name+'.ihp.'+kind+'_code')
    wrapper=PCellWrapper(getattr(module,kind)(),Tech.get('SG13_dev'),origPath=str(source/'ihp'/f'{kind}_code.py'))
    declarations=wrapper.get_parameters(); params={p.name:p.default for p in declarations}
    if not set(overrides) <= set(params):
        raise ValueError('Unsupported PCell parameter')
    params.update(overrides)
    cell=library.create_cell(identity)
    wrapper.produce(library,[],[params[p.name] for p in declarations],cell)
    if cell.bbox().empty():
        raise ValueError('PDK generated empty geometry')
    return cell,params


def _mos_pins(library,cell):
    """Semantic labels resolve to exact Metal1.pin polygons, never nearest faces."""
    import pya
    labels={}
    pins={}
    for li in library.layer_indices():
        info=library.get_info(li)
        for shape in cell.shapes(li).each():
            if shape.is_text() and shape.text.string in ('D','G','S','TIE'):
                label=shape.text.string
                if label in labels:
                    raise ValueError('Duplicate device terminal label '+label)
                labels[label]=pya.Point(shape.text.x,shape.text.y)
            if info.layer==8 and info.datatype==2 and not shape.is_text():
                polygon=shape.polygon
                pins[str(polygon)]=polygon
    result=[]
    for terminal in ('D','G','S','TIE'):
        if terminal not in labels:
            raise ValueError('Missing PDK terminal label '+terminal)
        choices=[p for p in pins.values() if p.inside(labels[terminal])]
        if len(choices)!=1:
            raise ValueError(f'Ambiguous physical terminal {terminal}: {len(choices)} exact label-containing polygons')
        polygon=choices[0]
        result.append({'terminal':terminal,'layer':'Metal1','gds_layer':8,'datatype':2,
            'anchor_um':[labels[terminal].x*library.dbu,labels[terminal].y*library.dbu],
            'polygon_um':[[point.x*library.dbu,point.y*library.dbu] for point in polygon.each_point_hull()],
            'semantic_selector':f'PDK.Metal1.pin[{terminal}]',
            'evidence':'Exact source MkPin polygon containing the unique source terminal label'})
    return result


def _snap(value,grid):
    return round(value/grid)*grid


def capacitor_parameters(source,capacitance_f):
    """Local source cmim square sizing, on the actual process fabrication grid."""
    package=_pdk(source);u=importlib.import_module(package+'.ihp.utility_functions')
    tech=json.loads((Path(source)/'sg13g2_tech.json').read_text())['techParams']
    grid=float(tech['grid'])*1e-6
    dimension=round(u.CbCapCalc('lw',capacitance_f,0,0,'cmim')/grid)*grid
    if not u.Numeric(tech['cmim_minLW'])<=dimension<=u.Numeric(tech['cmim_maxLW']):
        raise ValueError('Capacitor sizing outside actual PDK dimensions')
    estimate=u.CbCapCalc('C',0,dimension,dimension,'cmim')
    return {'parameters':{'w':f'{dimension*1e6:.6f}u','l':f'{dimension*1e6:.6f}u',
        'Calculate':'C','C':str(estimate)},'width_m':dimension,'length_m':dimension,
        'desired_f':capacitance_f,'estimated_f':estimate,'extracted_f':None}


def resistor_parameters(source,resistance_ohm,*,width_m=2e-6):
    """Source calculator, then upward fabrication-grid rounding, no fitted RF value."""
    package=_pdk(source);u=importlib.import_module(package+'.ihp.utility_functions')
    tech=json.loads((Path(source)/'sg13g2_tech.json').read_text())['techParams']
    numeric=u.Numeric;grid=float(tech['grid'])*1e-6
    if not math.isfinite(resistance_ohm) or resistance_ohm<=0:raise ValueError('Positive resistance required')
    if not numeric(tech['rhigh_minW'])<=width_m<=numeric(tech['rhigh_maxW']):raise ValueError('Resistor width outside PDK range')
    space=numeric(tech['rhigh_defPS'])
    length=u.CbResCalc('l',resistance_ohm,0,width_m,0,space,'rhigh')
    length=math.ceil(length/grid-1e-9)*grid
    if not numeric(tech['rhigh_minL'])<=length<=numeric(tech['rhigh_maxL']):
        raise ValueError('Requested gate resistance outside this physical rhigh sizing recipe; no clamped substitute')
    estimate=u.CbResCalc('R',0,length,width_m,0,space,'rhigh')
    return {'parameters':{'w':f'{width_m*1e6:.12g}u','l':f'{length*1e6:.12g}u',
        'b':'0','ps':tech['rhigh_defPS'],'Calculate':'R','R':str(estimate),'bn':'SUBSTRATE'},
        'desired_ohm':resistance_ohm,'estimated_ohm':estimate,'extracted_ohm':None,
        'source_calculator':'CbResCalc','physical_rf_qualified':False,
        'body_interface':body_interface(source,'rhigh')}


def validate_body_repair_options(*,body_variant=None,access_variant=None,gate_metal3_bridge=False,
                                body_escapes=False,body_metal2_trunk=False,body_metal3_bridge=False):
    """Explicit current recipe dependencies; no inferred body or ground edit."""
    if body_variant not in (None,COMMON_BODY_VARIANT):raise ValueError('Unknown body-domain variant')
    if any(type(value) is not bool for value in (body_escapes,body_metal2_trunk,body_metal3_bridge)):
        raise ValueError('Body repairs require explicit boolean options')
    if body_escapes and (body_variant!=COMMON_BODY_VARIANT or access_variant!='parallel_fingers_v1' or gate_metal3_bridge is not True):
        raise ValueError('Body escapes require explicit common-body, parallel-finger access and preceding gate Metal3 bridge recipe')
    if body_metal2_trunk and not body_escapes:raise ValueError('Body Metal2 trunk requires explicit body escapes')
    if body_metal3_bridge and not body_metal2_trunk:raise ValueError('Body Metal3 bridge requires explicit body Metal2 trunk')


def build_phase_cell(request, destination, *, pdk_source, gate_resistance_ohm=None, access_variant=None,
                     gate_bias_routes=False,gate_escapes=False,gate_metal2_routes=False,gate_metal3_bridge=False,
                     body_variant=None,body_escapes=False,body_metal2_trunk=False,body_metal3_bridge=False):
    """Generate eight RF MOS cells, both conductor paths, physical returns and pins.

    ``request`` uses the existing phase-cell component request. Geometry is
    independent of its operating bit. This is a named process variant, never
    a silent replacement of the neutral development preset.
    """
    validate_body_repair_options(body_variant=body_variant,access_variant=access_variant,gate_metal3_bridge=gate_metal3_bridge,
        body_escapes=body_escapes,body_metal2_trunk=body_metal2_trunk,body_metal3_bridge=body_metal3_bridge)
    import pya
    if body_variant not in (None,COMMON_BODY_VARIANT):
        raise ValueError('Unknown body-domain variant')
    if body_variant is not None:common_body_contract(pdk_source)
    if access_variant not in (None,'parallel_fingers_v1'):
        raise ValueError('Unknown physical device access variant')
    if type(gate_bias_routes) is not bool or gate_bias_routes and gate_resistance_ohm is None:
        raise ValueError('Gate route variant requires explicit boolean and actual generated gate resistors')
    if type(gate_escapes) is not bool or gate_escapes and (gate_resistance_ohm is None or gate_bias_routes):
        raise ValueError('Gate escape requires actual gate resistors and a separate candidate from planar routing')
    if type(gate_metal2_routes) is not bool or gate_metal2_routes and not gate_escapes:
        raise ValueError('Metal2 gate routes require explicit gate escapes in the same new candidate')
    if type(gate_metal3_bridge) is not bool or gate_metal3_bridge and not gate_metal2_routes:
        raise ValueError('Residual Metal3 bridge requires explicit preceding Metal2 routes')
    request=records.validate_request(request,'phase_cell')
    parameters=phase_cell._parameters(request)
    for role in ('series','shunt'):
        mos_parameter_agreement(pdk_source,parameters[role+'_width_um'],parameters['gate_length_um'],parameters[role+'_fingers'])
    source=Path(pdk_source).resolve(); name=_pdk(source)
    target=Path(destination); target.mkdir(parents=True,exist_ok=False)
    tech=json.loads((source/'sg13g2_tech.json').read_text(encoding='utf-8'))
    grid_um=float(tech['techParams']['grid'])
    kl=pya.Layout(); kl.dbu=grid_um
    top=kl.create_cell('array_binary_phase_process')
    devices=[]; terminals=[];gate_resistors=[]
    span=_snap(parameters['reference_length_um'],grid_um)
    extra=_snap(parameters['delay_extra_length_um']/2,grid_um)*2
    if span<80 or extra<80:
        raise ValueError('This process floorplan needs reference length >=80 um and delay extra >=80 um')
    # The layer-bound line width is an explicit physical candidate, not a
    # claim that it yields 50 ohms or eps_eff=4 in the selected process.
    width_um=4.; branch_y={'reference':0.,'delay':100.}
    for device,role,branch,drain,source_net,gate in phase_cell.DEVICES:
        cell,pp=_make_cell(kl,source,name,'rfnmos',device,dict(
            w=f'{parameters[role+"_width_um"]:.12g}u',
            ws=f'{parameters[role+"_width_um"]/parameters[role+"_fingers"]:.12g}u',
            l=f'{parameters["gate_length_um"]:.12g}u',ng=parameters[role+'_fingers']))
        pins=_mos_pins(kl,cell)
        access=None
        if access_variant is not None:
            from .physical_parallel_access import apply as apply_access
            access=apply_access(kl,cell,pdk_source=source,
                fingers=parameters[role+'_fingers'],pins=pins)
        is_input=device.startswith('m_in_')
        xy=[-35. if is_input else span+20.,branch_y[branch]+(20. if role=='series' else 40.)]
        xy=[_snap(v,grid_um) for v in xy]
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans(round(xy[0]/kl.dbu),round(xy[1]/kl.dbu))))
        nets={'D':drain,'G':('g_'+device if gate_resistance_ohm is not None else gate),'S':source_net,'TIE':'0'}
        for pin in pins:
            pin=deepcopy(pin); pin['id']=request['component_id']+'.'+device+'.'+pin['terminal']
            pin['device_id']=request['component_id']+'.'+device
            pin['circuit_binding']=dict(device=device,pin={'TIE':'b'}.get(pin['terminal'],pin['terminal'].lower()),net=nets[pin['terminal']])
            pin['position_m']=[(pin['anchor_um'][i]+xy[i])*1e-6 for i in range(2)]
            pin['polygon_um']=[[p[i]+xy[i] for i in range(2)] for p in pin['polygon_um']]
            terminals.append(pin)
        devices.append({'id':request['component_id']+'.'+device,'name':device,'role':role,'branch':branch,
                        'parameters':pp,'position_m':[v*1e-6 for v in xy], 'model':'sg13_lv_nmos','rfmode':1,
                        'cell_name':cell.name,'terminal_nets':nets,'ownership':'compact_model',
                        'external_em_included':False,'scope':'Actual PDK RF MOS PCell; compact access owned by PSP pre_layout=1'})
        if access is not None:
            devices[-1].update(access_variant=access_variant,parallel_access=access,
                ownership='compact_intrinsic_plus_external_access_partition_pending',
                scope='Actual PDK MOS plus explicit M2/Via2/M3 access; added access is not admitted as PSP intrinsic')
    if gate_resistance_ohm is not None:
        from . import process_terminals,process_stack
        source_stack=process_stack.manifest(source)
        sizing=resistor_parameters(source,gate_resistance_ohm)
        for index,(device,role,branch,drain,source_net,gate) in enumerate(phase_cell.DEVICES):
            ident=device+'_gate'
            cell,pp,pins=process_terminals.generate_pcell(kl,source,name,'rhigh',ident,sizing['parameters'],source_stack)
            if {pin['terminal'] for pin in pins}!={'PLUS0','MINUS0'}:
                raise ValueError('Unexpected source resistor terminal identity')
            # Separate source cells in the reserved interior gap. No route or
            # substrate connection is implied by this explicit placement.
            box=cell.bbox();x=20.+(index%4)*35.;y=32.+(index//4)*30.
            xy=[_snap(x-box.left*kl.dbu,grid_um),_snap(y-box.bottom*kl.dbu,grid_um)]
            top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans(round(xy[0]/kl.dbu),round(xy[1]/kl.dbu))))
            for pin in pins:
                terminal=process_terminals.transform_terminal(pin,component_id=request['component_id'],device_id=ident,
                    offset_um=xy,circuit_binding={'device':ident,'pin':'1' if pin['terminal']=='PLUS0' else '2',
                    'net':gate if pin['terminal']=='PLUS0' else 'g_'+device})
                terminals.append(terminal)
            gate_resistors.append({'id':request['component_id']+'.'+ident,'name':ident,'cell_name':cell.name,
                'parameters':pp,'position_m':[v*1e-6 for v in xy],**sizing,
                'model':'rhigh','model_binding':'local_model_card_dimensions_bound_not_characterized','substrate_contact':'unresolved',
                'terminal_nets':{'PLUS0':gate,'MINUS0':'g_'+device},'ownership':'passive_compact_pending',
                'external_em_included':False,'role':'gate_bias_resistor'})
    stack=existing_layout.read_technology(existing_layout.ASSETS/'SG13G2.xml')
    line_layer=next(l for l in stack['layers'] if l['name']=='TopMetal2')
    return_layer=next(l for l in stack['layers'] if l['name']=='Metal1')
    paths={'reference':[(0.,0.),(span,0.)],
           'delay':[(0.,100.),(0.,100.+extra/2),(span,100.+extra/2),(span,100.)]}
    line_records=[]; ports=[]
    signal_index=kl.layer(line_layer['gds_layer'],0); return_index=kl.layer(return_layer['gds_layer'],0)
    for branch,points in paths.items():
        path=pya.Path([pya.Point(round(x/kl.dbu),round(y/kl.dbu)) for x,y in points],round(width_um/kl.dbu))
        top.shapes(signal_index).insert(path)
        low_y=min(p[1] for p in points)-12.; high_y=max(p[1] for p in points)+12.
        top.shapes(return_index).insert(pya.Box(round(-12/kl.dbu),round(low_y/kl.dbu),round((span+12)/kl.dbu),round(high_y/kl.dbu)))
        identity=request['component_id']+'.tl_'+('ref' if branch=='reference' else 'dly')
        line_records.append({'id':identity,'branch':branch,'layer_id':'layer.TopMetal2','return_layer_id':'layer.Metal1',
            'centerline_m':[[x*1e-6,y*1e-6] for x,y in points], 'width_m':width_um*1e-6,
            'length_m':sum(math.dist(a,b) for a,b in zip(points,points[1:]))*1e-6,
            'material':line_layer['material'], 'ownership':'passive_em', 'extraction':'not_run',
            'circuit_surrogate_binding':False})
        for end,point in zip(('a','b'),(points[0],points[-1])):
            signal_z=(line_layer['z_min_um']+line_layer['thickness_um']/2)*1e-6
            return_z=(return_layer['z_min_um']+return_layer['thickness_um']/2)*1e-6
            x,y=(p*1e-6 for p in point)
            ports.append({'id':identity+'.'+end,'physical_kind':'lumped_terminal',
                'signal_terminal_id':identity+'.signal_'+end,'return_terminal_id':identity+'.return_'+end,
                'reference_plane':{'origin_m':[x,y,signal_z],'normal':[-1,0,0] if end=='a' else [1,0,0]},
                'integration_path_m':[[x,y,return_z],[x,y,signal_z]],
                'positive_voltage':'signal minus local Metal1 return','reference_impedance_ohm':50.,
                'wave_definition':records.WAVE_DEFINITION,'current_direction':'into_component',
                'extraction_role':'characterization','solver_admission':'requires port-sheet/native lowering checks'})
    gds=target/'phase-cell.gds'; kl.write(str(gds))
    scene=existing_layout.import_gds(gds,existing_layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=REVISION)
    scene['component_id']=request['component_id']; scene['architecture']=request['architecture']
    scene['design_revision_id']=request['design_revision_id']
    layer_lookup={row['id']:row for row in scene['layers']}
    for shape in scene['flattened_shapes']:
        inside=shape['cell_path']!=top.name
        if inside:
            device_name=shape['cell_path'].rsplit(':',1)[-1]
            if device_name not in {d['name'] for d in devices+gate_resistors}:
                raise ValueError('Unexpected PCell hierarchy: cannot assign compact-model ownership')
            shape['instance_id']=request['component_id']+'.'+device_name
            shape['mapping']='exact_source_pcell'
        shape['ownership']='compact_model' if inside else 'passive_em'
        if inside and access_variant is not None and device_name in {d['name'] for d in devices}:
            shape['ownership']='compact_intrinsic_plus_external_access_partition_pending'
        shape['external_em_included']=not inside and layer_lookup[shape['layer_id']]['passive_em_eligible']
    scene['parameters']=parameters
    scene['parameter_bounds']={**phase_cell.GEOMETRY,**phase_cell.LENGTHS}
    scene['coverage']={'scope':'Eight actual PDK MOS cells plus both line/return structures; selector/control escapes unresolved',
        'passive_em':'not_extracted','evidence':'generated_pdk_geometry','drc':'not_run','lvs':'not_run',
        'missing_physical_structures':['Selector local escapes','Gate/control routes','Selector physical return ties']}
    manifest={'schema':'metahz.rfic-array-physical-component/1','component_id':request['component_id'],
        'design_revision_id':request['design_revision_id'],'architecture':request['architecture'],
        'variant':'ihp_sg13g2_switched_line_process_candidate','technology_ref':technology.TECHNOLOGY_ID,
        'generator_revision':REVISION,'fabrication_grid_m':grid_um*1e-6,'devices':devices,'gate_resistors':gate_resistors,'terminals':terminals,
        'lines':line_records,'ports':ports,'parameters':parameters,
        'unresolved_terminals':[{'device_id':d['id'],'terminal':'bn','reason':'Local rhigh model has third bulk terminal; generated resistor has no physical bulk pin/tie'} for d in gate_resistors],
        'realized_parameters':{'reference_length_um':span,'delay_extra_length_um':extra},
        'scene_ref':'phase-cell-scene.yaml','gds_ref':'phase-cell.gds','stack':stack,
        'connectivity':{'status':'incomplete','is_foundry_lvs':False,
            'unresolved_connections':[{'terminal_id':t['id'],'net':t['circuit_binding']['net'],
                'reason':'Device pin is exact; external selector escape, gate/control and return routing not yet generated'} for t in terminals],
            'scope':'Two continuous line/return structures and eight actual PDK cells, not a routed complete phase cell'},
        'ownership':{'device_intrinsic_and_local_access':'PSP compact model pre_layout=1',
                     'lines_and_lower_returns':'passive_em_pending','external_selector_routes':'not_generated'},
        'solver_mapping':{'state_independent_passive_geometry':True,'device_regions_excluded':True,
            'backend':'unselected','admission':'blocked','blockers':['LOCAL_SELECTOR_ROUTING_MISSING','PASSIVE_EXTRACTION_MISSING',
                'DEVICE_ACCESS_BOUNDARY_UNVALIDATED','DIELECTRIC_LOSS_MODEL_MISSING']},
        'qualification':{'generated_geometry':True,'drc':'not_run','lvs':'not_run','em':'not_extracted',
                         'physical_rf':False,'fabrication_ready':False}}
    if access_variant is not None:
        manifest['access_variant']=access_variant
        manifest['variant']+='_'+access_variant
        manifest['ownership']['device_intrinsic_and_local_access']='PSP intrinsic; added M2/Via2/M3 external access partition/extraction pending'
        manifest['solver_mapping']['blockers'].append('PARALLEL_ACCESS_PARASITIC_PARTITION_MISSING')
        scene['access_variant']=access_variant
    if gate_bias_routes:
        from .process_repair import route_phase_gate_bias,GATE_VERSION
        scene,manifest=route_phase_gate_bias(scene,manifest,gds,pdk_source=source)
        manifest['variant']+='_gate_bias_routes_v1'
        manifest['generator_revision']=GATE_VERSION
    if gate_escapes:
        from .process_repair import route_phase_gate_escapes,ESCAPE_VERSION
        scene,manifest=route_phase_gate_escapes(scene,manifest,gds,pdk_source=source)
        manifest['variant']+='_gate_via1_escapes_v1'
        manifest['generator_revision']=ESCAPE_VERSION
        manifest['solver_mapping']['blockers'].append('GATE_ESCAPE_PARASITIC_PARTITION_MISSING')
    if gate_metal2_routes:
        from .process_repair import route_phase_gate_metal2,GATE_M2_VERSION
        scene,manifest=route_phase_gate_metal2(scene,manifest,gds,pdk_source=source)
        manifest['variant']+='_gate_metal2_bias_v3'
        manifest['generator_revision']=GATE_M2_VERSION
        manifest['solver_mapping']['blockers'].append('GATE_METAL2_ROUTE_NATIVE_AND_PARASITIC_QUALIFICATION_MISSING')
    if gate_metal3_bridge:
        from .process_repair import route_phase_gate_metal3,GATE_M3_VERSION
        scene,manifest=route_phase_gate_metal3(scene,manifest,gds,pdk_source=source)
        manifest['variant']+='_gate_metal3_bridge_v1'
        manifest['generator_revision']=GATE_M3_VERSION
        manifest['solver_mapping']['blockers'].append('GATE_METAL3_BRIDGE_NATIVE_AND_PARASITIC_QUALIFICATION_MISSING')
    if body_variant is not None:
        manifest=bind_common_phase_body(manifest,pdk_source=source)
        scene['body_contract']=deepcopy(manifest['body_contract'])
    if body_escapes:
        from .process_repair import route_phase_body_escapes,BODY_ESCAPE_VERSION
        scene,manifest=route_phase_body_escapes(scene,manifest,gds,pdk_source=source)
        manifest['variant']+='_body_via1_access_v1';manifest['generator_revision']=BODY_ESCAPE_VERSION
        manifest['solver_mapping']['blockers'].append('BODY_ACCESS_NATIVE_AND_PARASITIC_QUALIFICATION_MISSING')
    if body_metal2_trunk:
        from .process_repair import route_phase_body_metal2,BODY_M2_VERSION
        scene,manifest=route_phase_body_metal2(scene,manifest,gds,pdk_source=source)
        manifest['variant']+='_body_metal2_trunk_v1';manifest['generator_revision']=BODY_M2_VERSION
        manifest['solver_mapping']['blockers'].append('BODY_TRUNK_NATIVE_AND_PARASITIC_QUALIFICATION_MISSING')
    if body_metal3_bridge:
        from .process_repair import route_phase_body_metal3,BODY_M3_VERSION
        scene,manifest=route_phase_body_metal3(scene,manifest,gds,pdk_source=source)
        manifest['variant']+='_body_metal3_bridge_v1';manifest['generator_revision']=BODY_M3_VERSION
        manifest['solver_mapping']['blockers'].append('BODY_BRIDGE_NATIVE_AND_PARASITIC_QUALIFICATION_MISSING')
    yaml_io.write_yaml(target/'phase-cell-scene.yaml',records.transport(scene),max_bytes=32*1024**2)
    yaml_io.write_yaml(target/'phase-cell-manifest.yaml',records.transport(manifest),max_bytes=16*1024**2)
    return records.transport(manifest)


def build_matching_library(destination, *, pdk_source):
    """Reuse genuine IHP capacitor/resistor/inductor source generators.

    Their nominal targets are preserved and explicitly differ from the native
    pilot's ideal matching. No result is transplanted onto this geometry.
    """
    target=Path(destination); target.mkdir(parents=True,exist_ok=False)
    result=existing_layout.generate_pdk_component_candidates(pdk_source,target/'matching-library.gds')
    result['variant']='ihp_sg13g2_matching_library_candidates'
    result['native_pilot_binding']=False
    result['physical_rf_qualified']=False
    yaml_io.write_yaml(target/'matching-library.yaml',result)
    return result
