"""Two real process spiral bias-feed candidates, with exact private placement.

The retained L8=1uH cards are historical diagnostic fixtures. Source-estimated
spiral L/R is not a compact or extracted circuit model. This operation emits
actual masks, finite terminals and circuit-interface obligations; lowering to
an executable replacement circuit fails until an admitted impedance exists.
"""
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import importlib
import json
import math
import re
from metaclaw_core import yaml_io, rfdesign
from metaclaw_core.rfdesign.process_geometry import source_input
from metaclaw_core.rfdesign.records import identifier,same
from . import amplifier_two_stage_routes as base,physical_components as pc,process_terminals,process_stack
from . import amplifier_output_block as output_block

SCHEMA='metahz.rfic-two-ce-bias-feed-source/1'
VERSION='source-spiral-bias-feed-20261005-v2'
NATIVE_VERSION='source-spiral-bias-feed-native-bound-20261005-v2'
MATCHING_VERSION='source-spiral-bias-feed-matching-parent-20261005-v3'
LEGACY_PLACEMENT_POLICY='orthogonal_0_90_first32_v1'
PLACEMENT_POLICY='orthogonal_four_balanced_least32_v2'
IDS=('LS1_L8','LS2_L8')


def recipe(pdk_source,*,diameter_um=None):
    """Use the local one-turn PCell defaults and its actual Tcl estimator."""
    root=Path(pdk_source).resolve(strict=True);wrapper=root/'ihp/inductor2_code.py';generator=root/'ihp/inductors_code.py';callback=root/'callbacks/inductor_cb.tcl'
    wt=wrapper.read_text();gt=generator.read_text();script=callback.read_text()
    def unique(pattern,text):
        values=re.findall(pattern,text,re.M)
        if len(values)!=1:raise ValueError('Reviewed unique inductor source declaration missing')
        return float(values[0])
    minimum=unique(r"^\s*DMIN\s*=\s*'([0-9.]+)u'",wt)
    width=unique(r"^\s*defW\s*=\s*'([0-9.]+)u'",gt);space=unique(r"^\s*defS\s*=\s*'([0-9.]+)u'",gt)
    maximum=unique(r'^\s*set tmpDmaxS ([0-9.]+)u\s*$',script)
    if re.findall(r'^\s*NR\s*=\s*(\d+)\s*$',wt,re.M)!=['1'] or "grid = 0.01" not in gt:raise ValueError('Reviewed one-turn generator/grid changed')
    diameter=minimum if diameter_um is None else diameter_um
    if type(diameter) not in (int,float) or not math.isfinite(diameter) or not minimum<=diameter<=maximum or abs(diameter/.01-round(diameter/.01))>1e-7:
        raise ValueError('Explicit in-range exact10nm source spiral diameter required')
    try:
        import tkinter
    except ImportError as error:
        raise RuntimeError('BLOCKED_MISSING_TCL_ESTIMATOR: physical coil recipe requires tkinter and its Tcl runtime') from error
    try:
        interpreter=tkinter.Tcl()
    except tkinter.TclError as error:
        raise RuntimeError('BLOCKED_MISSING_TCL_ESTIMATOR: physical coil recipe could not initialize its Tcl runtime') from error
    package=pc._pdk(root);utility=importlib.import_module(package+'.ihp.utility_functions')
    if diameter<utility.inductor_minD(width,space,1,.01):raise ValueError('Source would silently enlarge requested diameter')
    parameters={'nr_r':1,'w':width*1e-6,'s':space*1e-6,'d':diameter*1e-6};values={}
    interpreter.createcommand('iPDK_getCurrentInst',lambda:'physical_bias_feed')
    interpreter.createcommand('iPDK_getParamValue',lambda name,cell:format(parameters[name],'.17g'))
    interpreter.createcommand('iPDK_setParamValue',lambda name,value,cell:values.__setitem__(name,float(value)) or '')
    interpreter.createcommand('Stof',lambda value:format(float(value),'.17g'));interpreter.createcommand('Ftos',lambda value,precision:format(float(value),'.17g'))
    start=script.index('proc inductor_L {} {');end=script.index('\nproc inductor_d',start)
    interpreter.eval(script[start:end]);interpreter.call('inductor_L')
    if set(values)!={'lEstim','rEstim'} or any(not math.isfinite(v) or v<=0 for v in values.values()):raise ValueError('Invalid actual source quasistatic estimate')
    return dict(version=VERSION,generator='inductor2',parameters={'w':f'{width:.12g}u','s':f'{space:.12g}u','d':f'{diameter:.2f}u','nr_r':1,
        'blockqrc':True,'subE':False,'lEstim':format(values['lEstim'],'.17g'),'rEstim':format(values['rEstim'],'.17g')},
        diameter_um=diameter,width_um=width,spacing_um=space,turns=1,source_grid_um=.01,
        estimate_H=values['lEstim'],estimate_ohm=values['rEstim'],estimate_scope='actual PDK inductor_L quasistatic estimate only; not RF impedance or1uH equivalence',
        source_files=[str(wrapper),str(generator),str(callback)],compact_model=None,extracted_model=None,
        ownership='entire finite coil/access/substrate coupling external EM pending; no simultaneous ideal L8 model',
        physical_qualified=False,rf_qualified=False)


def model_inventory(pdk_source):
    """Retained local files only; an absent admitted model is a concrete gate."""
    root=Path(pdk_source).resolve().parents[3]/'libs.tech/ngspice/models';matches=[];files=[]
    for path in sorted(root.glob('*.lib')):
        files.append(str(path))
        for line in path.read_text(errors='strict').splitlines():
            if re.match(r'\s*\.subckt\s+inductor\w*\b',line,re.I):matches.append(dict(path=str(path),declaration=line))
    if not files:raise FileNotFoundError('Actual local ngspice model library unavailable')
    return dict(source_root=str(root),files=files,inductor_declarations=matches,
        admitted_circuit_model=None,gate='NO_ADMITTED_SPIRAL_CIRCUIT_MODEL' if not matches else 'FOUND_MODEL_REQUIRES_DOMAIN_AND_OWNERSHIP_ADMISSION')


def _region(layout,cell):
    """All actual source drawing polygons, including holes and recognition masks."""
    import pya
    result=pya.Region()
    for index in layout.layer_indices():
        iterator=cell.begin_shapes_rec(index);iterator.shape_flags=pya.Shapes.SRegions
        result+=pya.Region(iterator)
    return result.merged()


def _layer_regions(layout,cell):
    """Retain actual masks separately for provenance, never for exclusion waiver."""
    import pya
    result={}
    for index in layout.layer_indices():
        iterator=cell.begin_shapes_rec(index);iterator.shape_flags=pya.Shapes.SRegions
        region=pya.Region(iterator).merged()
        if not region.is_empty():
            info=layout.get_info(index);result[(info.layer,info.datatype)]=region
    return result


def _translation_candidates(occupied,rotated,*,width,height,gap,maximum_candidates=200000):
    """Exact polygon configuration boundaries supplement the old bbox catalogue.

    Minkowski arithmetic is only candidate discovery. Every candidate is checked
    against the original exact masks below. No rounded/approximated configuration
    polygon grants placement. Degenerate/narrow unsampled translations remain
    explicitly outside an infeasibility claim.
    """
    import pya
    box=rotated.bbox();xmin=-box.left;xmax=width-box.right;ymin=-box.bottom;ymax=height-box.top
    if xmin>xmax or ymin>ymax:return [],{'bbox_candidates':0,'polygon_candidates':0,'scope':'part extent exceeds reservation'}
    xs={xmin,xmax};ys={ymin,ymax}
    for polygon in occupied.each():
        b=polygon.bbox();xs.update((b.right+gap-box.left,b.left-gap-box.right));ys.update((b.top+gap-box.bottom,b.bottom-gap-box.top))
    if len(xs)*len(ys)>maximum_candidates:raise ValueError('Source placement bbox catalogue exceeds finite candidate guard')
    old=sorted({(x,y) for x in xs for y in ys if xmin<=x<=xmax and ymin<=y<=ymax},key=lambda p:(p[1],p[0]))
    forbidden=pya.Region();reflected=rotated.transformed(pya.Trans(2,False,0,0));excluded=occupied.sized(gap).merged()
    # For translated P, (P+t) intersects O exactly when t belongs to O+(-P).
    # Retain holes in both operands using the documented native polygon API.
    for polygon in reflected.each():forbidden+=excluded.minkowski_sum(polygon)
    frame=pya.Region(pya.Box(xmin-1,ymin-1,xmax+1,ymax+1));forbidden=(forbidden&frame).merged()
    free=(frame-forbidden).merged();points=set(old)
    for region in (free,forbidden):
        for polygon in region.each():
            contours=[list(polygon.each_point_hull()),*[list(polygon.each_point_hole(i)) for i in range(polygon.holes())]]
            for contour in contours:
                for vertex in contour:
                    for dx in (-1,0,1):
                        for dy in (-1,0,1):
                            x,y=vertex.x+dx,vertex.y+dy
                            if xmin<=x<=xmax and ymin<=y<=ymax:points.add((x,y))
                    if len(points)>maximum_candidates:raise ValueError('Source polygon placement catalogue exceeds finite candidate guard')
    extra=sorted(points-set(old),key=lambda p:(p[1],p[0]))
    return old+extra,dict(bbox_candidates=len(old),polygon_candidates=len(extra),
        free_translation_region_count=free.count(),
        scope='integer translation candidates from full configuration polygon boundaries; exact original-mask acceptance; not global infeasibility')


def _layer_identity(mask,stack):
    names=sorted(name for name,value in stack['layer_purposes'].items() if tuple(value)==mask)
    physical=[row['role'] for row in stack['layers'] if (row['gds_layer'],row['datatype'])==mask]
    if 'PWell.block' in names:role='semiconductor_domain_mask'
    elif 'IND.drawing' in names:role='device_recognition_mask'
    elif 'NoRCX.drawing' in names:role='extraction_exclusion_mask'
    elif names and all(name.endswith('.nofill') for name in names):role='fill_exclusion_mask'
    elif physical:role='process_'+physical[0]
    else:role='source_mask_unresolved'
    return dict(gds_layer=mask[0],datatype=mask[1],source_layer_names=names,role=role,
        source_locator=stack['layer_purpose_source'],overlap_permission='NOT_ESTABLISHED')


def collision_provenance(original_layers,part_layers,*,rotation_deg,translation_dbu,gap,stack):
    """Classify retained collisions without declaring any cross-layer exemption."""
    import pya
    transform=pya.Trans(rotation_deg//90,False,*translation_dbu);rows=[]
    for source_mask,source_region in sorted(part_layers.items()):
        placed=source_region.transformed(transform)
        for occupied_mask,occupied_region in sorted(original_layers.items()):
            excluded=occupied_region.sized(gap);hit=placed&excluded
            if hit.is_empty():continue
            direct=placed&occupied_region
            rows.append(dict(candidate_mask=_layer_identity(source_mask,stack),occupied_mask=_layer_identity(occupied_mask,stack),
                direct_overlap_area_dbu2=direct.area(),exclusion_overlap_area_dbu2=hit.area(),
                requires_unestablished_overlap_permission=not direct.is_empty()))
    return dict(policy='all_actual_masks_cross_layer_exclusion_retained',additional_design_gap_dbu=gap,
        collisions=rows,process_rule_pass=False,semiconductor_domain_status='NOT_VERIFIED')


def _placement_policy(pdk_source,witness):
    """Bind the local reasons that marker polygons cannot simply be discarded."""
    root=Path(pdk_source).resolve();deck=root.parent.parent/'tech/lvs/rule_decks'
    required={deck/'general_derivations.lvs':[
        'pwell_allowed = CHIP.not(pwell_block)',
        'topmetal1_con = topmetal1.not(topmetal1_res).not(ind_drw)',
        'topmetal2_con = topmetal2.not(topmetal2_res).not(ind_drw)'],
        deck/'ind_derivations.lvs':[
        'ind_core_ = ind_wind.join(ind_cross).and(ind_drw).merged.not(ind_exc)',
        'ind2_sub2 = pwell_block.and(ind_drw).interacting(ind2_core).sized(1.nm)']}
    sources=[]
    for path,statements in required.items():
        witness.file(path);text=path.read_text()
        if any(line not in text for line in statements):raise ValueError('Reviewed inductor placement/recognition semantics changed')
        sources.append(dict(path=str(path),statements=statements))
    return dict(policy='all_source_masks_excluded_across_layers',overlap_exemptions=[],
        domain_and_recognition_sources=sources,
        justification='IND changes conductor/core recognition and PWell:block changes semiconductor domain; no marker-overlap permission established',
        design_gap_is_process_rule=False,selected_process_rules_executed=False)


def place_fixed(original,parts,*,width,height,gap,allow_rotate=True,policy_version=LEGACY_PLACEMENT_POLICY,cancelled=None):
    """Fixed original geometry; candidates from bounds, acceptance full polygons.

    Gap is a design placement choice, not a foundry inter-device rule. This
    deterministic search is deliberately finite; failure is not infeasibility.
    Unversioned capacitor callers retain their original persisted record. New
    bias-source producers explicitly select the four-orientation policy.
    """
    import pya
    if type(policy_version) is not str or policy_version not in (LEGACY_PLACEMENT_POLICY,PLACEMENT_POLICY):
        raise ValueError('Known explicit placement policy required')
    if cancelled is not None and not callable(cancelled):raise TypeError('Cancellation must be callable')
    def check_cancelled():
        if cancelled is not None and cancelled():raise KeyboardInterrupt('Source placement cancelled')
    check_cancelled()
    legacy=policy_version==LEGACY_PLACEMENT_POLICY
    if any(type(v) is not int or v<=0 for v in (width,height)) or type(gap) is not int or gap<0 or type(allow_rotate) is not bool:
        raise ValueError('Exact integer source grid, finite extent and declared gap required')
    if not parts or original.is_empty() or any(v.is_empty() for v in parts.values()):raise ValueError('Actual nonempty source masks required')
    extent=pya.Region(pya.Box(0,0,width,height))
    if not (original-extent).is_empty():raise ValueError('Original source already leaves private reservation')
    occupied=original.merged();placements={};diagnostics=[];search=[]
    angles=((0,1) if legacy else (0,1,2,3)) if allow_rotate else (0,)
    policy={} if legacy else dict(policy_version=policy_version)
    for identity in sorted(parts):
        check_cancelled()
        accepted=None;blocked=[]
        for angle in angles:
            check_cancelled()
            rotated=parts[identity].transformed(pya.Trans(angle,False,0,0));box=rotated.bbox()
            points,method=_translation_candidates(occupied,rotated,width=width,height=height,gap=gap)
            check_cancelled()
            attempted=dict(device_id=identity,rotation_deg=angle*90,**method);search.append(attempted)
            retained=[];tested=0;obstructed=0;outside=0
            exclusion=occupied.sized(gap).merged()
            for x,y in points:
                check_cancelled()
                tested+=1
                transform=pya.Trans(angle,False,x,y);candidate=parts[identity].transformed(transform)
                if not (candidate-extent).is_empty():outside+=1;continue
                intrusion=candidate&exclusion
                if not intrusion.is_empty():
                    obstructed+=1
                    row=dict(rotation_deg=angle*90,translation_dbu=[x,y],overlap_area_dbu2=intrusion.area())
                    if legacy:
                        if len(blocked)<32:blocked.append(row)
                    else:
                        # Equal bounded capacity per allowed orientation. Late
                        # low-overlap sites must replace early worse sites.
                        retained.append(row)
                        retained.sort(key=lambda r:(r['overlap_area_dbu2'],r['translation_dbu'][1],r['translation_dbu'][0]))
                        del retained[32//len(angles):]
                    continue
                accepted=(transform,candidate);break
            if not legacy:
                blocked.extend(retained)
                attempted.update(tested_candidate_count=tested,obstructed_candidate_count=obstructed,
                    outside_candidate_count=outside,retained_obstruction_count=len(retained))
            if accepted:break
        if not accepted:
            diagnostics.append(dict(code='NO_NONOVERLAPPING_FIXED_SOURCE_PLACEMENT',device_id=identity,
                unrotated_source_bounds_dbu=[parts[identity].bbox().left,parts[identity].bbox().bottom,parts[identity].bbox().right,parts[identity].bbox().top],
                reservation_size_dbu=[width,height],retained_obstructions=blocked,
                scope=('finite tested0/90degree bbox+polygon-configuration catalogue with full all-mask overlap; not global infeasibility' if legacy
                    else 'finite tested orthogonal orientations from recorded search; bbox+polygon-configuration catalogue with full all-mask overlap; balanced least-area obstructions, at most32; not global infeasibility')))
            return dict(status='blocked_no_fit',placements=placements,diagnostics=diagnostics,search=search,**policy)
        check_cancelled()
        trans,area=accepted;placements[identity]=dict(rotation_deg=trans.angle*90,mirror=False,translation_dbu=[trans.disp.x,trans.disp.y])
        occupied=(occupied+area).merged()
    return dict(status='placed_unrouted_bias_feeds',placements=placements,diagnostics=[],search=search,
        screen='exact full source masks and holes; no original movement; conservative all-layer exclusion',gap_dbu=gap,process_rules_verified=False,**policy)


def circuit_interfaces(original,parts,terminals):
    leaves={r['id']:r for r in original['topology']['leaves']};pins={p['id']:p for p in terminals};bindings=[]
    for stage,identity in enumerate(IDS,1):
        leaf=leaves[identity]
        if leaf['terminals']!=[f'S{stage}_VCC',f'S{stage}_COLLECTOR'] or float(leaf['source_tail'][0])!=1e-6 or leaf['ownership']!='unextracted_circuit_fixture':
            raise ValueError('Exact original internal diagnostic choke binding required')
        ids=[f'pa_ch_00.{identity}.LA',f'pa_ch_00.{identity}.LB']
        bindings.append(dict(id=identity,historical_leaf=deepcopy(leaf),new_primitive='finite_process_spiral_network',recipe=deepcopy(parts[identity]),
            port_order=['LA','LB'],intended_nodes=deepcopy(leaf['terminals']),finite_terminal_ids=ids,
            finite_source_available=all(i in pins for i in ids),compact_model=None,extracted_impedance=None,
            executable_lowering='BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE',historical_1uH_equivalence=False,
            ownership='new coil and access external extraction; omit historical ideal L8 when lowering this new topology'))
    return bindings


def lower_circuit(record):
    if record.get('schema')!=SCHEMA:raise ValueError('Known physical bias-feed source required')
    raise ValueError('BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE: no executable L8 replacement; source Tcl estimate is not an admitted circuit model')


def _inputs(development_root,readback_root,*,pdk_source,artifact_id,diameters_um=(None,None),gap_um=20.,allow_rotate=True,base_route_root=None,native_policy=False,omitted_marker_stage=None,parent_readback_root=None,matching_parent=False,placement_policy_version=LEGACY_PLACEMENT_POLICY):
    """Recompute source geometry without publishing or trusting stored verdicts."""
    import pya
    identifier(artifact_id,'artifact_id')
    if type(placement_policy_version) is not str or placement_policy_version not in (LEGACY_PLACEMENT_POLICY,PLACEMENT_POLICY):
        raise ValueError('Known explicit placement policy required')
    if type(native_policy) is not bool or omitted_marker_stage is not None and (type(omitted_marker_stage) is not int or omitted_marker_stage not in (1,2)):
        raise ValueError('Exact native policy and independent marker control required')
    if omitted_marker_stage is not None and not native_policy:raise ValueError('Legacy bias feed has no marker controls')
    if parent_readback_root is not None and not native_policy:raise ValueError('Legacy source cannot inherit native parent evidence')
    if type(matching_parent) is not bool or matching_parent and (not native_policy or base_route_root is None):raise ValueError('Explicit native-bound matching parent required')
    if len(diameters_um)!=2:raise ValueError('Exactly two explicit diameter choices required')
    parent_source=None
    if matching_parent:
        from . import amplifier_matching_layout as matching
        prior_parent,original,rows,witness=matching._verify(base_route_root)
        if (prior_parent['version']!=matching.FINITE_COLLECTOR_VERSION or prior_parent['status']!='screened_selected_matching' or prior_parent['omit_via1'] is not False
            or Path(prior_parent['source_root']).resolve()!=Path(development_root).resolve() or Path(prior_parent['source_readback_root']).resolve()!=Path(readback_root).resolve()
            or Path(prior_parent['pdk_source']).resolve()!=Path(pdk_source).resolve()):raise ValueError('Exact positive finite-collector matching ancestry required')
        input_root=Path(base_route_root).resolve();input_gds=input_root/matching.GDS
        _matching_parent_parts(prior_parent)
        parent_source=dict(kind='selected_matching',root=str(input_root),record=deepcopy(prior_parent));prior_route=deepcopy(prior_parent['prior_routes']['prior_base_route'])
        rows=dict(rows,matching_positive=_admit_matching_parent(input_root,parent_readback_root,prior_parent,witness))
    elif base_route_root is None:
        original,rows,witness=base._admit(development_root,readback_root);input_root=Path(development_root).resolve();input_gds=input_root/'two-stage.gds';prior_route=None
    elif native_policy and (Path(base_route_root)/'emitter-access.yaml').exists():
        from . import amplifier_emitter_access as emitter
        prior_parent,original,rows,witness=emitter._verify_inputs(base_route_root)
        if prior_parent.get('schema')!=emitter.PAIR_SCHEMA:raise ValueError('Both-stage positive emitter parent required')
        emitter.access_plans(prior_parent,positive_only=True)
        if Path(prior_parent['source_root']).resolve()!=Path(development_root).resolve() or Path(prior_parent['source_readback_root']).resolve()!=Path(readback_root).resolve():raise ValueError('Exact emitter ancestry required')
        input_root=Path(base_route_root).resolve();input_gds=input_root/'emitter-access.gds'
        parent_source=dict(kind='emitter_pair',root=str(input_root),record=deepcopy(prior_parent))
        prior_route=deepcopy(prior_parent['prior_base_route'])
        _admit_emitter_parent(input_root,parent_readback_root,prior_parent,witness)
    else:
        prior_route,original,rows,witness=base._verify_inputs(base_route_root)
        base.positive_routes(prior_route)
        if Path(prior_route['source_root']).resolve()!=Path(development_root).resolve() or Path(prior_route['source_readback_root']).resolve()!=Path(readback_root).resolve():raise ValueError('Exact positive base-route source required')
        input_root=Path(base_route_root).resolve();input_gds=input_root/'routed.gds'
        if native_policy:parent_source=dict(kind='base_route',root=str(input_root),record=deepcopy(prior_route))
    if parent_readback_root is not None and (parent_source is None or parent_source['kind'] not in ('emitter_pair','selected_matching')):
        raise ValueError('Native parent readback is scoped to the cumulative emitter or explicit matching parent')
    if artifact_id in {original['artifact_id'],*(r['request_binding']['geometry_artifact_id'] for r in rows.values())} or prior_route and artifact_id==prior_route['artifact_id']:
        raise ValueError('Distinct physical bias-feed source identity required')
    if parent_source and artifact_id==parent_source['record']['artifact_id']:raise ValueError('Fresh bias-feed parent identity required')
    pdk=Path(pdk_source).absolute()
    pcell_files=output_block._pcell_files(pdk)
    for _,path in pcell_files:witness.file(path)
    ngspice=pdk.resolve().parents[3]/'libs.tech/ngspice/models';witness.tree(ngspice)
    stack=process_stack.manifest(pdk);inventory=model_inventory(pdk);recipes={ident:recipe(pdk,diameter_um=d) for ident,d in zip(IDS,diameters_um)}
    layout=pya.Layout();layout.read(str(input_gds));top=layout.cell(base.source.TOP)
    if top is None or layout.dbu!=original['dbu_um']:raise ValueError('Original exact source top/grid required')
    if any(layout.cell(i) is not None for i in IDS):raise ValueError('Bias-feed cell identity already exists')
    if type(gap_um) not in (int,float) or not math.isfinite(gap_um) or gap_um<0:raise ValueError('Finite nonnegative design placement gap required')
    gap=base.source.exact._units(gap_um,layout.dbu);width,height=original['reservation_size_dbu']
    original_masks=_region(layout,top);original_layers=_layer_regions(layout,top)
    placement_policy=_placement_policy(pdk,witness);cells={};local_pins={};resolved={};shapes={};source_layers={}
    for identity in IDS:
        cell,params,pins=process_terminals.generate_pcell(layout,pdk,pc._pdk(pdk),'inductor2',identity,recipes[identity]['parameters'],stack)
        if {p['terminal']:p['layer'] for p in pins}!={'LA':'TopMetal2','LB':'TopMetal2'}:raise ValueError('Actual one-turn finite spiral pins differ')
        cells[identity]=cell;local_pins[identity]=pins;resolved[identity]=params;shapes[identity]=_region(layout,cell);source_layers[identity]=_layer_regions(layout,cell)
    placement=place_fixed(original_masks,shapes,width=width,height=height,gap=gap,allow_rotate=allow_rotate,policy_version=placement_policy_version)
    # Diagnostics retain semantic layer identity but never use it to drop an
    # exclusion. If a second coil fails, include any provisionally placed first
    # coil in the exact occupied-layer evidence; no partial parent is published.
    occupied_layers={mask:region.dup() for mask,region in original_layers.items()}
    for identity,move in placement['placements'].items():
        transform=pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu'])
        for mask,region in source_layers[identity].items():
            occupied_layers.setdefault(mask,pya.Region());occupied_layers[mask]+=region.transformed(transform)
    for diagnostic in placement['diagnostics']:
        if placement_policy_version==LEGACY_PLACEMENT_POLICY:
            samples=sorted(diagnostic['retained_obstructions'],key=lambda row:row['overlap_area_dbu2'])[:4]
        else:
            samples=[min((row for row in diagnostic['retained_obstructions'] if row['rotation_deg']==angle),
                key=lambda row:(row['overlap_area_dbu2'],row['translation_dbu'][1],row['translation_dbu'][0]))
                for angle in sorted({row['rotation_deg'] for row in diagnostic['retained_obstructions']})]
        diagnostic['layer_provenance_samples']=[dict(rotation_deg=row['rotation_deg'],translation_dbu=row['translation_dbu'],
            **collision_provenance(occupied_layers,source_layers[diagnostic['device_id']],rotation_deg=row['rotation_deg'],
                translation_dbu=row['translation_dbu'],gap=gap,stack=stack)) for row in samples]
        diagnostic['layer_provenance_scope']=('up to four least-area retained catalogue obstructions; no overlap exemptions inferred'
            if placement_policy_version==LEGACY_PLACEMENT_POLICY else 'one least-area retained obstruction per attempted orientation; no overlap exemptions inferred')
    terminals=[]
    for stage,identity in enumerate(IDS,1):
        if placement['status']=='blocked_no_fit':break
        move=placement['placements'][identity];x,y=move['translation_dbu'];rotation=move['rotation_deg']//90
        top.insert(pya.CellInstArray(cells[identity].cell_index(),pya.Trans(rotation,False,x,y)))
        dtrans=pya.DTrans(rotation,False,x*layout.dbu,y*layout.dbu)
        for pin in local_pins[identity]:
            terminals.append(process_terminals.transform_terminal(pin,component_id='pa_ch_00',device_id=identity,transform=dtrans,
                circuit_binding=dict(device=identity,pin=pin['terminal'],net=f'S{stage}_'+('VCC' if pin['terminal']=='LA' else 'COLLECTOR'),
                    binding_scope='physical spiral interface intent; access wiring and impedance unresolved')))
    # Always retain both exact standalone primitives even when the fixed PA
    # reservation rejects placement; do not publish a partial parent as success.
    primitive_top=layout.create_cell('BIAS_FEED_PRIMITIVES')
    for index,identity in enumerate(IDS):primitive_top.insert(pya.CellInstArray(cells[identity].cell_index(),pya.Trans((index*(width+gap)),0)))
    obligations=circuit_interfaces(original,recipes,terminals)
    collectors=[deepcopy(p) for p in original['terminals'] if p['id'] in {f'pa_ch_00.XS{s}_npn13G3.C' for s in (1,2)}]
    record=dict(schema=SCHEMA,version=VERSION,artifact_id=artifact_id,source_artifact_id=original['artifact_id'],source_binding=deepcopy(original['source_binding']),
        source_root=str(Path(development_root).resolve()),source_readback_root=str(Path(readback_root).resolve()),input_gds=str(input_gds),prior_base_route=prior_route,
        pdk_source=str(pdk),diameters_um=list(diameters_um),placement=placement,placement_policy=placement_policy,dbu_um=layout.dbu,top_cell=base.source.TOP,
        reservation_bounds_um=deepcopy(original['reservation_bounds_um']),reservation_size_dbu=[width,height],
        primitives=[dict(id=i,recipe=recipes[i],actual_pcell_parameters=resolved[i],source_pins=local_pins[i],source_bounds_dbu=[cells[i].bbox().left,cells[i].bbox().bottom,cells[i].bbox().right,cells[i].bbox().top]) for i in IDS],
        terminals=terminals,collector_route_targets=collectors,circuit_interfaces=obligations,local_model_inventory=inventory,
        connection_obligations=[dict(stage=s,from_terminal=f'pa_ch_00.LS{s}_L8.LB',to_terminal=f'pa_ch_00.XS{s}_npn13G3.C',
            source_layer='TopMetal2',destination_layer='Metal1',status='unrouted_full_stack_access_required') for s in (1,2)],
        supply_route_obligations=[dict(stage=s,terminal=f'pa_ch_00.LS{s}_L8.LA',net=f'S{s}_VCC',status='parent_supply_route_and_decoupling_unresolved') for s in (1,2)],
        physical_candidate_fit=placement['status']!='blocked_no_fit',canonical_parent_fit=False,parent_transform=None,
        body_access_qualified=False,physical_qualified=False,rf_qualified=False,adopted=False,
        circuit_lowering='BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE',stage_count=2)
    if native_policy:
        marker_path=pdk.resolve().parent.parent/'tech/lvs/rule_decks/layers_definitions.lvs'
        witness.file(marker_path)
        marker_statement='ind_drw  = get_polygons(27, 0)'
        if [line.strip() for line in marker_path.read_text(encoding='utf-8').splitlines()].count(marker_statement)!=1:
            raise ValueError('Exact source IND marker declaration required')
        record.update(version=MATCHING_VERSION if matching_parent else NATIVE_VERSION,source_options=dict(diameters_um=list(diameters_um),gap_um=gap_um,allow_rotate=allow_rotate),
            parent_source=parent_source,omitted_marker_stage=omitted_marker_stage,
            parent_readback_root=None if parent_readback_root is None else str(Path(parent_readback_root).resolve(strict=True)),
            marker_authority=dict(path=str(marker_path),statement=marker_statement,layer=[27,0]),
            control_scope='One source IND recognition marker only; unchanged conductor/pin masks, not a physical open',
            expected_recognized_device_count=(13 if matching_parent else 12)-(omitted_marker_stage is not None),
            native_execution='not_dispatched',supply_interfaces_connected=False,collector_interfaces_connected=False)
    if pcell_files!=output_block._pcell_files(pdk):raise ValueError('Actual consumed PCell source membership changed')
    witness.current();return record,original,rows,witness,layout,top,primitive_top


def build(development_root,readback_root,destination,*,pdk_source,artifact_id,diameters_um=(None,None),gap_um=20.,allow_rotate=True,base_route_root=None):
    """Historical generation; native-bound preparation is a separate API."""
    record,original,rows,witness,layout,top,primitives=_inputs(development_root,readback_root,pdk_source=pdk_source,
        artifact_id=artifact_id,diameters_um=diameters_um,gap_um=gap_um,allow_rotate=allow_rotate,base_route_root=base_route_root)
    out=base._destination(destination,witness);out.mkdir(parents=True,exist_ok=False)
    primitives.write(str(out/'bias-feed-primitives.gds'))
    if record['physical_candidate_fit']:top.write(str(out/'bias-feed-parent.gds'))
    (out/'historical-intended.sp').write_bytes((Path(development_root)/'intended.sp').read_bytes())
    yaml_io.write_yaml(out/'bias-feed.yaml',record,max_bytes=32*1024**2)
    if record['physical_candidate_fit']:_verify_gds(record['input_gds'],out/'bias-feed-parent.gds',record)
    witness.current();return record


def _marker_control(layout,record):
    """Only the admitted marker; conductor, exclusion and pin masks survive."""
    stage=record['omitted_marker_stage']
    if stage is None:return
    if type(stage) is not int or stage not in (1,2) or record['marker_authority']['layer']!=[27,0]:raise ValueError('Exact independent IND marker control required')
    cell=layout.cell(IDS[stage-1]);layer=layout.layer(27,0)
    if cell is None or cell.shapes(layer).is_empty():raise ValueError('Actual independent spiral marker unavailable')
    cell.shapes(layer).clear()


def _native_options(record):
    if record.get('schema')!=SCHEMA or record.get('version') not in (NATIVE_VERSION,MATCHING_VERSION):raise ValueError('Explicit native-bound bias-feed source required')
    matching=record['version']==MATCHING_VERSION
    # This decoder also serves recognition-only records. Full source admission
    # independently compares the complete regenerated placement in _verify_inputs.
    placement=record.get('placement',{})
    if not isinstance(placement,dict):raise ValueError('Actual placement record required')
    if 'policy_version' in placement:
        if type(placement['policy_version']) is not str or placement['policy_version']!=PLACEMENT_POLICY:
            raise ValueError('Known explicit placement policy required; legacy records omit the field')
        placement_policy_version=PLACEMENT_POLICY
    else:placement_policy_version=LEGACY_PLACEMENT_POLICY
    options=record.get('source_options')
    if not isinstance(options,dict) or set(options)!={'diameters_um','gap_um','allow_rotate'}:raise ValueError('Exact bias placement options required')
    if (type(options['allow_rotate']) is not bool or type(options['gap_um']) not in (int,float) or not math.isfinite(options['gap_um']) or options['gap_um']<0
        or not isinstance(options['diameters_um'],(list,tuple)) or len(options['diameters_um'])!=2
        or any(v is not None and (type(v) not in (int,float) or not math.isfinite(v) or v<=0) for v in options['diameters_um'])):
        raise ValueError('Finite exact source design options required')
    parent=record.get('parent_source')
    if parent is not None and (not isinstance(parent,dict) or set(parent)!={'kind','root','record'} or parent['kind'] not in ('base_route','emitter_pair','selected_matching')):
        raise ValueError('Exact source parent required')
    if matching!=(parent is not None and parent['kind']=='selected_matching'):raise ValueError('Matching-parent version and explicit source kind must agree')
    if matching and not isinstance(record.get('parent_readback_root'),str):raise ValueError('Exact matching native/control readback required')
    if matching:_matching_parent_parts(parent['record'])
    stage=record.get('omitted_marker_stage')
    if stage is not None and (type(stage) is not int or stage not in (1,2)):raise ValueError('Exact independent marker stage required')
    if type(record.get('expected_recognized_device_count')) is not int or record['expected_recognized_device_count']!=(13 if matching else 12)-(stage is not None):raise ValueError('Exact recognition population required')
    if any(record.get(key) is not False for key in ('physical_qualified','rf_qualified','adopted','body_access_qualified','supply_interfaces_connected','collector_interfaces_connected')):
        raise ValueError('Unqualified unrouted source flags required')
    return dict(pdk_source=record['pdk_source'],artifact_id=record['artifact_id'],**options,
        base_route_root=None if parent is None else parent['root'],native_policy=True,omitted_marker_stage=record['omitted_marker_stage'],
        parent_readback_root=record.get('parent_readback_root'),placement_policy_version=placement_policy_version,**({'matching_parent':True} if matching else {}))


def _matching_parent_parts(record):
    from . import amplifier_matching_layout as matching,amplifier_emitter_access as emitter
    matching._routing_options(record)
    if record['version']!=matching.FINITE_COLLECTOR_VERSION or record['status']!='screened_selected_matching' or record['omit_via1'] is not False:
        raise ValueError('Explicit positive finite-collector matching parent required')
    prior=record['prior_routes']
    if not isinstance(prior,dict) or prior.get('schema')!=emitter.PAIR_SCHEMA:raise ValueError('Both-stage emitter parent required')
    emitter._require_base_pair(prior['prior_base_route'])
    return emitter.access_plans(prior,positive_only=True)


def _admit_emitter_parent(source_root,readback_root,source_record,witness):
    """Recompute all three actual parent observations and selected source rules."""
    from . import amplifier_emitter_access as emitter,process_rule_check
    if readback_root is None:raise ValueError('Cumulative emitter source requires its independently checked native/control readback')
    root=Path(readback_root).resolve(strict=True);witness.tree(root)
    summary=yaml_io.read_yaml(root/'summary.yaml',max_bytes=32*1024**2);rows=[];identities=[];profile=None
    for case,stage in [('positive',None),('gap_stage1',1),('gap_stage2',2)]:
        retained=yaml_io.read_yaml(root/(case+'.yaml'),max_bytes=64*1024**2)
        observation=retained['observation'];native_root=Path(observation['native_root']).resolve(strict=True)
        candidate=Path(observation['source_root']).resolve(strict=True)
        witness.tree(native_root);witness.tree(candidate)
        current_profile=yaml_io.read_yaml(native_root/'extraction-plan.yaml',max_bytes=32*1024**2)['profile']
        if profile is None:profile=current_profile
        elif not same(profile,current_profile):raise ValueError('Independent emitter controls require one exact profile')
        actual=emitter.inspect_native(native_root,candidate)
        if not same(retained,actual) or actual['source']['plan']['open_stage']!=stage or actual['summary']['expected_topology_observed'] is not True or actual['summary']['device_count']!=10:
            raise ValueError('Exact independently observed emitter positive and both controls required')
        if case=='positive' and (candidate!=Path(source_root).resolve() or not same(actual['source'],source_record)):
            raise ValueError('Exact current positive emitter source required')
        if (actual['source']['source_binding']!=source_record['source_binding'] or actual['source']['source_root']!=source_record['source_root']
            or actual['source']['source_readback_root']!=source_record['source_readback_root'] or not same(actual['source']['prior_base_route'],source_record['prior_base_route'])):
            raise ValueError('Emitter controls must share the full unchanged source ancestry')
        identities.append(actual['observation']['request_binding']);rows.append(dict(case=case,**actual['summary']))
    for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
        if len({r[key] for r in identities})!=3:raise ValueError('Independent emitter native attempts required')
    selected=summary['selected_process'];execution=Path(selected['raw_refs']['execution']).resolve(strict=True)
    # Collected rule results expose their owned job directory, not a caller
    # supplied summary verdict. Its exact production plan is re-collected.
    if execution.name!='execution.yaml':raise ValueError('Exact selected-rule execution receipt required')
    plan_path=execution.parent/'process-rule-plan.yaml'
    witness.tree(plan_path.parent);plan=yaml_io.read_yaml(plan_path,max_bytes=32*1024**2)
    if (Path(plan['job_dir']).resolve()!=plan_path.parent or Path(plan['source_layout']).resolve()!=Path(source_root).resolve()/'emitter-access.gds'
        or plan['rule_set']!='main_core' or plan['scope']!='rfic_component' or plan['top_cell']!=base.source.TOP or not same(plan['profile'],profile)
        or not same(plan['source_binding'],dict(source_record['source_binding'],artifact_id=source_record['artifact_id'],component_id='pa_ch_00'))):
        raise ValueError('Exact emitter positive selected-rule source required')
    witness.tree(Path(plan['source_deck']));witness.file(plan['source_technology']);witness.file(plan['source_versions'])
    collected=process_rule_check.collect(plan)
    if (not same(selected,collected) or not same(collected,yaml_io.read_yaml(plan_path.parent/'process-rule-result.yaml',max_bytes=32*1024**2))
        or collected['rule_status']!='NO_VIOLATIONS_IN_SELECTED_SCOPE' or type(collected['violation_count']) is not int or collected['violation_count']!=0
        or not same(summary,dict(cases=rows,selected_process=collected,physical_qualified=False,rf_qualified=False,adopted=False))):
        raise ValueError('Current emitter source/control/rule completion required')
    witness.current()


def _structural_reference(record,original):
    """Nonexecutable recognition intent; retained RF deck stays separate."""
    oracle=_oracle(record,original,include_omitted=True)
    lines=['* Structural recognition reference only; not an executable RF replacement.',
        '* Bias coils remain unrouted. Source geometry is not1uH circuit equivalence.']
    for device in oracle['devices']:
        identity=device['id'];roles=device['all_roles']
        terminals=[identity+'_'+role for role in roles]
        parameters=[f'{key}={row["value"]:.17g}'+('u' if row['unit']=='um' else '') for key,row in device['parameters'].items()]
        lines.append(' '.join(['X'+identity,*terminals,device['family'],*parameters]))
    return '\n'.join(lines)+'\n'


def _admit_matching_parent(source_root,readback_root,source_record,witness):
    """Fresh eleven-device matching/control and selected-rule admission."""
    from . import amplifier_matching_layout as matching
    return _admit_matching_parent_current(source_root,readback_root,source_record,witness,
        native_reader=matching.inspect_native,current=witness.current)


def _admit_matching_pair(source_root,readback_root,*,cancelled=None):
    """Path-only private admission; reuse ancestry, never a case or native result."""
    from . import amplifier_matching_layout as matching
    if readback_root is None:raise ValueError('Matching parent requires independent positive/control and selected-rule readback')
    with matching._operation(source_root,cancelled=cancelled) as operation:
        parent=operation.verify(source_root)
        original,rows,witness,_,_,_=operation._source
        baseline=_admit_matching_parent_current(source_root,readback_root,parent,witness,
            native_reader=operation.inspect_native,current=operation.check)
        operation.check()
        return parent,deepcopy(original),deepcopy(rows),witness,baseline


def _admit_matching_parent_current(source_root,readback_root,source_record,witness,*,native_reader,current):
    """Internal body shared by fresh standalone and live private pair admission."""
    from . import amplifier_matching_layout as matching,process_rule_check
    current()
    if readback_root is None:raise ValueError('Matching parent requires independent positive/control and selected-rule readback')
    _matching_parent_parts(source_record)
    root=Path(readback_root).resolve(strict=True);witness.tree(root)
    summary=matching._captured_yaml(witness,root/'summary.yaml',max_bytes=32*1024**2);rows=[];identities=[];profile=None;positive=None
    shared=('version','source_binding','source_root','source_readback_root','pdk_source','selected_root','route_root',
        'selected_request','selected_execution_receipt','historical_native_request','prior_routes','current_primitives',
        'input_change','capacitor','placement','topology','source_rule_spacing')
    missing=[key for key in shared if key not in source_record]
    if missing:raise ValueError('Matching source missing shared fields: '+', '.join(missing))
    for case,omitted in [('positive',False),('missing_via1',True)]:
        current();retained=matching._captured_yaml(witness,root/(case+'.yaml'),max_bytes=64*1024**2)
        observation=retained['observation'];native_root=Path(observation['native_root']).resolve(strict=True)
        candidate=Path(observation['source_root']).resolve(strict=True);witness.tree(native_root);witness.tree(candidate)
        current_profile=matching._captured_yaml(witness,native_root/'extraction-plan.yaml',max_bytes=32*1024**2)['profile']
        if profile is None:profile=current_profile
        elif not same(profile,current_profile):raise ValueError('Matching positive/control profiles differ')
        actual=native_reader(native_root,candidate);current()
        if (not same(retained,actual) or actual['source']['omit_via1'] is not omitted
            or actual['summary']['expected_topology_observed'] is not True
            or type(actual['summary']['device_count']) is not int or actual['summary']['device_count']!=11):
            raise ValueError('Exact matching eleven-device positive and Via1 control required')
        missing=[key for key in shared if key not in actual['source']]
        if missing:raise ValueError('Matching source missing shared fields: '+', '.join(missing))
        if any(not same(actual['source'][key],source_record[key]) for key in shared):raise ValueError('Matching controls must retain exact selected source ancestry and primitives')
        if actual['source']['version']!=matching.FINITE_COLLECTOR_VERSION or actual['source']['status']!='screened_selected_matching':raise ValueError('Explicit finite-collector matching source required')
        if case=='positive':
            if candidate!=Path(source_root).resolve() or not same(actual['source'],source_record):raise ValueError('Exact current matching positive required')
            positive=deepcopy(actual['observation'])
        identities.append(actual['observation']['request_binding']);rows.append(dict(case=case,**actual['summary']))
    for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
        if len({r[key] for r in identities})!=2:raise ValueError('Independent matching native attempts required')
    selected=summary['selected_process'];execution=Path(selected['raw_refs']['execution']).resolve(strict=True)
    if execution.name!='execution.yaml':raise ValueError('Exact selected-rule execution receipt required')
    plan_path=execution.parent/'process-rule-plan.yaml';witness.tree(plan_path.parent)
    plan=matching._captured_yaml(witness,plan_path,max_bytes=32*1024**2)
    if (Path(plan['job_dir']).resolve()!=plan_path.parent or Path(plan['source_layout']).resolve()!=Path(source_root).resolve()/matching.GDS
        or plan['rule_set']!='main_core' or plan['scope']!='rfic_component' or plan['top_cell']!=base.source.TOP or not same(plan['profile'],profile)
        or not same(plan['source_binding'],dict(source_record['source_binding'],artifact_id=source_record['artifact_id'],component_id='pa_ch_00'))):
        raise ValueError('Exact matching positive selected-rule source required')
    witness.tree(Path(plan['source_deck']));witness.file(plan['source_technology']);witness.file(plan['source_versions'])
    current();collected=process_rule_check.collect(plan);current()
    if (not same(selected,collected) or not same(collected,matching._captured_yaml(witness,plan_path.parent/'process-rule-result.yaml',max_bytes=32*1024**2))
        or collected['rule_status']!='NO_VIOLATIONS_IN_SELECTED_SCOPE' or type(collected['violation_count']) is not int or collected['violation_count']!=0
        or not same(summary,dict(cases=rows,selected_process=collected,physical_qualified=False,rf_qualified=False,adopted=False))):
        raise ValueError('Current matching source/control/rule completion required')
    current();return positive


def build_native_source(development_root,readback_root,destination,*,pdk_source,artifact_id,diameters_um=(None,None),gap_um=5.,allow_rotate=True,route_root=None,omitted_marker_stage=None,parent_readback_root=None):
    """Fresh12-primitive source and independent marker control, never RF lowering."""
    record,original,rows,witness,layout,top,primitives=_inputs(development_root,readback_root,pdk_source=pdk_source,
        artifact_id=artifact_id,diameters_um=diameters_um,gap_um=gap_um,allow_rotate=allow_rotate,
        base_route_root=route_root,native_policy=True,omitted_marker_stage=omitted_marker_stage,parent_readback_root=parent_readback_root,
        placement_policy_version=PLACEMENT_POLICY)
    out=base._destination(destination,witness);out.mkdir(parents=True,exist_ok=False)
    primitives.write(str(out/'bias-feed-primitives.gds'))
    if record['physical_candidate_fit']:
        _marker_control(layout,record);top.write(str(out/'bias-feed-parent.gds'))
    (out/'historical-intended.sp').write_bytes((Path(development_root)/'intended.sp').read_bytes())
    (out/'structural-reference.cir').write_text(_structural_reference(record,original),encoding='utf-8',newline='\n')
    yaml_io.write_yaml(out/'bias-feed.yaml',record,max_bytes=32*1024**2)
    witness.current();return record


def build_matching_source(development_root,readback_root,destination,*,pdk_source,artifact_id,matching_root,matching_readback_root,
                          diameters_um=(None,None),gap_um=5.,allow_rotate=True,omitted_marker_stage=None):
    """Append two spirals to one admitted matching parent; no sibling union."""
    record,original,rows,witness,layout,top,primitives=_inputs(development_root,readback_root,pdk_source=pdk_source,
        artifact_id=artifact_id,diameters_um=diameters_um,gap_um=gap_um,allow_rotate=allow_rotate,
        base_route_root=matching_root,native_policy=True,omitted_marker_stage=omitted_marker_stage,
        parent_readback_root=matching_readback_root,matching_parent=True,placement_policy_version=PLACEMENT_POLICY)
    out=base._destination(destination,witness);out.mkdir(parents=True,exist_ok=False)
    primitives.write(str(out/'bias-feed-primitives.gds'))
    if record['physical_candidate_fit']:
        _marker_control(layout,record);top.write(str(out/'bias-feed-parent.gds'))
    (out/'historical-intended.sp').write_bytes((Path(development_root)/'intended.sp').read_bytes())
    (out/'parent-intended.sp').write_bytes((Path(matching_root)/'intended.sp').read_bytes())
    (out/'structural-reference.cir').write_text(_structural_reference(record,original),encoding='utf-8',newline='\n')
    yaml_io.write_yaml(out/'bias-feed.yaml',record,max_bytes=32*1024**2)
    witness.current();return record


def _compare_top(expected,cell,path):
    import pya
    actual=pya.Layout();actual.read(str(path));top=actual.cell(cell.name)
    if top is None or actual.dbu!=expected.dbu or [c.name for c in actual.top_cells()]!=[cell.name]:raise ValueError('Exact source top/grid required')
    a=list(cell.each_inst());b=list(top.each_inst())
    before={expected.cell(i.cell_index).name:i for i in a};after={actual.cell(i.cell_index).name:i for i in b}
    if len(a)!=len(before) or len(b)!=len(after) or set(before)!=set(after):raise ValueError('Exact source occurrence inventory required')
    for name,old in before.items():
        new=after[name]
        if old.cplx_trans!=new.cplx_trans or new.is_regular_array():raise ValueError('Source occurrence transform changed')
        base.source.exact._equal(base.source.exact._observed(expected,expected.cell(old.cell_index),pya.Trans()),
            base.source.exact._observed(actual,actual.cell(new.cell_index),pya.Trans()))
    base.source.exact._equal(base.source.exact._observed(expected,cell,pya.Trans()),base.source.exact._observed(actual,top,pya.Trans()))


def _verify_inputs(root):
    root=Path(root).absolute();record=yaml_io.read_yaml(root/'bias-feed.yaml',max_bytes=32*1024**2)
    expected,original,rows,witness,layout,top,primitives=_inputs(record['source_root'],record['source_readback_root'],**_native_options(record))
    witness.tree(root)
    if not same(record,expected) or not same(record,yaml_io.loads(witness.files[(root/'bias-feed.yaml').resolve()].decode('utf-8-sig'))):raise ValueError('Native-bound source record changed')
    _compare_top(layout,primitives,root/'bias-feed-primitives.gds')
    if (root/'historical-intended.sp').read_bytes()!=(Path(record['source_root'])/'intended.sp').read_bytes():raise ValueError('Historical circuit changed')
    if record['version']==MATCHING_VERSION and (root/'parent-intended.sp').read_bytes()!=(Path(record['parent_source']['root'])/'intended.sp').read_bytes():raise ValueError('Selected matching circuit changed')
    if (root/'structural-reference.cir').read_text(encoding='utf-8')!=_structural_reference(record,original):raise ValueError('Structural recognition reference changed')
    if record['physical_candidate_fit']:
        _marker_control(layout,record);_compare_top(layout,top,root/'bias-feed-parent.gds')
    elif (root/'bias-feed-parent.gds').exists():raise ValueError('Blocked source exposes a parent')
    witness.current();return record,original,rows,witness


def verify(root):return _verify_inputs(root)[0]


def _oracle(record,original,*,include_omitted=False):
    import pya
    if record['version']==MATCHING_VERSION:
        from . import amplifier_matching_layout as matching
        value=matching.oracle(record['parent_source']['record'],original)
    else:value=base.reader.expected(original)
    omitted=record['omitted_marker_stage']
    if not record['physical_candidate_fit']:
        value.update(artifact_id=record['artifact_id']);return value
    for stage,part in enumerate(record['primitives'],1):
        if stage==omitted and not include_omitted:continue
        identity=part['id'];params=part['recipe'];move=record['placement']['placements'][identity]
        transform=pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu'])
        box=pya.Box(*part['source_bounds_dbu']).transformed(transform)
        pins=[dict(terminal=deepcopy(t),native_role='inductor_1' if t['terminal']=='LA' else 'inductor_2') for t in record['terminals'] if t['device_id']=='pa_ch_00.'+identity]
        if {p['terminal']['terminal'] for p in pins}!={'LA','LB'} or len(pins)!=2:raise ValueError('Both actual finite spiral interfaces required')
        values={'w':(params['width_um'],'um'),'s':(params['spacing_um'],'um'),'d':(params['diameter_um'],'um'),'nr_r':(params['turns'],'1')}
        value['devices'].append(dict(id=identity,family='inductor',parameters={key:dict(value=n,unit=u) for key,(n,u) in values.items()},
            all_roles=deepcopy(base.reader.ALL_ROLES['inductor']),source_bbox_dbu=[box.left,box.bottom,box.right,box.top],pins=pins,interchangeable_ends=True))
    value.update(artifact_id=record['artifact_id'],expected_device_count=len(value['devices']))
    return value


def _context(record,original):
    if record['version']==MATCHING_VERSION:
        from . import amplifier_matching_layout as matching
        value=matching._context(record['parent_source']['record'],original)
    else:value=base.reader.context(original)
    value['bias_feed']=dict(version=record['version'],omitted_marker_stage=record['omitted_marker_stage'],
        interfaces=deepcopy(record['circuit_interfaces']),source_options=deepcopy(record['source_options']),
        parent_source=deepcopy(record['parent_source']),
        scope=('Thirteen cumulative matching source primitives or independent one-marker omission; no supply/collector wiring, body domain or spiral RF impedance'
            if record['version']==MATCHING_VERSION else 'Twelve source primitives or independent one-marker omission; no supply/collector wiring, body domain or spiral RF impedance'))
    return value


def _baseline_profile(rows):
    return yaml_io.read_yaml(Path(rows['positive']['native_root'])/'extraction-plan.yaml',max_bytes=32*1024**2)['profile']


def prepare_native(root,destination,*,profile):
    root=Path(root).resolve(strict=True);record,original,rows,witness=_verify_inputs(root)
    if not record['physical_candidate_fit']:raise ValueError('Blocked bias source cannot prepare native extraction')
    if not same(profile,_baseline_profile(rows)):raise ValueError('Exact original admitted inductor profile required')
    base._destination(destination,witness)
    request=base.extraction_request.prepare('bias-feed-parent.gds','structural-reference.cir',input_root=root,
        top_cell=base.source.TOP,profile=profile,destination=destination,context=_context(record,original),
        source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
    yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',_oracle(record,original))
    witness.current();return request


def assess_native(baseline,current,record,*,original_baseline=None):
    """Recognition/finite interfaces only; markers never prove a physical open."""
    from . import amplifier_output_assembly as assembly,amplifier_emitter_access as emitter
    issues=[];interfaces=[];parent_summary=None
    try:
        _native_options(record)
        if [p['id'] for p in record['primitives']]!=list(IDS):raise ValueError('Exact ordered two-stage primitive recipes required')
        omitted=record['omitted_marker_stage'];wanted=set(IDS)-({IDS[omitted-1]} if omitted is not None else set())
        parent_count=11 if record['version']==MATCHING_VERSION else 10
        inventory,groups=assembly._partition(current,parent_count+len(wanted))
        original_inventory,original_groups=assembly._partition(baseline,parent_count)
        if set(inventory)!=set(original_inventory)|wanted:raise ValueError('Exact parent and independently active spiral inventory required')
        if not same(original_inventory,{key:inventory[key] for key in original_inventory}):raise ValueError('Original primitive parameters changed')
        matches={r['source_occurrence_id']:r['native_device_ids'][0] for r in current['assessment']['occurrence_matches']}
        devices={d['id']:d for d in current['saved_inventory']['devices']}
        expected_pins=set(baseline['pin_observations'])|{'pa_ch_00.'+identity+'.'+pin for identity in wanted for pin in ('LA','LB')}
        if set(current['pin_observations'])!=expected_pins:raise ValueError('Exact original and active coil finite pin inventory required')
        old_nets={net for key,net in groups.items() if key[1] not in IDS and not (key[0]=='pin' and any(key[1].startswith('pa_ch_00.'+i+'.') for i in IDS))}
        ends=[]
        for stage,part in enumerate(record['primitives'],1):
            identity=part['id']
            if identity not in wanted:continue
            device=devices[matches[identity]];recipe=part['recipe']
            if (any(type(recipe[k]) not in (int,float) or not math.isfinite(recipe[k]) or recipe[k]<=0 for k in ('width_um','spacing_um','diameter_um'))
                or type(recipe['turns']) is not int or recipe['turns']!=1):raise ValueError('Finite reviewed one-turn source dimensions required')
            parameters={'w':dict(value=recipe['width_um'],unit='um'),'s':dict(value=recipe['spacing_um'],unit='um'),
                'd':dict(value=recipe['diameter_um'],unit='um'),'nr_r':dict(value=recipe['turns'],unit='1')}
            if device['family']!='inductor' or not base.reader._parameters(device,parameters):raise ValueError('Source coil dimensions/family changed')
            roles={r['role']:r['net_id'] for r in device['terminals']}
            if len(roles)!=len(device['terminals']) or set(roles)!=set(base.reader.ALL_ROLES['inductor']):raise ValueError('Exact source spiral roles required')
            pin_nets=[groups.get(('pin','pa_ch_00.'+identity+'.'+pin)) for pin in ('LA','LB')]
            if any(not isinstance(n,str) or not n for n in pin_nets) or len(set(pin_nets))!=2 or set(pin_nets)!={roles['inductor_1'],roles['inductor_2']}:
                raise ValueError('Both distinct full finite spiral interfaces required')
            if set(pin_nets)&old_nets or set(pin_nets)&set(ends):raise ValueError('Unrouted coil interface unexpectedly shares a prior or other coil net')
            ends.extend(pin_nets)
            interfaces.append(dict(stage=stage,device_id=identity,LA_native_net=pin_nets[0],LB_native_net=pin_nets[1],
                native_body_net=roles['inductor_sub'],scope='Full source semantic ports only; no hard wiring or body-domain proof'))
        # Project only original devices/pins for the existing route assessors;
        # retain the complete new inventory unchanged in the returned observation.
        reduced=deepcopy(current);ids={matches[key] for key in original_inventory}
        reduced['saved_inventory']['devices']=[d for d in reduced['saved_inventory']['devices'] if d['id'] in ids]
        reduced['assessment']['occurrence_matches']=[r for r in reduced['assessment']['occurrence_matches'] if r['source_occurrence_id'] in original_inventory]
        reduced['pin_observations']={key:value for key,value in reduced['pin_observations'].items() if key in baseline['pin_observations']}
        parent=record['parent_source']
        if parent and parent['kind']=='selected_matching':
            from . import amplifier_matching_layout as matching
            if original_baseline is None:raise ValueError('Original ten-device source observation required for cumulative matching assessment')
            _,reduced_groups=assembly._partition(reduced,11)
            base.branch.check_partition(original_groups,reduced_groups,[])
            parent_summary=matching.assess_native(original_baseline,reduced,parent['record'])
        elif parent and parent['kind']=='emitter_pair':
            parent_summary=emitter.assess_pair_native(baseline,reduced,parent['record'])
        elif parent:
            parent_summary=base.assess_native(baseline,reduced,parent['record']['plan'])
        else:
            _,reduced_groups=assembly._partition(reduced,10);base.branch.check_partition(original_groups,reduced_groups,[])
        if parent_summary and parent_summary['expected_topology_observed'] is not True:raise ValueError('Prior base/emitter partition or landing changed')
        if current.get('unavailable_conductor_symbols'):raise ValueError('Required saved conductor/semantic-port layer unavailable')
    except (ValueError,KeyError,TypeError,IndexError,StopIteration) as exc:
        issues.append(dict(code='BIAS_PRIMITIVE_OR_FINITE_INTERFACE_UNESTABLISHED',detail=str(exc)))
    return dict(schema='metahz.rfic-two-ce-bias-feed-observation/1',request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']),omitted_marker_stage=record['omitted_marker_stage'],
        expected_recognition_observed=not issues,device_count=len(current['saved_inventory']['devices']),
        expected_device_count=(13 if record['version']==MATCHING_VERSION else 12)-(record['omitted_marker_stage'] is not None),interfaces=interfaces,parent_observation=parent_summary,
        diagnostics=issues,scope='Original primitive/declared route partitions and source spiral recognition/finite ports; marker control is not a conductor open',
        raw_saved_replay_status=current.get('strict_raw_saved_replay',{}).get('status','NOT_ESTABLISHED'),
        supplies_connected=False,collectors_connected=False,body_access_qualified=False,external_return_connected=False,
        full_lvs=False,extracted_spiral_impedance=None,physical_qualified=False,rf_qualified=False,adopted=False)


def inspect_native(job_dir,source_root):
    """Actual saved database inspection, no engine launch or supplied verdict."""
    import pya
    from . import extraction_database as database,extraction_backend,amplifier_emitter_access as emitter,amplifier_output_assembly as assembly
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=Path(job_dir).resolve(strict=True);source_root=Path(source_root).resolve(strict=True)
    record,original,rows,witness=_verify_inputs(source_root);witness.tree(root)
    if not record['physical_candidate_fit']:raise ValueError('Blocked bias source cannot admit native readback')
    request=yaml_io.read_yaml(root/'request.yaml');base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
        or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
        or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_context(record,original))
        or Path(request['inputs']['layout']['source_path']).resolve()!=source_root/'bias-feed-parent.gds'
        or Path(request['inputs']['intended']['source_path']).resolve()!=source_root/'structural-reference.cir'):
        raise ValueError('Exact bias-feed/native source binding required')
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,_baseline_profile(rows)):raise ValueError('Original admitted inductor profile changed')
    receipt=base.reader._receipt(root,request);oracle=_oracle(record,original)
    if not same(yaml_io.read_yaml(root/'source-expectation.yaml'),oracle):raise ValueError('Independent bias primitive expectation changed')
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(yaml_io.read_yaml(root/'extraction-plan.yaml'),exit_code=0)
    if result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'} or result['reduction_map']:
        raise ValueError('Only unreduced native recognition admitted')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    parent=record['parent_source'];parts=[]
    if parent and parent['kind']=='emitter_pair':parts=emitter.access_plans(parent['record'],positive_only=True)
    if parent and parent['kind']=='selected_matching':
        parts=_matching_parent_parts(parent['record'])
    symbols=sorted({base.reader.METALS[p['terminal']['layer']] for d in oracle['devices'] if d['family']!='inductor' for p in d['pins']}
        |set(support['symbols'])|{base.reader.METALS[p['landing']['layer']] for p in parts}
        |({base.reader.METALS[parent['record']['plan']['external_face']['layer']]} if parent and parent['kind']=='selected_matching' else set()))
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in symbols:
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat bias parent required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.bias.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',native_layer_symbol=symbol,
                    source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(oracle,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(oracle,saved,request=request);assessment=base.reader.assess(oracle,saved,pins,local)
    assessment['scope']='Source primitive recipes and complete finite conductor/inductor-semantic pins; no RF or body-domain qualification'
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=assessment,strict_raw_saved_replay=database.compare(raw,saved),native_contact_regions=regions,
        unavailable_conductor_symbols=unavailable,execution_receipt=receipt,source_root=str(source_root),native_root=str(root))
    if parts:current['prior_emitter_landings' if record['version']==MATCHING_VERSION else 'landing_observations']={str(p['stage']):emitter.observe_landing(p['landing'],regions,
        source_dbu_um=oracle['source_dbu_um'],native_dbu_um=request['dbu_um']) for p in parts}
    if record['version']==MATCHING_VERSION:
        current['output_observation']=assembly.observe_output(parent['record']['plan']['external_face'],regions,
            source_dbu_um=oracle['source_dbu_um'],native_dbu_um=request['dbu_um'])
        summary=assess_native(rows['matching_positive'],current,record,original_baseline=rows['positive'])
    else:summary=assess_native(rows['positive'],current,record)
    witness.current()
    return dict(schema='metahz.rfic-two-ce-bias-feed-readback/1',source=deepcopy(record),observation=current,summary=summary,
        physical_qualified=False,rf_qualified=False,adopted=False)


def _verify_gds(original_gds,output_gds,record):
    """Exact original hierarchy/masks/text and independently located new cells."""
    import pya
    before=pya.Layout();before.read(str(original_gds));after=pya.Layout();after.read(str(output_gds))
    old=before.cell(base.source.TOP);top=after.cell(base.source.TOP)
    if old is None or top is None or before.dbu!=after.dbu or after.dbu!=record['dbu_um']:raise ValueError('Parent source top/grid changed')
    old_instances={before.cell(i.cell_index).name:i for i in old.each_inst()};instances={after.cell(i.cell_index).name:i for i in top.each_inst()}
    if len(list(top.each_inst()))!=len(old_instances)+2 or set(instances)!=set(old_instances)|set(IDS):raise ValueError('Original occurrence inventory changed')
    for name,prior in old_instances.items():
        current=instances[name]
        if current.cplx_trans!=prior.cplx_trans or current.is_regular_array():raise ValueError('Original device placement changed')
        base.source.exact._equal(base.source.exact._observed(before,before.cell(prior.cell_index),pya.Trans()),base.source.exact._observed(after,after.cell(current.cell_index),pya.Trans()))
    for part in record['primitives']:
        identity=part['id'];instance=instances[identity];move=record['placement']['placements'][identity]
        expected=pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu'])
        if instance.trans!=expected or instance.is_regular_array():raise ValueError('New finite spiral transform changed')
        regenerated=pya.Layout();regenerated.dbu=before.dbu
        cell,params,pins=process_terminals.generate_pcell(regenerated,Path(record['pdk_source']),pc._pdk(record['pdk_source']),
            'inductor2',identity,part['recipe']['parameters'],process_stack.manifest(record['pdk_source']))
        if not same(params,part['actual_pcell_parameters']) or not same(pins,part['source_pins']):raise ValueError('Actual spiral source/terminal parameters changed')
        base.source.exact._equal(base.source.exact._observed(regenerated,cell,pya.Trans()),base.source.exact._observed(after,after.cell(instance.cell_index),pya.Trans()))
        copied=before.create_cell(identity);copied.copy_tree(cell);old.insert(pya.CellInstArray(copied.cell_index(),expected))
    base.source.exact._equal(base.source.exact._observed(before,old,pya.Trans()),base.source.exact._observed(after,top,pya.Trans()))

JOINT_VERSION = 'source-spiral-bias-feed-joint-thirteen-revision-20261005-v1'
JOINT_IDS = frozenset((*base.source.ROSTER, 'XS2_C12', *IDS))
JOINT_GAP_UM = 5.0
JOINT_DBU_UM = .005


def _joint13_revision(project, request):
    """Only an explicit instance footprint transaction; never edit live project.

Called AFTER a blocked attempt in the unchanged reservation. The normal core
transaction owns bounds, revision/history and regenerated parent validation.
No approval, fit or physical qualification is inferred from transaction success.
"""
    before = deepcopy(project)
    if not isinstance(request, dict) or set(request) != {
        'expected_revision_id', 'idempotency_key', 'operations'
    }:
        raise ValueError('Exact canonical footprint transaction required')
    if request['expected_revision_id'] != project['revision']['design_revision_id']:
        raise ValueError('Exact historical parent revision required')
    if not isinstance(request['idempotency_key'], str) or not 1 <= len(request['idempotency_key']) <= 120:
        raise ValueError('Bounded explicit transaction identity required')
    if request['idempotency_key'] in project['idempotency']:
        raise ValueError('Fresh private development transaction required')
    operations = request['operations']
    if not isinstance(operations, list) or len(operations) != 2:
        raise ValueError('Width and height must be explicitly selected together')
    if {op.get('parameter') for op in operations if isinstance(op, dict)} != {
        'footprint_width', 'footprint_height'
    }:
        raise ValueError('Only the two PA footprint parameters are admitted')
    for op in operations:
        if (set(op) != {'op', 'scope', 'entity_id', 'parameter', 'value'}
            or op['op'] != 'set_parameter' or op['scope'] != 'instance'
            or op['entity_id'] != 'pa_ch_00'):
            raise ValueError('Only a pa_ch_00 instance footprint edit is admitted')
        q = op['value']
        if (not isinstance(q, dict) or set(q) != {'value', 'unit'} or q['unit'] != 'm'
            or type(q['value']) not in (int, float)
            or not math.isfinite(q['value']) or q['value'] <= 0):
            raise ValueError('Explicit finite SI footprint quantities required')
        base.source.exact._units(q['value'] * 1e6, JOINT_DBU_UM)
    result = rfdesign.apply_transaction(project, deepcopy(request))
    if not same(project, before):
        raise ValueError('Canonical transaction mutated its input')
    if result['status'] != 'applied':
        # Retain this complete core result in the blocked candidate receipt.
        return result
    candidate = result['project']
    if (candidate['revision']['parent_revision_id'] != before['revision']['design_revision_id']
        or candidate['revision']['design_revision_id'] == before['revision']['design_revision_id']
        or candidate['history'][:-1] != before['history']
        or result['changed_entity_ids'] != ['pa_ch_00']):
        raise ValueError('Exact fresh instance revision/history required')
    a, b = source_input(before), source_input(candidate)
    # All canonical modeling inputs except these two instance overrides survive.
    for item in (a, b):
        values = item['overrides'].get('pa_ch_00', {})
        for key in ('footprint_width', 'footprint_height'):
            values.pop(key, None)
        if not values:
            item['overrides'].pop('pa_ch_00', None)
    if not same(a, b):
        raise ValueError('Footprint-only transaction changed another source input')
    return result


def _joint13_reservation(project):
    """Read regenerated canonical placeholder; never mutate a saved rectangle."""
    physical = rfdesign.generate_physical(project)
    if any(i['severity'] == 'error' for i in physical['diagnostics']):
        raise ValueError('Canonical parent geometry rejects footprint')
    rows = [r for r in physical['shapes']
            if r['id'] == 'shape.pa_ch_00.footprint'
            and r['kind'] == 'device_placeholder_footprint'
            and r['component_id'] == 'pa_ch_00']
    if len(rows) != 1:
        raise ValueError('Unique canonical PA footprint required')
    box = rows[0]['bbox_m']
    bounds = [box[i] * 1e6 for i in (0, 1, 3, 4)]
    extent = [base.source.exact._units(bounds[i + 2] - bounds[i], JOINT_DBU_UM)
              for i in (0, 1)]
    return dict(reservation_bounds_um=bounds, reservation_size_dbu=extent)


def _joint13_check(parts, placements, width, height, gap):
    """Independent complete all-pair/extent replay, including recognition masks."""
    import pya
    if set(parts) != JOINT_IDS or set(placements) != JOINT_IDS:
        raise ValueError('Exactly thirteen original primitive identities required')
    frame = pya.Region(pya.Box(0, 0, width, height))
    occupied = pya.Region()
    for identity in sorted(parts):
        move = placements[identity]
        if (set(move) != {'rotation_deg', 'mirror', 'translation_dbu'}
            or type(move['rotation_deg']) is not int or move['rotation_deg'] not in (0, 90, 180, 270)
            or move['mirror'] is not False or not isinstance(move['translation_dbu'], list)
            or len(move['translation_dbu']) != 2
            or any(type(n) is not int for n in move['translation_dbu'])):
            raise ValueError('Exact nonmirrored orthogonal source-grid transform required')
        area = parts[identity].transformed(pya.Trans(move['rotation_deg'] // 90, False,
                                                  *move['translation_dbu']))
        if area.is_empty() or not (area - frame).is_empty() or not (area & occupied.sized(gap)).is_empty():
            raise ValueError('Full primitive source masks violate extent or design gap')
        occupied += area
    return occupied.merged()


def _joint13_pack(parts, *, width, height, cancelled=None):
    """At most52 anchor trials; all remaining masks use existing bounded policy.

    All thirteen may move. No route is carried with them. Anchor enumeration is
    deliberately finite, not an exhaustive packing or infeasibility proof.
    Legacy place_fixed still rejects empty originals and is not changed.
    """
    import pya
    if (set(parts) != JOINT_IDS or any(v.is_empty() for v in parts.values())
        or any(type(v) is not int or v <= 0 for v in (width, height))):
        raise ValueError('Thirteen exact full-mask regions and integer extent required')
    if cancelled is not None and not callable(cancelled):
        raise TypeError('Cancellation must be callable')
    def check():
        if cancelled is not None and cancelled():
            raise KeyboardInterrupt('Joint PA placement cancelled')
    gap = base.source.exact._units(JOINT_GAP_UM, JOINT_DBU_UM)
    inputs = {key: region.dup() for key, region in parts.items()}
    attempts = []
    # Large-area first is a deterministic order only, never a feasibility oracle.
    order = sorted(parts, key=lambda key: (-parts[key].area(), key))
    for anchor in order:
        for angle in range(4):
            check()
            rotated = parts[anchor].transformed(pya.Trans(angle, False, 0, 0))
            box = rotated.bbox()
            if box.width() > width or box.height() > height:
                attempts.append(dict(anchor=anchor, angle=angle*90, status='anchor_outside'))
                continue
            move = dict(rotation_deg=angle*90, mirror=False, translation_dbu=[-box.left, -box.bottom])
            occupied = rotated.transformed(pya.Trans(-box.left, -box.bottom))
            remaining = {key: value.dup() for key, value in parts.items() if key != anchor}
            result = place_fixed(occupied, remaining, width=width, height=height, gap=gap,
                                      allow_rotate=True, policy_version=PLACEMENT_POLICY, cancelled=cancelled)
            check()
            if any(not (inputs[k] ^ parts[k]).is_empty() for k in inputs):
                raise ValueError('Original primitive source masks changed during placement')
            attempts.append(dict(anchor=anchor, angle=angle*90, result=deepcopy(result)))
            if result['status'] == 'placed_unrouted_bias_feeds':
                placements = {anchor: move, **result['placements']}
                _joint13_check(parts, placements, width, height, gap)
                return dict(status='placed_unrouted_bias_feeds', placements=placements,
                            attempts=attempts, gap_um=JOINT_GAP_UM,
                            scope='finite joint full-mask placement; process rules not executed')
    return dict(status='blocked_no_fit', placements={}, attempts=attempts, gap_um=JOINT_GAP_UM,
                scope='finite joint search exhausted; not global infeasibility')


def _joint13_attempts(project, parts, *, footprint_request=None, cancelled=None):
    """Production seam inside the ONE live matching operation, before publication."""
    before = deepcopy(project)
    original = _joint13_reservation(project)
    first = _joint13_pack(parts, width=original['reservation_size_dbu'][0],
                         height=original['reservation_size_dbu'][1], cancelled=cancelled)
    result = dict(version=JOINT_VERSION, project=deepcopy(project), transaction=None,
                  source_input=source_input(project), reservation=original,
                  attempts=[dict(kind='original_reservation', placement=first)], placement=first,
                  historical_native_verdict_reused=False, native_execution='not_dispatched',
                  process_drc='not_executed', parent_transform=None,
                  physical_qualified=False, rf_qualified=False, adopted=False,
                  circuit_lowering='BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE')
    if first['status'] == 'blocked_no_fit' and footprint_request is not None:
        transaction = _joint13_revision(project, footprint_request)
        result['transaction'] = deepcopy(transaction)
        if transaction['status'] == 'applied':
            new_project = transaction['project']
            new_reservation = _joint13_reservation(new_project)
            candidate = _joint13_pack(parts, width=new_reservation['reservation_size_dbu'][0],
                                     height=new_reservation['reservation_size_dbu'][1], cancelled=cancelled)
            result.update(project=deepcopy(new_project), source_input=source_input(new_project),
                          reservation=new_reservation, placement=candidate)
            result['attempts'].append(dict(kind='explicit_private_revision', placement=candidate))
    if not same(before, project):
        raise ValueError('Joint placement must preserve original canonical project')
    return result

JOINT_FILE = 'bias-feed.yaml'
JOINT_GDS = 'bias-feed-parent.gds'


def _joint13_captured(owner, path):
    path = Path(path).absolute()
    owner.check()
    if path not in owner._witness.files:
        raise ValueError('Joint source input absent from original operation capture')
    return owner._witness.files[path]


def _joint13_binding(project):
    return dict(project_id=project['project_id'], design_id=project['design_id'],
                design_revision_id=project['revision']['design_revision_id'],
                architecture=project['architecture'])


def _joint13_pin_grid(pin, dbu):
    for point in pin['polygon_um']:
        if len(point) != 2:
            raise ValueError('Exact finite source pin polygon required')
        for value in point:
            base.source.exact._units(value, dbu)


def _joint13_render(owner, matching_root, matching_readback_root, *, artifact_id,
                    footprint_request=None, cancelled=None):
    """Private current owner only; outputs cannot authorize later native work."""
    import pya
    from . import amplifier_matching_layout as matching
    from . import amplifier_two_stage_physical as physical_reader
    owner.check()
    identifier(artifact_id, 'artifact_id')
    root = Path(matching_root).resolve(strict=True)
    parent = owner.verify(root)
    original, rows, witness, _, _, _ = owner._source
    if (parent['version'] != matching.FINITE_COLLECTOR_VERSION
        or parent['status'] != 'screened_selected_matching' or parent['omit_via1'] is not False):
        raise ValueError('Exact selected-eleven positive parent required')
    ancestor = _admit_matching_parent_current(root, matching_readback_root, parent, witness,
                                              native_reader=owner.inspect_native, current=owner.check)
    forbidden = {original['artifact_id'], parent['artifact_id'], parent['selected_request']['development_artifact_id']}
    forbidden.update(r['request_binding']['geometry_artifact_id'] for r in rows.values())
    # Source/control admission above checks independent IDs; reserve every native
    # request already captured, not only the positive parent.
    for path, raw in witness.files.items():
        if path.name == 'request.yaml':
            # Parsing remains the repository YAML parser; no outside path read.
            request = matching._captured_yaml(witness, path, max_bytes=64*1024**2)
            if isinstance(request, dict) and isinstance(request.get('geometry_artifact_id'), str):
                forbidden.add(request['geometry_artifact_id'])
    if artifact_id in forbidden:
        raise ValueError('Fresh joint physical artifact identity required')
    projection = physical_reader._matching_projection_current(root, parent, original, witness)
    project_bytes = _joint13_captured(owner, Path(original['source_geometry_root'])/'project.json')
    project = json.loads(project_bytes.decode('utf-8'))
    if not same(_joint13_binding(project), original['source_binding']):
        raise ValueError('Original canonical source revision differs')
    source_bytes = _joint13_captured(owner, Path(original['source_geometry_root'])/'process-geometry.json')
    if not same(json.loads(source_bytes.decode('utf-8'))['source_input'], source_input(project)):
        raise ValueError('Original canonical modeling inputs differ')
    reservation = _joint13_reservation(project)
    if reservation['reservation_size_dbu'] != original['reservation_size_dbu']:
        raise ValueError('Original canonical reservation differs')
    if [base.source.exact._units(v, JOINT_DBU_UM) for v in reservation['reservation_bounds_um']] != [
        base.source.exact._units(v, JOINT_DBU_UM) for v in original['reservation_bounds_um']]:
        raise ValueError('Original canonical footprint frame differs')

    pdk = Path(parent['pdk_source']).resolve(strict=True)
    pcell_files = output_block._pcell_files(pdk)
    for _, path in pcell_files:
        witness.file(path)
    witness.tree(pdk.parents[3]/'libs.tech/ngspice/models')
    stack = process_stack.manifest(pdk)
    placement_policy = _placement_policy(pdk, witness)
    inventory = model_inventory(pdk)
    source_layout = pya.Layout(); source_layout.read(str(root/matching.GDS))
    if source_layout.dbu != JOINT_DBU_UM:
        raise ValueError('Exact five-nanometre physical source required')
    recipes = {ident: recipe(pdk) for ident in IDS}
    cells = {}; parts = {}; local_pins = {}; primitives = []
    old_rows = {r['id']: r for r in projection['occurrences']}
    pins = deepcopy(parent['current_primitives']['terminals']) + deepcopy(parent['capacitor']['terminals'])
    if len(old_rows) != 11 or set(old_rows) != JOINT_IDS - set(IDS):
        raise ValueError('Exact selected eleven primitive roster required')
    for identity in sorted(old_rows):
        row = old_rows[identity]; cell = source_layout.cell(identity)
        if cell is None:
            raise ValueError('Actual selected primitive cell absent')
        cells[identity] = cell; parts[identity] = _region(source_layout, cell)
        local_pins[identity] = []
        delta = [-v*JOINT_DBU_UM for v in row['translation_dbu']]
        for pin in pins:
            if pin['device_id'] != 'pa_ch_00.'+identity:
                continue
            _joint13_pin_grid(pin, JOINT_DBU_UM)
            local = process_terminals.transform_terminal(pin, component_id='pa_ch_00',
                device_id=identity, offset_um=delta, circuit_binding=pin['circuit_binding'])
            _joint13_pin_grid(local, JOINT_DBU_UM)
            process_terminals._contact(source_layout, cell, local['polygon_um'], local['gds_layer'])
            local_pins[identity].append(local)
        if not local_pins[identity]:
            raise ValueError('Every primitive retains its finite source pins')
        primitives.append(dict(id=identity, source_occurrence=deepcopy(row),
            source_parameters=deepcopy(projection['masters'][row['master_id']]['source_parameters']),
            source_pins=deepcopy(local_pins[identity]), ownership=row['ownership']))
    for stage, identity in enumerate(IDS, 1):
        if source_layout.cell(identity) is not None:
            raise ValueError('New bias cell collides with original hierarchy')
        cell, params, source_pins = process_terminals.generate_pcell(source_layout, pdk, pc._pdk(pdk),
            'inductor2', identity, recipes[identity]['parameters'], stack)
        if {p['terminal']: p['layer'] for p in source_pins} != {'LA':'TopMetal2', 'LB':'TopMetal2'}:
            raise ValueError('Exact finite source bias coil pins required')
        cells[identity] = cell; parts[identity] = _region(source_layout, cell)
        local_pins[identity] = []
        for pin in source_pins:
            _joint13_pin_grid(pin, JOINT_DBU_UM)
            local_pins[identity].append(process_terminals.transform_terminal(pin, component_id='pa_ch_00',
                device_id=identity, circuit_binding=dict(device=identity, pin=pin['terminal'],
                    net=f'S{stage}_'+('VCC' if pin['terminal']=='LA' else 'COLLECTOR'),
                    binding_scope='finite coil interface intent; impedance and routing unestablished')))
        primitives.append(dict(id=identity, recipe=recipes[identity], actual_pcell_parameters=params,
            source_pins=deepcopy(local_pins[identity]), ownership='finite coil/access/substrate EM pending'))
    selection = _joint13_attempts(project, parts, footprint_request=footprint_request, cancelled=cancelled)
    selected_project = selection['project']; placement = selection['placement']
    output = pya.Layout(); output.dbu = JOINT_DBU_UM
    top = output.create_cell(base.source.TOP)
    terminals = []
    if placement['status'] != 'blocked_no_fit':
        for identity in sorted(cells):
            move = placement['placements'][identity]
            transform = pya.Trans(move['rotation_deg']//90, False, *move['translation_dbu'])
            copied = output.create_cell(identity); copied.copy_tree(cells[identity])
            base.source.exact._equal(base.source.exact._observed(source_layout, cells[identity], pya.Trans()),
                                    base.source.exact._observed(output, copied, pya.Trans()))
            top.insert(pya.CellInstArray(copied.cell_index(), transform))
            dtrans = pya.DTrans(move['rotation_deg']//90, False,
                               *(v*JOINT_DBU_UM for v in move['translation_dbu']))
            for pin in local_pins[identity]:
                moved = process_terminals.transform_terminal(pin, component_id='pa_ch_00', device_id=identity,
                                                            transform=dtrans, circuit_binding=pin['circuit_binding'])
                _joint13_pin_grid(moved, JOINT_DBU_UM)
                moved['external_routing'] = 'unresolved'; terminals.append(moved)
    record = dict(schema=SCHEMA, version=JOINT_VERSION, artifact_id=artifact_id,
        component_id='pa_ch_00', source_binding=_joint13_binding(selected_project),
        source_input=source_input(selected_project), source_root=str(root),
        source_readback_root=str(Path(matching_readback_root).resolve(strict=True)),
        source_artifact_id=parent['artifact_id'], historical_source_binding=deepcopy(parent['source_binding']),
        historical_parent_source=deepcopy(parent), historical_native_observation=deepcopy(ancestor),
        historical_native_verdict_reused=False, source_project_member='source-project.json',
        project_member='project.json', footprint_request=deepcopy(footprint_request),
        project_transaction=deepcopy(selection['transaction']), placement_attempts=selection['attempts'],
        placement=placement, placement_policy=placement_policy, pdk_source=str(pdk),
        dbu_um=JOINT_DBU_UM, top_cell=base.source.TOP if placement['status']!='blocked_no_fit' else None,
        gds_path=JOINT_GDS if placement['status']!='blocked_no_fit' else None,
        **selection['reservation'], primitives=primitives, terminals=terminals, ports=[],
        topology=deepcopy(parent['topology']), topology_scope='historical intended graph; not an executable finite-spiral circuit',
        historical_circuit_member='historical-intended.sp',
        circuit_lowering='BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE',
        retired_routes=deepcopy(projection['interconnect']), retired_access_terminals=deepcopy(projection['access_terminals']),
        source_top_routes_reused=False, added_routes=[], unresolved_body_terminals=deepcopy(original['unresolved_body_terminals']),
        unimplemented_fixture_leaves=deepcopy(parent['unimplemented_fixture_leaves']),
        local_model_inventory=inventory, circuit_interfaces=circuit_interfaces(original, recipes, terminals),
        physical_candidate_fit=placement['status']!='blocked_no_fit', canonical_parent_fit=False, parent_transform=None,
        native_execution='not_dispatched', process_drc='not_executed', body_access_qualified=False,
        physical_qualified=False, rf_qualified=False, adopted=False,
        scope='Joint primitive placement only; all prior routing and native verdicts retired for this candidate')
    if pcell_files != output_block._pcell_files(pdk):
        raise ValueError('PCell membership changed during joint generation')
    owner.check()
    return record, output, cells, project_bytes, selected_project, _joint13_captured(owner, root/'intended.sp')


def _joint13_reopen_gds(path, expected, record):
    import pya
    actual = pya.Layout(); actual.read(str(path))
    if actual.dbu != JOINT_DBU_UM or [c.name for c in actual.top_cells()] != [base.source.TOP]:
        raise ValueError('Exact joint source top/grid required')
    if {c.name for c in actual.each_cell()} != {c.name for c in expected.each_cell()}:
        raise ValueError('Joint primitive hierarchy changed')
    top = actual.cell(base.source.TOP); wanted = expected.cell(base.source.TOP)
    instances = list(top.each_inst()); names = [actual.cell(i.cell_index).name for i in instances]
    if len(names) != 13 or set(names) != JOINT_IDS:
        raise ValueError('Thirteen exact joint occurrences required')
    for instance, identity in zip(instances, names):
        move = record['placement']['placements'][identity]
        trans = pya.Trans(move['rotation_deg']//90, False, *move['translation_dbu'])
        if instance.is_regular_array() or instance.cplx_trans != pya.ICplxTrans(trans):
            raise ValueError('Joint transform changed')
    for cell in expected.each_cell():
        base.source.exact._equal(base.source.exact._observed(expected, cell, pya.Trans()),
            base.source.exact._observed(actual, actual.cell(cell.name), pya.Trans()))
    base.source.exact._equal(base.source.exact._observed(expected, wanted, pya.Trans()),
                            base.source.exact._observed(actual, top, pya.Trans()))
    parts = {i: _region(actual, actual.cell(i)) for i in JOINT_IDS}
    _joint13_check(parts, record['placement']['placements'], *record['reservation_size_dbu'],
                   base.source.exact._units(JOINT_GAP_UM, JOINT_DBU_UM))
    for pin in record['terminals']:
        _joint13_pin_grid(pin, JOINT_DBU_UM)
        process_terminals._contact(actual, top, pin['polygon_um'], pin['gds_layer'])


def _joint13_reopen(out, expected, layout, project_bytes, project, circuit_bytes):
    """Current rendered expectation, not stored flags, admits source publication."""
    wanted = {JOINT_FILE, 'source-project.json', 'project.json', 'historical-intended.sp'}
    if expected['physical_candidate_fit']:
        wanted |= {JOINT_GDS, 'scene.json'}
    entries = list(out.iterdir())
    if {p.name for p in entries} != wanted or any(not p.is_file() for p in entries):
        raise ValueError('Joint output file membership differs')
    for path in entries:
        base.reader._Witness._plain(path)
    if (not same(yaml_io.read_yaml(out/JOINT_FILE, max_bytes=64*1024**2), expected)
        or (out/'source-project.json').read_bytes() != project_bytes
        or not same(json.loads((out/'project.json').read_text(encoding='utf-8')), project)
        or (out/'historical-intended.sp').read_bytes() != circuit_bytes):
        raise ValueError('Joint project/circuit/record publication changed')
    if expected['physical_candidate_fit']:
        _joint13_reopen_gds(out/JOINT_GDS, layout, expected)
        scene = base.source.scene_io.import_gds(out/JOINT_GDS, base.source.scene_io.ASSETS/'SG13G2.xml',
                                               top_cell=base.source.TOP, source_revision=JOINT_VERSION)
        if not same(json.loads((out/'scene.json').read_text(encoding='utf-8')), scene):
            raise ValueError('Joint inspectable source scene changed')


def build_joint_source(matching_root, matching_readback_root, destination, *, artifact_id,
                       footprint_request=None, cancelled=None):
    """Explicit opt-in; new source only, never native preparation or adoption."""
    from . import amplifier_matching_layout as matching
    with matching._operation(matching_root, cancelled=cancelled) as owner:
        out = base._destination(destination, owner._witness)
        record, layout, _, old_project, project, circuit = _joint13_render(owner, matching_root,
            matching_readback_root, artifact_id=artifact_id, footprint_request=footprint_request, cancelled=cancelled)
        # Admission may add protected readback/model trees; repeat overlap guard.
        base._destination(out, owner._witness); owner.check(); out.mkdir(parents=True, exist_ok=False)
        (out/'source-project.json').write_bytes(old_project)
        base.source._write_json(out/'project.json', project)
        (out/'historical-intended.sp').write_bytes(circuit)
        yaml_io.write_yaml(out/JOINT_FILE, record, max_bytes=64*1024**2)
        if record['physical_candidate_fit']:
            layout.write(str(out/JOINT_GDS))
            scene = base.source.scene_io.import_gds(out/JOINT_GDS, base.source.scene_io.ASSETS/'SG13G2.xml',
                                                   top_cell=base.source.TOP, source_revision=JOINT_VERSION)
            base.source._write_json(out/'scene.json', scene)
        publication = base.reader._Witness(); publication.tree(out)
        _joint13_reopen(out, record, layout, old_project, project, circuit)
        owner.check(); publication.current(); return deepcopy(record)


def verify_joint_source(root, *, cancelled=None):
    from . import amplifier_matching_layout as matching
    out = Path(root).absolute()
    for path in (out, *out.parents):
        base.reader._Witness._plain(path)
    bootstrap = base.reader._Witness(); bootstrap.tree(out)
    # The bootstrap record locates inputs only; exact regeneration admits it.
    initial = yaml_io.read_yaml(out/JOINT_FILE, max_bytes=64*1024**2)
    if initial.get('schema') != SCHEMA or initial.get('version') != JOINT_VERSION:
        raise ValueError('Explicit joint-thirteen source version required')
    with matching._operation(initial['source_root'], cancelled=cancelled) as owner:
        # Refuse an output nested in any original evidence tree.
        for protected in list(owner._witness.trees)+list(owner._witness.files):
            if out == protected or out.is_relative_to(protected) or protected.is_relative_to(out):
                raise ValueError('Joint output overlaps original source')
        record, layout, _, old_project, project, circuit = _joint13_render(owner, initial['source_root'],
            initial['source_readback_root'], artifact_id=initial['artifact_id'],
            footprint_request=initial['footprint_request'], cancelled=cancelled)
        for protected in list(owner._witness.trees)+list(owner._witness.files):
            if out == protected or out.is_relative_to(protected) or protected.is_relative_to(out):
                raise ValueError('Joint output overlaps admitted readback/source')
        bootstrap.current(); _joint13_reopen(out, record, layout, old_project, project, circuit)
        bootstrap.current(); owner.check()
        for path in (out, *out.parents):
            base.reader._Witness._plain(path)
        return deepcopy(record)


# Additive branch for amplifier_bias_feed.py; legacy native APIs are unchanged.
JOINT_NATIVE_VERSION='source-spiral-bias-feed-joint-thirteen-native-20261005-v1'
JOINT_NATIVE_CASES=('positive','omit_stage1_IND','omit_stage2_IND')
JOINT_REFERENCE='structural-reference.cir'


def _joint13_case(case):
    if type(case) is not str or case not in JOINT_NATIVE_CASES:
        raise ValueError('Exact joint13 positive or independent IND control required')
    return None if case=='positive' else JOINT_NATIVE_CASES.index(case)


def _joint13_native_claims():
    return dict(physical_qualified=False,rf_qualified=False,adopted=False,full_lvs=False,
        body_access_qualified=False,supplies_connected=False,collectors_connected=False,
        external_return_connected=False,historical_native_verdict_reused=False,
        extracted_spiral_impedance=None,circuit_lowering='BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE')


def _joint13_profile_capture(witness,profile):
    """Capture actual tool/profile ancestry; no cached or caller-created approval."""
    from . import amplifier_interstage_route as first
    seen=set();row=profile
    while True:
        root=Path(row['profile_root']).absolute()
        if root in seen:raise ValueError('Cyclic native profile ancestry')
        seen.add(root);first._capture_current_tree(witness,root)
        for path in (Path(row['executable']),*[Path(row['source_root'])/p['path'] for p in row['files']]):
            for parent in (path,*path.parents):witness._plain(parent)
            witness.current();witness.file(path);witness.current()
        if 'family_semantics_parent' not in row:break
        row=first._captured_yaml(witness,root/row['family_semantics_parent']['record'],max_bytes=32*1024**2)


def _joint13_native_oracle(joint,original,layout,*,artifact_id,case):
    """Old eleven supply recipes only; all spatial expectations are new."""
    import pya
    from . import amplifier_matching_layout as matching
    omitted=_joint13_case(case)
    if (joint['version']!=JOINT_VERSION or joint['physical_candidate_fit'] is not True
        or joint['dbu_um']!=JOINT_DBU_UM or layout.dbu!=JOINT_DBU_UM):
        raise ValueError('Fresh fitted joint source on exact drawing grid required')
    parent=matching.oracle(joint['historical_parent_source'],original)
    old={d['id']:deepcopy(d) for d in parent['devices']}
    if len(old)!=11 or set(old)!=JOINT_IDS-set(IDS):raise ValueError('Exact original eleven recipe identities required')
    parts={r['id']:r for r in joint['primitives']}
    if len(parts)!=13 or set(parts)!=JOINT_IDS:raise ValueError('Exact thirteen source masters required')
    all_pins={p['id']:p for p in joint['terminals']}
    if len(all_pins)!=len(joint['terminals']):raise ValueError('Duplicate finite source pin')
    rows=[]
    for identity in sorted(JOINT_IDS):
        if omitted is not None and identity==IDS[omitted-1]:continue
        cell=layout.cell(identity);move=joint['placement']['placements'][identity]
        if cell is None or move['mirror'] is not False or move['rotation_deg'] not in (0,90,180,270):
            raise ValueError('Exact source cell and orthogonal placement required')
        if any(type(v) is not int for v in move['translation_dbu']):raise ValueError('Integer source placement required')
        transform=pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu'])
        box=_region(layout,cell).bbox().transformed(transform)
        pins=[deepcopy(p) for p in joint['terminals'] if p['device_id']=='pa_ch_00.'+identity]
        for pin in pins:
            _joint13_pin_grid(pin,JOINT_DBU_UM)
            process_terminals._contact(layout,layout.cell(base.source.TOP),pin['polygon_um'],pin['gds_layer'])
        if identity in old:
            row=old[identity]
            roles={p['terminal']['terminal']:p['native_role'] for p in row['pins']}
            if len(roles)!=len(row['pins']):raise ValueError('Duplicate old primitive role')
        else:
            recipe=parts[identity]['recipe']
            if (type(recipe['turns']) is not int or recipe['turns']!=1
                or any(type(recipe[k]) not in (int,float) or not math.isfinite(recipe[k]) or recipe[k]<=0
                    for k in ('width_um','spacing_um','diameter_um'))):
                raise ValueError('Exact finite source spiral dimensions required')
            values={'w':(recipe['width_um'],'um'),'s':(recipe['spacing_um'],'um'),
                'd':(recipe['diameter_um'],'um'),'nr_r':(recipe['turns'],'1')}
            row=dict(id=identity,family='inductor',parameters={k:dict(value=v,unit=u) for k,(v,u) in values.items()},
                all_roles=deepcopy(base.reader.ALL_ROLES['inductor']),interchangeable_ends=True)
            roles={'LA':'inductor_1','LB':'inductor_2'}
        if len(pins)!=len(roles) or {p['terminal'] for p in pins}!=set(roles):
            raise ValueError('Complete exact current finite pins required')
        row.update(source_bbox_dbu=[box.left,box.bottom,box.right,box.top],
            pins=[dict(terminal=p,native_role=roles[p['terminal']]) for p in pins])
        rows.append(row)
    _joint13_hard_faces(layout,rows)
    return dict(artifact_id=artifact_id,source_binding=deepcopy(joint['source_binding']),source_dbu_um=JOINT_DBU_UM,
        expected_device_count=13-(omitted is not None),devices=rows,physical_qualified=False,
        body_access_qualified=False,rf_qualified=False)


def _joint13_hard_faces(layout,rows):
    """Finite ordinary pins must occupy separate whole source metal islands.

    Inductor ends are semantic ports of a continuous winding and deliberately
    excluded from this source-metal-isolation predicate.
    """
    import pya
    top=layout.cell(base.source.TOP);regions={};assigned={}
    for row in rows:
        if row['family']=='inductor':continue
        for value in row['pins']:
            pin=value['terminal'];layer=pin['gds_layer']
            if layer not in regions:
                shapes=top.begin_shapes_rec(layout.layer(layer,0));shapes.shape_flags=pya.Shapes.SRegions
                regions[layer]=[pya.Region(poly) for poly in pya.Region(shapes).merged().each()]
            face=base._region(dict(outer_um=pin['polygon_um'],holes_um=pin.get('holes_um',[])),layout.dbu)
            matches=[i for i,part in enumerate(regions[layer]) if (face-part).is_empty()]
            if len(matches)!=1:raise ValueError('Full finite pin must occupy one current source metal island')
            key=(layer,matches[0])
            if key in assigned:raise ValueError('Unrouted source ordinary signal pins already share hard metal')
            assigned[key]=pin['id']


def _joint13_reference(oracle):
    """Recognition-only ports; no old routed nets or ideal choke substitutions."""
    lines=['* Joint thirteen structural recognition only; NOT executable RF intent.',
        '* Original diagnostic and all previous native connections are historical.']
    for row in oracle['devices']:
        roles=row['all_roles'];params=row['parameters']
        if set(roles)!=set(base.reader.ALL_ROLES[row['family']]):raise ValueError('Exact native primitive roles required')
        values=[]
        for key,p in params.items():
            if p['unit'] not in ('um','1') or type(p['value']) not in (int,float) or not math.isfinite(p['value']):
                raise ValueError('Finite reviewed recognition parameter unit required')
            values.append(f'{key}={p["value"]:.17g}'+('u' if p['unit']=='um' else ''))
        lines.append(' '.join(['X'+row['id'],*[row['id']+'_'+r for r in roles],row['family'],*values]))
    return ('\n'.join(lines)+'\n').encode('utf-8')


def _joint13_native_context(record):
    return dict(mode='component_local_with_parent_obligations',parent_obligations=[
        'joint_development_not_canonical_adoption','all_prior_routes_retired_for_new_placement',
        'all_new_signal_bias_supply_return_routes_absent','finite_spiral_impedance_and_circuit_lowering_unresolved',
        'intrinsic_body_partition_and_external_body_access_unqualified','parent_placement_unresolved'],
        joint_bias_feed=dict(version=JOINT_NATIVE_VERSION,source_version=JOINT_VERSION,
        source_artifact_id=record['source_artifact_id'],case=record['case'],
        marker_authority=deepcopy(record['marker_authority']),placement=deepcopy(record['joint_source']['placement']),
        expected_device_count=record['expected_recognized_device_count'],
        topology_scope='New unconnected primitive placement; original circuit historical and unlowered',
        recognition_control='IND omission only, not metal open',**_joint13_native_claims()))


def _joint13_native_guard(method):
    from functools import wraps
    @wraps(method)
    def checked(self,*args,**kwargs):
        self.check()
        try:
            result=method(self,*args,**kwargs);self.check();return result
        except BaseException:
            self._closed=True;raise
    return checked


class _Joint13NativeOperation:
    """Private path-admitted owner; no returned record is a future authority."""
    def __init__(self,owner,root,record,layout,original,profile):
        self._owner=owner;self._root=root;self._joint=record;self._layout=layout
        self._original=original;self._profile=profile;self._witness=owner._witness
        self._closed=False;self._identities={}

    def check(self):
        if self._closed:raise ValueError('Joint native operation closed')
        try:self._owner.check()
        except BaseException:
            self._closed=True
            raise

    def _render(self,artifact_id,case):
        import pya
        from . import amplifier_interstage_route as first
        stage=_joint13_case(case);identifier(artifact_id,'artifact_id')
        reserved={self._joint['artifact_id'],self._joint['source_artifact_id']}
        for path in self._witness.files:
            if path.name=='request.yaml':
                request=first._captured_yaml(self._witness,path,max_bytes=64*1024**2)
                if isinstance(request,dict) and isinstance(request.get('geometry_artifact_id'),str):reserved.add(request['geometry_artifact_id'])
        if artifact_id in reserved:raise ValueError('Fresh joint native case artifact required')
        marker=Path(self._joint['pdk_source']).parent.parent/'tech/lvs/rule_decks/layers_definitions.lvs'
        self._witness.current();self._witness.file(marker);self._witness.current()
        statement='ind_drw  = get_polygons(27, 0)'
        if [l.strip() for l in first._captured_bytes(self._witness,marker,max_bytes=4*1024**2).decode('utf-8').splitlines()].count(statement)!=1:
            raise ValueError('Exact source IND marker authority required')
        kl=pya.Layout();kl.read(str(self._root/JOINT_GDS))
        _joint13_reopen_gds(self._root/JOINT_GDS,self._layout,self._joint)
        complete=_joint13_native_oracle(self._joint,self._original,kl,artifact_id=artifact_id,case='positive')
        oracle=_joint13_native_oracle(self._joint,self._original,kl,artifact_id=artifact_id,case=case)
        authority=dict(path=str(marker),statement=statement,layer=[27,0])
        # Fixed positive geometry first; only the owned cell's declared marker changes.
        _marker_control(kl,dict(omitted_marker_stage=stage,marker_authority=authority))
        record=dict(schema=SCHEMA,version=JOINT_NATIVE_VERSION,artifact_id=artifact_id,case=case,
            source_root=str(self._root),source_artifact_id=self._joint['artifact_id'],joint_source=deepcopy(self._joint),
            source_binding=deepcopy(self._joint['source_binding']),dbu_um=JOINT_DBU_UM,top_cell=base.source.TOP,
            omitted_marker_stage=stage,marker_authority=authority,expected_recognized_device_count=oracle['expected_device_count'],
            control_scope='One exact owned IND marker only; all conductors/pin masks and placements unchanged; not a metal open',
            native_execution='not_dispatched',**_joint13_native_claims())
        self.check();return record,kl,oracle,_joint13_reference(complete)

    def _claim(self,root,record):
        identity=record['artifact_id'];binding=(str(root),record['case'])
        if identity in self._identities and self._identities[identity]!=binding:raise ValueError('Independent case identity required')
        self._identities[identity]=binding

    @_joint13_native_guard
    def build(self,destination,*,artifact_id,case='positive'):
        from . import amplifier_interstage_route as first
        record,layout,_,reference=self._render(artifact_id,case)
        out=base._destination(destination,self._witness);self._claim(out,record)
        out.mkdir(parents=True,exist_ok=False);layout.write(str(out/JOINT_GDS))
        (out/JOINT_REFERENCE).write_bytes(reference)
        (out/'historical-intended.sp').write_bytes(first._captured_bytes(self._witness,self._root/'historical-intended.sp',max_bytes=64*1024**2))
        yaml_io.write_yaml(out/JOINT_FILE,record,max_bytes=64*1024**2)
        first._capture_current_tree(self._witness,out);self._verify(out);return deepcopy(record)

    def _verify(self,root):
        from . import amplifier_interstage_route as first
        root=Path(root).absolute()
        for path in (root,*root.parents):self._witness._plain(path)
        first._capture_current_tree(self._witness,root)
        old=first._captured_yaml(self._witness,root/JOINT_FILE,max_bytes=64*1024**2)
        if old.get('version')!=JOINT_NATIVE_VERSION or Path(old['source_root']).resolve()!=self._root:
            raise ValueError('Exact joint source/case binding required')
        record,layout,oracle,reference=self._render(old['artifact_id'],old['case'])
        if not same(record,old):raise ValueError('Joint case source/control metadata changed')
        files={JOINT_GDS,JOINT_FILE,JOINT_REFERENCE,'historical-intended.sp'}
        if {p.name for p in root.iterdir()}!=files or any(not p.is_file() for p in root.iterdir()):raise ValueError('Exact case output membership required')
        if (first._captured_bytes(self._witness,root/JOINT_REFERENCE,max_bytes=4*1024**2)!=reference
            or first._captured_bytes(self._witness,root/'historical-intended.sp',max_bytes=64*1024**2)
                !=first._captured_bytes(self._witness,self._root/'historical-intended.sp',max_bytes=64*1024**2)):
            raise ValueError('Recognition reference or historical circuit changed')
        _compare_top(layout,layout.cell(base.source.TOP),root/JOINT_GDS)
        self._claim(root,record);self.check();return record,oracle

    @_joint13_native_guard
    def verify(self,root):return deepcopy(self._verify(root)[0])

    @_joint13_native_guard
    def prepare_native(self,root,destination,*,profile):
        record,oracle=self._verify(root)
        if not same(profile,self._profile):raise ValueError('Exact actual original four-family profile required')
        _joint13_profile_capture(self._witness,profile);base._destination(destination,self._witness)
        request=base.extraction_request.prepare(JOINT_GDS,JOINT_REFERENCE,input_root=root,
            top_cell=base.source.TOP,profile=profile,destination=destination,context=_joint13_native_context(record),
            source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
        yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',oracle)
        return request

    @_joint13_native_guard
    def inspect_native(self,job_dir,root):
        record,oracle=self._verify(root)
        return _joint13_inspect_current(self,job_dir,root,record,oracle)


@contextmanager
def _joint13_native_operation(joint_root,*,cancelled=None):
    """One current reconstruction through source creation or native readback."""
    from . import amplifier_matching_layout as matching,amplifier_interstage_route as first
    root=Path(joint_root).absolute();initial=base.reader._Witness()
    for path in (root,*root.parents):initial._plain(path)
    initial.tree(root)
    saved=first._captured_yaml(initial,root/JOINT_FILE,max_bytes=64*1024**2)
    if saved.get('schema')!=SCHEMA or saved.get('version')!=JOINT_VERSION or saved.get('physical_candidate_fit') is not True:
        raise ValueError('Fitted source-only joint13 ancestor required')
    with matching._operation(saved['source_root'],cancelled=cancelled) as owner:
        initial.current();first._capture_current_tree(owner._witness,root)
        if any(owner._witness.files[p]!=raw for p,raw in initial.files.items()):raise ValueError('Joint source changed during admission')
        record,layout,_,project_bytes,project,circuit=_joint13_render(owner,saved['source_root'],saved['source_readback_root'],
            artifact_id=saved['artifact_id'],footprint_request=saved['footprint_request'],cancelled=cancelled)
        _joint13_reopen(root,record,layout,project_bytes,project,circuit);initial.current();owner.check()
        original=owner._source[0]
        profile_path=Path(record['historical_native_observation']['native_root'])/'extraction-plan.yaml'
        profile=first._captured_yaml(owner._witness,profile_path,max_bytes=32*1024**2)['profile']
        _joint13_profile_capture(owner._witness,profile)
        op=_Joint13NativeOperation(owner,root,record,layout,original,profile)
        try:op.check();yield op;op.check()
        finally:op._closed=True


def build_joint_native_source(joint_root,destination,*,artifact_id,case='positive',cancelled=None):
    with _joint13_native_operation(joint_root,cancelled=cancelled) as op:
        return op.build(destination,artifact_id=artifact_id,case=case)


@contextmanager
def _joint13_native_record_operation(root,*,cancelled=None):
    from . import amplifier_interstage_route as first
    root=Path(root).absolute();initial=base.reader._Witness()
    for path in (root,*root.parents):initial._plain(path)
    first._capture_current_tree(initial,root)
    record=first._captured_yaml(initial,root/JOINT_FILE,max_bytes=64*1024**2)
    if record.get('version')!=JOINT_NATIVE_VERSION:raise ValueError('Explicit joint native version required')
    with _joint13_native_operation(record['source_root'],cancelled=cancelled) as op:
        initial.current();first._capture_current_tree(op._witness,root)
        if any(op._witness.files[p]!=data for p,data in initial.files.items()):raise ValueError('Case changed during admission')
        op.verify(root);yield op;initial.current();op.check()


def verify_joint_native_source(root,*,cancelled=None):
    with _joint13_native_record_operation(root,cancelled=cancelled) as op:return op.verify(root)


def prepare_joint_native(root,destination,*,profile,cancelled=None):
    with _joint13_native_record_operation(root,cancelled=cancelled) as op:
        return op.prepare_native(root,destination,profile=profile)


def inspect_joint_native(job_dir,source_root,*,cancelled=None):
    with _joint13_native_record_operation(source_root,cancelled=cancelled) as op:
        return op.inspect_native(job_dir,source_root)


def assess_joint_native(oracle,current,record):
    """New local association only; never compare against retired routed partitions."""
    issues=[];body=[];pins=current['pin_observations']
    try:
        stage=_joint13_case(record['case'])
        if (record['version']!=JOINT_NATIVE_VERSION or record['omitted_marker_stage']!=stage
            or record['expected_recognized_device_count']!=13-(stage is not None)
            or oracle['expected_device_count']!=record['expected_recognized_device_count']
            or oracle['artifact_id']!=record['artifact_id'] or not same(oracle['source_binding'],record['source_binding'])
            or any(k not in record or not same(record[k],v) for k,v in _joint13_native_claims().items())):
            raise ValueError('Exact independent joint case required')
        if current['assessment']['status']!='PASS':raise ValueError('Source recipe/locality/full-pin association failed')
        if not same(current['request_binding']['geometry_artifact_id'],record['artifact_id']):raise ValueError('Current native artifact differs')
        wanted={p['terminal']['id'] for d in oracle['devices'] for p in d['pins']}
        if set(pins)!=wanted or len(current['saved_inventory']['devices'])!=13-(stage is not None):raise ValueError('Exact active primitive/full-pin inventory required')
        matches=current['assessment']['occurrence_matches']
        if len(matches)!=len(oracle['devices']) or {r['source_occurrence_id'] for r in matches}!={d['id'] for d in oracle['devices']}:
            raise ValueError('Exact current device association inventory required')
        devices={d['id']:d for d in current['saved_inventory']['devices']};finite=[]
        for row in matches:
            if len(row['native_device_ids'])!=1:raise ValueError('Unique local native device association required')
            device=devices[row['native_device_ids'][0]]
            for terminal in device['terminals']:
                if terminal['role'] in ('S','rhigh_sub','inductor_sub'):
                    body.append(dict(device_id=row['source_occurrence_id'],role=terminal['role'],net_id=terminal['net_id']))
        for pin in pins.values():
            if (pin['anchor_status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(pin['full_pin_net_ids'])!=1
                or pin['anchor_net_ids']!=pin['full_pin_net_ids']):raise ValueError('Complete finite source face support required')
            finite.append(pin['full_pin_net_ids'][0])
        # Entire source masks have disjoint five-micron placement clearance.
        # Internal inductor conductor continuity uses semantic-port observations,
        # never a blanket hard-conductor union of the two inductor ends.
        if len(set(finite))!=len(finite):raise ValueError('Unrouted finite signal/semantic interfaces unexpectedly aliased')
        if current.get('unavailable_conductor_symbols'):raise ValueError('Required complete conductor/semantic layer unavailable')
    except (ValueError,KeyError,TypeError,IndexError) as error:
        issues.append(dict(code='JOINT_RECOGNITION_OR_FINITE_INTERFACE_UNESTABLISHED',detail=str(error)))
    return dict(schema='metahz.rfic-two-ce-joint-bias-observation/1',request_binding=deepcopy(current['request_binding']),
        case=record['case'],expected_recognition_observed=not issues,device_count=len(current['saved_inventory']['devices']),
        expected_device_count=oracle['expected_device_count'],diagnostics=issues,observed_intrinsic_body_roles=body,
        body_partition_equivalence='NOT_ESTABLISHED',retired_route_connectivity='NOT_APPLICABLE_TO_NEW_PLACEMENT',
        control_scope='IND recognizer omission only; not an open or isolation-domain experiment',
        raw_saved_replay_status=current['strict_raw_saved_replay'].get('status','NOT_ESTABLISHED'),
        **_joint13_native_claims())


def _joint13_request_bound(record,request,plan,root,source_root,profile):
    root=Path(root).absolute();source_root=Path(source_root).absolute()
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
        or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
        or type(request['dbu_um']) not in (int,float) or request['dbu_um']!=.001
        or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_joint13_native_context(record))
        or Path(request['inputs']['layout']['source_path']).resolve()!=source_root/JOINT_GDS
        or Path(request['inputs']['intended']['source_path']).resolve()!=source_root/JOINT_REFERENCE
        or Path(plan['job_dir']).resolve()!=root or not same(plan['request'],request) or not same(plan['profile'],profile)):
        raise ValueError('Exact joint13 current source/request/profile binding required')


def _joint13_inspect_current(op,job_dir,source_root,record,oracle):
    import pya
    from . import extraction_database as database,extraction_backend,amplifier_interstage_route as first
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=Path(job_dir).absolute();source_root=Path(source_root).absolute();witness=op._witness
    for path in (root,*root.parents):witness._plain(path)
    first._capture_current_tree(witness,root)
    read=lambda name,limit=64*1024**2:first._captured_yaml(witness,root/name,max_bytes=limit)
    request=read('request.yaml');plan=read('extraction-plan.yaml')
    _joint13_request_bound(record,request,plan,root,source_root,op._profile)
    base.extraction_request.validate_staged(request,root);_joint13_profile_capture(witness,op._profile)
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,op._profile) or not same(read('source-expectation.yaml'),oracle):raise ValueError('Current profile or independently transformed oracle differs')
    receipt=base.reader._receipt(root,request);result=read('result.yaml',database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(plan,exit_code=0)
    if (result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'}
        or result['process_rules']!={'status':'not_requested'} or result['reduction_map']):
        raise ValueError('Complete unreduced recognition only required')
    op.check()
    raw=json.loads(first._captured_bytes(witness,root/'native/raw-extraction.json',max_bytes=database.MAX_JSON_BYTES).decode('utf-8'))
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    symbols=sorted({base.reader.METALS[p['terminal']['layer']] for d in oracle['devices'] if d['family']!='inductor' for p in d['pins']}|set(support['symbols']))
    regions=[];unavailable=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
    for symbol in symbols:
        op.check()
        if symbol not in bindings or sum(r['name']==symbol for r in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat joint native source required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.joint.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',
                    native_layer_symbol=symbol,source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',
                    dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(oracle,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(oracle,saved,request=request);assessment=base.reader.assess(oracle,saved,pins,local)
    assessment['scope']='Joint relocated source dimensions/locality and complete finite pin or semantic-port associations only'
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=assessment,strict_raw_saved_replay=database.compare(raw,saved),native_contact_regions=regions,
        unavailable_conductor_symbols=unavailable,execution_receipt=receipt,source_root=str(source_root),native_root=str(root))
    summary=assess_joint_native(oracle,current,record);op.check()
    return dict(schema='metahz.rfic-two-ce-joint-bias-readback/1',source=deepcopy(record),observation=current,summary=summary,
        physical_qualified=False,rf_qualified=False,adopted=False)


def inspect_joint_native_cases(joint_root,*,source_cases,native_cases,selected_rule_root,cancelled=None):
    """Independently read all three cases and actual selected positive rules.

    No stored summary admits a case. This is a read-only recognition/control
    group, not an executable circuit, body-domain or old-route qualification.
    """
    from . import amplifier_interstage_route as first,process_rule_check
    if (type(source_cases) is not dict or type(native_cases) is not dict
        or set(source_cases)!=set(JOINT_NATIVE_CASES) or set(native_cases)!=set(JOINT_NATIVE_CASES)):
        raise ValueError('All three exact joint native case paths required')
    roots=[Path(value).absolute() for values in (source_cases,native_cases) for value in values.values()]
    if len(set(roots))!=6:raise ValueError('Independent source/native case paths required')
    with _joint13_native_operation(joint_root,cancelled=cancelled) as op:
        rows=[];bindings=[]
        for case in JOINT_NATIVE_CASES:
            value=op.inspect_native(native_cases[case],source_cases[case])
            if (value['source']['case']!=case or value['summary']['case']!=case
                or value['summary']['expected_recognition_observed'] is not True):
                raise ValueError('Current positive and each causal recognition control must pass')
            rows.append(value);bindings.append(value['observation']['request_binding'])
        for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
            if len({r[key] for r in bindings})!=3:raise ValueError('Independent native request/artifact identities required')
        rule_root=Path(selected_rule_root).absolute()
        for path in (rule_root,*rule_root.parents):op._witness._plain(path)
        first._capture_current_tree(op._witness,rule_root)
        plan=first._captured_yaml(op._witness,rule_root/'process-rule-plan.yaml',max_bytes=32*1024**2)
        positive=rows[0]['source']
        if (Path(plan['job_dir']).resolve()!=rule_root or plan['rule_set']!='main_core' or plan['scope']!='rfic_component'
            or Path(plan['source_layout']).resolve()!=Path(source_cases['positive']).absolute()/JOINT_GDS
            or plan['top_cell']!=base.source.TOP or not same(plan['profile'],op._profile)
            or not same(plan['source_binding'],dict(positive['source_binding'],artifact_id=positive['artifact_id'],component_id='pa_ch_00'))):
            raise ValueError('Exact positive joint main_core source binding required')
        first._capture_current_tree(op._witness,Path(plan['source_deck']).absolute())
        for field in ('source_technology','source_versions'):
            op.check();op._witness.file(Path(plan[field]).absolute());op.check()
        selected=process_rule_check.collect(plan);op.check()
        if (not same(selected,first._captured_yaml(op._witness,rule_root/'process-rule-result.yaml',max_bytes=32*1024**2))
            or selected['execution_status']!='PROCESS_COMPLETED' or selected['rule_status']!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            or type(selected['violation_count']) is not int or selected['violation_count']!=0):
            raise ValueError('Actual selected positive main_core completion required')
        return dict(schema='metahz.rfic-two-ce-joint-bias-case-readback/1',cases=rows,selected_process=selected,
            recognition_controls_established=True,marker_control_is_metal_open=False,**_joint13_native_claims())
