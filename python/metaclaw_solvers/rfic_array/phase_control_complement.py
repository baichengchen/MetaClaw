"""Source-bound SEL_N Via1/M2 tree with finite Via2/M3 crossings.

Uses the existing process landing and exact Manhattan geometry primitives.
Native execution, process checks, driver behavior and RF qualification are
separate operations. No source geometry is changed when a plan is blocked.
"""
from copy import deepcopy
from pathlib import Path
import math
from . import phase_control_stem as stem, phase_control_bus as pairs
from . import phase_delay_branch as branch, phase_return_join as returns
from . import physical_design, physical_rf_access as access, process_repair as repair
from . import process_routing, process_stack, process_terminals, physical_components

VERSION='ihp-phase-sel-complement-20261004-v3'
CELL='phase_sel_complement_v3'
KEY='selector_complement_tree'
ROLES=('m_in_ref_ser_gate.PLUS0','m_in_dly_sh_gate.PLUS0',
       'm_out_ref_ser_gate.PLUS0','m_out_dly_sh_gate.PLUS0')
EDGES=((0,2),(1,3),(0,1))
SCOPE='Finite four-terminal SEL_N access tree only; driver, timing, external ground, RF/PEX/LVS and body-domain qualification remain unestablished'


def control_spec(control):
    if control is None:return None
    if (not isinstance(control,dict) or set(control)!={'kind','index'} or control['kind'] not in ('via1','via2','edge')
            or type(control['index']) is not int or not 0<=control['index']<(3 if control['kind']=='edge' else 4)):
        raise ValueError('Explicit single new Via1/Via2 or tree-edge control required')
    return deepcopy(control)


def expected_groups(control=None,edge_layers=None):
    control=control_spec(control);groups=[{i} for i in range(4)]
    if control and control['kind']=='via2':
        if edge_layers is None or len(edge_layers)!=3 or any(x not in ('metal2','metal3') for x in edge_layers):
            raise ValueError('Frozen physical edge layers required for Via2 control')
        vertices=list(range(8))
        def root(i):
            while vertices[i]!=i:i=vertices[i]
            return i
        def join(a,b):vertices[root(a)]=root(b)
        used={i for e,l in zip(EDGES,edge_layers) if l=='metal3' for i in e}
        if control['index'] not in used:raise ValueError('Control does not select an installed Via2')
        for (a,b),layer in zip(EDGES,edge_layers):join(a+(4 if layer=='metal3' else 0),b+(4 if layer=='metal3' else 0))
        for i in used:
            if i!=control['index']:join(i,i+4)
        result={}
        for i in range(4):result.setdefault(root(i),[]).append(i)
        return sorted(result.values())
    for ei,(a,b) in enumerate(EDGES):
        if control and ((control['kind']=='edge' and ei==control['index']) or
                        (control['kind']=='via1' and control['index'] in (a,b))):continue
        left=next(g for g in groups if a in g);right=next(g for g in groups if b in g)
        if left is not right:left.update(right);groups.remove(right)
    # A removed access does not break the upper tree; all other accesses join.
    if control and control['kind']=='via1':groups=[{control['index']},set(range(4))-{control['index']}]
    return sorted([sorted(g) for g in groups])


def partition_edges(terminal_ids,control=None,edge_layers=None):
    """Lower the actual finite tree to pair edges for the shared partition API.

    Removing a Via1 disconnects its old source terminal, not the upper wire
    junction. Contract that junction to its first actual tree neighbor; retain
    the other tree edges, without introducing a union with the omitted source.
    """
    control=control_spec(control)
    if len(terminal_ids)!=4 or len(set(terminal_ids))!=4:raise ValueError('Four unique complementary source terminals required')
    if control and control['kind']=='via2':
        return [(terminal_ids[g[0]],terminal_ids[i]) for g in expected_groups(control,edge_layers) for i in g[1:]]
    replacement={i:i for i in range(4)}
    if control and control['kind']=='via1':
        omitted=control['index'];edge=next(e for e in EDGES if omitted in e)
        replacement[omitted]=edge[1] if edge[0]==omitted else edge[0]
    result=[]
    for index,(a,b) in enumerate(EDGES):
        if control=={'kind':'edge','index':index}:continue
        a,b=replacement[a],replacement[b]
        if a!=b:result.append((terminal_ids[a],terminal_ids[b]))
    return result


def rules(pdk_source):
    lower=returns.rules(pdk_source);escape=repair.gate_escape_rules(pdk_source);wire=repair.gate_metal2_rules(pdk_source)
    if lower['grid_um']!=escape['grid_um'] or wire['grid_um']!=escape['grid_um']:
        raise ValueError('One exact process grid required')
    deck=Path(wire['source_path']).parent/'beol/5_17_metaln.drc';lines=deck.read_text().splitlines()
    expressions=("mn_f_width = drc_rules['Mn_f_w'].to_f / 2",
        'mn_f_l1 = met_lay.sized(-1 * mn_f_width.um).sized(mn_f_width.um)',
        'mn_f_l = met_lay.sep(mn_f_l1, mn_f_value.um, projection_limits(mn_f_length.um + 0.001.um, nil))')
    evidence=[]
    for expression in expressions:
        matches=[i for i,line in enumerate(lines,1) if line.strip()==expression]
        if len(matches)!=1:raise ValueError('Unique official Metaln wide-material derivation required')
        evidence.append({'path':str(deck),'line':matches[0],'text':expression})
    wire['scope']='Manhattan narrow candidate; Mn.e spacing everywhere, Mn.f spacing around official eroded/dilated wide material without parallel-run relaxation; full DRC pending'
    bridge=repair.gate_metal3_rules(pdk_source)
    if bridge['grid_um']!=wire['grid_um']:raise ValueError('One exact bridge process grid required')
    return {'lower':lower,'escape':escape,'wire':wire,'bridge':bridge,'wide_obstacle_policy':{
        'method':'official_width_erosion_dilation; base spacing everywhere, wide spacing without run-length relaxation',
        'source':evidence,'new_wide_material':'rejected; narrow candidate only'}}


def _wide_material(region,*,wire_rule,dbu):
    half=wire_rule['raw_values']['Mn_f_w']/(2*dbu)
    if abs(half-round(half))>1e-7 or half<=0:raise ValueError('Exact positive native-grid wide-rule radius required')
    return region.merged().sized(-round(half)).sized(round(half)).merged()


def _metal2_obstacles(shape_regions,*,wire_rule,dbu):
    """Official wide-material morphology, never polygon bounding-box length.

    Mn.e spacing is retained everywhere; Mn.f around actual wide material is
    applied irrespective of parallel-run length. Fillers are conservatively
    included in the wide derivation too. All foreign cuts remain obstacles.
    """
    import pya
    masks=wire_rule['source_masks'];metal=pya.Region();cuts=pya.Region()
    for shape,region in shape_regions:
        if shape['layer_id'] in (masks['metal2_drw'],masks['metal2_filler']):metal+=region
        elif shape['layer_id'] in (masks['via1_drw'],masks['via2_drw']):cuts+=region
    metal.merge();wide=_wide_material(metal,wire_rule=wire_rule,dbu=dbu)
    base=math.ceil(wire_rule['clearance_um']/dbu-1e-9);extra=math.ceil(wire_rule['wide_clearance_um']/dbu-1e-9)
    return (metal.sized(base)+wide.sized(extra)+cuts.sized(1)).merged()


def _polygons(region,dbu):
    return [{'outer_um':[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hull()],
        'holes_um':[[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hole(i)] for i in range(p.holes())]}
        for p in region.merged().each()]


def _r(points,dbu):return branch._region({'outer_um':points,'holes_um':[]},dbu)


def _select(scene,manifest,stack,rule,audit):
    cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6
    shapes=list(physical_design.component_shapes(branch._candidate(scene,manifest,stack),cid))
    contacts={p['id']:p for p in audit['terminal_contacts']};selected=[];pins=[];tids=[cid+'.'+r for r in ROLES]
    for tid in tids:
        terminal=next(t for t in manifest['terminals'] if t['id']==tid)
        device=next(d for d in manifest['gate_resistors'] if d['id']==tid.rsplit('.',1)[0]);contact=contacts[tid]
        if (device['model']!='rhigh' or terminal['terminal']!='PLUS0' or terminal['circuit_binding']['pin']!='1'
                or terminal['circuit_binding']['net']!='SEL_N' or contact['net']!='SEL_N' or contact['contact_status']!='resolved'):
            raise ValueError('Exact source rhigh pin1/PLUS0 SEL_N binding required')
        ids={s for i in audit['conductive_islands'] if i['conductive_group_id']==contact['conductive_group_id'] for s in i['source_shape_ids']}
        matches=[s for s in shapes if s['id'] in ids and s['layer_id']==rule['lower']['masks']['metal1_drw']
            and s.get('instance_id')==device['id']]
        if len(matches)!=1 or not (branch._region(matches[0],dbu)^_r(terminal['polygon_um'],dbu)).is_empty():
            raise ValueError('Complete source-owned PLUS0 Metal1 polygon required')
        if {t for t,p in contacts.items() if p.get('conductive_group_id')==contact['conductive_group_id']}!={tid}:
            raise ValueError('SEL_N access must be an isolated original terminal group')
        selected.append(matches[0]);pins.append(terminal)
    if len({contacts[t]['conductive_group_id'] for t in tids})!=4:raise ValueError('Four distinct SEL_N accesses required')
    return selected,pins,shapes,tids


def _landing_errors(proposal,source,shapes,*,rule,dbu,bounds):
    lower=rule['lower'];escape=rule['escape'];wire=rule['wire'];m1=lower['masks']['metal1_drw'];m2=wire['source_masks']['metal2_drw']
    regions=[(s,branch._region(s,dbu)) for s in shapes];source_m1=branch._region(source,dbu)
    errors=repair.screen_gate_escape(proposal,shape_regions=regions,source_m1=source_m1,allowed={source['id']},dbu=dbu,bounds=bounds,
        layer_ids={'metal1':m1,'metal2':m2,'via1':lower['masks']['via1_drw']},via2_id=wire['source_masks']['via2_drw'],
        cont_id=lower['masks']['cont_drw'],rules=escape)
    add=_r(proposal['metal1'],dbu)-source_m1;upper=_r(proposal['metal2'],dbu)
    for shape,r in regions:
        if shape['id']==source['id']:continue
        if shape['layer_id'] in (m1,lower['masks']['metal1_filler']) and not (add.sized(math.ceil(lower['clearance_um']/dbu-1e-9))&r).is_empty():
            errors.append({'code':'LOWER_FOREIGN_DRAWING_OR_FILLER','object_id':shape['id']})
        if shape['layer_id'] in (m2,wire['source_masks']['metal2_filler']) and not (upper.sized(math.ceil(wire['wide_clearance_um']/dbu-1e-9))&r).is_empty():
            errors.append({'code':'UPPER_FOREIGN_DRAWING_OR_FILLER','object_id':shape['id']})
    whole=(_r(proposal['metal1'],dbu)+source_m1).merged()
    if (not whole.width_check(round(lower['width_um']/dbu)).is_empty()
            or not whole.notch_check(round(lower['values']['M1_b']/dbu)).is_empty()):errors.append({'code':'LOWER_WIDTH_OR_SELF_NOTCH'})
    return errors


def _path_region(path,width,dbu):
    import pya
    out=pya.Region();h=round(width/(2*dbu))
    for a,b in zip(path,path[1:]):
        aa=[round(v/dbu) for v in a];bb=[round(v/dbu) for v in b]
        out+=pya.Region(pya.Box(min(aa[0],bb[0])-h,min(aa[1],bb[1])-h,max(aa[0],bb[0])+h,max(aa[1],bb[1])+h))
    return out.merged()


def _membership(region,landings):
    import pya
    groups=[]
    for p in region.merged().each():
        members=[i for i,r in enumerate(landings) if (pya.Region(p)&r).area()>0]
        if not members:return None
        groups.append(members)
    return sorted(groups)


def _opened_geometry_errors(opened,*,wire_rule,dbu):
    """A control must preserve legal finite metal, not merely disconnect nets."""
    import pya
    pieces=[pya.Region(p) for p in opened.merged().each()];errors=[]
    width=round(wire_rule['width_um']/dbu)
    notch=round(wire_rule['raw_values']['Mn_b']/dbu)
    spacing=math.ceil(wire_rule['wide_clearance_um']/dbu-1e-9)
    for i,piece in enumerate(pieces):
        if not piece.width_check(width).is_empty():errors.append({'code':'CONTROL_METAL_WIDTH','piece_index':i})
        if not piece.notch_check(notch).is_empty():errors.append({'code':'CONTROL_METAL_NOTCH','piece_index':i})
        if piece.area()*dbu**2<wire_rule['minimum_area_um2']:errors.append({'code':'CONTROL_METAL_AREA','piece_index':i})
        for j in range(i):
            if not piece.separation_check(pieces[j],spacing).is_empty():
                errors.append({'code':'CONTROL_INTER_PIECE_SPACING','piece_indices':[j,i]})
    return errors


def _square(center,width,dbu):
    h=round(width/(2*dbu));x,y=[round(v/dbu) for v in center]
    return [[(x-h)*dbu,(y-h)*dbu],[(x+h)*dbu,(y-h)*dbu],
            [(x+h)*dbu,(y+h)*dbu],[(x-h)*dbu,(y+h)*dbu]]


def _layer_membership(metal2,metal3,cuts,landings):
    """Finite layer components joined ONLY by full-area Via2 faces."""
    import pya
    parts=[[pya.Region(p) for p in r.merged().each()] for r in (metal2,metal3)]
    offset=len(parts[0]);parents=list(range(offset+len(parts[1])))
    def root(i):
        while parents[i]!=i:i=parents[i]
        return i
    for cut in cuts:
        lower=[i for i,r in enumerate(parts[0]) if (cut-r).is_empty()]
        upper=[offset+i for i,r in enumerate(parts[1]) if (cut-r).is_empty()]
        if len(lower)!=1 or len(upper)!=1:return None
        parents[root(lower[0])]=root(upper[0])
    groups={}
    for i,landing in enumerate(landings):
        hits=[j for j,r in enumerate(parts[0]) if (landing-r).is_empty()]
        if len(hits)!=1:return None
        groups.setdefault(root(hits[0]),[]).append(i)
    # An unconnected new metal fragment is not an admissible control artifact.
    if set(groups)!=set(root(i) for i in range(len(parents))):return None
    return sorted(groups.values())


def _bridge_path(a,b,landings,upper,base_regions,prior,*,rule,dbu,bounds):
    """Source-backed M2 faces, exact M3 route, no same-net foreign exemptions."""
    import pya
    br=rule['bridge'];masks=br['source_masks'];space=math.ceil(br['metal_clearance_um']/dbu-1e-9)
    forbidden=pya.Region()
    for shape,r in base_regions:
        if shape['layer_id'] in (masks['metal3_drw'],masks['metal3_filler']):forbidden+=r.sized(space)
        elif shape['layer_id'] in (masks['via2_drw'],masks['via3_drw']):forbidden+=r.sized(1)
    pads=[_r(_square(landings[i]['center_um'],br['pad_width_um'],dbu),dbu) for i in (a,b)]
    shared=(pads[0]+pads[1]).sized(space+round(br['wire_width_um']/dbu))
    for r in prior:forbidden+=r.sized(space)-shared
    path=repair.plan_metal2_path(landings[a]['center_um'],landings[b]['center_um'],forbidden=forbidden.merged(),
        bounds=bounds,width_um=br['wire_width_um'],dbu=dbu)
    if path['status']!='proposed':return {'status':'blocked','reason':'NO_CLEAR_METAL3_BRIDGE','route_diagnostic':path}
    metal=(_path_region(path['centerline_um'],br['wire_width_um'],dbu)+pads[0]+pads[1]).merged()
    cuts=[_square(landings[i]['center_um'],br['via_width_um'],dbu) for i in (a,b)]
    polygons=_polygons(metal,dbu)
    if any(p['holes_um'] for p in polygons):return {'status':'blocked','reason':'BRIDGE_HOLED_POLYGON_UNSUPPORTED'}
    errors=repair.screen_metal3_bridge(metal_polygons=[p['outer_um'] for p in polygons],via_polygons=cuts,
        lower_regions=[upper[a],upper[b]],shape_regions=base_regions,rules=br,dbu=dbu,bounds=bounds)
    if not metal.notch_check(round(rule['wire']['raw_values']['Mn_b']/dbu)).is_empty():errors.append({'code':'METAL3_BRIDGE_NOTCH'})
    if errors:return {'status':'blocked','reason':'METAL3_BRIDGE_SCREEN_FAILED','screen_diagnostics':errors}
    return dict(path,layer='metal3',endpoint_indices=[a,b],metal_polygons=polygons,
        via2_polygons=cuts,screen_diagnostics=[])


def plan_tree(selected,pins,shapes,*,rule,dbu,bounds,control=None):
    """Reserve four landings; route M2, then screened M3 only for blocked edges."""
    import pya
    control=control_spec(control);wire=rule['wire'];lower=rule['lower'];escape=rule['escape']
    if len(selected)!=4 or len(pins)!=4 or abs(dbu-escape['grid_um'])>1e-9:raise ValueError('Four exact grid-bound accesses required')
    lookup={s['id']:s for s in shapes}
    if len(lookup)!=len(shapes) or len({s['id'] for s in selected})!=4 or any(s['id'] not in lookup or not branch._same_shape(s,lookup[s['id']],dbu) for s in selected):
        raise ValueError('Exact unique original endpoint shapes required')
    current=list(shapes);landings=[];diagnostics=[];masks={'metal1':lower['masks']['metal1_drw'],'via1':lower['masks']['via1_drw'],'metal2':wire['source_masks']['metal2_drw']}
    for index,(source,pin) in enumerate(zip(selected,pins)):
        if not (branch._region(source,dbu)^_r(pin['polygon_um'],dbu)).is_empty():raise ValueError('Complete pin and source polygon differ')
        foreign=[s['outer_um'] for s in current if s['layer_id'] in (masks['metal2'],wire['source_masks']['metal2_filler'])]
        attempts=[];chosen=None
        for proposal in repair.resistor_escape_candidates(pin,escape,metal2_obstacles=foreign,clearance_um=wire['wide_clearance_um']):
            errors=_landing_errors(proposal,source,current,rule=rule,dbu=dbu,bounds=bounds)
            attempts.append({'center_um':proposal['center_um'],'diagnostics':errors})
            if not errors:chosen=proposal;break
        if chosen is None:return {'status':'blocked','reason':'NO_CLEAR_SEL_N_VIA1_LANDING','endpoint_index':index,'landing_attempts':attempts,'screen_diagnostics':diagnostics}
        landings.append(chosen)
        for kind,layer in masks.items():current.append({'id':f'reserved.{index}.{kind}','layer_id':layer,'outer_um':chosen[kind],'holes_um':[]})
    # Reservations have only removed free space; they have not been installed.
    base_regions=[(s,branch._region(s,dbu)) for s in shapes];upper=[_r(p['metal2'],dbu) for p in landings]
    original_forbidden=_metal2_obstacles(base_regions,wire_rule=wire,dbu=dbu)
    paths=[];wires=[];space=math.ceil(wire['wide_clearance_um']/dbu-1e-9)
    for ei,(a,b) in enumerate(EDGES):
        forbidden=original_forbidden.dup()
        for i,r in enumerate(upper):
            if i not in (a,b):forbidden+=r.sized(space)
        # Prior wires are obstacles except the exact shared endpoint landing.
        shared=(upper[a]+upper[b]).sized(space+round(wire['width_um']/dbu))
        for route,r in zip(paths,wires):
            if route['layer']=='metal2':forbidden+=r.sized(space)-shared
        path=repair.plan_metal2_path(landings[a]['center_um'],landings[b]['center_um'],forbidden=forbidden.merged(),bounds=bounds,width_um=wire['width_um'],dbu=dbu)
        if path['status']!='proposed':
            m2_failure=deepcopy(path)
            path=_bridge_path(a,b,landings,upper,base_regions,[r for route,r in zip(paths,wires) if route['layer']=='metal3'],
                rule=rule,dbu=dbu,bounds=bounds)
            if path['status']!='proposed':return {'status':'blocked','reason':path['reason'],'edge_index':ei,'landings':landings,
                'edges':paths,'metal2_attempt':m2_failure,'bridge_attempt':path,'screen_diagnostics':diagnostics}
            path['metal2_attempt']=m2_failure;region=pya.Region()
            for p in path['metal_polygons']:region+=branch._region(p,dbu)
            region.merge()
        else:
            path=dict(path,layer='metal2',endpoint_indices=[a,b]);region=_path_region(path['centerline_um'],wire['width_um'],dbu)
            if not (region&original_forbidden).is_empty():raise ValueError('Router admitted foreign M2/cut geometry')
        paths.append(path);wires.append(region)
    edge_layers=[p['layer'] for p in paths]
    via2_indices=sorted({i for p in paths if p['layer']=='metal3' for i in p['endpoint_indices']})
    if control and control['kind']=='via2' and control['index'] not in via2_indices:raise ValueError('Control does not select an installed Via2')
    via2={i:_r(_square(landings[i]['center_um'],rule['bridge']['via_width_um'],dbu),dbu) for i in via2_indices}
    via_spacing=math.ceil(rule['bridge']['via_clearance_um']/dbu-1e-9)
    if any(not (via2[a].sized(via_spacing)&via2[b]).is_empty() for ai,a in enumerate(via2_indices) for b in via2_indices[:ai]):
        return {'status':'blocked','reason':'NEW_VIA2_PAIR_SPACING','landings':landings,'edges':paths}
    def assemble(gap_edge=None,gap=None):
        layers={'metal2':pya.Region(),'metal3':pya.Region()}
        for r in upper:layers['metal2']+=r
        for ei,(route,r) in enumerate(zip(paths,wires)):layers[route['layer']]+=(r-gap if ei==gap_edge else r)
        for r in layers.values():r.merge()
        return layers
    layers=assemble()
    for layer,whole in layers.items():
        if whole.is_empty():continue
        errors=_opened_geometry_errors(whole,wire_rule=wire,dbu=dbu)
        if not _wide_material(whole,wire_rule=wire,dbu=dbu).is_empty():errors.append({'code':'NEW_TREE_EXCEEDS_NARROW_WIRE_SCOPE'})
        if errors:return {'status':'blocked','reason':'SEL_N_TREE_WIDTH_AREA_NOTCH_OR_SPACING','layer':layer,'landings':landings,'edges':paths,'screen_diagnostics':errors}
    if _layer_membership(layers['metal2'],layers['metal3'],list(via2.values()),upper)!=[[0,1,2,3]]:
        return {'status':'blocked','reason':'LAYERED_TREE_PARTITION_INVALID','landings':landings,'edges':paths}
    # Freeze discriminating gap positions for every edge before any variant.
    gaps=[];gap_units=math.ceil(wire['wide_clearance_um']/(2*dbu))*2;half=round(wire['width_um']/(2*dbu))
    for ei,route in enumerate(paths):
        found=None;gap_errors=[]
        for a,b in sorted(zip(route['centerline_um'],route['centerline_um'][1:]),key=lambda ab:-sum(abs(x-y) for x,y in zip(*ab))):
            axis=0 if a[1]==b[1] else 1;center=[round((a[i]+b[i])/(2*dbu)) for i in range(2)]
            lo=center.copy();hi=center.copy();lo[axis]-=gap_units//2;hi[axis]+=gap_units//2;lo[1-axis]-=half+1;hi[1-axis]+=half+1
            cut=pya.Region(pya.Box(*lo,*hi))
            if any(not (cut&r).is_empty() for r in upper) or any(not (cut&r).is_empty() for i,r in enumerate(wires) if i!=ei and paths[i]['layer']==route['layer']):continue
            opened=assemble(ei,cut)
            if _layer_membership(opened['metal2'],opened['metal3'],list(via2.values()),upper)!=expected_groups({'kind':'edge','index':ei}):continue
            errors=_opened_geometry_errors(opened[route['layer']],wire_rule=wire,dbu=dbu)
            if errors:
                gap_errors.append({'code':'TREE_EDGE_CONTROL_GEOMETRY_INVALID','cut':_polygons(cut,dbu),'diagnostics':errors})
                continue
            found=_polygons(cut,dbu)[0];break
        if found is None:return {'status':'blocked','reason':'NO_DISCRIMINATING_TREE_EDGE_GAP','edge_index':ei,'landings':landings,'edges':paths,'screen_diagnostics':gap_errors or diagnostics}
        gaps.append(found)
    # Every missing Via2 must independently break the exact layered tree.
    for i in via2_indices:
        actual=_layer_membership(layers['metal2'],layers['metal3'],[r for j,r in via2.items() if j!=i],upper)
        expected=expected_groups({'kind':'via2','index':i},edge_layers)
        if actual!=expected or actual==[[0,1,2,3]]:
            return {'status':'blocked','reason':'VIA2_CONTROL_NOT_DISCRIMINATING','endpoint_index':i,'landings':landings,'edges':paths}
    installed=[]
    for i,p in enumerate(landings):
        for kind in ('metal1','via1','metal2'):
            if control=={'kind':'via1','index':i} and kind=='via1':continue
            installed.append({'layer_id':masks[kind],'outer_um':p[kind],'holes_um':[],'role':kind,'endpoint_index':i})
    for ei,r in enumerate(wires):
        if control=={'kind':'edge','index':ei}:r=r-branch._region(gaps[ei],dbu)
        layer=masks['metal2'] if paths[ei]['layer']=='metal2' else rule['bridge']['source_masks']['metal3_drw']
        installed.extend(dict(p,layer_id=layer,role='wire',edge_index=ei) for p in _polygons(r,dbu))
    for i,r in via2.items():
        if control!={'kind':'via2','index':i}:
            installed.extend(dict(p,layer_id=rule['bridge']['source_masks']['via2_drw'],role='via2',endpoint_index=i) for p in _polygons(r,dbu))
    return {'status':'proposed','landings':landings,'edges':paths,'gaps':gaps,'installed':installed,'control':control,
        'edge_layers':edge_layers,'via2_endpoint_indices':via2_indices,
        'expected_endpoint_groups':expected_groups(control,edge_layers),'screen_diagnostics':[],
        'new_via_count':4+len(via2_indices)-int(bool(control and control['kind'] in ('via1','via2')))}


def _require(scene,manifest,gds,ob,summary,drc,negative,pdk):
    binding=ob['request_binding'];prior=manifest.get(stem.KEY,{})
    required=('expected_topology_observed','selector_all_four_same_saved_net','source_selector_pairs_preserved',
        'primitive_inventory_preserved','terminal_statuses_preserved','expected_partition_observed','full_original_native_polygons_preserved',
        'prior_common_input_bus_preserved','prior_common_output_bus_preserved','prior_joined_local_return_preserved',
        'separate_native_body_net_preserved','prior_gate_body_finger_relations_preserved','inherited_distributed_classifications_current')
    if (KEY in manifest or prior.get('status')!='generated_sel_pair_stem' or prior.get('diagnostic_open') is not False
            or summary.get('schema')!='metahz.phase-sel-stem-observation/1' or summary.get('request_binding')!=binding
            or summary.get('diagnostic_open') is not False or summary.get('device_count')!=48 or summary.get('diagnostics')!=[]
            or any(summary.get(k) is not True for k in required) or binding['component_id']!=manifest['component_id']
            or binding['source_revision_id']!=manifest['design_revision_id'] or manifest['body_contract']!=physical_components.common_body_contract(pdk)):
        raise ValueError('Actual admitted positive17 source and full native scope required')
    ds=drc.get('source_binding',{})
    if (drc.get('schema')!='metahz.ihp-process-rule-result/1' or drc.get('rule_set')!='main_core' or drc.get('execution_status')!='PROCESS_COMPLETED'
            or drc.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE' or type(drc.get('violation_count')) is not int or drc['violation_count']!=0
            or any(ds.get(k)!=v for k,v in {'artifact_id':binding['geometry_artifact_id'],'component_id':binding['component_id'],
                'design_revision_id':binding['source_revision_id'],'architecture':manifest['architecture']}.items())):
        raise ValueError('Exact source17 selected main_core required')
    if (negative.get('schema')!=summary['schema'] or negative.get('diagnostic_open') is not True or negative.get('expected_topology_observed') is not True
            or negative.get('selector_all_four_same_saved_net') is not False or negative.get('device_count')!=48
            or not isinstance(summary.get('baseline_request_binding'),dict) or negative.get('baseline_request_binding')!=summary['baseline_request_binding']
            or any(negative.get('request_binding',{}).get(k)!=binding[k] for k in ('component_id','source_revision_id','profile_id','dbu_um'))
            or negative['request_binding']['geometry_artifact_id']==binding['geometry_artifact_id']):raise ValueError('Independent actual17 gap control required')
    source=Path(ob['phase']['observation']['source_master']).resolve(strict=True);target=Path(gds).resolve(strict=True)
    if source==target or source.read_bytes()!=target.read_bytes():raise ValueError('Separate unchanged actual17 source copy required')
    stem.validate_geometry(scene,manifest,pdk_source=pdk)
    return binding


def _base(scene,manifest):
    sc=deepcopy(scene);sc['flattened_shapes']=[s for s in sc['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=CELL]
    mf=deepcopy(manifest);mf.pop(KEY,None);return sc,mf


def join_sel_complement(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,control_assessment,control=None):
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    control=control_spec(control);ob=source_observation;binding=_require(scene,manifest,gds_path,ob,prior_assessment,process_assessment,control_assessment,pdk_source)
    cid=manifest['component_id'];stack=process_stack.manifest(pdk_source);rule=rules(pdk_source);dbu=scene['source']['precision_m']*1e6
    current=deepcopy(scene);out=deepcopy(manifest);target=Path(gds_path)
    if process_terminals.line_characterization_ports(manifest,stack,gds_file=target)!=manifest['ports']:raise ValueError('Original full3D ports differ')
    before=process_routing.audit_component(branch._candidate(scene,manifest,stack),cid)
    if before['unexpected_multinet_groups'] or len([r for r in before['distributed_access_validation'] if r['status']=='geometrically_classified'])!=2:raise ValueError('Inherited distributed paths required')
    selected,pins,shapes,tids=_select(scene,manifest,stack,rule,before);native=pairs._pins(ob)
    supports=[returns._support(s,ob,dbu,symbol='metal1_con') for s in selected];nets=[stem._scalar(s) for s in supports]
    if None in nets or len(set(nets))!=4 or set(nets)&set(returns._body_nets(ob)):raise ValueError('Four distinct complete native SEL_N source islands required')
    if any(native[t]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or native[t]['net_ids']!=[n] for t,n in zip(tids,nets)):
        raise ValueError('Source pin and full native polygon support differ')
    if {t for t,p in native.items() if len(p['net_ids'])==1 and p['net_ids'][0] in nets}!=set(tids):raise ValueError('Native access includes another old terminal')
    plan=plan_tree(selected,pins,shapes,rule=rule,dbu=dbu,bounds=scene['bounds_um'],control=control)
    record={'generator_version':VERSION,'status':'blocked','source_geometry_modified':False,'control':control,'diagnostic_open':control is not None,
        'terminal_ids':tids,'intended_net':'SEL_N','source_observation_binding':deepcopy(binding),'prior_control_observation_binding':deepcopy(control_assessment['request_binding']),
        'source_shapes':deepcopy(selected),'source_native_support':supports,'rules':rule,'plan':plan,'original_ports':deepcopy(manifest['ports']),
        'original_shape_inventory':stem._shape_record(scene['flattened_shapes'],dbu),'ownership':'external_control_access_partition_pending',
        'native_extraction':'not_run','physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,'rf_node_merge':False,'adoptable':False,'scope':SCOPE}
    out[KEY]=record
    if plan['status']!='proposed':return current,out
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(CELL) is not None:raise ValueError('Immutable complementary bus already exists')
    cell=kl.create_cell(CELL)
    for s in plan['installed']:
        _,layer,datatype=s['layer_id'].split(':');cell.shapes(kl.layer(int(layer),int(datatype))).insert(process_routing._polygon(s['outer_um'],s['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(CELL+'.gds')
    if path.exists():raise FileExistsError('Complementary bus candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    repair.preserve_route_ownership(current,updated,new_route_cell=CELL,component_id=cid)
    record['status']='generated_sel_complement_tree'
    after=process_routing.audit_component(branch._candidate(updated,out,stack),cid)
    try:
        validate_geometry(updated,out,pdk_source=pdk_source)
        old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']};new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']}
        branch.check_partition(old,new,partition_edges(tids,control,plan['edge_layers']))
        if after['unexpected_multinet_groups'] or len([r for r in after['distributed_access_validation'] if r['status']=='geometrically_classified'])!=2:raise ValueError('Inherited distributed geometry changed')
        all_shapes=list(physical_design.component_shapes(branch._candidate(updated,out,stack),cid));old_shapes=[s for s in all_shapes if s['cell_path'].rsplit(':',1)[-1]!=CELL]
        old_ids={s['id'] for s in old_shapes};filtered=deepcopy(after);filtered['via_continuity']=[v for v in after['via_continuity'] if v['id'] in old_ids]
        repair_vias=access.validate_reference_vias(before,filtered,before_shapes=shapes,after_shapes=old_shapes,dbu=dbu)
        new_vias=[v for v in after['via_continuity'] if v['id'] not in old_ids]
        if len(new_vias)!=plan['new_via_count'] or any(v['conductive_union_admitted'] is not True or v['continuity']!='both_faces_covered' for v in new_vias):raise ValueError('New Via1/Via2 full-face admission incomplete')
        if process_terminals.line_characterization_ports(manifest,stack,gds_file=path)!=manifest['ports']:raise ValueError('Full3D ports changed')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_COMPLEMENT_REJECTED',detail=str(error),rejected_candidate_gds=str(path));return current,out
    baseline=target.with_name('phase-cell-before-sel-complement.gds')
    if baseline.exists():raise FileExistsError('Complementary bus baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),via_preservation=repair_vias,
        original_polygons_preserved=True,original_ports_preserved=True,inherited_distributed_classifications_current=True)
    return updated,out


def validate_geometry(scene,manifest,*,pdk_source):
    record=manifest[KEY];dbu=scene['source']['precision_m']*1e6;rule=rules(pdk_source);cid=manifest['component_id'];control=control_spec(record['control'])
    if (record['generator_version']!=VERSION or record['status']!='generated_sel_complement_tree' or record['rules']!=rule
            or record['terminal_ids']!=[cid+'.'+r for r in ROLES] or record['intended_net']!='SEL_N' or record['original_ports']!=manifest['ports']
            or record['diagnostic_open'] is not (control is not None) or any(record.get(k) is not False for k in ('physical_qualified','body_access_verified','external_ground_connected','rf_node_merge','adoptable'))):
        raise ValueError('Exact complementary bus intent/ports/rules required')
    base,mf=_base(scene,manifest)
    if stem._shape_record(base['flattened_shapes'],dbu)!=record['original_shape_inventory']:raise ValueError('Original complete mask/ownership inventory changed')
    stem.validate_geometry(base,mf,pdk_source=pdk_source)
    stack=process_stack.manifest(pdk_source);audit=process_routing.audit_component(branch._candidate(base,mf,stack),cid)
    selected,pins,shapes,tids=_select(base,mf,stack,rule,audit)
    if len(record['source_shapes'])!=4 or any(not branch._same_shape(a,b,dbu) for a,b in zip(selected,record['source_shapes'])):raise ValueError('Complete source access changed')
    plan=plan_tree(selected,pins,shapes,rule=rule,dbu=dbu,bounds=scene['bounds_um'],control=control)
    actual=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==CELL]
    if (plan!=record['plan'] or plan['status']!='proposed' or branch._inventory(actual,dbu)!=branch._inventory(plan['installed'],dbu)
            or any(s.get('ownership')!='passive_em_pending' or s.get('external_em_included') is not False for s in actual)):
        raise ValueError('Actual complementary bus/control differs from source plan')
    return {'exact_complement_tree_control':True,'complete_original_masks_preserved':True,'physical_qualified':False}


def _support(shape,ob,dbu,symbol):
    from .extraction_database import source_polygon_dbu
    polygon=source_polygon_dbu(shape['outer_um'],shape.get('holes_um',[]),source_dbu_um=dbu,native_dbu_um=ob['request_binding']['dbu_um'])
    # The phase inspector can retain M2 under body-contact queries. Select one
    # complete declared layer inventory rather than duplicate native records.
    rows=[r for r in ob['native_regions'] if r['native_layer_symbol']==symbol]
    if not rows:rows=[r for r in ob['phase']['observation']['contact_regions'] if r['native_layer_symbol']==symbol]
    return access.full_polygon_support(polygon,rows,symbol=symbol)


def assess(observed,manifest,scene,*,baseline_observation,pdk_source):
    """Independent saved-native primitive/full-polygon partition comparison."""
    validate_geometry(scene,manifest,pdk_source=pdk_source)
    record=manifest[KEY];control=record['control'];binding=observed['request_binding'];baseline=baseline_observation
    if (record['source_observation_binding']!=baseline['request_binding'] or binding['component_id']!=manifest['component_id']
            or any(binding[k]!=baseline['request_binding'][k] for k in ('component_id','source_revision_id','profile_id','dbu_um'))
            or binding['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):raise ValueError('Exact new complementary source and original17 binding required')
    old_pins=pairs._pins(baseline);new_pins=pairs._pins(observed);tids=record['terminal_ids'];dbu=scene['source']['precision_m']*1e6
    old={k:p['net_ids'][0] if len(p['net_ids'])==1 else None for k,p in old_pins.items()}
    new={k:p['net_ids'][0] if len(p['net_ids'])==1 else None for k,p in new_pins.items()}
    if any(old.get(t) is None for t in tids) or len({old[t] for t in tids})!=4:raise ValueError('Four initially separate saved SEL_N source nets required')
    statuses=set(old_pins)==set(new_pins) and all(old_pins[k]['status']==new_pins[k]['status'] for k in old_pins)
    oi,op=stem._primitive(baseline);ni,np=stem._primitive(observed);inventory=oi==ni and len(ni)==48;old.update(op);new.update(np);diagnostics=[]
    for label,rows in [('native',baseline['native_regions']),('contact',baseline['phase']['observation']['contact_regions'])]:
        target=observed['native_regions'] if label=='native' else observed['phase']['observation']['contact_regions']
        if any(r['native_layer_symbol'] not in stem.CONDUCTIVE_SYMBOLS for r in [*rows,*target]):raise ValueError('Unknown old conductor layer blocks complete preservation')
        for ri,row in enumerate(rows):
            for pi,polygon in enumerate(row['polygons']):
                support=access.full_polygon_support(polygon,target,symbol=row['native_layer_symbol']);key=f'old_region:{label}:{ri}:{pi}'
                old[key]=row['net_id'];new[key]=stem._scalar(support)
                if new[key] is None:diagnostics.append({'code':'OLD_NATIVE_POLYGON_SUPPORT_LOST','key':key})
    edges=partition_edges(tids,control,record['plan']['edge_layers'])
    try:branch.check_partition(old,new,edges);partition=True
    except ValueError as error:partition=False;diagnostics.append({'code':'UNEXPECTED_NATIVE_PARTITION','detail':str(error)})
    source=[_support(s,observed,dbu,'metal1_con') for s in record['source_shapes']]
    source_ok=all(stem._scalar(s) is not None and stem._scalar(s)==new.get(t) for s,t in zip(source,tids))
    upper=[_support({'outer_um':p['metal2'],'holes_um':[]},observed,dbu,'metal2_con') for p in record['plan']['landings']]
    uppernets=[stem._scalar(s) for s in upper];upper_ok=None not in uppernets
    for i,net in enumerate(uppernets):
        if control=={'kind':'via1','index':i}:upper_ok=upper_ok and net!=new.get(tids[i]) and net==new.get(tids[(i+1)%4])
        else:upper_ok=upper_ok and net==new.get(tids[i])
    if not upper_ok:diagnostics.append({'code':'NEW_METAL2_LANDING_OR_CONTROL_SUPPORT_INVALID'})
    wire_symbols={record['rules']['wire']['source_masks']['metal2_drw']:'metal2_con',record['rules']['bridge']['source_masks']['metal3_drw']:'metal3_con'}
    wires=[_support(s,observed,dbu,wire_symbols[s['layer_id']]) for s in record['plan']['installed'] if s['role']=='wire']
    permitted={new.get(t) for t in tids};wire_ok=bool(wires) and all(stem._scalar(s) is not None and stem._scalar(s) in set(uppernets) for s in wires)
    via2_support=[];via2_ok=True
    for i in record['plan']['via2_endpoint_indices']:
        pad=_square(record['plan']['landings'][i]['center_um'],record['rules']['bridge']['pad_width_um'],dbu)
        upper_face=_support({'outer_um':pad,'holes_um':[]},observed,dbu,'metal3_con');net=stem._scalar(upper_face)
        omitted=control=={'kind':'via2','index':i}
        passed=net is not None and uppernets[i] is not None and ((net!=uppernets[i]) if omitted else (net==uppernets[i]))
        via2_ok=via2_ok and passed
        via2_support.append({'endpoint_index':i,'lower_metal2':upper[i],'upper_metal3':upper_face,'cut_omitted':omitted,'expected_face_relation_observed':passed})
    if not via2_ok:diagnostics.append({'code':'VIA2_FINITE_FACE_OR_CONTROL_SUPPORT_INVALID'})
    gates=[new.get(t['id']) for t in manifest['terminals'] if t.get('terminal')=='MINUS0' and t.get('device_id','').endswith('_gate')]
    gate_ok=len(gates)==8 and None not in gates and not set(gates)&permitted
    body=returns._body_nets(observed);body_ok=not set(body)&permitted
    sel=[new.get(manifest['component_id']+'.'+r) for r in stem.ROLES]
    sel_ok=None not in sel and len(set(sel))==1 and not set(sel)&permitted
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in
        ('parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified','gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    audit=process_routing.audit_component(branch._candidate(scene,manifest,process_stack.manifest(pdk_source)),manifest['component_id'])
    distributed=not audit['unexpected_multinet_groups'] and len([r for r in audit['distributed_access_validation'] if r['status']=='geometrically_classified'])==2
    good=all((inventory,statuses,partition,source_ok,upper_ok,wire_ok,via2_ok,gate_ok,body_ok,sel_ok,prior,distributed)) and not diagnostics
    return {'schema':'metahz.phase-sel-complement-observation/1','request_binding':deepcopy(binding),'baseline_request_binding':deepcopy(baseline['request_binding']),
        'control':deepcopy(control),'diagnostic_open':control is not None,'expected_endpoint_groups':expected_groups(control,record['plan']['edge_layers']),'device_count':len(ni),
        'primitive_inventory_preserved':inventory,'terminal_statuses_preserved':statuses,'expected_partition_observed':partition,
        'full_original_native_polygons_preserved':not any(d['code']=='OLD_NATIVE_POLYGON_SUPPORT_LOST' for d in diagnostics),
        'selector_complement_all_four_same_saved_net':source_ok and len(permitted)==1,'source_rail_support':source,'new_landing_support':upper,'new_wire_support':wires,
        'source_accesses_supported':source_ok,'new_landings_and_control_supported':upper_ok,'new_wires_supported':wire_ok,
        'edge_layers':deepcopy(record['plan']['edge_layers']),'new_via2_face_support':via2_support,'new_via2_faces_and_controls_supported':via2_ok,
        'prior_sel_bus_preserved_and_separate':sel_ok,'gate_outputs_separate_from_selector':gate_ok,'separate_native_body_net_preserved':body_ok,
        'prior_gate_body_finger_relations_preserved':prior,'inherited_distributed_classifications_current':distributed,'expected_topology_observed':good,'diagnostics':diagnostics,
        'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,'rf_node_merge':False,'scope':SCOPE}
