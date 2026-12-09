"""Additive stage-2 collector access on the actual cumulative bias13 source.

The new metal ends at a finite spiral semantic port. It does not replace that
spiral with an ideal wire or lower any historical support fixture into a model.
Old source, recognition controls and selected process evidence are reopened.
No native process is launched by this module.
"""
from copy import deepcopy
from pathlib import Path
import json
import math

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import amplifier_bias_feed as bias, amplifier_output_assembly as assembly
from . import amplifier_matching_layout as matching, amplifier_emitter_access as emitter
from . import physical_rf_access as access

base = bias.base
SCHEMA = 'metahz.rfic-bias-collector-route/1'
VERSION = 'bias13-stage2-collector-topvia2-20261005-v1'
FILE = 'bias-route.yaml'
GDS = 'bias-route.gds'
CELL = 'pa_bias_stage2_collector_access'
COIL = 'LS2_L8'
LB = 'pa_ch_00.LS2_L8.LB'
COLLECTOR = assembly.COLLECTOR
CASES = ('positive', 'missing_topvia2', 'wire_gap')


def _case(case):
    if type(case) is not str or case not in CASES:
        raise ValueError('Explicit positive, missing_topvia2 or wire_gap case required')


def rules(pdk_source):
    """Existing reviewed upper BEOL source, including conservative TM2 spacing."""
    lower = assembly.rules(pdk_source)
    upper = access.rules(pdk_source)
    if any(lower['masks'][k] != v for k, v in upper['masks'].items()):
        raise ValueError('Existing upper/lower source mask authorities differ')
    result = deepcopy(lower)
    result['metals']['TopMetal2'] = deepcopy(upper['metals']['TopMetal2'])
    result['metals']['TopMetal2']['notch'] = upper['values']['TM2_b']
    result['vias']['TopVia2'] = deepcopy(upper['vias']['TopVia2'])
    result['scope'] = 'One external TopVia2 collector extension; selected DRC and RF remain separate'
    return result


def _square(center, width, dbu, *, exact=False):
    import pya
    if (len(center) != 2 or any(type(v) not in (int, float) or not math.isfinite(v)
                              or abs(v / dbu - round(v / dbu)) > 1e-6 for v in center)):
        raise ValueError('Exact-grid finite access centre required')
    x, y = [round(v / dbu) for v in center]
    n = round(width / dbu) if exact else 2 * math.ceil(width / (2 * dbu) - 1e-8)
    if n <= 0 or exact and abs(n * dbu - width) > 1e-9:
        raise ValueError('Exact process cut dimensions required')
    return pya.Region(pya.Box(x - n // 2, y - n // 2, x - n // 2 + n, y - n // 2 + n))


def landing(center, rule, dbu):
    """Enlarge the old 1.64um TM1 face; TopVia2 requires 1.9um support."""
    via = rule['vias']['TopVia2']
    return {'TopVia2': _square(center, via['width'], dbu, exact=True),
            'TopMetal1': _square(center, max(rule['metals']['TopMetal1']['width'],
                                            via['width'] + 2 * via['lower_enclosure']), dbu),
            'TopMetal2': _square(center, max(rule['metals']['TopMetal2']['width'],
                                            via['width'] + 2 * via['upper_enclosure']), dbu)}


def _union(rows, dbu):
    return assembly._union(rows, dbu)


def _pin_region(pin, dbu):
    return base._region(dict(outer_um=pin['polygon_um'], holes_um=pin.get('holes_um', [])), dbu).merged()


def _shape(identity, mask, region, dbu):
    return assembly._shape(identity, mask, region, dbu)


def _source_parts(parent):
    if (parent.get('schema') != bias.SCHEMA or parent.get('version') != bias.MATCHING_VERSION
            or parent.get('omitted_marker_stage') is not None or parent.get('physical_candidate_fit') is not True
            or type(parent.get('expected_recognized_device_count')) is not int
            or parent['expected_recognized_device_count'] != 13
            or parent.get('physical_qualified') is not False or parent.get('rf_qualified') is not False
            or parent.get('adopted') is not False):
        raise ValueError('Exact unpromoted positive cumulative bias13 source required')
    previous = parent['parent_source']
    if previous['kind'] != 'selected_matching':
        raise ValueError('Current selected matching ancestry required')
    bias._matching_parent_parts(previous['record'])
    pins = [p for p in parent['terminals'] if p['id'] == LB]
    if (len(pins) != 1 or pins[0]['layer'] != 'TopMetal2' or pins[0]['datatype'] != 2
            or pins[0]['circuit_binding']['net'] != 'S2_COLLECTOR'
            or pins[0]['circuit_binding']['pin'] != 'LB'):
        raise ValueError('Actual finite LS2_L8.LB TopMetal2 source terminal required')
    return previous['record'], pins[0]


def _parts(shapes, pin, parent, rule, dbu):
    """Exact admitted route occurrence and coil; labels never waive geometry."""
    import pya
    lookup = {s['id']: s for s in shapes}
    if len(lookup) != len(shapes):
        raise ValueError('Unique source shape identities required')
    tm1 = rule['masks']['TopMetal1']; tm2 = rule['masks']['TopMetal2']
    old = parent['parent_source']['record']['plan']
    lower = _union([s for s in shapes if s['instance_id'] == assembly.CELL and s['layer_id'] == tm1], dbu)
    intended = _union([s for s in old['new_polygons'] if s['layer_id'] == tm1], dbu)
    if lower.is_empty() or lower.count() != 1 or not (lower ^ intended).is_empty():
        raise ValueError('Exact current connected collector TopMetal1 route required')
    coil_rows = [s for s in shapes if s['instance_id'] == COIL and s['layer_id'] == tm2]
    coil = _union(coil_rows, dbu)
    face = _pin_region(pin, dbu)
    if face.count() != 1 or coil.is_empty() or not (face - coil).is_empty():
        raise ValueError('Whole finite spiral pin must be supported by its actual source metal')
    mask = parent['marker_authority']['layer']
    marker = _union([s for s in shapes if s['instance_id'] == COIL
                     and s['layer_id'] == 'gds:%s:%s' % tuple(mask)], dbu)
    if marker.is_empty():
        raise ValueError('Actual source inductor core marker required for external metal cuts')
    old_cuts = pya.Region()
    for s in old['new_polygons']:
        if s['id'].startswith('output_stack.') and s['layer_id'] in {rule['masks'][v] for v in rule['vias']}:
            old_cuts += base._region(s, dbu)
    return lower, coil, face, marker, old_cuts.merged()


def _screen_landing(value, shapes, *, lower, old_cuts, rule, dbu, bounds, marker_mask):
    import pya
    errors = []; extent = pya.Region(pya.Box(0, 0, *bounds)); cut = value['TopVia2']
    for name, region in value.items():
        if not (region - extent).is_empty(): errors.append('LANDING_OUTSIDE_RESERVATION:' + name)
    if (value['TopMetal1'] & lower).area() <= 0 or (value['TopMetal1'] + lower).merged().count() != 1:
        errors.append('COLLECTOR_LOWER_CONTACT_MISSING')
    for side, metal in [('lower', 'TopMetal1'), ('upper', 'TopMetal2')]:
        support = value[metal] + (lower if side == 'lower' else pya.Region())
        if not (cut.sized(math.ceil(rule['vias']['TopVia2'][side + '_enclosure'] / dbu - 1e-8)) - support).is_empty():
            errors.append('TOPVIA2_' + side.upper() + '_ENCLOSURE')
        lim = rule['metals'][metal]
        if not support.merged().width_check(round(lim['width'] / dbu)).is_empty(): errors.append(metal + '_WIDTH')
        if not support.merged().notch_check(round(lim['notch'] / dbu)).is_empty(): errors.append(metal + '_NOTCH')
    cuts = {rule['masks'][v] for v in rule['vias']} | {rule['masks']['Cont'], rule['masks']['Vmim']}
    for s in shapes:
        r = base._region(s, dbu); mask = s['layer_id']
        if mask == marker_mask and not ((value['TopMetal1']+value['TopMetal2']+cut)&r).is_empty():
            errors.append('LANDING_IN_RECOGNITION_CORE:' + s['id'])
        for metal in ('TopMetal1', 'TopMetal2'):
            if mask in (rule['masks'][metal], rule['masks'][metal + '_filler']):
                if metal == 'TopMetal1' and mask == rule['masks'][metal] and s['instance_id'] == assembly.CELL:
                    continue
                if not (value[metal].sized(math.ceil(rule['metals'][metal]['spacing'] / dbu - 1e-8)) & r).is_empty():
                    errors.append('FOREIGN_' + metal + ':' + s['id'])
        if mask in cuts:
            allowed_old = (s['instance_id'] == assembly.CELL and mask != rule['masks']['TopVia2']
                           and (r - old_cuts).is_empty() and (r - lower).is_empty())
            if not allowed_old and not ((value['TopMetal1'] + value['TopMetal2']) & r).is_empty():
                errors.append('FOREIGN_CUT_CONTACT:' + s['id'])
            if mask == rule['masks']['TopVia2'] and not (cut.sized(math.ceil(rule['vias']['TopVia2']['spacing'] / dbu - 1e-8)) & r).is_empty():
                errors.append('TOPVIA2_SPACING:' + s['id'])
    return errors


def _centers(face, half, dbu):
    """Discovery only; exact filled source polygon admits every full square."""
    import pya
    region = face.sized(-half).merged(); points = set()
    for polygon in region.each():
        b = polygon.bbox(); points.add((b.center().x, b.center().y))
        for ring in [list(polygon.each_point_hull())] + [list(polygon.each_point_hole(i)) for i in range(polygon.holes())]:
            for p in ring: points.add((p.x, p.y))
    # An exactly wire-width pin erodes to an empty region. Its exact bbox centre
    # is still a candidate; original filled geometry must cover the full square.
    b = face.bbox(); points.add(((b.left + b.right) // 2, (b.bottom + b.top) // 2))
    return [[x * dbu, y * dbu] for x, y in sorted(points)
            if (pya.Region(pya.Box(x-half, y-half, x+half, y+half)) - face).is_empty()]


def _wire_region(path, half, dbu):
    import pya
    wire = pya.Region()
    for a, b in zip(path['centerline_um'], path['centerline_um'][1:]):
        x0, y0 = [round(v / dbu) for v in a]; x1, y1 = [round(v / dbu) for v in b]
        wire.insert(pya.Box(min(x0,x1)-half, min(y0,y1)-half, max(x0,x1)+half, max(y0,y1)+half))
    return wire.merged()


def _gap(wire, path, protected, *, width, space, dbu):
    """Cut new wire only; both endpoint islands and all source masks survive."""
    import pya
    half = round(width / (2 * dbu)); size = math.ceil(space / dbu - 1e-8)
    for a, b in sorted(zip(path['centerline_um'], path['centerline_um'][1:]),
                       key=lambda pair: -sum(abs(x-y) for x,y in zip(*pair))):
        a = [round(v/dbu) for v in a]; b = [round(v/dbu) for v in b]
        axis = int(a[0] == b[0])
        if abs(a[axis]-b[axis]) <= size + 4*half: continue
        c = [(x+y)//2 for x,y in zip(a,b)]; lo = c[axis]-size//2; hi = lo+size
        cut = pya.Region(pya.Box(lo,c[1]-half-1,hi,c[1]+half+1) if axis == 0
                         else pya.Box(c[0]-half-1,lo,c[0]+half+1,hi))
        if not (cut & protected).is_empty(): continue
        split = (wire-cut).merged()
        if (split.count() == 2 and (split+protected).merged().count() == 2
                and split.width_check(round(width/dbu)).is_empty()
                and split.space_check(size).is_empty()):
            return split, cut
    raise ValueError('NO_CAUSAL_NEW_WIRE_GAP: no independent gap outside both original endpoints')


def plan(parent, shapes, *, rule, case='positive'):
    """Screen actual masks. A blocked source never exposes a ready GDS."""
    import pya
    _case(case); previous, pin = _source_parts(parent)
    dbu = parent['dbu_um']; bounds = parent['reservation_size_dbu']
    lower, coil, face, marker, old_cuts = _parts(shapes, pin, parent, rule, dbu)
    center = previous['plan']['stack_center_um']; pads = landing(center, rule, dbu)
    marker_mask = 'gds:%s:%s' % tuple(parent['marker_authority']['layer'])
    errors = _screen_landing(pads, shapes, lower=lower, old_cuts=old_cuts, rule=rule, dbu=dbu, bounds=bounds, marker_mask=marker_mask)
    result = dict(version=VERSION, case=case, stage=2, source_terminal=deepcopy(pin), collector_terminal_id=COLLECTOR,
                  lower_center_um=deepcopy(center), status='blocked', diagnostics=errors, attempts=[],
                  new_polygons=[], native_queries=[], control_polygon=None, rules=deepcopy(rule),
                  physical_qualified=False, rf_qualified=False, external_supply_connected=False)
    if errors: return result
    lim = rule['metals']['TopMetal2']; half = math.ceil(lim['width']/(2*dbu)-1e-8); width = 2*half*dbu
    forbidden = pya.Region(); cut_masks = {rule['masks'][v] for v in rule['vias']} | {rule['masks']['Cont'], rule['masks']['Vmim']}
    for s in shapes:
        r = base._region(s, dbu); mask = s['layer_id']
        if mask in (rule['masks']['TopMetal2'], rule['masks']['TopMetal2_filler']):
            if mask == rule['masks']['TopMetal2'] and s['instance_id'] == COIL:
                # Permit contact only inside the exact semantic pin. The rest
                # of the winding remains an obstacle; never route across it.
                forbidden += r-face
            else: forbidden += r.sized(math.ceil(lim['spacing']/dbu-1e-8))
        elif mask == marker_mask:
            # A lead crossing another recognition core, or this coil's empty
            # interior, is not an external access. Only the exact selected
            # semantic face can admit the endpoint inside its IND boundary.
            forbidden += r-face if s['instance_id'] == COIL else r
        elif mask in cut_masks:
            old = s['instance_id'] == assembly.CELL and (r-old_cuts).is_empty() and (r-lower).is_empty()
            if not old: forbidden += r
    foreign = forbidden.merged(); chosen = None
    candidates = _centers(face, half, dbu)
    candidates.sort(key=lambda p: (sum(abs(a-b) for a,b in zip(p,center)), p))
    for endpoint in candidates[:64]:
        path = base.process_repair.plan_metal2_path(center, endpoint, forbidden=foreign,
            bounds=[0.,0.,bounds[0]*dbu,bounds[1]*dbu], width_um=width, dbu=dbu)
        why = []; wire = None
        if path['status'] == 'proposed':
            wire = _wire_region(path, half, dbu); prospective = (wire+coil+pads['TopMetal2']).merged()
            if not (wire & foreign).is_empty(): why.append('FOREIGN_ROUTE_CONTACT')
            if not (wire & (coil-face)).is_empty(): why.append('COIL_BYPASS_OUTSIDE_FINITE_PIN')
            if (wire & face).area() <= 0 or (wire+pads['TopMetal2']+face).merged().count() != 1: why.append('FINITE_ENDPOINT_CONTACT_MISSING')
            if not prospective.width_check(round(lim['width']/dbu)).is_empty(): why.append('PROSPECTIVE_TOPMETAL2_WIDTH')
            if not prospective.notch_check(round(lim['notch']/dbu)).is_empty(): why.append('PROSPECTIVE_TOPMETAL2_NOTCH')
        else: why.append(path['reason'])
        result['attempts'].append(dict(endpoint_um=endpoint, path=path, diagnostics=why))
        if wire is not None and not why: chosen=(wire,path,endpoint); break
    if chosen is None:
        result['diagnostics'] = ['NO_SCREENED_FINITE_LB_COLLECTOR_PATH']; return result
    wire, path, endpoint = chosen
    if case == 'wire_gap':
        try: wire, gap = _gap(wire,path,face+pads['TopMetal2'],width=width,space=lim['spacing'],dbu=dbu)
        except ValueError as exc:
            result['diagnostics']=[str(exc)]; return result
        result['control_polygon']=base._polygons(gap,dbu)
    local = (wire+pads['TopMetal2']+face).merged()
    desired = 2 if case == 'wire_gap' else 1
    if local.count()!=desired:
        result['diagnostics']=['LOCAL_ACCESS_COMPONENT_COUNT']; return result
    endpoints=[]
    for polygon in local.each():
        piece=pya.Region(polygon)
        endpoints.append(((piece&pads['TopMetal2']).area()>0,(piece&face).area()>0))
    if (case=='wire_gap' and sorted(endpoints)!=[(False,True),(True,False)]
            or case!='wire_gap' and endpoints!=[(True,True)]):
        result['diagnostics']=['LOCAL_ACCESS_ENDPOINT_PARTITION']; return result
    new = _shape('bias2.lower',rule['masks']['TopMetal1'],pads['TopMetal1'],dbu)
    if case != 'missing_topvia2': new += _shape('bias2.cut',rule['masks']['TopVia2'],pads['TopVia2'],dbu)
    new += _shape('bias2.upper',rule['masks']['TopMetal2'],pads['TopMetal2'],dbu)
    new += _shape('bias2.wire',rule['masks']['TopMetal2'],wire,dbu)
    # Hard-conductor queries explicitly stop outside IND. Full semantic pin
    # association is independently established by the process reader.
    external = ((wire+pads['TopMetal2'])-marker).merged()
    if external.is_empty(): result['diagnostics']=['NO_EXTERNAL_HARD_METAL']; return result
    queries = [dict(id='collector_lower',symbol='topmetal1_con',expected_endpoint=COLLECTOR,
                    **p) for p in base._polygons(pads['TopMetal1'],dbu)]
    for n, polygon in enumerate(external.each()):
        component = pya.Region(polygon)
        on_lower = (component & pads['TopMetal2']).area() > 0
        role = COLLECTOR if case == 'wire_gap' and on_lower else LB
        if case == 'wire_gap' and (external.count()!=2):
            result['diagnostics']=['GAP_MUST_SPLIT_TWO_EXTERNAL_METAL_COMPONENTS']; return result
        queries.append(dict(id=f'external_upper_{n}',symbol='topmetal2_con',expected_endpoint=role,
                            **base._polygons(component,dbu)[0]))
    if case != 'wire_gap' and external.count()!=1:
        result['diagnostics']=['EXTERNAL_METAL_NOT_ONE_COMPONENT']; return result
    result.update(status='screened_bias_collector_access',new_polygons=new,native_queries=queries,
                  endpoint_um=endpoint,path=path,wire_width_um=width)
    return result


def _admit(source_root, readback_root):
    """Fresh source/13-12-12 recognition/control/selected-rule admission."""
    from . import process_rule_check
    source_root=Path(source_root).resolve(strict=True); readback_root=Path(readback_root).resolve(strict=True)
    parent,original,rows,witness=bias._verify_inputs(source_root); _source_parts(parent)
    witness.tree(readback_root); summary=yaml_io.read_yaml(readback_root/'summary.yaml',max_bytes=64*1024**2)
    positive=None; observed=[]; identities=[]; profile=None
    shared=('version','source_root','source_readback_root','source_binding','pdk_source','source_options',
            'placement','primitives','terminals','parent_source','parent_readback_root','marker_authority')
    for case, stage in [('positive',None),('missing_marker_stage1',1),('missing_marker_stage2',2)]:
        retained=yaml_io.read_yaml(readback_root/(case+'.yaml'),max_bytes=64*1024**2)
        native=Path(retained['observation']['native_root']).resolve(strict=True)
        candidate=Path(retained['observation']['source_root']).resolve(strict=True)
        witness.tree(native); witness.tree(candidate)
        actual=bias.inspect_native(native,candidate)
        if (not same(retained,actual) or actual['source']['omitted_marker_stage']!=stage
                or actual['summary']['expected_recognition_observed'] is not True
                or type(actual['summary']['device_count']) is not int
                or actual['summary']['device_count']!=13-(stage is not None)
                or any(not same(actual['source'][k],parent[k]) for k in shared)):
            raise ValueError('Current independent bias13 recognition/control evidence required')
        current_profile=yaml_io.read_yaml(native/'extraction-plan.yaml',max_bytes=32*1024**2)['profile']
        if profile is None: profile=current_profile
        elif not same(profile,current_profile): raise ValueError('One exact bias source/control profile required')
        if stage is None:
            if candidate!=source_root or not same(actual['source'],parent): raise ValueError('Exact positive bias parent required')
            positive=deepcopy(actual['observation'])
        identities.append(actual['observation']['request_binding']); observed.append(dict(case=case,**actual['summary']))
    for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
        if len({i[key] for i in identities})!=3: raise ValueError('Independent bias native attempts required')
    selected=summary['selected_process']; execution=Path(selected['raw_refs']['execution']).resolve(strict=True)
    if execution.name!='execution.yaml': raise ValueError('Exact selected-rule receipt required')
    witness.tree(execution.parent); process_plan=yaml_io.read_yaml(execution.parent/'process-rule-plan.yaml',max_bytes=32*1024**2)
    if (Path(process_plan['job_dir']).resolve()!=execution.parent or Path(process_plan['source_layout']).resolve()!=source_root/'bias-feed-parent.gds'
            or process_plan['rule_set']!='main_core' or process_plan['scope']!='rfic_component' or process_plan['top_cell']!=base.source.TOP
            or not same(process_plan['profile'],profile)
            or not same(process_plan['source_binding'],dict(parent['source_binding'],artifact_id=parent['artifact_id'],component_id='pa_ch_00'))):
        raise ValueError('Exact positive bias source selected-rule plan required')
    witness.tree(Path(process_plan['source_deck'])); witness.file(process_plan['source_technology']); witness.file(process_plan['source_versions'])
    collected=process_rule_check.collect(process_plan)
    if (not same(selected,collected) or not same(collected,yaml_io.read_yaml(execution.parent/'process-rule-result.yaml',max_bytes=32*1024**2))
            or collected['rule_status']!='NO_VIOLATIONS_IN_SELECTED_SCOPE' or type(collected['violation_count']) is not int
            or collected['violation_count']!=0
            or not same(summary,dict(cases=observed,selected_process=collected,physical_qualified=False,rf_qualified=False,adopted=False))):
        raise ValueError('Current bias source/control/selected-rule completion required')
    witness.current(); return parent,original,rows,witness,positive,profile


def _inputs(source_root,readback_root,*,artifact_id,case):
    import pya
    _case(case); identifier(artifact_id,'artifact_id')
    parent,original,rows,witness,baseline,profile=_admit(source_root,readback_root)
    if artifact_id in {parent['artifact_id'],parent['source_artifact_id'],parent['parent_source']['record']['artifact_id']}:
        raise ValueError('Fresh additive route artifact required')
    base._process_inputs(parent['pdk_source'],witness)
    rule=rules(parent['pdk_source']); layout=pya.Layout(); layout.read(str(Path(source_root)/'bias-feed-parent.gds'))
    top=layout.cell(base.source.TOP)
    if top is None or layout.dbu!=parent['dbu_um'] or layout.cell(CELL) is not None: raise ValueError('Exact bias source top/grid required')
    shapes=[]
    for instance in top.each_inst():
        cell=layout.cell(instance.cell_index)
        if instance.is_regular_array(): raise ValueError('Unique fixed source occurrences required')
        for mask,region in bias._layer_regions(layout,cell).items():
            for shape in _shape(cell.name+'.%s.%s'%mask,'gds:%s:%s'%mask,region.transformed(instance.trans),layout.dbu):
                shape['instance_id']=cell.name; shapes.append(shape)
    proposal=plan(parent,shapes,rule=rule,case=case)
    record=dict(schema=SCHEMA,version=VERSION,artifact_id=artifact_id,source_binding=deepcopy(parent['source_binding']),
                source_root=str(Path(source_root).resolve()),source_readback_root=str(Path(readback_root).resolve()),
                parent=deepcopy(parent),case=case,plan=proposal,dbu_um=layout.dbu,top_cell=base.source.TOP,
                expected_device_count=13,physical_qualified=False,rf_qualified=False,adopted=False,
                body_access_qualified=False,external_supply_connected=False,external_return_connected=False,
                extracted_spiral_impedance=None,circuit_lowering='BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE',
                scope='One stage2 finite LB/collector route; unchanged historical support and circuit intent')
    if proposal['status']=='screened_bias_collector_access':
        cell=layout.create_cell(CELL)
        for row in proposal['new_polygons']:
            _,layer,datatype=row['layer_id'].split(':')
            for polygon in base._region(row,layout.dbu).each(): cell.shapes(layout.layer(int(layer),int(datatype))).insert(polygon)
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    witness.current(); return record,original,rows,witness,baseline,profile,layout,top


def build(source_root,readback_root,destination,*,artifact_id,case='positive'):
    value,_,_,witness,_,_,layout,top=_inputs(source_root,readback_root,artifact_id=artifact_id,case=case)
    out=base._destination(destination,witness); out.mkdir(parents=True,exist_ok=False)
    yaml_io.write_yaml(out/FILE,value,max_bytes=64*1024**2)
    for name in ('historical-intended.sp','parent-intended.sp','structural-reference.cir'):
        (out/name).write_bytes((Path(source_root)/name).read_bytes())
    if value['plan']['status']=='screened_bias_collector_access':
        top.write(str(out/GDS)); bias._compare_top(layout,top,out/GDS)
    witness.current(); return value


def _verify(root):
    root=Path(root).resolve(strict=True); retained=yaml_io.read_yaml(root/FILE,max_bytes=64*1024**2)
    if retained.get('schema')!=SCHEMA or retained.get('version')!=VERSION: raise ValueError('Explicit bias route source version required')
    result=_inputs(retained['source_root'],retained['source_readback_root'],artifact_id=retained['artifact_id'],case=retained['case'])
    value,_,_,witness,_,_,layout,top=result; witness.tree(root)
    if not same(value,retained) or not same(retained,yaml_io.loads(witness.files[root/FILE].decode('utf-8-sig'))): raise ValueError('Current bias route source differs')
    for name in ('historical-intended.sp','parent-intended.sp','structural-reference.cir'):
        if (root/name).read_bytes()!=(Path(value['source_root'])/name).read_bytes(): raise ValueError('Original circuit intent changed')
    if value['plan']['status']=='screened_bias_collector_access': bias._compare_top(layout,top,root/GDS)
    elif (root/GDS).exists(): raise ValueError('Blocked route cannot expose accepted geometry')
    witness.current(); return result


def verify(root):
    return _verify(root)[0]


def _context(record,original):
    value=bias._context(record['parent'],original)
    value['bias_collector_access']=dict(version=VERSION,case=record['case'],stage=2,
        source_terminal=deepcopy(record['plan']['source_terminal']),collector_terminal_id=COLLECTOR,
        native_queries=deepcopy(record['plan']['native_queries']),
        scope='One declared hard access to a semantic coil terminal; no ideal coil or supply/body/RF qualification')
    return value


def _oracle(record,original):
    result=bias._oracle(record['parent'],original); result['artifact_id']=record['artifact_id']; return result


def prepare_native(root,destination,*,profile):
    record,original,_,witness,_,admitted,_,_=_verify(root)
    if record['plan']['status']!='screened_bias_collector_access': raise ValueError('Blocked route cannot dispatch')
    if not same(profile,admitted): raise ValueError('Exact admitted bias source profile required')
    base._destination(destination,witness)
    request=base.extraction_request.prepare(GDS,'structural-reference.cir',input_root=root,top_cell=base.source.TOP,
        profile=profile,destination=destination,context=_context(record,original),source_binding=record['source_binding'],
        geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
    yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',dict(primitives=_oracle(record,original),queries=record['plan']['native_queries']))
    witness.current(); return request


def observe_route(plan,regions,*,source_dbu_um,native_dbu_um):
    from . import extraction_database as database
    result=[]
    for query in plan['native_queries']:
        polygon=database.source_polygon_dbu(query['outer_um'],query['holes_um'],source_dbu_um=source_dbu_um,native_dbu_um=native_dbu_um)
        result.append(dict(query=deepcopy(query),support=access.full_polygon_support(polygon,regions,symbol=query['symbol'])))
    return result


def assess_native(baseline,current,record):
    """Independent complete13-device partitions plus full new hard metal."""
    issues=[]; joined=False
    try:
        _case(record['case']); old_inventory,old=assembly._partition(baseline,13); inventory,new=assembly._partition(current,13)
        if not same(old_inventory,inventory): raise ValueError('All thirteen source device families and parameters must survive')
        a=('pin',COLLECTOR); b=('pin',LB)
        if not old.get(a) or not old.get(b) or old[a]==old[b]: raise ValueError('Independent original collector and LB are required')
        base.branch.check_partition(old,new,[(a,b)] if record['case']=='positive' else [])
        joined=new[a]==new[b]
        if joined!=(record['case']=='positive'): raise ValueError('Causal route/control partition differs')
        expected=record['plan']['native_queries']; observed=current['route_observations']
        if len(expected)!=len(observed) or not expected: raise ValueError('Every exact new hard-metal component needs saved support')
        for query,item in zip(expected,observed):
            if (not same(query,item['query']) or item['support']['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'
                    or item['support']['net_ids']!=[new[('pin',query['expected_endpoint'])]]):
                raise ValueError('Full source-bound external metal support/endpoint association differs')
        for key in ('prior_emitter_landings','output_observation'):
            before=baseline[key]; after=current[key]
            pairs=zip([before],[after]) if key=='output_observation' else ((before[k],after[k]) for k in before)
            if key=='prior_emitter_landings' and set(before)!=set(after): raise ValueError('Both retained emitter faces required')
            for first,last in pairs:
                if first['support_status']!='OBSERVED' or last['support_status']!='OBSERVED' or not same(first['source_terminal'],last['source_terminal']):
                    raise ValueError('Old finite access face changed or lost support')
                fid=first['source_terminal']['id']; old_key=('retained_face',fid)
                if len(first['full_pin_net_ids'])!=1 or len(last['full_pin_net_ids'])!=1: raise ValueError('Old finite face support unknown')
                old[old_key]=first['full_pin_net_ids'][0]; new[old_key]=last['full_pin_net_ids'][0]
        base.branch.check_partition(old,new,[(a,b)] if record['case']=='positive' else [])
        if current.get('unavailable_conductor_symbols'): raise ValueError('Required conductor or semantic-port query unavailable')
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        issues.append(dict(code='BIAS_COLLECTOR_ROUTE_UNESTABLISHED',detail=str(exc)))
    return dict(schema='metahz.rfic-bias-collector-route-assessment/1',request_binding=deepcopy(current['request_binding']),
        case=record['case'],expected_topology_observed=not issues,device_count=len(current['saved_inventory']['devices']),
        stage2_collector_LB_connected=joined,diagnostics=issues,physical_qualified=False,rf_qualified=False,adopted=False,
        full_lvs=False,body_access_qualified=False,external_supply_connected=False,external_return_connected=False,
        extracted_spiral_impedance=None,scope='Stage2 external access only; spiral impedance and all support fixtures remain unresolved')


def inspect_native(job_dir,source_root):
    """Reopen the saved database under the existing request/native contracts."""
    import pya
    from . import extraction_database as database, extraction_backend
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=Path(job_dir).resolve(strict=True); source_root=Path(source_root).resolve(strict=True)
    record,original,_,witness,baseline,profile,_,_=_verify(source_root); witness.tree(root)
    if record['plan']['status']!='screened_bias_collector_access': raise ValueError('Blocked route cannot enter native readback')
    request=yaml_io.read_yaml(root/'request.yaml'); base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
            or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
            or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_context(record,original))
            or Path(request['inputs']['layout']['source_path']).resolve()!=source_root/GDS
            or Path(request['inputs']['intended']['source_path']).resolve()!=source_root/'structural-reference.cir'):
        raise ValueError('Exact current route/native request binding required')
    if not same(base.reader._admitted_profile(root,request),profile): raise ValueError('Native profile changed')
    receipt=base.reader._receipt(root,request); oracle=_oracle(record,original)
    if not same(yaml_io.read_yaml(root/'source-expectation.yaml'),dict(primitives=oracle,queries=record['plan']['native_queries'])):
        raise ValueError('Independent route source expectation changed')
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(yaml_io.read_yaml(root/'extraction-plan.yaml'),exit_code=0)
    if result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'} or result['reduction_map']:
        raise ValueError('Unreduced source recognition required')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw); native=pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    parent=record['parent']['parent_source']['record']; parts=bias._matching_parent_parts(parent)
    symbols=sorted({base.reader.METALS[p['terminal']['layer']] for d in oracle['devices'] if d['family']!='inductor' for p in d['pins']}
        |set(support['symbols'])|{base.reader.METALS[p['landing']['layer']] for p in parts}
        |{'metal5_con','topmetal1_con','topmetal2_con'})
    regions=[]; unavailable=[]; budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
    for symbol in symbols:
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1: unavailable.append(symbol); continue
        layer=_read(native,'polygons_by_name',symbol)
        if layer is None: unavailable.append(symbol); continue
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']: raise ValueError('Exact flat bias route circuit required')
            for net in _read(circuit,'each_net'):
                geometry=_read(native,'shapes_of_net',net,layer,False)
                if geometry is None: unavailable.append(symbol); continue
                polygons=database._region_polygons(geometry,budget)
                if polygons: regions.append(dict(id=f'pa.bias.route.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',
                    native_layer_symbol=symbol,source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(oracle,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(oracle,saved,request=request)
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=base.reader.assess(oracle,saved,pins,local),strict_raw_saved_replay=database.compare(raw,saved),
        native_contact_regions=regions,unavailable_conductor_symbols=unavailable,execution_receipt=receipt,
        source_root=str(source_root),native_root=str(root),
        prior_emitter_landings={str(p['stage']):emitter.observe_landing(p['landing'],regions,source_dbu_um=oracle['source_dbu_um'],native_dbu_um=request['dbu_um']) for p in parts},
        output_observation=assembly.observe_output(parent['plan']['external_face'],regions,source_dbu_um=oracle['source_dbu_um'],native_dbu_um=request['dbu_um']),
        route_observations=observe_route(record['plan'],regions,source_dbu_um=oracle['source_dbu_um'],native_dbu_um=request['dbu_um']))
    summary=assess_native(baseline,current,record); witness.current()
    return dict(schema='metahz.rfic-bias-collector-route-readback/1',source=deepcopy(record),observation=current,summary=summary,
                physical_qualified=False,rf_qualified=False,adopted=False)
