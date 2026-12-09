"""Finite A/A/VDD Via1–Metal2 access on the actually admitted common-bias v5 parent.

No parent branch from source22, external supply, decoder wire, circuit lowering,
body-domain or RF qualification. Public batch entrypoints re-admit all four
common-return cases; no serialized success token can bypass that admission.
"""
from copy import deepcopy
from pathlib import Path
import json
import math

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import driver_common_bias_return as common, driver_output_access as access
from . import extraction_request, extraction_backend, extraction_database as database

layout = access.layout
parent = access.baseline
SCHEMA = 'metahz.rfic-driver-input-supply-access/1'
VERSION = 'ihp-common-bias-v5-driver-input-supply-via1-v1'
REROUTE_VERSION = 'ihp-common-bias-v5-input-reservation-sel-wire-reroute-v2'
SOURCE_VERSION = common.METAL3_VERSION
CELL = 'driver_input_supply_access_v1'
KEYS = ('sel_a', 'sel_n_a', 'vdd')
PIN_IDS = (('control_driver_ch_00.SEL.A',), ('control_driver_ch_00.SEL_N.A',),
           ('control_driver_ch_00.SEL.VDD', 'control_driver_ch_00.SEL_N.VDD'))
CONTROLS = (None, 'sel_a_via1', 'sel_n_a_via1', 'vdd_via1')
NAMES = ('positive', *CONTROLS[1:])
SCOPE = 'Three finite driver A/A/VDD accesses on unchanged common-bias v5 parent; decoder wires, external supply, timing, finite substrate RF and adoption unqualified'
REROUTE_SCOPE = 'Three finite driver A/A/VDD accesses and explicit replacement of only the admitted SEL wire on common-bias v5; original circuits, retained masks and terminal partitions preserved, decoder/supply/timing/substrate RF unqualified'
FAMILIES = ['rfnmos', 'rhigh', 'sg13_lv_nmos', 'sg13_lv_pmos']


def _version(value):
    if type(value) is not str or value not in (VERSION,REROUTE_VERSION):raise ValueError('Explicit reviewed input-access recipe required')
    return value


def _claims(version=VERSION):
    _version(version)
    result=dict(common._claims(), external_supply_connected=False, controller_connected=False,
                timing_qualified=False, long_route_added=version==REROUTE_VERSION)
    if version==REROUTE_VERSION:result['existing_sel_wire_relocated']=True
    return result


def _scope(version):return REROUTE_SCOPE if _version(version)==REROUTE_VERSION else SCOPE


def reroute_wire_objects(record):
    """Exact SEL22 producer wrapping, not a geometry-only ownership inference."""
    selector=common.selector
    if (record.get('schema')!=selector.SEL_SCHEMA or record.get('version')!=selector.SEL_VERSION
        or record.get('operation_kind')!='sel_pin1_access' or record.get('status')!='generated_selector_access_route'
        or record.get('control') is not None or record.get('dbu_um')!=.001):raise ValueError('Exact positive SEL22 ownership required')
    plan=record['plan'];wire=plan['wire'];objects=wire['installed'];installed=plan['installed']
    if (plan['status']!='proposed' or plan['control'] is not None or wire['status']!='proposed' or wire['wire_gap'] is not False
        or not objects or [s['id'] for s in objects]!=[f'sel_n_wire_{i}' for i in range(len(objects))]
        or any(s['layer_id']!='gds:10:0' or s.get('ownership')!='external_selector_route_partition_pending' for s in objects)):
        raise ValueError('Exact positive indexed SEL wire objects required')
    removed=[dict(s,id=f'sel_wire_{i}') for i,s in enumerate(objects)];ids=[s['id'] for s in installed]
    if len(ids)!=len(set(ids)) or any(sum(same(r,s) for s in installed)!=1 for r in removed):raise ValueError('Exact unique wrapped wire membership required')
    retained=[s for s in installed if s['id'] not in {r['id'] for r in removed}]
    if [s['id'] for s in retained]!=['sel_access_metal1','sel_access_via1','sel_access_metal2']:
        raise ValueError('Exact retained SEL landing and cut required')
    if [s['layer_id'] for s in retained]!=['gds:8:0','gds:19:0','gds:10:0']:raise ValueError('Retained access layers changed')
    return dict(removed=deepcopy(removed),retained=deepcopy(retained),
                identity_map=[dict(nested_wire_id=a['id'],installed_wire_id=b['id']) for a,b in zip(objects,removed)])


def _masks(shapes):
    import pya
    masks={}
    for shape in shapes:
        _,l,d=shape['layer_id'].split(':');masks.setdefault((int(l),int(d)),pya.Region()).insert(access._region(shape,.001))
    return masks


def _direct(layout_):
    from collections import Counter
    return {cell.name:(Counter((layout_.get_info(i).layer,layout_.get_info(i).datatype,str(s))
                    for i in layout_.layer_indices() for s in cell.shapes(i).each()),
                Counter((layout_.cell(j.cell_index).name,str(j.cplx_trans),j.na,j.nb,j.a.x,j.a.y,j.b.x,j.b.y)
                        for j in cell.each_inst())) for cell in layout_.each_cell()}


def remove_owned_sel_wire(kl,top,record):
    """Geometric operation only; public preparation supplies full native ancestry.

    Validate before mutation; preserve overlapping unowned metal by changing
    only the exact dedicated cell, never subtracting a flattened net island.
    """
    import pya
    from collections import Counter
    owned=reroute_wire_objects(record);name=common.selector.SEL_CELL;cell=kl.cell(name)
    refs=[(c,i) for c in kl.each_cell() for i in c.each_inst() if kl.cell(i.cell_index).name==name]
    if (kl.dbu!=.001 or top.name!=record['top_cell'] or cell is None or len(refs)!=1
        or refs[0][0].cell_index()!=top.cell_index() or refs[0][1].is_regular_array()
        or str(refs[0][1].cplx_trans)!=str(pya.ICplxTrans()) or list(cell.each_inst())):
        raise ValueError('One direct identity owned SEL cell required')
    layout._equal(layout._observed(kl,cell,pya.Trans()),(_masks(record['plan']['installed']),Counter()))
    before=_direct(kl);cell.clear()
    for (l,d),region in _masks(owned['retained']).items():cell.shapes(kl.layer(l,d)).insert(region)
    after=_direct(kl)
    if set(before)!=set(after) or any(before[k]!=after[k] for k in before if k!=name):raise ValueError('Unowned original cell changed')
    layout._equal(layout._observed(kl,cell,pya.Trans()),(_masks(owned['retained']),Counter()))
    return owned


def _control(value):
    if value is not None and (type(value) is not str or value not in CONTROLS[1:]):
        raise ValueError('Only one declared new A/A/VDD Via1 omission is admitted')
    return None if value is None else CONTROLS.index(value)-1


def _select(terminal, shapes, regions, *, rule, dbu):
    import pya
    index = KEYS.index(terminal['key'])
    if terminal['pin_ids'] != list(PIN_IDS[index]) or terminal['terminal'] != ('VDD' if index == 2 else 'A'):
        raise ValueError('Exact original A/A/both-VDD pin identities required')
    if not isinstance(terminal.get('native_net_id'), str) or not terminal['native_net_id']:
        raise ValueError('Actual finite source/native pin support required')
    pin = pya.Region()
    for polygon in terminal['polygons']:
        if polygon['layer'] != 'Metal1':raise ValueError('Original Metal1 pin polygons required')
        pin += access._region(polygon, dbu)
    if pin.is_empty():raise ValueError('Nonempty complete original pin union required')
    matches = [s for s in shapes if s['layer_id'] == rule['lower']['masks']['metal1_drw']
               and (pin-access._region(s, dbu)).is_empty()]
    if len(matches) != 1:raise ValueError('One actual source island must cover every declared pin polygon')
    support = access.access.full_polygon_support(access._poly(matches[0], dbu), regions, symbol='metal1_con')
    if support['status'] != 'FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids'] != [terminal['native_net_id']]:
        raise ValueError('Full original source island/native support differs')
    return matches[0], support


def _pin_candidates(polygon, rule):
    """Grid landings on unchanged finite pin support, including half-grid centers.

    The source pin is never snapped or replaced. Candidate metal must retain
    minimum-width overlap on both axes; the full island screen remains final.
    """
    points = polygon['outer_um']
    if polygon.get('holes_um') or len(points) != 4:
        raise ValueError('Exact rectangular source pin support required')
    x0, y0 = min(p[0] for p in points), min(p[1] for p in points)
    x1, y1 = max(p[0] for p in points), max(p[1] for p in points)
    if set(map(tuple, points)) != {(x0,y0),(x0,y1),(x1,y0),(x1,y1)}:
        raise ValueError('Exact rectangular source pin support required')
    grid=rule['grid_um']; pad=rule['pad_width_um']; overlap=rule['raw_values_um']['M1_a']
    if min(x1-x0,y1-y0,pad) < overlap-1e-12:
        raise ValueError('Source pin cannot retain minimum-width landing overlap')
    axes=[range(math.ceil((lo+overlap-pad/2)/grid-1e-8),
                math.floor((hi-overlap+pad/2)/grid+1e-8)+1) for lo,hi in ((x0,x1),(y0,y1))]
    if len(axes[0])*len(axes[1]) > 65536:
        raise ValueError('Finite source landing search exceeds declared local bound')
    center=((x0+x1)/2,(y0+y1)/2)
    sites=sorted(((round(x*grid,9),round(y*grid,9)) for x in axes[0] for y in axes[1]),
                 key=lambda p:((p[0]-center[0])**2+(p[1]-center[1])**2,p))
    transverse=0 if x1-x0<=y1-y0 else 1
    def rectangle(x,y,width,height):
        return [[round(x-width/2,9),round(y-height/2,9)],[round(x+width/2,9),round(y-height/2,9)],
                [round(x+width/2,9),round(y+height/2,9)],[round(x-width/2,9),round(y+height/2,9)]]
    result=[]
    for x,y in sites:
        dims=[pad,pad];dims[1-transverse]=rule['metal2_length_um']
        result.append(dict(center_um=[x,y],source_center_um=list(center),transverse_axis=transverse,
            metal1=rectangle(x,y,pad,pad),via1=rectangle(x,y,rule['cut_width_um'],rule['cut_width_um']),
            metal2=rectangle(x,y,*dims)))
    return result


def plan(terminals, shapes, regions, *, rule, dbu, bounds):
    """Reserve all three sites using the existing exact finite escape screen."""
    if dbu != .001 or [t['key'] for t in terminals] != list(KEYS):
        raise ValueError('Ordered A/A/VDD terminals on exact parent DBU required')
    if len({s['id'] for s in shapes}) != len(shapes) or len({t['native_net_id'] for t in terminals}) != 3:
        raise ValueError('Unique source shapes and three distinct original terminal nets required')
    layout.conversion_factor(rule['escape']['grid_um'], dbu)
    active = deepcopy(shapes); landings = []
    for index, terminal in enumerate(terminals):
        island, support = _select(terminal, shapes, regions, rule=rule, dbu=dbu)
        chosen = None; rejected = []
        for pi, polygon in enumerate(terminal['polygons']):
            if polygon.get('holes_um'):continue
            try:proposals = _pin_candidates(polygon, rule['escape'])
            except ValueError as error:
                rejected.append(dict(pin_polygon_index=pi, code='SOURCE_RECTANGLE_UNSUITABLE', detail=str(error)));continue
            for proposal in proposals:
                errors = access._screen(proposal, island, active, rule=rule, dbu=dbu, bounds=bounds)
                if errors:
                    rejected.append(dict(pin_polygon_index=pi, center_um=proposal['center_um'], errors=errors));continue
                chosen = dict(key=terminal['key'], pin_ids=deepcopy(terminal['pin_ids']),
                    source_island=deepcopy(island), source_native_support=support,
                    source_pin_polygon_index=pi, proposal=proposal, ownership='external_access_partition_pending')
                break
            if chosen is not None:break
        if chosen is None:
            return dict(status='blocked', landings=landings,
                diagnostics=[dict(code='NO_LEGAL_DRIVER_INPUT_SUPPLY_ESCAPE', key=terminal['key'], rejected=rejected)])
        landings.append(chosen)
        for kind, layer in _layers(rule):
            active.append(access._plain(f'input_access_{index}_{kind}', layer, chosen['proposal'][kind]))
    # Final pairwise screen uses every other reserved site, never virtual space.
    for i, landing in enumerate(landings):
        others = shapes + [s for s in active[len(shapes):] if not s['id'].startswith(f'input_access_{i}_')]
        errors = access._screen(landing['proposal'], landing['source_island'], others, rule=rule, dbu=dbu, bounds=bounds)
        if errors:return dict(status='blocked', landings=landings, diagnostics=[dict(code='RESERVED_SITES_INTERFERE', key=landing['key'], errors=errors)])
    return dict(status='proposed', landings=landings, diagnostics=[], **_claims())


def _layers(rule):
    return [('metal1', rule['lower']['masks']['metal1_drw']), ('via1', rule['lower']['masks']['via1_drw']),
            ('metal2', rule['upper']['source_masks']['metal2_drw'])]


def installed(proposal, rule, control=None):
    omit = _control(control)
    if proposal.get('status') != 'proposed' or [l['key'] for l in proposal['landings']] != list(KEYS):
        raise ValueError('Three exact screened access sites required')
    return [access._plain(f'input_access_{i}_{kind}', layer, landing['proposal'][kind])
        for i, landing in enumerate(proposal['landings']) for kind, layer in _layers(rule)
        if not (kind == 'via1' and i == omit)]


def _reroute_candidates(polygon,rule):
    """Both legal pad orientations; entire M1 stays on the original pin."""
    pin=access._region(polygon,.001)
    for row in _pin_candidates(polygon,rule):
        if not (access._region(access._plain('new','gds:8:0',row['metal1']),.001)-pin).is_empty():continue
        yield row
        other=deepcopy(row);x,y=other['center_um'];other['transverse_axis']=1-other['transverse_axis']
        other['metal2']=[[round(x-(b-y),9),round(y+(a-x),9)] for a,b in other['metal2']]
        yield other


def plan_rerouted(terminals,shapes,regions,endpoints,*,rule,dbu,bounds,cancelled=None):
    """Reserve all input faces before replacing one exact source-owned wire.

    The caller has removed only the validated SEL cell wire. Current native
    support still comes from admitted24deve, never from a fabricated proposal.
    """
    import pya
    selector=common.selector
    if (dbu!=.001 or [t['key'] for t in terminals]!=list(KEYS) or len({s['id'] for s in shapes})!=len(shapes)
        or len({t['native_net_id'] for t in terminals})!=3
        or [e['id'] for e in endpoints]!=[selector.SEL_DRIVER,'pc_ch_00.SEL']):raise ValueError('Exact input and SEL endpoint roster required')
    if rule['lower']['clearance_um']!=.6 or rule['upper']['wide_clearance_um']!=.6:raise ValueError('Unchanged conservative0.6 clearance required')
    active=deepcopy(shapes);landings=[]
    for index,terminal in enumerate(terminals):
        island,support=_select(terminal,shapes,regions,rule=rule,dbu=dbu)
        chosen=None;errors=[]
        for pi,polygon in enumerate(terminal['polygons']):
            for ci,proposal in enumerate(_reroute_candidates(polygon,rule['escape'])):
                if ci%64==0:access._cancel(cancelled)
                errors=access._screen(proposal,island,active,rule=rule,dbu=dbu,bounds=bounds)
                if errors:continue
                chosen=dict(key=terminal['key'],pin_ids=deepcopy(terminal['pin_ids']),source_island=deepcopy(island),
                    source_native_support=support,source_pin_polygon_index=pi,proposal=proposal,ownership='external_access_partition_pending');break
            if chosen is not None:break
        if chosen is None:return dict(status='blocked',landings=landings,diagnostics=[dict(code='NO_RESERVED_INPUT_SITE',key=terminal['key'],last_errors=errors)])
        landings.append(chosen)
        for kind,layer in _layers(rule):active.append(access._plain(f'input_access_{index}_{kind}',layer,chosen['proposal'][kind]))
    groups=[];supports=[];allowed=set();nets=[]
    for endpoint in endpoints:
        if endpoint['shape']['layer_id']!='gds:10:0':raise ValueError('Original finite SEL M2 face required')
        face=access._region(endpoint['shape'],dbu);support=selector._support(endpoint['shape'],regions,dbu)
        if support['net_ids']!=[endpoint['native_net_id']]:raise ValueError('Actual SEL endpoint support differs')
        matches=[s for s in shapes if s['layer_id']=='gds:10:0' and (face-access._region(s,dbu)).is_empty()]
        if len(matches)!=1:raise ValueError('Whole retained SEL endpoint island required')
        group=access._region(matches[0],dbu);anchor=[layout._units(v,dbu) for v in endpoint['anchor_um']]
        if not (pya.Region(pya.Box(anchor[0]-1,anchor[1]-1,anchor[0]+1,anchor[1]+1))-face).is_empty():raise ValueError('SEL anchor outside original face')
        groups.append(group);allowed.add(matches[0]['id']);supports.append(support);nets.append(endpoint['native_net_id'])
    if len(set(nets))!=1 or nets[0] in {t['native_net_id'] for t in terminals}:raise ValueError('Already joined SEL and three distinct input nets required')
    if not (groups[0]&groups[1]).is_empty():raise ValueError('Removing owned wire did not separate finite SEL islands')
    whole=(groups[0]+groups[1]).merged();foreign=[];cuts=[]
    for shape in active:
        r=access._region(shape,dbu)
        if shape['id'] in allowed:continue
        if (shape['layer_id'] in ('gds:19:0','gds:29:0') and not shape['id'].startswith('input_access_')
            and (r-whole).is_empty()):cuts.append(shape['id']);continue
        foreign.append((shape,r))
    forbidden=selector.complement._metal2_obstacles(foreign,wire_rule=rule['upper'],dbu=dbu)
    # The full0.6 input-access gate, not just the wire planner's ordinary
    # spacing, is reserved before route selection and checked again afterward.
    for s in active[len(shapes):]:
        if s['layer_id']=='gds:10:0':forbidden+=access._region(s,dbu).sized(600)
    access._cancel(cancelled)
    wire=selector._wire_plan([e['anchor_um'] for e in endpoints],groups,forbidden.merged(),rule=rule['upper'],dbu=dbu,bounds=bounds,
        wire_gap=False,nets=nets,supports=supports,allowed=allowed,allowed_cuts=cuts)
    if wire['status']!='proposed':return dict(status='blocked',landings=landings,diagnostics=[dict(code='SEL_REPLACEMENT_ROUTE_BLOCKED',wire=wire)])
    # This is restoration of an already joined net, not a newly admitted union.
    wire['expected_old_net_union']=[]
    wire['installed']=[dict(s,id=f'input_rerouted_sel_wire_{i}') for i,s in enumerate(wire['installed'])]
    for i,landing in enumerate(landings):
        others=shapes+[s for s in active[len(shapes):] if not s['id'].startswith(f'input_access_{i}_')]+wire['installed']
        errors=access._screen(landing['proposal'],landing['source_island'],others,rule=rule,dbu=dbu,bounds=bounds)
        if errors:return dict(status='blocked',landings=landings,diagnostics=[dict(code='REPLACEMENT_INTERFERES_WITH_RESERVED_ACCESS',key=landing['key'],errors=errors)])
    return dict(status='proposed',landings=landings,diagnostics=[],replacement_wire=wire,source_selector_net=nets[0],**_claims(REROUTE_VERSION))


class _Context:
    """Private call-local v5 replay, with complete ancestor witness until exit."""
    def __init__(self, source, *, cases, readback, selected_rule_result, pdk_source, outputs, cancelled):
        self.source = access._Inputs.plain(source)
        self.rows = common._escape_rows(cases, new=False, existing_phase=True, metal3=True)
        if self.source != Path(self.rows[0]['source']):raise ValueError('Only actual positive common-bias v5 parent admitted')
        first = common._escape_record(self.source, existing_phase=True, metal3=True)
        self.base = common.legacy._Context(first['source_root'], cases=first['source_cases'], readback=first['source_readback'],
            selected_rule_result=first['source_rule_result'], pdk_source=pdk_source, outputs=outputs, cancelled=cancelled)
        self.batch = self.base.batch; self.profile = self.base.profile
        self.readback = access._Inputs.plain(readback); self.rules_path = access._Inputs.plain(selected_rule_result)
        inputs = self.batch.inputs; inputs.tree(self.readback); inputs.rules(self.rules_path)
        for row in self.rows:inputs.tree(row['source']); inputs.native(row['native'])
        access._safe_outputs(inputs, outputs); self.check()
        seen = {k:set() for k in ('request_id', 'attempt_id', 'nonce')}; done = []
        for row in self.rows:
            record = common._escape_verify(row['source'], self.base, pdk_source, existing_phase=True, metal3=True)
            if record['artifact_id'] != row['artifact_id'] or record['control'] != row['control']:raise ValueError('Common v5 case identity changed')
            native = Path(row['native']); access._request_identity(inputs.read(native/'request.yaml'), seen)
            report = common._inspect(native, Path(row['source']), record, self.base)
            if not same(report, inputs.read(self.readback/(row['name']+'-native-observation.json'))):raise ValueError('Actual common v5 observation changed')
            summary = deepcopy(report['assessment'])
            if summary['expected_topology_observed'] is not True or summary['device_count'] != 56:raise ValueError('Every actual common v5 positive/control must pass')
            if row['control'] is None:
                summary['selected_process_result'] = parent._collect_rule_result(self.rules_path, source_layout=self.source/'parent.gds',
                    top_cell=record['top_cell'], source_binding=dict(record['source_binding'], artifact_id=record['artifact_id'], component_id='ch_00'))
                self.original = report; self.record = record
            if not same(summary, inputs.read(self.readback/(row['name']+'-summary.yaml'))):raise ValueError('Actual common v5 rule/summary changed')
            done.append(dict(name=row['name'], request_binding=report['request_binding'], assessment=summary)); self.check()
        if not same(inputs.read(self.readback/'summary.yaml'), dict(version=SOURCE_VERSION, cases=done, **common._claims())):
            raise ValueError('Complete actual common v5 matrix summary changed')
        self.check()

    def check(self):self.base.check()


def _geometry(ctx, pdk_source):
    import pya
    kl = pya.Layout(); kl.read(str(ctx.source/'parent.gds')); top = kl.cell(ctx.record['top_cell'])
    if kl.dbu != .001 or top is None or kl.cell(CELL) is not None:raise ValueError('Unmodified common v5 parent/grid required')
    shapes = []
    for (layer, datatype), region in sorted(layout._observed(kl, top, pya.Trans())[0].items()):
        for poly in region.merged().each():shapes.append(access._shape(f'old_{layer}_{datatype}_{len(shapes)}', f'gds:{layer}:{datatype}', pya.Region(poly), .001))
    ancestor = ctx.batch.admission[0]
    driver = ctx.batch.inputs.read(Path(ancestor['source_driver_root'])/'driver.json')
    occurrence = next(o for o in ancestor['occurrences'] if o['component_id'] == 'control_driver_ch_00')
    shift = occurrence['translation_um']
    if [layout._units(v, .001) for v in shift] != occurrence['translation_dbu']:raise ValueError('Exact driver occurrence transform changed')
    terminals = []
    for i, ids in enumerate(PIN_IDS):
        rows = [p for p in driver['terminals'] if p['id'] in ids]
        if len(rows) != len(ids) or {p['id'] for p in rows} != set(ids):raise ValueError('Exact original driver pin roster required')
        polygons = []; nets = []
        for pin in rows:
            if pin['terminal'] != ('VDD' if i == 2 else 'A'):raise ValueError('Original driver pin role changed')
            for index, poly in enumerate(pin['polygons']):
                if poly['layer'] != 'Metal1':raise ValueError('Original source Metal1 required')
                shape = common.selector._shift_shape(dict(poly, id=pin['id']+str(index), layer_id='gds:8:0'), shift)
                shape['layer'] = 'Metal1'; polygons.append(shape)
                support = access.access.full_polygon_support(access._poly(shape, .001), ctx.original['native_regions'], symbol='metal1_con')
                if support['status'] != 'FULL_POLYGON_SINGLE_NATIVE_NET' or len(support['net_ids']) != 1:raise ValueError('Actual full transformed driver pin support unavailable')
                nets += support['net_ids']
        if not nets or len(set(nets)) != 1:raise ValueError('Each whole pin union must have one actual saved support')
        terminals.append(dict(key=KEYS[i], pin_ids=list(ids), terminal='VDD' if i == 2 else 'A', polygons=polygons, native_net_id=nets[0]))
    return kl, top, shapes, terminals, access.rules(pdk_source), deepcopy(ctx.record['bounds_um'])


def _flatten(kl,top):
    import pya
    shapes=[]
    for (l,d),region in sorted(layout._observed(kl,top,pya.Trans())[0].items()):
        for poly in region.merged().each():shapes.append(access._shape(f'retained_{l}_{d}_{len(shapes)}',f'gds:{l}:{d}',pya.Region(poly),.001))
    return shapes


def _reroute_geometry(ctx,pdk_source):
    import pya
    kl,top,_,terminals,rule,bounds=_geometry(ctx,pdk_source)
    source=ctx.base.record
    if (source['artifact_id']!=ctx.record['baseline_request_binding']['geometry_artifact_id']
        or source['source_binding']!=ctx.record['source_binding'] or ctx.base.source!=Path(ctx.record['source_root'])):
        raise ValueError('Exact admitted SEL22 source ancestry required')
    owned=remove_owned_sel_wire(kl,top,source);shapes=_flatten(kl,top)
    old_wire=_masks(owned['removed'])[(10,0)];remainder=layout._observed(kl,top,pya.Trans())[0].get((10,0),pya.Region())
    exclusive=(old_wire-remainder).merged()
    if exclusive.is_empty():raise ValueError('Owned SEL wire has no exclusive material to replace')
    driver=deepcopy(source['endpoints'][0]);phase_face=deepcopy(owned['retained'][2])
    endpoints=[driver,dict(id='pc_ch_00.SEL',shape=phase_face,anchor_um=deepcopy(source['plan']['landing']['center_um']))]
    for endpoint in endpoints:
        endpoint['native_net_id']=common.selector._support(endpoint['shape'],ctx.original['native_regions'],.001)['net_ids'][0]
    nets={e['native_net_id'] for e in endpoints}
    if len(nets)!=1:raise ValueError('Current24deve SEL endpoints must already share actual support')
    for shape in owned['removed']:
        if common.selector._support(shape,ctx.original['native_regions'],.001)['net_ids']!=[endpoints[0]['native_net_id']]:
            raise ValueError('Removed wire differs from exact original SEL native support')
    body={t['net_id'] for d in ctx.original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    if nets&body:raise ValueError('No body net may be the relocated selector')
    proposal=plan_rerouted(terminals,shapes,ctx.original['native_regions'],endpoints,rule=rule,dbu=.001,bounds=bounds,cancelled=ctx.batch.cancelled)
    evidence=dict(source_root=str(ctx.base.source),source_artifact_id=source['artifact_id'],source_version=source['version'],
        generated_cell=common.selector.SEL_CELL,**owned,endpoints=endpoints,
        removed_exclusive_metal2=common.selector.complement._polygons(exclusive,.001),
        substitution_scope='Only proven exclusive generated SEL M2 material replaced; every retained original mask and native partition still required')
    return kl,top,terminals,rule,bounds,proposal,evidence


def _put_access(kl,top,shapes):
    import pya
    if kl.cell(CELL) is not None:raise ValueError('Access cell already exists')
    cell=kl.create_cell(CELL)
    for (l,d),region in _masks(shapes).items():cell.shapes(kl.layer(l,d)).insert(region)
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))


def _same_hierarchy(expected,current):
    """Every direct mask/text and exact occurrence; no flattened subtraction."""
    import pya
    from collections import Counter
    a={c.name:c for c in expected.each_cell()};b={c.name:c for c in current.each_cell()}
    if expected.dbu!=current.dbu or set(a)!=set(b):raise ValueError('Reroute hierarchy/grid differs')
    def direct(kl,cell):
        masks={};labels=Counter()
        for i in kl.layer_indices():
            info=kl.get_info(i);r=pya.Region(cell.shapes(i))
            if not r.is_empty():masks[(info.layer,info.datatype)]=r
            for s in cell.shapes(i).each():
                if s.is_text():labels[(info.layer,info.datatype,s.text.string,str(s.text.trans))]+=1
        instances=Counter((kl.cell(j.cell_index).name,str(j.cplx_trans),j.na,j.nb,j.a.x,j.a.y,j.b.x,j.b.y) for j in cell.each_inst())
        return (masks,labels),instances
    for name in a:
        x,xi=direct(expected,a[name]);y,yi=direct(current,b[name]);layout._equal(x,y)
        if xi!=yi:raise ValueError('Reroute original occurrence changed')


def _reroute_installed(proposal,rule,control):
    return installed(proposal,rule,control)+deepcopy(proposal['replacement_wire']['installed'])


def _reroute_captured_text(ctx,root):
    """Use this operation's captured project/circuit, never a second disk state."""
    result={}
    for name in ('project.json','intended-parent.cir'):
        path=access._Inputs.plain(Path(root)/name)
        if path not in ctx.batch.inputs.files:
            raise ValueError('Reroute project/circuit must already be captured')
        payload=ctx.batch.inputs.files[path]
        if not isinstance(payload,bytes):raise ValueError('Exact captured reroute bytes required')
        result[name]=payload
    return result


def _generate_reroute(ctx,out,pdk_source,artifact_id,control):
    import pya
    identifier(artifact_id,'rerouted input access artifact');_control(control)
    if artifact_id in (ctx.record['artifact_id'],ctx.base.record['artifact_id']):raise ValueError('Fresh reroute artifact identity required')
    kl,top,terminals,rule,bounds,proposal,evidence=_reroute_geometry(ctx,pdk_source)
    record=dict(schema=SCHEMA,version=REROUTE_VERSION,artifact_id=artifact_id,scope=REROUTE_SCOPE,control=control,
        source_root=str(ctx.source),source_cases=deepcopy(ctx.rows),source_readback=str(ctx.readback),source_rule_result=str(ctx.rules_path),
        source_route_version=SOURCE_VERSION,source_binding=deepcopy(ctx.record['source_binding']),baseline_request_binding=deepcopy(ctx.original['request_binding']),
        top_cell=top.name,dbu_um=.001,terminals=terminals,rules=rule,bounds_um=bounds,plan=proposal,sel_reroute=evidence,
        native_extraction='not_run',process_rules='not_run',status='blocked',**_claims(REROUTE_VERSION))
    ctx.check();source_text=_reroute_captured_text(ctx,ctx.source)
    common._intent(source_text['intended-parent.cir']);out.mkdir(parents=True,exist_ok=False)
    for name,payload in source_text.items():(out/name).write_bytes(payload)
    if proposal['status']=='proposed':
        record['installed']=_reroute_installed(proposal,rule,control);_put_access(kl,top,record['installed'])
        kl.write(str(out/'parent.gds'));reopened=pya.Layout();reopened.read(str(out/'parent.gds'));_same_hierarchy(kl,reopened)
        record['status']='generated_finite_input_supply_access'
    ctx.check();yaml_io.write_yaml(out/'input-access.yaml',record,max_bytes=layout.LIMIT);return record


def _verify_reroute(root,record,ctx,pdk_source):
    import pya
    kl,top,terminals,rule,bounds,proposal,evidence=_reroute_geometry(ctx,pdk_source)
    if proposal['status']!='proposed':raise ValueError('Current reserved-input SEL reroute blocked')
    expected=dict(terminals=terminals,rules=rule,bounds_um=bounds,plan=proposal,sel_reroute=evidence,
        installed=_reroute_installed(proposal,rule,record['control']),source_binding=ctx.record['source_binding'],
        baseline_request_binding=ctx.original['request_binding'],top_cell=top.name)
    if any(not same(record[k],v) for k,v in expected.items()):raise ValueError('Exact reroute masks/ownership/source changed')
    if record['artifact_id'] in (ctx.record['artifact_id'],ctx.base.record['artifact_id']):raise ValueError('Fresh reroute identity required')
    _put_access(kl,top,expected['installed']);current=pya.Layout();current.read(str(root/'parent.gds'));_same_hierarchy(kl,current)
    source_text=_reroute_captured_text(ctx,ctx.source);current_text=_reroute_captured_text(ctx,root)
    if current_text!=source_text:raise ValueError('Original project/circuit/eight ports changed')
    common._intent(current_text['intended-parent.cir']);ctx.check();return record


def _record(root):
    record = parent._yaml(Path(root)/'input-access.yaml'); identifier(record['artifact_id'], 'driver input access artifact'); _control(record['control'])
    version=_version(record.get('version'))
    if (record.get('schema') != SCHEMA or record.get('scope') != _scope(version)
            or record.get('source_route_version') != SOURCE_VERSION
            or record.get('status') != 'generated_finite_input_supply_access' or record.get('dbu_um') != .001
            or record.get('native_extraction') != 'not_run' or record.get('process_rules') != 'not_run'
            or any(not same(record.get(k), v) for k,v in _claims(version).items())):raise ValueError('Exact finite input/supply source contract required')
    if (version==REROUTE_VERSION)!=('sel_reroute' in record):raise ValueError('Version-bound relocation evidence required')
    return record


def _generate(ctx, out, pdk_source, artifact_id, control, *, recipe_version=VERSION):
    import pya
    if _version(recipe_version)==REROUTE_VERSION:return _generate_reroute(ctx,out,pdk_source,artifact_id,control)
    identifier(artifact_id, 'driver input access artifact'); _control(control)
    kl, top, shapes, terminals, rule, bounds = _geometry(ctx, pdk_source)
    proposal = plan(terminals, shapes, ctx.original['native_regions'], rule=rule, dbu=.001, bounds=bounds)
    record = dict(schema=SCHEMA, version=VERSION, artifact_id=artifact_id, scope=SCOPE, control=control,
        source_root=str(ctx.source), source_cases=deepcopy(ctx.rows), source_readback=str(ctx.readback), source_rule_result=str(ctx.rules_path),
        source_route_version=SOURCE_VERSION, source_binding=deepcopy(ctx.record['source_binding']), baseline_request_binding=deepcopy(ctx.original['request_binding']),
        top_cell=top.name, dbu_um=.001, terminals=terminals, rules=rule, bounds_um=bounds, plan=proposal,
        native_extraction='not_run', process_rules='not_run', status='blocked', **_claims())
    ctx.check(); out.mkdir(parents=True, exist_ok=False)
    for name in ('project.json','intended-parent.cir'):(out/name).write_bytes((ctx.source/name).read_bytes())
    common._intent((out/'intended-parent.cir').read_bytes())
    if proposal['status'] == 'proposed':
        additions = installed(proposal, rule, control); record['installed'] = additions
        cell = kl.create_cell(CELL)
        for shape in additions:
            _, layer, datatype = shape['layer_id'].split(':'); cell.shapes(kl.layer(int(layer), int(datatype))).insert(access._region(shape, .001))
        top.insert(pya.CellInstArray(cell.cell_index(), pya.Trans())); kl.write(str(out/'parent.gds'))
        before = pya.Layout(); before.read(str(ctx.source/'parent.gds'))
        after = pya.Layout(); after.read(str(out/'parent.gds'))
        common.selector._preserved(before, after, top.name, additions, owned_cell=CELL)
        record['status'] = 'generated_finite_input_supply_access'
    ctx.check(); yaml_io.write_yaml(out/'input-access.yaml', record, max_bytes=layout.LIMIT); return record


def _verify(root, ctx, pdk_source):
    import pya
    root = access._Inputs.plain(root); ctx.batch.inputs.tree(root); ctx.check(); record = _record(root)
    if (access._Inputs.plain(record['source_root']) != ctx.source or not same(record['source_cases'], ctx.rows)
            or access._Inputs.plain(record['source_readback']) != ctx.readback or access._Inputs.plain(record['source_rule_result']) != ctx.rules_path):
        raise ValueError('Exact positive common v5 ancestry required')
    if record['version']==REROUTE_VERSION:return _verify_reroute(root,record,ctx,pdk_source)
    kl, top, shapes, terminals, rule, bounds = _geometry(ctx, pdk_source)
    proposal = plan(terminals, shapes, ctx.original['native_regions'], rule=rule, dbu=.001, bounds=bounds)
    if proposal['status'] != 'proposed':raise ValueError('Current finite input/supply plan blocked')
    expected = dict(terminals=terminals, rules=rule, bounds_um=bounds, plan=proposal, installed=installed(proposal,rule,record['control']),
        source_binding=ctx.record['source_binding'], baseline_request_binding=ctx.original['request_binding'], top_cell=top.name)
    if any(not same(record[k], v) for k,v in expected.items()):raise ValueError('Exact current finite access plan/source changed')
    current = pya.Layout(); current.read(str(root/'parent.gds'))
    if current.dbu != .001:raise ValueError('Current finite access DBU changed')
    common.selector._preserved(kl, current, top.name, expected['installed'], owned_cell=CELL)
    for name in ('project.json','intended-parent.cir'):
        if (root/name).read_bytes() != (ctx.source/name).read_bytes():raise ValueError('Original project/circuit/eight ports changed')
    common._intent((root/'intended-parent.cir').read_bytes()); ctx.check(); return record


def _rows(cases, *, new):
    if not isinstance(cases,list) or len(cases) != 4:raise ValueError('Four independent input/supply cases required')
    result=[]; paths=[]; artifacts=set()
    for row,name,control in zip(cases,NAMES,CONTROLS,strict=True):
        if set(row) != {'name','control','source','native','artifact_id'} or row['name'] != name or row['control'] != control:raise ValueError('Exact ordered positive/three omissions required')
        identifier(row['artifact_id'],'input access artifact')
        if row['artifact_id'] in artifacts:raise ValueError('Separate access artifacts required')
        artifacts.add(row['artifact_id']); value=deepcopy(row)
        for key in ('source','native'):
            path=access._output_path(row[key]) if new else access._Inputs.plain(row[key])
            if new and path.exists():raise FileExistsError('Prior source/native case immutable')
            if any(path==p or path.is_relative_to(p) or p.is_relative_to(path) for p in paths):raise ValueError('Disjoint case directories required')
            paths.append(path); value[key]=str(path)
        result.append(value)
    return result


def _native_context(record):
    version=_version(record['version'])
    return dict(mode='component_local_with_parent_obligations',parent_obligations=deepcopy(parent.OBLIGATIONS),scope=_scope(version),
        baseline_request_binding=deepcopy(record['baseline_request_binding']),source_route_version=version,control=record['control'],
        expected_device_count=56,intended_circuit_changed=False,circuit_lowering_status=common.LOWERING,port_mapping=deepcopy(common.PORT_MAPPING))


def prepare_cases(source, *, cases, readback, selected_rule_result, pdk_source, profile, access_cases, receipt_path, cancelled=None, recipe_version=VERSION):
    """Generate/reopen four current source cases and native plans; never dispatch."""
    _version(recipe_version);rows=_rows(access_cases,new=True); receipt=access._output_path(receipt_path)
    paths=[Path(r[k]) for r in rows for k in ('source','native')]
    if receipt.exists():raise FileExistsError('Prior preparation receipt immutable')
    if any(receipt==p or receipt.is_relative_to(p) or p.is_relative_to(receipt) for p in paths):raise ValueError('Receipt overlaps case')
    ctx=_Context(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,outputs=[receipt,*paths],cancelled=cancelled)
    if not same(profile,ctx.profile):raise ValueError('Exact original complete native profile required')
    done=[]; seen={k:set() for k in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            ctx.check(); root=Path(row['source']); record=_generate(ctx,root,pdk_source,row['artifact_id'],row['control'],recipe_version=recipe_version)
            ctx.batch.inputs.tree(root); ctx.check()
            if record['status']!='generated_finite_input_supply_access':raise ValueError('Finite input/supply sites blocked; exact proposal retained')
            record=_verify(root,ctx,pdk_source)
            request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=record['top_cell'],profile=ctx.profile,
                destination=row['native'],source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='ch_00',
                required_families=FAMILIES,context=_native_context(record))
            prepared=extraction_backend.prepare(request,row['native'],profile=ctx.profile);ctx.batch.inputs.native(row['native']);ctx.check()
            if not same(prepared,ctx.batch.inputs.read(Path(row['native'])/'extraction-plan.yaml')):raise ValueError('Frozen access native plan changed')
            access._request_identity(request,seen);done.append(row)
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note(str(changed))
            else:error=changed
        access._batch_receipt(receipt,'prepare_driver_input_supply_access',done,error,inputs=ctx.batch.inputs);raise error
    ctx.check();access._batch_receipt(receipt,'prepare_driver_input_supply_access',done,inputs=ctx.batch.inputs);return done


def _retained_native_reference(original,substitution):
    """Exact native-query subtraction only at proven exclusive old M2 material.

    The file reader recomputes substitution against retained source cells. All
    other symbols/rows remain byte-for-byte data; every old net must survive.
    """
    import pya
    removed=pya.Region()
    for polygon in substitution['removed_exclusive_metal2']:removed+=access._region(polygon,.001)
    if removed.is_empty():raise ValueError('Nonempty explicit substituted material required')
    wanted={e['native_net_id'] for e in substitution['endpoints']}
    if len(wanted)!=1:raise ValueError('Exactly one pre-existing SEL native partition required')
    result=deepcopy(original);rows=[];covered=pya.Region();budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
    for row in original['native_regions']:
        if row['native_layer_symbol']!='metal2_con':rows.append(deepcopy(row));continue
        whole=pya.Region()
        for value in row['polygons']:
            polygon=pya.Polygon([pya.Point(*xy) for xy in database._ring(value['outer_dbu'])])
            for hole in value['holes_dbu']:polygon.insert_hole([pya.Point(*xy) for xy in database._ring(hole)])
            whole.insert(polygon)
        overlap=whole&removed
        if overlap.is_empty():rows.append(deepcopy(row));continue
        if not overlap.is_empty() and row['net_id'] not in wanted:raise ValueError('Substitution overlaps foreign native material')
        covered+=overlap
        remaining=(whole-removed).merged()
        if not remaining.is_empty():rows.append(dict(deepcopy(row),polygons=database._region_polygons(remaining,budget)))
    if not (removed-covered).is_empty():raise ValueError('Substituted material lacks complete original native support')
    if {r['net_id'] for r in rows}!={r['net_id'] for r in original['native_regions']}:raise ValueError('Substitution erased an original native partition')
    result['native_regions']=rows;return result


def assess(record, original, saved, regions, *, unavailable=()):
    """Full finite conductor, unchanged56-device graph and causal cut oracle."""
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    version=_version(record.get('version',VERSION));omit=_control(record['control'])
    if record['dbu_um'] != .001 or original['saved_inventory']['dbu_um'] != .001 or saved['dbu_um'] != .001:raise ValueError('Exact parent grids required')
    expected=(_reroute_installed if version==REROUTE_VERSION else installed)(record['plan'],record['rules'],record['control'])
    if not same(record['installed'],expected):raise ValueError('Exact independent omission geometry required')
    if any(not same(record.get(k),v) for k,v in _claims(version).items()):raise ValueError('No circuit/body/supply/RF promotion admitted')
    symbols={r['native_layer_symbol'] for r in original['native_regions']+regions}
    if not symbols<=CONDUCTIVE_SYMBOLS:raise ValueError('Unknown finite conductor symbol')
    reference=_retained_native_reference(original,record['sel_reroute']) if version==REROUTE_VERSION else original
    mapping=parent._map_conductors(reference['native_regions'],regions,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    diagnostics=deepcopy(mapping['diagnostics'])
    try:primitives=parent._primitive_correspondence({'parent':{'devices':original['saved_inventory']['devices'],'net_map':mapping['net_map']}},saved)
    except (ValueError,KeyError,TypeError) as error:
        primitives=dict(groups=[],diagnostics=[dict(code='PRIMITIVE_CORRESPONDENCE_INVALID',detail=str(error))],nonbody_graph_and_parameters_preserved=False)
    diagnostics+=deepcopy(primitives['diagnostics']); body=access._body_partition(primitives,mapping['net_map']);diagnostics+=body
    if len(saved['devices'])!=56 or len(original['saved_inventory']['devices'])!=56:diagnostics.append(dict(code='EXACT_56_DEVICE_ROSTER_REQUIRED'))
    if unavailable:diagnostics.append(dict(code='NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'))
    all_old=set(mapping['net_map'].values()); seen=set(); landings=[]
    for i,landing in enumerate(record['plan']['landings']):
        original_support=access.access.full_polygon_support(access._poly(landing['source_island'],.001),original['native_regions'],symbol='metal1_con')
        old=original_support['net_ids'][0] if original_support['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and len(original_support['net_ids'])==1 else None
        if not same(original_support,landing['source_native_support']):diagnostics.append(dict(code='ORIGINAL_SOURCE_SUPPORT_CHANGED',key=landing['key']))
        lower=mapping['net_map'].get(old)
        lower_face=access.access.full_polygon_support(access._poly(access._plain('lower','Metal1',landing['proposal']['metal1']),.001),regions,symbol='metal1_con')
        upper=access.access.full_polygon_support(access._poly(access._plain('upper','Metal2',landing['proposal']['metal2']),.001),regions,symbol='metal2_con')
        target=upper['net_ids'][0] if upper['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and len(upper['net_ids'])==1 else None
        correct=lower is not None and lower_face['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and lower_face['net_ids']==[lower] and target is not None
        correct=correct and (target not in all_old if i==omit else target==lower)
        if not correct:diagnostics.append(dict(code='FINITE_INPUT_SUPPLY_ACCESS_RELATION_FAILED',key=landing['key']))
        if target is not None and target in seen:diagnostics.append(dict(code='INDEPENDENT_ACCESS_LANDINGS_MERGED'))
        if target is not None:seen.add(target)
        landings.append(dict(key=landing['key'],pin_ids=deepcopy(landing['pin_ids']),old_net=old,current_lower_net=lower,lower_support=lower_face,
            upper_support=upper,missing_via1=i==omit,relation=parent._relation(lower,target),expected_relation_observed=correct))
    replacement=[]
    if version==REROUTE_VERSION:
        old=record['plan']['source_selector_net'];target=mapping['net_map'].get(old)
        if {e['native_net_id'] for e in record['sel_reroute']['endpoints']}!={old}:raise ValueError('Replacement endpoint native partition changed')
        for shape in record['plan']['replacement_wire']['installed']:
            support=access.access.full_polygon_support(access._poly(shape,.001),regions,symbol='metal2_con')
            replacement.append(dict(shape_id=shape['id'],support=support))
            if target is None or support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=[target]:
                diagnostics.append(dict(code='REPLACEMENT_SEL_WIRE_FULL_SUPPORT_FAILED',shape_id=shape['id']))
        if not replacement:diagnostics.append(dict(code='REPLACEMENT_SEL_WIRE_ABSENT'))
    result=dict(schema='metahz.rfic-driver-input-supply-access-assessment/1',version=version,control=record['control'],device_count=len(saved['devices']),
        original_conductor_support=mapping,primitive_correspondence=primitives,landings=landings,diagnostics=diagnostics,
        expected_topology_observed=not diagnostics,all_original_native_partitions_preserved=not unavailable and not mapping['diagnostics'] and not primitives['diagnostics'] and not body
            and len(saved['devices'])==len(original['saved_inventory']['devices'])==56,
        scope=_scope(version),**_claims(version))
    if version==REROUTE_VERSION:
        result['substituted_material']=deepcopy(record['sel_reroute']['removed_exclusive_metal2'])
        result['replacement_wire_support']=replacement
        result['source_geometry_scope']='Retained full original conductors plus explicit old SEL wire substitution; old wire coordinates not claimed preserved'
    return result


def _inspect(native, source, record, ctx):
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_reconciliation, channel_observations
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    request=ctx.batch.inputs.read(native/'request.yaml');extraction_request.validate_staged(request,native)
    if (not same(request['context'],_native_context(record)) or request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='ch_00'
        or not same(request['source_binding'],record['source_binding']) or request['source_revision_id']!=record['source_binding']['design_revision_id']
        or request['profile_id']!=ctx.profile['profile_id'] or request['top_cell']!=record['top_cell'] or request['dbu_um']!=.001
        or request['required_families']!=FAMILIES or access._Inputs.plain(request['inputs']['layout']['source_path'])!=source/'parent.gds'
        or access._Inputs.plain(request['inputs']['intended']['source_path'])!=source/'intended-parent.cir'):raise ValueError('Exact finite input/supply source/request/control required')
    receipt=ctx.batch.inputs.read(native/'execution.yaml');tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY) or receipt.get('status')!='COLLECTED' or receipt.get('process_release')!='owned context closed'
        or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0 or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):raise ValueError('Actual stopped owned native receipt required')
    result=ctx.batch.inputs.read(native/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=native)
    if result['recognition']['status']!='complete' or result['reduction_map']!=[] or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'}:raise ValueError('Unreduced recognition-only result required')
    profile=extraction_reconciliation._admitted_profile(native,request)
    if not same(profile,ctx.profile):raise ValueError('Exact complete source profile changed')
    raw=ctx.batch.inputs.read(native/'native/raw-extraction.json')
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat saved observation required')
    bindings=database.source_layer_bindings(request,raw);db=pya.LayoutToNetlist();db.read_l2n(str(database._bounded(native/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(db,database_id=request['attempt_id']+'.saved_readback',top_cell=record['top_cell'],dbu_um=.001,
        source_bindings=bindings,rule_locators=database.connection_rule_locators(native/'native/deck'),families=profile['families'])
    symbols={r['native_layer_symbol'] for r in ctx.original['native_regions']}|{'metal1_con','metal2_con'}
    if not symbols<=CONDUCTIVE_SYMBOLS:raise ValueError('Unknown original conductor layer')
    regions,unavailable=channel_observations._regions(db,saved,bindings,symbols)
    assessment=assess(record,ctx.original,saved,regions,unavailable=unavailable)
    extraction_request.validate_staged(request,native);ctx.check()
    return dict(schema='metahz.rfic-driver-input-supply-access-observation/1',request_binding={k:request[k] for k in database.IDENTITY},
        source_root=str(source),source_database=str(native/'native/result.l2n'),saved_inventory=saved,native_regions=regions,unavailable_queries=unavailable,
        assessment=assessment,raw_saved_replay=database.compare(raw,saved),raw_diagnostics=deepcopy(raw.get('diagnostics',[])),
        normalized_diagnostics=deepcopy(result['diagnostics']),**_claims(record['version']))


def inspect_cases(access_cases, *, pdk_source, destination, selected_rule_result, cancelled=None):
    """Reopen actual completed native cases; no execution or portable admission."""
    rows=_rows(access_cases,new=False);out=access._output_path(destination)
    if out.exists():raise FileExistsError('Prior access readback immutable')
    first=_record(rows[0]['source'])
    ctx=_Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],selected_rule_result=first['source_rule_result'],
        pdk_source=pdk_source,outputs=[out],cancelled=cancelled)
    for row in rows:ctx.batch.inputs.tree(row['source']);ctx.batch.inputs.native(row['native'])
    ctx.batch.inputs.rules(selected_rule_result);access._safe_outputs(ctx.batch.inputs,[out]);ctx.check();out.mkdir(parents=True,exist_ok=False)
    done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            record=_verify(row['source'],ctx,pdk_source)
            if record['artifact_id']!=row['artifact_id'] or record['control']!=row['control'] or record['version']!=first['version']:raise ValueError('Actual input/supply case identity changed')
            native=Path(row['native']);access._request_identity(ctx.batch.inputs.read(native/'request.yaml'),seen)
            report=_inspect(native,Path(row['source']),record,ctx);summary=deepcopy(report['assessment'])
            if row['control'] is None:summary['selected_process_result']=parent._collect_rule_result(selected_rule_result,source_layout=Path(row['source'])/'parent.gds',
                top_cell=record['top_cell'],source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
            observation=out/(row['name']+'-native-observation.json');assessment=out/(row['name']+'-summary.yaml')
            observation.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');yaml_io.write_yaml(assessment,summary,max_bytes=layout.LIMIT)
            ctx.batch.inputs.add(observation);ctx.batch.inputs.add(assessment);ctx.check();done.append(dict(name=row['name'],request_binding=report['request_binding'],assessment=summary))
            if summary['expected_topology_observed'] is not True:raise ValueError('Actual finite input/supply assertion failed; record retained')
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note(str(changed))
            else:error=changed
        access._batch_receipt(out/'batch-receipt.yaml','inspect_driver_input_supply_access',done,error,inputs=ctx.batch.inputs);raise error
    ctx.check();result=dict(version=first['version'],cases=done,**_claims(first['version']));yaml_io.write_yaml(out/'summary.yaml',result,max_bytes=layout.LIMIT)
    access._batch_receipt(out/'batch-receipt.yaml','inspect_driver_input_supply_access',done,inputs=ctx.batch.inputs);return result
