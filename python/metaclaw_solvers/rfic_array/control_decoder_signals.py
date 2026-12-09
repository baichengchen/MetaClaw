"""Private, source-bound wiring of the three unchanged bit/enable cells.

Only three declared signal pairs are added to the qualified-scoped local rail
specimen. This is not parent placement, controller timing or RF qualification.
"""
from copy import deepcopy
from collections import Counter
import json
import math
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import control_decoder_rails as rails, control_decoder_rails_native as rail_native
from . import driver_output_access as metal, driver_selector_route as selector
from . import process_repair as repair, phase_control_complement as paths
from . import extraction_request, extraction_backend, extraction_profile

decoder=rails.decoder
VERSION='ihp-bit-enable-local-signal-wiring-v1'
WELL_SPACING_VERSION='ihp-bit-enable-well-spaced-local-signal-wiring-v2'
SCHEMA='metahz.rfic-decoder-local-signals/1'
CELL='metaclaw_decoder_signal_routes_v1'
PAIRS=(('BIT_N','INV_BIT.Y','AND_SEL_N.B'),('BIT','INV_BIT.A','AND_SEL.B'),('ENABLE','AND_SEL.A','AND_SEL_N.A'))
CONTROLS=('positive','bit_n_missing_via1','bit_n_wire_gap')
EXTERNAL={'BIT':'INV_BIT.A','ENABLE':'AND_SEL.A','SEL':'AND_SEL.X','SEL_N':'AND_SEL_N.X','VDD':'INV_BIT.VDD','VSS':'INV_BIT.VSS'}
SCOPE='Three local decoder signal unions and original rail/pin preservation only; parent placement, sequencing, timing, loaded voltage, body-domain and RF unqualified'


def _claims():
    return dict(native_status='NOT_EXECUTED',drc_status='NOT_EXECUTED',parent_transform=None,
        parent_adopted=False,external_supply_connected=False,body_domain_qualified=False,
        timing_qualified=False,physical_qualified=False,rf_qualified=False)


def _source_version(record):
    if record.get('version')==VERSION and 'source_decoder_version' not in record:return decoder.VERSION
    if record.get('version')==WELL_SPACING_VERSION and record.get('source_decoder_version')==decoder.WELL_SPACING_VERSION:return decoder.WELL_SPACING_VERSION
    raise ValueError('Exact signal/decoder source versions required')


def expected_partition(terminals,control):
    if control not in CONTROLS:raise ValueError('Exact decoder signal variant required')
    groups=[{p['id']} for p in terminals]
    joins=[tuple(p['id'] for p in terminals if p['terminal']==name) for name in ('VDD','VSS')]
    joins += [pair[1:] for pair in PAIRS if pair[0]!='BIT_N' or control=='positive']
    for keys in joins:
        selected=[g for g in groups if g.intersection(keys)]
        if set(keys)-set().union(*selected):raise ValueError('Declared original pin missing')
        groups=[g for g in groups if g not in selected]+[set().union(*selected)]
    return sorted(sorted(g) for g in groups)


def _source_shapes(layout):
    import pya
    top=layout.cell(decoder.TOP)
    if top is None or layout.dbu!=.001:raise ValueError('Exact original decoder top and source DBU required')
    masks,text=metal.layout._observed(layout,top,pya.Trans());fixed={};shapes=[]
    for key,region in sorted(masks.items()):
        fixed[key]=pya.Region()
        for polygon in region.each():fixed[key].insert(polygon)
        for polygon in fixed[key].merged().each():
            shapes.append(metal._shape('source_'+str(len(shapes)),f'gds:{key[0]}:{key[1]}',pya.Region(polygon),layout.dbu))
    return (fixed,text),shapes


def _landing_candidates(pin,escape,dbu):
    """Search source-grid positions, never snap an already accepted route.

    Finite original pin rectangles define the search domain. Grid-adjacent
    centers and legal overlap extrema are deterministic candidates; this is
    a bounded local search, not a completeness claim for arbitrary routing.
    """
    step=metal.layout.conversion_factor(escape['grid_um'],dbu)
    pad=metal.layout._units(escape['pad_width_um'],dbu)
    length=metal.layout._units(escape['metal2_length_um'],dbu)
    cut=metal.layout._units(escape['cut_width_um'],dbu)
    overlap=metal.layout._units(escape['raw_values_um']['M1_a'],dbu)
    if any(v%(2*step) for v in (pad,length,cut)):raise ValueError('Landing edges must lie on source grid')
    seen=set()
    for index,polygon in enumerate(pin['polygons_um']):
        xy=[[metal.layout._units(v,dbu) for v in p] for p in polygon]
        lo=[min(p[i] for p in xy) for i in (0,1)];hi=[max(p[i] for p in xy) for i in (0,1)]
        if set(map(tuple,xy))!={(lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1])}:raise ValueError('Actual rectangular LEF pin face required')
        axes=[]
        for i in (0,1):
            low=-(-(lo[i]-pad//2+overlap)//step)*step;high=(hi[i]+pad//2-overlap)//step*step
            center=(lo[i]+hi[i])/2
            values={low,high,math.floor(center/step)*step,math.ceil(center/step)*step}
            # Real cell masks can make the overlap extrema illegal while the
            # centered M2 pad obstructs an adjacent signal. Also try the exact
            # source-grid boundaries at which the entire M1 pad fits inside
            # the original finite pin. Empty inset intervals add no position.
            inset_low=-(-(lo[i]+pad//2)//step)*step
            inset_high=(hi[i]-pad//2)//step*step
            if inset_low<=inset_high:values.update((inset_low,inset_high))
            axes.append(sorted(values,key=lambda v:(abs(v-center),v)))
        for x in axes[0]:
            for y in axes[1]:
                if (x,y) in seen:continue
                seen.add((x,y))
                if not lo[0]-pad//2+overlap<=x<=hi[0]+pad//2-overlap or not lo[1]-pad//2+overlap<=y<=hi[1]+pad//2-overlap:continue
                def box(w,h):return [[round(a*dbu,12),round(b*dbu,12)] for a,b in ((x-w//2,y-h//2),(x+w//2,y-h//2),(x+w//2,y+h//2),(x-w//2,y+h//2))]
                yield dict(center_um=[round(x*dbu,12),round(y*dbu,12)],source_pin_polygon_index=index,
                    metal1=box(pad,pad),via1=box(cut,cut),metal2=box(pad,length))


def _partition(shapes,pins,dbu,rule):
    """Independent full-polygon M1/Via1/M2 connected-component oracle."""
    import pya
    lids=(rule['lower']['masks']['metal1_drw'],rule['upper']['source_masks']['metal2_drw'])
    islands=[];by_layer={}
    for lid in lids:
        union=pya.Region()
        for s in shapes:
            if s['layer_id']==lid:union+=metal._region(s,dbu)
        by_layer[lid]=[]
        for p in union.merged().each():by_layer[lid].append(len(islands));islands.append(pya.Region(p))
    parent=list(range(len(islands)))
    def find(i):
        while parent[i]!=i:i=parent[i]
        return i
    for s in shapes:
        if s['layer_id']!=rule['lower']['masks']['via1_drw']:continue
        face=metal._region(s,dbu);matches=[]
        for lid in lids:
            found=[i for i in by_layer[lid] if not face.is_empty() and (face-islands[i]).is_empty()]
            if len(found)!=1:raise ValueError('Whole Via1 lacks exactly one conductor on each side')
            matches.append(found[0])
        parent[find(matches[0])]=find(matches[1])
    groups={}
    for pin in pins:
        face=rails._pin(pin,dbu,pya);found=[i for i in by_layer[lids[0]] if not face.is_empty() and (face-islands[i]).is_empty()]
        if len(found)!=1:raise ValueError('Whole original pin has no unique M1 island')
        groups.setdefault(find(found[0]),[]).append(pin['id'])
    return sorted(sorted(g) for g in groups.values())


def _wire_candidates(anchors,groups,forbidden,*,rule,dbu,bounds,endpoints):
    """Both endpoint traversal orders, each retaining the full rule screen.

    The shared shortest-path planner has a deterministic equal-length elbow
    tie-break. A locally valid first elbow may obstruct a later signal landing.
    Reversing traversal is a distinct geometric candidate, not relaxed spacing
    or a changed source pin. The caller backtracks across the complete circuit.
    """
    seen=set()
    for order in ((0,1),(1,0)):
        selected=[anchors[i] for i in order]
        wire=selector._wire_plan(selected,[groups[i] for i in order],forbidden,rule=rule,dbu=dbu,bounds=bounds,wire_gap=False,
            nets=[endpoints[i] for i in order],supports=[dict(status='SOURCE_GEOMETRY_ONLY') for _ in order],allowed=set(),allowed_cuts=set())
        points=tuple(tuple(p) for p in wire.get('route',{}).get('centerline_um',[]))
        key=(wire['status'],wire.get('reason'),min(points,tuple(reversed(points))))
        if key in seen:continue
        seen.add(key)
        yield dict(wire,routing_endpoint_order=[endpoints[i] for i in order])


def _future_landing_blocker(pending,pins,shapes,*,rule,dbu,bounds,cancelled=None):
    """Reject a partial route that already excludes every future pin landing.

    This is a necessary condition only, never a landing reservation/admission.
    Subsequent search still checks both complete landings and the actual wire.
    New routes only add foreign geometry, so a lost landing cannot be recovered
    by deeper recursion. Check it before spending the finite search budget.
    """
    import pya
    for terminal_id in pending:
        rails._cancel(cancelled)
        face=rails._pin(pins[terminal_id],dbu,pya)
        sources=[s for s in shapes if s['layer_id']==rule['lower']['masks']['metal1_drw'] and (face-metal._region(s,dbu)).is_empty()]
        if len(sources)!=1:raise ValueError('One complete original signal island required')
        diagnostics=[]
        for proposal in _landing_candidates(pins[terminal_id],rule['escape'],dbu):
            rails._cancel(cancelled)
            errors=metal._screen(proposal,sources[0],shapes,rule=rule,dbu=dbu,bounds=bounds)
            if not errors:break
            diagnostics.append(dict(center_um=proposal['center_um'],errors=errors))
        else:
            return dict(terminal_id=terminal_id,diagnostics=diagnostics)
    return None


def plan(layout,record,rule,*,control='positive',cancelled=None):
    """Additive source plan with deterministic causal controls, no native solve."""
    import pya
    rails._cancel(cancelled);rail_native._oracle(record)
    if record['rail_plan']['variant']!='positive' or control not in CONTROLS:raise ValueError('Positive original rails and explicit signal variant required')
    original,shapes=_source_shapes(layout);dbu=layout.dbu;rule=deepcopy(rule)
    source_box=layout.cell(decoder.TOP).bbox();bounds=[round(v*dbu,12) for v in (source_box.left,source_box.bottom,source_box.right,source_box.top)]
    source_version=rails._source_version(record)
    if source_version==decoder.VERSION:
        if max(source_box.width(),source_box.height())*dbu>=rule['lower']['values']['M1_f_w']:
            return dict(status='blocked',reason='SOURCE_EXCEEDS_REVIEWED_NARROW_M1_ENVELOPE',scope=SCOPE)
        envelope=dict(rule='M1.f',bounds_um=bounds,threshold_um=rule['lower']['values']['M1_f_w'])
    else:
        try:envelope=rails._narrow_envelope(source_box,rule['lower'],dbu,source_decoder_version=source_version)
        except ValueError:return dict(status='blocked',reason='SOURCE_EXCEEDS_REVIEWED_NARROW_M1_ENVELOPE',scope=SCOPE)
    # Every new M1 landing remains inside this small original footprint.
    # Therefore the vendor >10um-width M1.f prerequisite cannot occur. Keep
    # M1.e everywhere (conservative for its projected-length predicate).
    rule['lower']['clearance_um']=max(rule['lower']['values']['M1_b'],rule['lower']['values']['M1_e'])
    rule['lower']['wide_line_exclusion']=envelope
    initial=_partition(shapes,record['terminals'],dbu,rule)
    if initial!=rail_native._expected_partition(record):raise ValueError('Original rail/source pin partition changed')
    pins={p['id']:p for p in record['terminals']};rejected=[];attempts=0
    def search(index,active,rows):
        nonlocal attempts
        rails._cancel(cancelled)
        if index==len(PAIRS):return rows
        name,left,right=PAIRS[index];sources=[]
        for key in (left,right):
            face=rails._pin(pins[key],dbu,pya)
            found=[s for s in active if s['layer_id']==rule['lower']['masks']['metal1_drw'] and (face-metal._region(s,dbu)).is_empty()]
            if len(found)!=1:raise ValueError('One complete original signal island required')
            sources.append(found[0])
        for a in _landing_candidates(pins[left],rule['escape'],dbu):
            if metal._screen(a,sources[0],active,rule=rule,dbu=dbu,bounds=bounds):continue
            lower=rule['lower']['masks'];upper=rule['upper']['source_masks']
            def additions(proposal,prefix):return [metal._plain(prefix+'_'+kind,lid,proposal[kind]) for kind,lid in (('metal1',lower['metal1_drw']),('via1',lower['via1_drw']),('metal2',upper['metal2_drw']))]
            added_a=additions(a,name+'_left')
            for b in _landing_candidates(pins[right],rule['escape'],dbu):
                rails._cancel(cancelled);attempts+=1
                if attempts>2048:return None
                if metal._screen(b,sources[1],active+added_a,rule=rule,dbu=dbu,bounds=bounds):continue
                added_b=additions(b,name+'_right');groups=[metal._region(added_a[-1],dbu),metal._region(added_b[-1],dbu)]
                forbidden=repair.metal2_route_obstacles([(s,metal._region(s,dbu)) for s in active],allowed_shape_ids=set(),allowed_via_ids=set(),rules=rule['upper'],dbu=dbu)
                for wire in _wire_candidates([a['center_um'],b['center_um']],groups,forbidden,rule=rule['upper'],dbu=dbu,bounds=bounds,endpoints=[left,right]):
                    rails._cancel(cancelled)
                    if wire['status']!='proposed':
                        rejected.append(dict(pair=name,reason=wire['reason'],diagnostics=deepcopy(wire.get('diagnostics',[]))));continue
                    wires=[dict(s,id=name+'_'+s['id']) for s in wire['installed']]
                    added=[dict(s,ownership='decoder_signal_partition_pending') for s in added_a+added_b+wires]
                    pending=[key for pair in PAIRS[index+1:] for key in pair[1:]]
                    blocked=_future_landing_blocker(pending,pins,active+added,rule=rule,dbu=dbu,bounds=bounds,cancelled=cancelled)
                    if blocked is not None:
                        rejected.append(dict(pair=name,reason='FUTURE_SIGNAL_PIN_HAS_NO_LEGAL_LANDING',**blocked));continue
                    row=dict(name=name,endpoints=[left,right],landings=[a,b],wire=wire,installed=added)
                    answer=search(index+1,active+added,rows+[row])
                    if answer is not None:return answer
                    rejected.append(dict(pair=name,reason='DOWNSTREAM_SIGNAL_NO_LEGAL_COMPLETION',next_pair=PAIRS[index+1][0] if index+1<len(PAIRS) else None,
                        routing_endpoint_order=wire['routing_endpoint_order']))
        return None
    rows=search(0,shapes,[])
    if rows is None:return dict(status='blocked',reason='DECODER_SIGNAL_ROUTE_SEARCH_BOUND' if attempts>2048 else 'NO_SOURCE_SCREENED_DECODER_SIGNAL_PATH',attempts=attempts,rejected=rejected,scope=SCOPE)
    installed=[deepcopy(s) for row in rows for s in row['installed']]
    if control=='bit_n_missing_via1':installed=[s for s in installed if s['id']!='BIT_N_right_via1']
    if control=='bit_n_wire_gap':
        gap=metal._region(dict(rows[0]['wire']['gap'],layer_id=rule['upper']['source_masks']['metal2_drw']),dbu)
        revised=[]
        for s in installed:
            if s['id'].startswith('BIT_N_sel_n_wire_'):
                for i,p in enumerate(paths._polygons(metal._region(s,dbu)-gap,dbu)):revised.append(dict(p,id=s['id']+'_part_'+str(i),layer_id=s['layer_id'],ownership=s['ownership']))
            else:revised.append(s)
        installed=revised
    for s in installed:metal.database.source_polygon_dbu(s['outer_um'],s.get('holes_um',[]),source_dbu_um=rule['upper']['grid_um'],native_dbu_um=dbu)
    if source_version==decoder.WELL_SPACING_VERSION:
        if any(not (metal._region(s,dbu)-pya.Region(source_box)).is_empty() for s in installed):
            raise ValueError('New v2 signal geometry escaped the source morphology envelope')
    observed=_partition(shapes+installed,record['terminals'],dbu,rule);expected=expected_partition(record['terminals'],control)
    if observed!=expected:raise ValueError('Signal route/control differs from independent full-pin partition')
    rails._cancel(cancelled)
    result=dict(status='proposed',version=WELL_SPACING_VERSION if source_version==decoder.WELL_SPACING_VERSION else VERSION,control=control,pairs=rows,installed=installed,rules=deepcopy(rule),bounds_um=bounds,
        source_pin_partition=initial,expected_pin_partition=expected,source_geometry_partition=observed,search_attempts=attempts,scope=SCOPE)
    if source_version==decoder.WELL_SPACING_VERSION:result['source_decoder_version']=source_version
    return result


def _admit(source,positive_job,control_source,control_job,pdk_source,cancelled):
    source=Path(source).absolute();control_source=Path(control_source).absolute()
    pointer=decoder._capture([source/'rails.json',control_source/'rails.json'])
    records=[json.loads(decoder.driver._text(p/'rails.json')) for p in (source,control_source)]
    if records[0]['source_root']!=records[1]['source_root']:raise ValueError('Independent rail pair must share unchanged original source')
    _,_,_,witness=rails._inputs(Path(records[0]['source_root']),pdk_source)
    for p in (source,Path(positive_job).absolute(),control_source,Path(control_job).absolute()):
        for parent in (p,*p.parents):witness._plain(parent)
        witness.tree(p)
    for job in (positive_job,control_job):
        profile=yaml_io.read_yaml(Path(job)/'extraction-plan.yaml',max_bytes=64*1024**2)['profile']
        rail_native._profile_witness(profile,witness)
    reports=[rail_native.inspect(job,p,pdk_source=pdk_source,cancelled=cancelled) for job,p in ((positive_job,source),(control_job,control_source))]
    for report,variant in zip(reports,rails.VARIANTS,strict=True):
        if report['assessment']['assertion']!='PASS' or report['assessment']['variant']!=variant:raise ValueError('Fresh positive/gap rail assertions required')
    if reports[0]['source_binding']!=reports[1]['source_binding'] or reports[0]['request_binding']['profile_id']!=reports[1]['request_binding']['profile_id']:raise ValueError('Original rail pair identity differs')
    pycell=Path(pdk_source).absolute()/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    rule=metal.rules(pycell)
    for path in (rule['escape']['source_path'],rule['escape']['endcap_source']['path'],rule['upper']['declarations_path']):witness.file(path)
    # Authoritative source is two CMOS inverter stages per buffer, not an
    # assumed ideal inversion. This is symbolic compatibility only.
    views=decoder.driver.source_views(pdk_source)
    if views is None:raise ValueError('Actual unchanged parent buffer source required')
    pointer.current();witness.current();rails._cancel(cancelled)
    return records[0],rule,witness,reports


def _render(record,source,artifact_id,spec,positive_job,control_source,control_job):
    source_version=rails._source_version(record)
    value=dict(schema=SCHEMA,version=WELL_SPACING_VERSION if source_version==decoder.WELL_SPACING_VERSION else VERSION,artifact_id=artifact_id,component_id=record['component_id'],source_root=str(source),
        source_artifact_id=record['artifact_id'],source_binding=deepcopy(record['source_binding']),top_cell=decoder.TOP,dbu_um=record['dbu_um'],
        instances=deepcopy(record['instances']),terminals=deepcopy(record['terminals']),signal_plan=spec,
        rail_ancestry=dict(positive_job=str(Path(positive_job).absolute()),control_source=str(Path(control_source).absolute()),control_job=str(Path(control_job).absolute())),
        external_faces={k:deepcopy(next(p for p in record['terminals'] if p['id']==v)) for k,v in EXTERNAL.items()},
        parent_interface=dict(source_cell=decoder.driver.CELL,source_transfer='two_cmos_inversions_noninverting',physical_connection='not_implemented',
            stable_truth_table=[dict(BIT=b,ENABLE=e,**decoder.stable_outputs(b,e)) for e in (0,1) for b in (0,1)],
            external_sequencing='ENABLE sequencing, break/fault/reset, skew, voltage/load and timing not qualified'),
        status='generated_local_signals_unqualified',**_claims(),scope=SCOPE)
    if source_version==decoder.WELL_SPACING_VERSION:value['source_decoder_version']=source_version
    return value


def _write_geometry(layout,spec,out):
    import pya
    if layout.cell(CELL) is not None:raise ValueError('Source already contains signal route cell')
    cell=layout.create_cell(CELL)
    for s in spec['installed']:
        _,layer,datatype=s['layer_id'].split(':');cell.shapes(layout.layer(int(layer),int(datatype))).insert(metal._region(s,layout.dbu))
    layout.cell(decoder.TOP).insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    layout.write(str(out/'decoder.gds'))


def _scene(root,record):
    api=decoder.driver.layout_io
    scene=api.import_gds(root/'decoder.gds',api.ASSETS/'SG13G2.xml',top_cell=decoder.TOP,source_revision=record['version'])
    scene['source']['path']='decoder.gds';scene.pop('parameters',None);scene.pop('parameter_bounds',None)
    scene.update(terminals=record['terminals'],component_id=record['component_id'],physical_qualified=False,scope=SCOPE)
    return scene


def build(source,destination,*,positive_job,control_source,control_job,pdk_source,artifact_id,control='positive',cancelled=None):
    import pya
    identifier(artifact_id,'decoder signal artifact');source=Path(source).absolute()
    record,rule,witness,reports=_admit(source,positive_job,control_source,control_job,pdk_source,cancelled)
    if artifact_id in (record['artifact_id'],record['source_artifact_id']):raise ValueError('New private signal artifact identity required')
    out=Path(destination).absolute()
    for p in (source,Path(positive_job).absolute(),Path(control_source).absolute(),Path(control_job).absolute()):
        if out==p or out.is_relative_to(p) or p.is_relative_to(out):raise ValueError('Output overlaps original evidence')
    out=decoder._new(out,pdk_source)
    layout=pya.Layout();layout.read(str(source/'decoder.gds'));spec=plan(layout,record,rule,control=control,cancelled=cancelled)
    if spec['status']!='proposed':
        decoder.driver._write(out/'blocked.json',spec);witness.current();raise ValueError(spec['reason'])
    value=_render(record,source,artifact_id,spec,positive_job,control_source,control_job)
    _write_geometry(layout,spec,out)
    for name in ('decoder.cir','source-project.json'):(out/name).write_bytes((source/name).read_bytes())
    decoder.driver._write(out/'signals.json',value)
    scene=_scene(out,value);decoder.driver._write(out/'scene.json',scene)
    decoder.driver._write(out/'rail-admission.json',reports)
    _verify_files(out,value,source,spec,reports)
    witness.current();rails._cancel(cancelled)
    return value


def verify(destination,*,pdk_source,cancelled=None):
    return _verify_with_inputs(destination,pdk_source=pdk_source,cancelled=cancelled)[0]


def _verify_with_inputs(destination,*,pdk_source,cancelled=None):
    """Full admission always executes; private operation-local result reuse."""
    import pya
    out=Path(destination).absolute();pointer=decoder._capture([out/'signals.json']);record=json.loads(decoder.driver._text(out/'signals.json'))
    _source_version(record)
    if record.get('schema')!=SCHEMA:raise ValueError('Exact private decoder signal source required')
    source=Path(record['source_root']);ancestry=record['rail_ancestry']
    baseline,rule,witness,reports=_admit(source,ancestry['positive_job'],ancestry['control_source'],ancestry['control_job'],pdk_source,cancelled)
    witness.tree(out)
    original=pya.Layout();original.read(str(source/'decoder.gds'));fixed,_=_source_shapes(original)
    spec=plan(original,baseline,rule,control=record['signal_plan']['control'],cancelled=cancelled)
    if spec['status']!='proposed' or not same(record,_render(baseline,source,record['artifact_id'],spec,**ancestry)):raise ValueError('Exact regenerated signal plan/source record required')
    _verify_files(out,record,source,spec,reports)
    pointer.current();witness.current();rails._cancel(cancelled);return record,witness,reports


def _verify_files(out,record,source,spec,reports):
    import pya
    original=pya.Layout();original.read(str(source/'decoder.gds'));fixed,_=_source_shapes(original)
    current=pya.Layout();current.read(str(out/'decoder.gds'))
    if current.dbu!=original.dbu or current.cell(decoder.TOP) is None or current.cell(CELL) is None:raise ValueError('Original source layout grid/top and route cell required')
    observed=metal.layout._observed(current,current.cell(decoder.TOP),pya.Trans());metal._delta(fixed,observed,spec['installed'],current.dbu)
    if sorted(c.name for c in current.each_cell())!=sorted([c.name for c in original.each_cell()]+[CELL]):raise ValueError('Original source hierarchy changed')
    for cell in original.each_cell():
        if cell.name!=decoder.TOP:metal.layout._equal(metal.layout._observed(current,current.cell(cell.name),pya.Trans()),metal.layout._observed(original,cell,pya.Trans()))
    expected_layers={}
    for s in spec['installed']:
        _,l,d=s['layer_id'].split(':');expected_layers.setdefault((int(l),int(d)),pya.Region()).insert(metal._region(s,current.dbu))
    metal.layout._equal(metal.layout._observed(current,current.cell(CELL),pya.Trans()),(expected_layers,Counter()))
    original_instances=[(original.cell(i.cell_index).name,str(i.cplx_trans),i.is_regular_array()) for i in original.cell(decoder.TOP).each_inst()]
    actual_instances=[(current.cell(i.cell_index).name,str(i.cplx_trans),i.is_regular_array()) for i in current.cell(decoder.TOP).each_inst()]
    if sorted(actual_instances)!=sorted(original_instances+[(CELL,str(pya.ICplxTrans()),False)]):raise ValueError('Original cell occurrence transform changed')
    for name in ('decoder.cir','source-project.json'):
        if (out/name).read_bytes()!=(source/name).read_bytes():raise ValueError('Original source circuit/project changed')
    if not same(json.loads(decoder.driver._text(out/'rail-admission.json')),reports) or not same(json.loads(decoder.driver._text(out/'scene.json')),_scene(out,record)):raise ValueError('Inspectable scene/source ancestry changed')


def prepare_native(source,*,pdk_source,profile,destination,cancelled=None):
    """Frozen recognition request only; routed signal readback remains required."""
    witness=decoder._capture([]);witness.tree(Path(source).absolute())
    record=verify(source,pdk_source=pdk_source,cancelled=cancelled)
    extraction_profile.validate_profile(profile)
    rail_native._profile_witness(profile,witness)
    original=yaml_io.read_yaml(Path(record['rail_ancestry']['positive_job'])/'extraction-plan.yaml',max_bytes=64*1024**2)['profile']
    if not same(profile,original):raise ValueError('Original admitted base-MOS profile required')
    request=extraction_request.prepare('decoder.gds','decoder.cir',input_root=source,top_cell=decoder.TOP,profile=profile,destination=destination,
        context={'mode':'process_fixture','parent_obligations':[]},required_families=decoder.controls.FAMILIES,
        source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id=record['component_id'])
    extraction_backend.prepare(request,destination,profile=profile)
    frozen=dict(schema='metahz.rfic-decoder-signal-oracle/1',version=record['version'],
        artifact_id=record['artifact_id'],source_binding=record['source_binding'],control=record['signal_plan']['control'],
        source_devices=[dict(occurrence_id=r['id'],source=decoder.oracle(r['cell_type'])) for r in record['instances']],
        declared_signal_pairs=[list(p) for p in PAIRS],terminals=record['terminals'],expected_pin_partition=record['signal_plan']['expected_pin_partition'],
        required_readback='Exact14 source graph under declared unions; complete old/new conductor support and causal finite pin partition',**_claims(),scope=SCOPE)
    if _source_version(record)==decoder.WELL_SPACING_VERSION:frozen['source_decoder_version']=decoder.WELL_SPACING_VERSION
    decoder.driver._write(Path(destination)/'source-signal-oracle.json',frozen)
    witness.current();rails._cancel(cancelled);return request
