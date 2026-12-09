"""Source-bound local decoder power bridges; no external supply or body proof.

The three original masters and fourteen finite pins remain inspectable. This
producer adds only Metal1 in a fresh private candidate. Signal routes, parent
placement, native recognition and process qualification remain separate gates.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from metaclaw_core.rfdesign.records import identifier, same
from . import control_decoder as decoder, channel_layout as exact
from . import phase_return_join as returns, driver_common_return as metal

VERSION = 'ihp-decoder-local-m1-power-rails-v1'
WELL_SPACING_VERSION = 'ihp-decoder-well-spaced-local-m1-power-rails-v2'
SCHEMA = 'metahz.rfic-decoder-local-power-rails/1'
VARIANTS = ('positive', 'vdd_first_bridge_gap')
SCOPE = 'Local source Metal1 rail islands only; no signal routing, external power, body-domain, timing, RF or parent qualification'


def _cancel(callback):
    if callback is not None and callback():
        raise InterruptedError('Decoder rail preparation cancelled')


def _rect(bounds, dbu, api):
    return api.Region(api.Box(*[exact._units(v, dbu) for v in bounds]))


def _pin(pin, dbu, api):
    result = api.Region()
    for polygon in pin['polygons_um']:
        result += api.Region(api.Polygon([api.Point(*[exact._units(v, dbu) for v in p]) for p in polygon]))
    return result.merged()


def _pins(record):
    """Reconstruct every finite pin from the unchanged source interface."""
    expected = []
    if record.get('schema') != decoder.SCHEMA or record.get('version') not in (decoder.VERSION,decoder.WELL_SPACING_VERSION):
        raise ValueError('Exact original decoder source required')
    if len(record.get('instances', [])) != 3:
        raise ValueError('Three original decoder occurrences required')
    for row, source in zip(record['instances'], decoder.INSTANCES):
        if any(row.get(k) != source[k] for k in ('id', 'cell_type', 'connections')) or row.get('orientation') != 'N':
            raise ValueError('Original decoder occurrence identity changed')
        if len(row['origin_dbu']) != 2 or any(type(v) is not int for v in row['origin_dbu']):
            raise ValueError('Exact integer decoder origins required')
        x, y = [v * record['dbu_um'] for v in row['origin_dbu']]
        for name, rects in decoder.PINS[row['cell_type']].items():
            expected.append(dict(id=row['id']+'.'+name, terminal=name, instance_id=row['id'],
                intended_net=row['connections'][name], layer=[8, 0],
                polygons_um=[[[x+a,y+b],[x+c,y+b],[x+c,y+d],[x+a,y+d]] for a,b,c,d in rects],
                source_full_metal_support=True, physical_net_verified=False))
    if not same(record.get('terminals'), expected):
        raise ValueError('Exact fourteen finite source pins required')
    return expected


def _source_version(record):
    """New source lineage is explicit; historical v1 records stay exact."""
    if record.get('version')==VERSION and 'source_decoder_version' not in record:return decoder.VERSION
    if record.get('version')==WELL_SPACING_VERSION and record.get('source_decoder_version')==decoder.WELL_SPACING_VERSION:return decoder.WELL_SPACING_VERSION
    raise ValueError('Exact paired rail/decoder versions required')


def _narrow_envelope(box,rule,dbu,*,source_decoder_version):
    import pya
    threshold=rule['values']['M1_f_w']
    if source_decoder_version==decoder.VERSION:
        if max(box.width(),box.height())*dbu>=threshold:raise ValueError('Decoder exceeds reviewed narrow Metal1 envelope')
        return dict(rule='M1.f',source_bbox_dbu=[box.left,box.bottom,box.right,box.top],
            threshold_um=threshold,basis='Entire original and added Metal1 bounds smaller than width prerequisite')
    if source_decoder_version!=decoder.WELL_SPACING_VERSION:raise ValueError('Exact source placement version required')
    half=exact._units(threshold/2,dbu)
    if half<=0 or not pya.Region(box).sized(-half).is_empty():raise ValueError('Decoder envelope has possible source-rule wide Metal1 material')
    return dict(rule='M1.f',source_bbox_dbu=[box.left,box.bottom,box.right,box.top],threshold_um=threshold,
        basis='Entire containing rectangle eroded by M1_f_w/2 is empty; every old/new Metal1 shape stays inside',
        erosion_dbu=half,eroded_bbox_empty=True,source_decoder_version=source_decoder_version)


def _partition(region, pins, dbu, api):
    islands = [api.Region(p) for p in region.merged().each()]
    indices = {}
    for pin in pins:
        face = _pin(pin, dbu, api)
        candidates = [i for i, r in enumerate(islands) if not face.is_empty() and (face-r).is_empty()]
        if len(candidates) != 1:
            raise ValueError('Each complete finite source pin must have one Metal1 island')
        indices[pin['id']] = candidates[0]
    return sorted(sorted(k for k, value in indices.items() if value == i) for i in set(indices.values()))


def plan(original, record, rule, *, variant='positive', cancelled=None):
    """Pure source geometry plan; no saved native names are treated as metal."""
    import pya
    _cancel(cancelled)
    if variant not in VARIANTS or original.dbu != record['dbu_um']:
        raise ValueError('Explicit rail variant and exact source DBU required')
    pins = _pins(record); top = original.cell(decoder.TOP)
    if top is None or rule['masks']['metal1_drw'] != 'gds:8:0':
        raise ValueError('Original decoder top and declared Metal1 required')
    dbu = original.dbu; grid = rule['grid_um']
    exact.conversion_factor(grid, dbu)
    source = pya.Region(top.begin_shapes_rec(original.layer(8,0))).merged()
    # The full source drawing fits below the vendor's 10um-wide M1.f
    # prerequisite. Added bridges stay in this bbox. This is a geometric
    # exclusion, not a waiver of the wide-line rule for arbitrary layouts.
    rule = deepcopy(rule)
    box = source.bbox()
    envelope=_narrow_envelope(box,rule,dbu,source_decoder_version=record['version'])
    rule['clearance_um'] = rule['values']['M1_b']
    rule['control_gap_um'] = math.ceil(max(rule['values']['M1_b'],rule['values']['M1_e'])/grid-1e-9)*grid
    rule['wide_line_exclusion'] = envelope
    source_partition = _partition(source, pins, dbu, pya)
    if source_partition != sorted([[p['id']] for p in pins]):
        raise ValueError('Unrouted decoder source already has inter-pin Metal1 joins')
    islands = [pya.Region(p) for p in source.each()]
    additions = pya.Region(); rows = []; cut = None
    for name in ('VDD', 'VSS'):
        selected = [p for p in pins if p['terminal'] == name]
        primary = [_pin(dict(polygons_um=[p['polygons_um'][0]]), dbu, pya).bbox() for p in selected]
        allowed = pya.Region()
        for pin in selected:
            face = _pin(pin, dbu, pya)
            allowed += next(r for r in islands if (face-r).is_empty())
        for edge, (left, right) in enumerate(zip(primary, primary[1:])):
            overlap = exact._units(rule['width_um'], dbu)
            if left.bottom != right.bottom or left.top != right.top or left.right >= right.left:
                raise ValueError('Separate aligned source horizontal rail faces required')
            bridge = pya.Region(pya.Box(left.right-overlap,left.bottom,right.left+overlap,left.top))
            if not (bridge-pya.Region(box)).is_empty():raise ValueError('Rail escaped reviewed source envelope')
            bounds = [v*dbu for v in (left.right-overlap,left.bottom,right.left+overlap,left.top)]
            for value in bounds: exact._units(value, grid)
            if not (pya.Region(pya.Box(left.right-overlap,left.bottom,left.right,left.top))-allowed).is_empty() or not (pya.Region(pya.Box(right.left,right.bottom,right.left+overlap,right.top))-allowed).is_empty():
                raise ValueError('Positive finite full-width rail endpoint overlap required')
            clearance = exact._units(rule['clearance_um'], dbu)
            filler = rule['masks']['metal1_filler'].split(':')[1:]
            foreign = (source-allowed) + pya.Region(top.begin_shapes_rec(original.layer(*map(int,filler))))
            if not (bridge.sized(clearance) & foreign).is_empty():
                raise ValueError('Rail bridge infringes foreign Metal1/filler clearance')
            for symbol in ('cont_drw','via1_drw'):
                pair = list(map(int,rule['masks'][symbol].split(':')[1:]))
                cuts = pya.Region(top.begin_shapes_rec(original.layer(*pair)))
                if not ((bridge-source) & cuts).is_empty():
                    raise ValueError('New rail would connect an unrelated source cut')
            if not metal._screen(allowed+bridge, rule, dbu):
                raise ValueError('Full local rail union fails source width/area/notch subset')
            rows.append(dict(id=f'{name}_bridge_{edge}',intended_net=name,bounds_um=bounds,
                endpoints=[selected[edge]['id'],selected[edge+1]['id']],layer=[8,0]))
            additions += bridge
            if name == 'VDD' and edge == 0 and variant != 'positive':
                width = exact._units(rule['control_gap_um'],grid)
                center = (left.right+right.left)//2
                step = exact.conversion_factor(grid, dbu)
                low = (center//step-width//2)*step; high = low+width*step
                candidate = pya.Region(pya.Box(low,left.bottom,high,left.top))
                if low <= left.right or high >= right.left or not (candidate&source).is_empty():
                    raise ValueError('No source-preserving causal gap fits the actual cell interval')
                cut = dict(bounds_um=[v*dbu for v in (low,left.bottom,high,left.top)],layer=[8,0],bridge_id=rows[-1]['id'])
    if cut: additions -= _rect(cut['bounds_um'],dbu,pya)
    expected = [[p['id']] for p in pins if p['terminal'] not in ('VDD','VSS')]
    expected += [[p['id'] for p in pins if p['terminal']=='VSS']]
    vdd = [p['id'] for p in pins if p['terminal']=='VDD']
    expected += [vdd] if cut is None else [[vdd[0]],vdd[1:]]
    expected = sorted(sorted(group) for group in expected)
    observed = _partition(source+additions,pins,dbu,pya)
    if observed != expected:
        raise ValueError('Rail partition or independent signal pin changed')
    # Mirror the actual M1.e projected-length predicate on the completed
    # drawing, not a blanket .22um distance around short source pin edges.
    # The latter wrongly rejects legal short original pin/rail clearances.
    drawing=(source+additions).merged()
    half_width=exact._units(rule['values']['M1_e_w']/2,dbu)
    wide=drawing.sized(-half_width).sized(half_width)
    if not drawing.separation_check(wide,exact._units(rule['values']['M1_e'],dbu),False,
        pya.Region.Euclidian,None,exact._units(rule['values']['M1_e_cr']+.001,dbu),None).is_empty():
        raise ValueError('Completed rail union fails source projected Metal1 spacing')
    for net in ('VDD','VSS'):
        selected=[p for p in pins if p['terminal']==net]; union=pya.Region()
        for island in (source+additions).merged().each():
            r=pya.Region(island)
            if any(not (r&_pin(p,dbu,pya)).is_empty() for p in selected):union+=r
        if not metal._screen(union,rule,dbu):raise ValueError('Completed/control rail union fails local rule subset')
    _cancel(cancelled)
    spec=dict(version=WELL_SPACING_VERSION if record['version']==decoder.WELL_SPACING_VERSION else VERSION,variant=variant,bridges=rows,cut=cut,rules=deepcopy(rule),
        source_pin_partition=source_partition,expected_pin_partition=expected,
        source_geometry_partition=observed,scope=SCOPE)
    if record['version']==decoder.WELL_SPACING_VERSION:spec['source_decoder_version']=record['version']
    return spec,additions


def _inputs(source, pdk_source):
    source=Path(source).absolute(); pdk=Path(pdk_source).absolute()
    _,paths,_,witness=decoder._views(pdk)
    for item in (source,*source.parents):witness._plain(item)
    witness.tree(source)
    witness.tree(pdk/'ihp-sg13g2/libs.tech/klayout/tech/drc/rule_decks')
    pycell=pdk/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    witness.file(pycell/'sg13g2_tech.json')
    witness.file(pdk/'ihp-sg13g2/libs.tech/klayout/tech/lvs/rule_decks/layers_definitions.lvs')
    base=decoder.verify(source,pdk_source=pdk)
    rule=returns.rules(pycell)
    witness.current()
    return source,base,rule,witness


def _record(base,source,artifact_id,spec):
    identifier(artifact_id,'decoder rail artifact')
    if artifact_id==base['artifact_id']:raise ValueError('New source variant requires a distinct artifact identity')
    value=dict(schema=SCHEMA,version=spec.get('version',VERSION),artifact_id=artifact_id,component_id=base['component_id'],
        source_root=str(source),source_artifact_id=base['artifact_id'],source_binding=deepcopy(base['source_binding']),
        top_cell=decoder.TOP,dbu_um=base['dbu_um'],instances=deepcopy(base['instances']),terminals=deepcopy(base['terminals']),
        rail_plan=spec,status='generated_local_rails_unqualified',native_status='NOT_EXECUTED',drc_status='NOT_EXECUTED',
        signal_routes_connected=False,external_supply_connected=False,body_domain_qualified=False,
        parent_transform=None,parent_adopted=False,physical_qualified=False,rf_qualified=False,scope=SCOPE)
    if base.get('version')==decoder.WELL_SPACING_VERSION:value['source_decoder_version']=base['version']
    if _source_version(value)!=base.get('version',decoder.VERSION):raise ValueError('Source and rail version differ')
    return value


def _scene(root, record):
    scene=decoder.driver.layout_io.import_gds(root/'decoder.gds',decoder.driver.layout_io.ASSETS/'SG13G2.xml',top_cell=decoder.TOP,source_revision=record['version'])
    scene['source']['path']='decoder.gds';scene.pop('parameters',None);scene.pop('parameter_bounds',None)
    scene.update(terminals=record['terminals'],component_id=record['component_id'],physical_qualified=False,scope=SCOPE)
    return scene


def build(source, destination, *, pdk_source, artifact_id, variant='positive', cancelled=None):
    import pya
    _cancel(cancelled);source,base,rule,witness=_inputs(source,pdk_source)
    out=Path(destination).absolute()
    if out==source or out.is_relative_to(source) or source.is_relative_to(out):raise ValueError('Output overlaps original decoder')
    original=pya.Layout();original.read(str(source/'decoder.gds'))
    spec,additions=plan(original,base,rule,variant=variant,cancelled=cancelled)
    record=_record(base,source,artifact_id,spec)
    candidate=pya.Layout();candidate.dbu=original.dbu;top=candidate.create_cell(decoder.TOP);top.copy_tree(original.cell(decoder.TOP))
    for polygon in additions.each():top.shapes(candidate.layer(8,0)).insert(polygon)
    witness.current();_cancel(cancelled);out=decoder._new(out,pdk_source)
    candidate.write(str(out/'decoder.gds'))
    for name in ('decoder.cir','source-project.json'):(out/name).write_bytes((source/name).read_bytes())
    decoder.driver._write(out/'rails.json',record);decoder.driver._write(out/'scene.json',_scene(out,record))
    witness.current();_cancel(cancelled)
    verify(out,pdk_source=pdk_source,cancelled=cancelled)
    return record


def verify(destination, *, pdk_source, cancelled=None):
    import pya
    _cancel(cancelled);out=Path(destination).absolute()
    from .amplifier_two_stage_physical import _Witness
    for item in (out,*out.parents):_Witness._plain(item)
    record=json.loads(decoder.driver._text(out/'rails.json'))
    source,base,rule,witness=_inputs(record['source_root'],pdk_source);witness.tree(out)
    if source==out or out.is_relative_to(source) or source.is_relative_to(out):raise ValueError('Original decoder and route candidate must remain separate')
    original=pya.Layout();original.read(str(source/'decoder.gds'))
    spec,additions=plan(original,base,rule,variant=record['rail_plan']['variant'],cancelled=cancelled)
    if not same(record,_record(base,source,record['artifact_id'],spec)):raise ValueError('Rail source/intent/claims changed')
    expected=pya.Layout();expected.dbu=original.dbu;top=expected.create_cell(decoder.TOP);top.copy_tree(original.cell(decoder.TOP))
    for polygon in additions.each():top.shapes(expected.layer(8,0)).insert(polygon)
    actual=pya.Layout();actual.read(str(out/'decoder.gds'))
    if actual.dbu!=expected.dbu or sorted(c.name for c in actual.each_cell())!=sorted(c.name for c in expected.each_cell()) or [c.name for c in actual.top_cells()]!=[decoder.TOP]:raise ValueError('Rail hierarchy/grid differs')
    decoder._check(original,original,base,pya)
    for cell in (decoder.TOP,*decoder.CELLS):exact._equal(exact._observed(actual,actual.cell(cell),pya.Trans()),exact._observed(expected,expected.cell(cell),pya.Trans()))
    actual_instances=sorted((actual.cell(i.cell_index).name,str(i.cplx_trans),i.is_regular_array()) for i in actual.cell(decoder.TOP).each_inst())
    expected_instances=sorted((expected.cell(i.cell_index).name,str(i.cplx_trans),i.is_regular_array()) for i in expected.cell(decoder.TOP).each_inst())
    if actual_instances!=expected_instances:raise ValueError('Original decoder occurrence transforms changed')
    for name in ('decoder.cir','source-project.json'):
        if (out/name).read_bytes()!=(source/name).read_bytes():raise ValueError('Original decoder circuit/project changed')
    if not same(_scene(out,record),json.loads(decoder.driver._text(out/'scene.json'))):raise ValueError('Rail scene changed')
    witness.current();_cancel(cancelled);return record


def prepare_native(source, *, pdk_source, profile, destination, cancelled=None):
    """Prepare recognition only; no dispatch or claim that decoder cells passed."""
    from . import extraction_profile, extraction_request, extraction_backend
    _cancel(cancelled);witness=decoder._capture([]);witness.tree(Path(source).absolute())
    record=verify(source,pdk_source=pdk_source,cancelled=cancelled)
    extraction_profile.validate_profile(profile)
    if profile.get('family_semantics_policy')!=extraction_profile.CONTROL_FAMILY_POLICY or Path(profile['source_root']).resolve()!=Path(pdk_source).resolve()/'ihp-sg13g2/libs.tech/klayout/tech/lvs':
        raise ValueError('Same-process explicit base-MOS native profile required')
    _cancel(cancelled)
    request=extraction_request.prepare('decoder.gds','decoder.cir',input_root=source,top_cell=decoder.TOP,
        profile=profile,destination=destination,context={'mode':'process_fixture','parent_obligations':[]},
        required_families=decoder.controls.FAMILIES,source_binding=record['source_binding'],
        geometry_artifact_id=record['artifact_id'],component_id=record['component_id'])
    extraction_backend.prepare(request,destination,profile=profile)
    frozen=dict(schema='metahz.rfic-decoder-local-rail-oracle/1',version=record['version'],
        artifact_id=record['artifact_id'],source_artifact_id=record['source_artifact_id'],source_binding=record['source_binding'],
        variant=record['rail_plan']['variant'],expected_devices=[dict(occurrence_id=row['id'],source=decoder.oracle(row['cell_type'])) for row in record['instances']],
        expected_device_count=14,terminals=record['terminals'],expected_metal1_pin_partition=record['rail_plan']['expected_pin_partition'],
        intended_signal_graph_unrouted=True,scope=SCOPE,physical_qualified=False,rf_qualified=False)
    if _source_version(record)==decoder.WELL_SPACING_VERSION:frozen['source_decoder_version']=decoder.WELL_SPACING_VERSION
    decoder.driver._write(Path(destination)/'source-rail-oracle.json',frozen)
    witness.current();_cancel(cancelled);return request
