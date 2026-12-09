"""Rigid, source-mask-preserving CMIM occurrences and independent role anchors.

CAP02 remains blocked by a recorded local rule conflict. No via/metal is added.
CAP04 tests transform and terminal identity; it does not complete routed-parent,
DRC, body-access, native-execution or process qualification requirements.
"""
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import json
from metaclaw_core import yaml_io
from . import extraction_fixtures as base

REVISION='ihp-cmim-transform-fixtures-20261003-v1'
BASE='ihp_cmim_c0_anchored_occurrence_v1'
ROTATED='ihp_cmim_c0_r90_occurrence_v1'
IDS=(BASE,ROTATED)
TOP='ihp_cmim_occurrence_fixture'
# These are points inside independently known original source plate-access
# rectangles, not fabricated conductor rectangles or native query evidence.
ANCHORS={'mim_top':{'net':'PLUS1','layer':[126,25],'point':[1000,1000]},
         'mim_btm':{'net':'MINUS1','layer':[67,25],'point':[-300,3495]}}


def frozen_oracle(identity):
    if identity not in IDS: raise ValueError('Unknown CMIM occurrence fixture')
    rotated=identity==ROTATED
    anchors=deepcopy(ANCHORS)
    for value in anchors.values():
        x,y=value['point']; value['world_point_dbu']=[20000-y,-10000+x] if rotated else [x,y]
    return {'schema':'metahz.rfic-cmim-occurrence-oracle/1','revision':REVISION,'fixture_id':identity,
        'family':'cap_cmim','top_cell':TOP,'expected_device_count':1,
        'expected_parameters_si':base.frozen_oracle(base.POSITIVE)['expected_parameters_si'],
        'terminal_order':['mim_top','mim_btm'],'anchors':anchors,
        'source_reference_line':base.REFERENCE_LINE,
        'parent_transform':{'rotation_quarter_turns':1 if rotated else 0,'mirror':False,
                            'translation_dbu':[20000,-10000] if rotated else [0,0]},
        'expected_terminal_bbox_dbu':[13010,-10000,20000,-3010] if rotated else [0,0,6990,6990],
        'transform_equation':'world=(20000-y,-10000+x)' if rotated else 'world=(x,y)',
        'required_native_scope':'flat layout-side root; exact terminal role→named external net; observed query supports at transformed MIM square',
        'scope':'rigid occurrence and existing plate-access labels only; no new routed parent',
        'physical_qualified':False,'extractor_qualified':False,
        'limitations':['No native execution or DRC. No complete routed-parent acceptance.',
                       'Original source masks unchanged. Added role labels do not manufacture electrical connections.']}


def validate_oracle(value):
    if json.dumps(value,sort_keys=True,allow_nan=False)!=json.dumps(frozen_oracle(value.get('fixture_id')),sort_keys=True,allow_nan=False):raise ValueError('Frozen CMIM occurrence oracle changed')
    return deepcopy(value)


def _layout(pdk_root,identity):
    import pya
    oracle=frozen_oracle(identity); pdk=Path(pdk_root).resolve(); deck=pdk/'libs.tech/klayout/tech/lvs'
    source=deck/'testing/testcases/unit/cap_devices/layout/cap_cmim.gds'
    cdl=deck/'testing/testcases/unit/cap_devices/netlist/cap_cmim.cdl'
    if cdl.read_text(encoding='utf-8').splitlines().count(base.REFERENCE_LINE)!=1:raise ValueError('Source reference changed')
    authority={'general_connections.lvs':['connect(metal5_con, metal5_text)','connect(topmetal1_con, topmetal1_text)'],
        'layers_definitions.lvs':['metal5_text = labels(67, 25)','topmetal1_text = labels(126, 25)'],
        'custom_mim_extractor.lvs':['clear_equivalent_terminal_ids']}
    for file,phrases in authority.items():
        text=(deck/'rule_decks'/file).read_text(encoding='utf-8')
        if any(s not in text for s in phrases):raise ValueError('CMIM role/label authority changed')
    raw=pya.Layout();raw.read(str(source)); src=raw.top_cell()
    if raw.dbu!=.001 or src is None or src.name!='cap_cmim' or src.child_instances():raise ValueError('Actual original flat CMIM source required')
    l=pya.Layout();l.dbu=.001; child=l.create_cell('source_cmim_c0'); box=pya.Box(*base.SOURCE_BOX_DBU);counts={}
    for i in raw.layer_indexes():
        info=raw.get_info(i);out=l.layer(info)
        for shape in src.shapes(i).each():
            b=shape.bbox()
            if not box.overlaps(b):continue
            if not box.contains(b.p1) or not box.contains(b.p2):raise ValueError('Source geometry would be cropped')
            child.shapes(out).insert(shape)
            if not shape.is_text():
                k=f'{info.layer}/{info.datatype}';counts[k]=counts.get(k,0)+1
    if counts!={'36/0':1,'126/0':1,'126/2':1,'67/0':1,'67/2':1,'129/0':25}:raise ValueError('Source mask inventory changed')
    for a in ANCHORS.values():
        point=pya.Point(*a['point']); conductor=126 if a['layer'][0]==126 else 67
        region=pya.Region(child.begin_shapes_rec(l.find_layer(conductor,0)))
        if not any(p.inside(point) for p in region.each()):raise ValueError('Independent anchor is outside actual source conductor')
        child.shapes(l.layer(*a['layer'])).insert(pya.Text(a['net'],pya.Trans(*a['point'])))
    top=l.create_cell(TOP);t=oracle['parent_transform'];tr=pya.Trans(t['rotation_quarter_turns'],False,*t['translation_dbu'])
    top.insert(pya.CellInstArray(child.cell_index(),tr))
    return l,source,cdl


def _text_snapshot(layout):
    result=[];top=layout.top_cell()
    for i in layout.layer_indexes():
        info=layout.get_info(i);it=top.begin_shapes_rec(i)
        while not it.at_end():
            if it.shape().is_text():result.append((info.layer,info.datatype,str(it.shape().text.transformed(it.itrans()))))
            it.next()
    return sorted(result)


def _equal(expected,actual):
    import pya
    if actual.dbu!=.001 or len(actual.top_cells())!=1 or actual.top_cell().name!=TOP:raise ValueError('Occurrence root/DBU changed')
    # Preserve occurrence identity, not merely equivalent flattened polygons.
    expected_instances=list(expected.top_cell().each_inst());actual_instances=list(actual.top_cell().each_inst())
    if len(actual_instances)!=1 or str(actual_instances[0].trans)!=str(expected_instances[0].trans) or actual_instances[0].cell.name!='source_cmim_c0':raise ValueError('Occurrence transform/definition changed')
    a=base._region_snapshot(expected,expected.top_cell());b=base._region_snapshot(actual,actual.top_cell())
    if any(not (a.get(k,pya.Region())^b.get(k,pya.Region())).is_empty() for k in set(a)|set(b)):raise ValueError('Source occurrence masks differ')
    if _text_snapshot(expected)!=_text_snapshot(actual):raise ValueError('Source occurrence labels differ')


def prepare_variants(pdk_root,destination):
    import pya
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False);records=[]
    for identity in IDS:
        folder=root/identity;folder.mkdir();oracle=frozen_oracle(identity);base._write_json(folder/'oracle.json',oracle)
        l,source,cdl=_layout(pdk_root,identity);l.write(str(folder/'layout.gds'))
        read=pya.Layout();read.read(str(folder/'layout.gds'));_equal(l,read)
        (folder/'reference.cdl').write_text('.SUBCKT '+TOP+'\n'+base.REFERENCE_LINE+'\n.ENDS '+TOP+'\n',encoding='ascii')
        record={'fixture_id':identity,'fixture_revision':REVISION,'pdk_root':str(Path(pdk_root).resolve()),
            'top_cell':TOP,'dbu_um':.001,'layout':str(folder/'layout.gds'),'reference_netlist':str(folder/'reference.cdl'),
            'oracle':str(folder/'oracle.json'),'source_layout':str(source),'source_reference':str(cdl),
            'required_families':['cap_cmim'],'status':'PREPARED_NOT_EXECUTED','physical_qualified':False,
            'source_mask_changes':[],'added_annotations':deepcopy(ANCHORS),'parent_transform':oracle['parent_transform'],
            'native_dispatch_allowed':False,'full_CAP04_acceptance':False,'limitations':oracle['limitations']}
        base._write_json(folder/'fixture.json',record);records.append(record)
    base._write_json(root/'fixtures.json',records)
    base._write_json(root/'CAP02-local-rule-gap.json',{'case_id':'CAP02','status':'LOCAL_RULE_INVESTIGATION_REMAINS',
        'native_execution':False,'geometry_created':False,
        'available':'LVS general_connections permits metal5_con→topvia1_n_cap→topmetal1_con; TV1 dimensions/enclosures available in actual rule source.',
        'conflict':'drc/rule_decks/beol/6_11_mim.drc within TABLES.include?(mim)||BEOL and unless PRECHECK_DRC uses unfiltered topvia1_drw.enclosed(mim_drw,Mim_d), while proposed external short via must be outside MIM to avoid being a capacitor top contact.',
        'next_work':'Reconcile exact active local rule intent and applicable scope from authoritative process release; do not guess an exemption or mark entire PDK missing.'})
    return records


def validate_prepared(path):
    import pya
    path=Path(path).resolve();v=yaml_io.read_yaml(path);o=validate_oracle(yaml_io.read_yaml(path.parent/'oracle.json'))
    if v.get('fixture_id')!=o['fixture_id'] or v.get('fixture_revision')!=REVISION or v.get('top_cell')!=TOP or v.get('dbu_um')!=.001 or v.get('required_families')!=['cap_cmim'] or v.get('status')!='PREPARED_NOT_EXECUTED':raise ValueError('Occurrence fixture binding differs')
    expected,source,cdl=_layout(v['pdk_root'],o['fixture_id']);actual=pya.Layout();actual.read(str(path.parent/'layout.gds'));_equal(expected,actual)
    for key,target in [('source_layout',source),('source_reference',cdl),('layout',path.parent/'layout.gds'),('reference_netlist',path.parent/'reference.cdl'),('oracle',path.parent/'oracle.json')]:
        if Path(v[key]).resolve()!=target.resolve():raise ValueError('Occurrence source/member path changed')
    if (path.parent/'reference.cdl').read_text(encoding='ascii')!='.SUBCKT '+TOP+'\n'+base.REFERENCE_LINE+'\n.ENDS '+TOP+'\n':raise ValueError('Independent reference changed')
    if v.get('source_mask_changes')!=[] or v.get('added_annotations')!=ANCHORS or v.get('parent_transform')!=o['parent_transform']:raise ValueError('Occurrence mutation metadata changed')
    return v,o


def evaluate_imported_result(oracle,result,*,request):
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    o=validate_oracle(oracle);base.validate_observation_schema(result,request)
    for key in extraction_evidence.BINDING_FIELDS:
        if key not in result or key not in request or json.dumps(result[key],sort_keys=True,allow_nan=False)!=json.dumps(request[key],sort_keys=True,allow_nan=False):raise ValueError('Occurrence result/request differs')
    identity=o['fixture_id']
    if (request['component_id']!=identity or request['geometry_artifact_id']!=identity or request['source_binding']['design_id']!=identity or
        request['source_binding']['design_revision_id']!=REVISION or request['top_cell']!=TOP or request['dbu_um']!=.001 or
        request['context']!={'mode':'process_fixture','parent_obligations':[]} or request['required_families']!=['cap_cmim']):raise ValueError('Occurrence context differs')
    if result.get('reduction_map')!=[] or result.get('process_rules')!={'status':'not_requested'}:raise ValueError('Unreduced occurrence scope required')
    converted=[]
    for d in result['devices']:
        params={};terms={}
        units={'w':'um','l':'um','A':'um^2','P':'um','m':'1'}
        for p in d['parameters']:
            if p['name'] in params or units.get(p['name'])!=p['unit'] or type(p['value']) not in (int,float) or not Decimal(str(p['value'])).is_finite():raise ValueError('Occurrence native parameter invalid')
            params[p['name']]=str(Decimal(str(p['value']))*{'um':Decimal('1e-6'),'um^2':Decimal('1e-12'),'1':Decimal(1)}[p['unit']])
        for t in d['terminals']:
            if t['role'] in terms:raise ValueError('Duplicate occurrence terminal')
            terms[t['role']]=t['net_id']
        converted.append({'family':d['family'],'parameters_si':params,'terminals':terms})
    out=base.evaluate_observation(base.frozen_oracle(base.POSITIVE),devices=converted,execution=result['execution']['status'],comparison=result['comparison']['status'])
    issues=out['issues']
    names={n['id']:n['name'] for n in result['nets']}
    if len(converted)==1:
        for role,a in o['anchors'].items():
            if names.get(converted[0]['terminals'].get(role))!=a['net']:issues.append('ANCHORED_TERMINAL_ROLE_MISMATCH:'+role)
    if result.get('schema')!=extraction_evidence.SCHEMA_V2:issues.append('NATIVE_TRANSFORM_OBSERVATIONS_UNAVAILABLE')
    else:
        regions={r['id']:r for r in result['regions']}
        for role in o['terminal_order']:
            rows=[q for q in result['terminal_observations'] if q['terminal_role']==role]
            if len(rows)!=1 or rows[0]['query_status']!='OBSERVED':issues.append('NATIVE_TERMINAL_REGION_UNAVAILABLE:'+role);continue
            polygons=[p for r in rows[0]['region_ids'] for p in regions[r]['polygons']]
            observed=pya.Region()
            for p in polygons:
                polygon=pya.Polygon([pya.Point(*v) for v in p['outer_dbu']])
                for hole in p['holes_dbu']:polygon.insert_hole([pya.Point(*v) for v in hole])
                observed.insert(polygon)
            expected_region=pya.Region(pya.Box(*o['expected_terminal_bbox_dbu']))
            if not (observed^expected_region).is_empty():issues.append('NATIVE_TRANSFORM_SUPPORT_MISMATCH:'+role)
    for d in result.get('diagnostics',[]):
        if d.get('code')!='REGION_LOCATORS_UNAVAILABLE':issues.append('UNEXPECTED_NATIVE_DIAGNOSTIC:'+str(d.get('code')))
    if out['assertion']!='NOT_EVALUATED':out['assertion']='FAIL' if issues else 'PASS'
    out.update(fixture_id=identity,request_id=request['request_id'],scope='role-anchored rigid occurrence and exact expected MIM support mask; not complete parent routing or DRC',full_CAP04_acceptance=False)
    return out
