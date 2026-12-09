"""Private bit/enable decoder from unchanged IHP inverter and AND masters.

The intended transistor circuit has three cells. Their physical specimen is
explicitly unrouted: neither Boolean evaluation nor cell recognition proves a
connected decoder, timing, stress, controller protocol, or parent adoption.
"""
from copy import deepcopy
from pathlib import Path
from decimal import Decimal, ROUND_CEILING
import itertools
import json
import re

from metaclaw_core import rfdesign, yaml_io
from metaclaw_core.rfdesign.records import has_errors, identifier, same
from metaclaw_core.rfic_control.physical import read_cell_lef
from . import control_driver as driver, extraction_control_fixtures as controls
from . import extraction_profile, channel_layout as exact

SCHEMA = 'metahz.rfic-bit-enable-decoder/1'
VERSION = 'ihp-inv-and-bit-enable-source-v1'
WELL_SPACING_VERSION = 'ihp-inv-and-bit-enable-well-spaced-source-v2'
TOP = 'METACLAW_BIT_ENABLE_DECODER'
CELLS = ('sg13g2_inv_1', 'sg13g2_and2_1')
SPICE = {
CELLS[0]: '''.subckt sg13g2_inv_1 Y A VDD VSS
XN0 Y A VSS VSS sg13_lv_nmos w=740.00n l=130.00n ng=1 ad=2.516e-13 as=2.516e-13 pd=2.16e-06 ps=2.16e-06 m=1
XP0 Y A VDD VDD sg13_lv_pmos w=1.12u l=130.00n ng=1 ad=3.808e-13 as=3.808e-13 pd=2.92e-06 ps=2.92e-06 m=1
.ends''',
CELLS[1]: '''.subckt sg13g2_and2_1 X A B VDD VSS
XN0 net4 A net2 VSS sg13_lv_nmos w=640.00n l=130.00n ng=1 ad=2.176e-13 as=2.176e-13 pd=1.96e-06 ps=1.96e-06 m=1
XN2 X net4 VSS VSS sg13_lv_nmos w=740.00n l=130.00n ng=1 ad=2.516e-13 as=2.516e-13 pd=2.16e-06 ps=2.16e-06 m=1
XN1 net2 B VSS VSS sg13_lv_nmos w=640.00n l=130.00n ng=1 ad=2.176e-13 as=2.176e-13 pd=1.96e-06 ps=1.96e-06 m=1
XP0 net4 B VDD VDD sg13_lv_pmos w=840.00n l=130.00n ng=1 ad=2.856e-13 as=2.856e-13 pd=2.36e-06 ps=2.36e-06 m=1
XP2 X net4 VDD VDD sg13_lv_pmos w=1.12u l=130.00n ng=1 ad=3.808e-13 as=3.808e-13 pd=2.92e-06 ps=2.92e-06 m=1
XP1 net4 A VDD VDD sg13_lv_pmos w=840.00n l=130.00n ng=1 ad=2.856e-13 as=2.856e-13 pd=2.36e-06 ps=2.36e-06 m=1
.ends'''}
PINS = {
CELLS[0]: {'VDD': [[0,3.56,1.44,4],[.33,2.235,.59,4]], 'Y': [[.855,.61,1.085,3.175]],
           'A': [[.31,1.52,.625,1.85]], 'VSS': [[0,-.22,1.44,.22],[.33,-.22,.59,1.21]]},
CELLS[1]: {'A': [[.105,.405,.78,.96]], 'B': [[.78,1.435,1.17,1.87]],
           'X': [[1.775,2.14,2.275,3.16],[2.04,.72,2.275,3.16],[1.775,.72,2.275,1.32]],
           'VDD': [[0,3.56,2.4,4],[1.265,2.56,1.525,4],[.245,2.56,.505,4]],
           'VSS': [[0,-.22,2.4,.22],[1.265,-.22,1.525,1.155]]}}
INSTANCES = [
    dict(id='INV_BIT', cell_type=CELLS[0], connections={'Y':'BIT_N','A':'BIT','VDD':'VDD','VSS':'VSS'}),
    dict(id='AND_SEL', cell_type=CELLS[1], connections={'X':'SEL','A':'ENABLE','B':'BIT','VDD':'VDD','VSS':'VSS'}),
    dict(id='AND_SEL_N', cell_type=CELLS[1], connections={'X':'SEL_N','A':'ENABLE','B':'BIT_N','VDD':'VDD','VSS':'VSS'})]
LIMITATIONS = [
    'Cell placement is a private development hypothesis; intercell signals and power rails are unrouted.',
    'BIT and ENABLE sequencing are explicit external testbench boundaries, not a physical controller.',
    'Stable Boolean function is not glitch, dead-time, fault priority, reset, loaded timing or voltage-stress qualification.',
    'No RF enable driver, pad, level shifter, die placement, physical qualification or canonical adoption.']


def _cell(value):
    if value not in CELLS: raise ValueError('Only exact reviewed inverter/AND cell admitted')
    return value


def _capture(paths):
    from .amplifier_two_stage_physical import _Witness
    witness = _Witness()
    for path in paths:
        path = Path(path).absolute()
        for ancestor in (path, *path.parents): witness._plain(ancestor)
        witness.file(path)
    return witness


def _new(destination,pdk_source):
    out=Path(destination).absolute();pdk=Path(pdk_source).resolve(strict=True)
    from .amplifier_two_stage_physical import _Witness
    for p in (out,*out.parents):
        if p.exists() or p.is_symlink():_Witness._plain(p)
    if out==pdk or out.is_relative_to(pdk) or pdk.is_relative_to(out):raise ValueError('Output overlaps original process source')
    out.mkdir(parents=True,exist_ok=False);return out


def _reviewed_site(text):
    """Read the single reviewed site declaration, independent of LEF spacing.

    Macro SITE references have a semicolon; they are not declarations. Keep
    the reviewed class, symmetry and dimensions exact rather than borrowing a
    later macro SIZE when a site is malformed.
    """
    text = re.sub(r'#[^\n]*', '', text)
    starts = list(re.finditer(r'(?m)^[ \t]*SITE[ \t]+CoreSite[ \t]*\r?$', text))
    if len(starts) != 1: raise ValueError('Reviewed source site changed')
    tail = text[starts[0].end():]
    end = re.search(r'(?m)^[ \t]*END[ \t]+CoreSite[ \t]*\r?$', tail)
    if end is None: raise ValueError('Reviewed source site changed')
    tokens = re.findall(r'[^\s;]+|;', tail[:end.start()])
    if tokens != ['CLASS','CORE',';','SYMMETRY','Y',';','SIZE','0.48','BY','3.78',';']:
        raise ValueError('Reviewed source site changed')
    return [.48, 3.78]


def _views(pdk_source):
    """pdk_source is the IHP checkout root, not its ihp-sg13g2 child."""
    root = Path(pdk_source).resolve(strict=True)
    library = root / driver.LIBRARY
    paths = {key: library / name for key, name in {
        'gds':'gds/sg13g2_stdcell.gds', 'spice':'spice/sg13g2_stdcell.spice',
        'lef':'lef/sg13g2_stdcell.lef', 'verilog':'verilog/sg13g2_stdcell.v',
        'liberty':'lib/sg13g2_stdcell_typ_1p20V_25C.lib'}.items()}
    paths['model'] = root/'ihp-sg13g2/libs.tech/ngspice/models/sg13g2_moslv_mod.lib'
    witness = _capture(paths.values())
    texts = {k:driver._text(p) for k,p in paths.items() if k != 'gds'}
    library_cells = read_cell_lef(paths['lef']); views = {}
    _reviewed_site(texts['lef'])
    if not re.search(r'nom_voltage\s*:\s*1\.2\s*;', texts['liberty']) or not re.search(r'nom_temperature\s*:\s*25\s*;', texts['liberty']):
        raise ValueError('Actual nominal library condition changed')
    for family in controls.FAMILIES:
        if len(re.findall(r'(?m)^\.subckt\s+'+family+r'\s+d\s+g\s+s\s+b\s*$',texts['model'])) != 1:
            raise ValueError('Compact transistor terminal signature changed')
    for cell in CELLS:
        blocks = re.findall(r'(?ms)^\.subckt '+cell+r'\b[^\n]*\n.*?^\.ends[^\n]*',texts['spice'])
        if len(blocks) != 1 or blocks[0].split() != SPICE[cell].split():
            raise ValueError('Reviewed complete transistor source changed: '+cell)
        lef = re.findall(r'(?ms)^MACRO '+cell+r'\s*\n.*?^END '+cell+r'\s*$',texts['lef'])
        view = library_cells.get(cell)
        if len(lef)!=1 or not view or view['height_um']!=3.78 or view['width_um']!={CELLS[0]:1.44,CELLS[1]:2.4}[cell] or set(view['pins'])!=set(PINS[cell]):
            raise ValueError('Exact reviewed source cell/interface required')
        for pin, rects in PINS[cell].items():
            actual = view['pins'][pin]
            direction = 'INOUT' if pin in ('VDD','VSS') else 'OUTPUT' if pin in ('X','Y') else 'INPUT'
            use = {'VDD':'POWER','VSS':'GROUND'}.get(pin,'SIGNAL')
            if actual['direction']!=direction or actual['use']!=use or actual['rectangles']!=[{'layer':'Metal1','bounds_um':r} for r in rects]:
                raise ValueError('Finite source pin geometry/role changed')
        module = re.findall(r'(?ms)^module '+cell+r'\s*\([^;]+;(.*?)\bendmodule',texts['verilog'])
        gate = r'not\s*\(Y, A\)' if cell==CELLS[0] else r'and\s*\(X, A, B\)'
        lib = re.findall(r'(?ms)^  cell \('+cell+r'\) \{(.*?)(?=^  cell \(|\Z)',texts['liberty'])
        function = '!(A)' if cell==CELLS[0] else '(A*B)'
        if len(module)!=1 or not re.search(gate,module[0]) or len(lib)!=1 or f'function : "{function}";' not in lib[0]:
            raise ValueError('Actual source Boolean function differs')
        views[cell] = dict(spice=SPICE[cell]+'\n',lef=lef[0]+'\n',cell=deepcopy(view))
    witness.current()
    return root, paths, views, witness


def stable_outputs(bit, enable):
    """Stable symbolic source function; not transient or physical evidence."""
    if type(bit) is not int or bit not in (0,1) or type(enable) is not int or enable not in (0,1):
        raise ValueError('Explicit binary BIT and ENABLE required')
    return {'SEL': enable & bit, 'SEL_N': enable & (1-bit)}


def circuit_text():
    lines = [SPICE[cell] for cell in CELLS]
    lines += ['* Unrouted private decoder; ENABLE sequencing remains external.',
              f'.subckt {TOP} BIT ENABLE VDD VSS SEL SEL_N']
    for row in INSTANCES:
        order = SPICE[row['cell_type']].splitlines()[0].split()[2:]
        lines.append(' '.join(['X'+row['id'],*[row['connections'][p] for p in order],row['cell_type']]))
    return '\n'.join([*lines,'.ends '+TOP,''])


def _source(paths, cell, api):
    source=api.Layout();source.read(str(paths['gds']));master=source.cell(cell)
    if master is None: raise ValueError('Exact original source master absent')
    metal=api.Region(master.begin_shapes_rec(source.layer(8,0)))
    for rects in PINS[cell].values():
        for rect in rects:
            if not (controls._box(rect,source.dbu)-metal).is_empty(): raise ValueError('Source finite LEF pin lacks full Metal1 support')
    return source,master


def _placement_policy(pdk_source,witness):
    """Conservative well spacing without inferring a shared well/body net."""
    root=Path(pdk_source).resolve(strict=True)/'ihp-sg13g2/libs.tech/klayout/tech/drc/rule_decks'
    paths={'spacing_table':root/'sg13g2_tech_default.json','spacing_nwell':root/'feol/5_1_nwell.drc',
        'spacing_layers':root/'layers_def.drc','spacing_metal1':root/'beol/5_16_metal1.drc'}
    for path in paths.values():
        for ancestor in (path,*path.parents):witness._plain(ancestor)
        witness.file(path)
    texts={key:driver._text(path) for key,path in paths.items()}
    values=json.loads(texts['spacing_table'])['drc_rules']
    for key in ('NW_b','NW_b1','grid','M1_f_w'):
        if type(values[key]) not in (int,float) or not Decimal(str(values[key])).is_finite() or values[key]<=0:
            raise ValueError('Finite positive source spacing rule required')
    snippets={'spacing_nwell':["nw_b_value = drc_rules['NW_b'].to_f","nw_b_l = nwell_nets.space(nw_b_value.um, props_eq)",
        "nw_b1_value = drc_rules['NW_b1'].to_f","nw_b1_l1 = nwell_nets.space(nw_b1_value.um, props_ne).polygons"],
        'spacing_layers':['nwell_drw = get_polygons(31, 0)'],
        'spacing_metal1':["m1_f_width = drc_rules['M1_f_w'].to_f / 2","m1_f_l1 = metal1_drw.sized(-1 * m1_f_width.um).sized(m1_f_width.um)"]}
    evidence=[]
    for key,required in snippets.items():
        lines=texts[key].splitlines()
        for snippet in required:
            hits=[i for i,line in enumerate(lines,1) if line.strip()==snippet]
            if len(hits)!=1:raise ValueError('Reviewed placement/morphology rule expression changed')
            evidence.append(dict(path=str(paths[key]),line=hits[0],text=snippet))
    site=Decimal('.48');gap=max(Decimal(str(values[k])) for k in ('NW_b','NW_b1'))
    rounded=(gap/site).to_integral_value(rounding=ROUND_CEILING)*site
    if rounded%Decimal(str(values['grid'])):raise ValueError('Site-rounded spacing is not process-grid exact')
    policy=dict(method='max_same_and_different_net_nwell_space_rounded_up_to_source_site',
        source_values_um={k:values[k] for k in ('NW_b','NW_b1','grid','M1_f_w')},source_site_um=float(site),
        whole_master_gap_um=float(rounded),nwell_layer=[31,0],rule_source=evidence,
        well_net_assignment='not_inferred',body_domain_qualified=False,selected_rule_execution='not_run')
    witness.current();return paths,policy


def _plan(project, artifact_id, views, source, api, *, placement_version=VERSION, placement_rule=None):
    if has_errors(rfdesign.validate_project(project)): raise ValueError('Valid current canonical project required')
    identifier(artifact_id,'decoder artifact')
    # Explicit private row placement: whole source bbox, then one source-site
    # pitch gap. This is neither parent fit nor a DRC spacing qualification.
    if placement_version not in (VERSION,WELL_SPACING_VERSION):raise ValueError('Exact explicit decoder placement version required')
    if (placement_version==WELL_SPACING_VERSION)!=(placement_rule is not None):raise ValueError('Source-bound v2 placement rules required')
    gap_um=.48 if placement_rule is None else placement_rule['whole_master_gap_um']
    cursor=0; rows=[];gap=driver._units(gap_um,source.dbu)
    for row in INSTANCES:
        master=source.cell(row['cell_type']);box=master.bbox()
        x=cursor-box.left;y=-box.bottom
        rows.append({**deepcopy(row),'origin_dbu':[x,y],'orientation':'N'})
        cursor=x+box.right+gap
    record=dict(schema=SCHEMA,version=placement_version,artifact_id=artifact_id,component_id='control_decoder_ch_00',
        source_binding={k:project[k] for k in ('project_id','design_id','architecture')}|
            {'design_revision_id':project['revision']['design_revision_id']},
        top_cell=TOP,dbu_um=source.dbu,instances=rows,source_cells={k:v['cell'] for k,v in views.items()},
        placement={'kind':'private_row_hypothesis','gap_source_site_um':.48,'parent_transform':None,'parent_fit_verified':False},
        intended_driver_connections={'SEL':'control_driver_ch_00.SEL.A','SEL_N':'control_driver_ch_00.SEL_N.A'},
        truth_table=[dict(BIT=b,ENABLE=e,**stable_outputs(b,e)) for e in (0,1) for b in (0,1)],
        external_ports=['BIT','ENABLE','VDD','VSS','SEL','SEL_N'],
        status='placed_unrouted',new_routes=[],native_status='NOT_EXECUTED',electrical_status='NOT_EXECUTED',
        controller_protocol_implemented=False,physical_qualified=False,rf_qualified=False,parent_adopted=False,
        limitations=LIMITATIONS[:])
    if placement_rule is not None:
        record['placement'].update(gap_source_site_um=gap_um,source_site_pitch_um=placement_rule['source_site_um'],
            spacing_policy=deepcopy(placement_rule))
    return record


def _check(layout, source, record, api):
    top=layout.cell(TOP)
    if top is None or layout.dbu!=source.dbu or {c.name for c in layout.each_cell()}!={TOP,*CELLS} or [c.name for c in layout.top_cells()]!=[TOP]:
        raise ValueError('Exact private decoder hierarchy/grid required')
    if any(not top.shapes(i).is_empty() for i in layout.layer_indices()):raise ValueError('Unexpected top routing/labels')
    seen=[]
    for inst in top.each_inst():
        if inst.is_regular_array() or inst.cplx_trans.mag!=1 or inst.cplx_trans.angle!=0 or inst.trans.is_mirror():
            raise ValueError('Unexpected decoder occurrence transform')
        seen.append((layout.cell(inst.cell_index).name,inst.trans.disp.x,inst.trans.disp.y))
    if sorted(seen)!=sorted((r['cell_type'],*r['origin_dbu']) for r in record['instances']):raise ValueError('Decoder occurrence changed')
    for cell in CELLS:exact._equal(exact._observed(layout,layout.cell(cell),api.Trans()),exact._observed(source,source.cell(cell),api.Trans()))
    terminals=[]
    for row in record['instances']:
        x,y=[v*source.dbu for v in row['origin_dbu']]
        for pin,rects in PINS[row['cell_type']].items():
            terminals.append(dict(id=row['id']+'.'+pin,terminal=pin,instance_id=row['id'],intended_net=row['connections'][pin],
                layer=[8,0],polygons_um=[[[x+a,y+b],[x+c,y+b],[x+c,y+d],[x+a,y+d]] for a,b,c,d in rects],
                source_full_metal_support=True,physical_net_verified=False))
    return terminals


def build(destination,*,project,pdk_source,artifact_id,placement_version=VERSION):
    import pya
    _,paths,views,witness=_views(pdk_source)
    if placement_version not in (VERSION,WELL_SPACING_VERSION):raise ValueError('Exact explicit decoder placement version required')
    placement_rule=None
    if placement_version==WELL_SPACING_VERSION:
        spacing_paths,placement_rule=_placement_policy(pdk_source,witness);paths.update(spacing_paths)
    source,_=_source(paths,CELLS[0],pya);_source(paths,CELLS[1],pya)
    record=_plan(project,artifact_id,views,source,pya,placement_version=placement_version,placement_rule=placement_rule)
    layout=pya.Layout();layout.dbu=source.dbu;top=layout.create_cell(TOP)
    for cell in CELLS:layout.create_cell(cell).copy_tree(source.cell(cell))
    for row in record['instances']:top.insert(pya.CellInstArray(layout.cell(row['cell_type']).cell_index(),pya.Trans(0,False,*row['origin_dbu'])))
    record['terminals']=_check(layout,source,record,pya)
    out=_new(destination,pdk_source)
    layout.write(str(out/'decoder.gds'));(out/'decoder.cir').write_text(circuit_text(),encoding='utf-8',newline='\n')
    driver._write(out/'source-project.json',project)
    for cell in CELLS:
        (out/(cell+'.cir')).write_text(views[cell]['spice'],encoding='utf-8',newline='\n')
        (out/(cell+'.lef')).write_text(views[cell]['lef'],encoding='utf-8',newline='\n')
    record['source_paths']={k:str(v) for k,v in paths.items()}
    (out/'source').mkdir()
    for key,path in paths.items():(out/'source'/(key+path.suffix)).write_bytes(witness.files[path.absolute()])
    scene=driver.layout_io.import_gds(out/'decoder.gds',driver.layout_io.ASSETS/'SG13G2.xml',top_cell=TOP,source_revision=record['version'])
    scene['source']['path']='decoder.gds';scene.pop('parameters',None);scene.pop('parameter_bounds',None)
    scene.update(terminals=record['terminals'],component_id=record['component_id'],physical_qualified=False,scope='Unchanged source masks; private unrouted decoder')
    driver._write(out/'scene.json',scene);driver._write(out/'decoder.json',record);witness.current()
    verify(out,pdk_source=pdk_source)
    return record


def verify(destination,*,pdk_source):
    import pya
    out=Path(destination).resolve(strict=True);_,paths,views,witness=_views(pdk_source);witness.tree(out)
    actual=json.loads(driver._text(out/'decoder.json'));project=json.loads(driver._text(out/'source-project.json'))
    placement_rule=None
    if actual.get('version')==WELL_SPACING_VERSION:
        spacing_paths,placement_rule=_placement_policy(pdk_source,witness);paths.update(spacing_paths)
    source,_=_source(paths,CELLS[0],pya);_source(paths,CELLS[1],pya)
    expected=_plan(project,actual['artifact_id'],views,source,pya,placement_version=actual.get('version'),placement_rule=placement_rule)
    layout=pya.Layout();layout.read(str(out/'decoder.gds'))
    expected['terminals']=_check(layout,source,expected,pya);expected['source_paths']={k:str(v) for k,v in paths.items()}
    for key,path in paths.items():
        if (out/'source'/(key+path.suffix)).read_bytes()!=path.read_bytes():raise ValueError('Original source bytes changed')
    if not same(actual,expected) or (out/'decoder.cir').read_text()!=circuit_text():raise ValueError('Decoder graph/source/claims changed')
    for cell in CELLS:
        if (out/(cell+'.cir')).read_text()!=views[cell]['spice'] or (out/(cell+'.lef')).read_text()!=views[cell]['lef']:
            raise ValueError('Retained source view changed')
    scene=driver.layout_io.import_gds(out/'decoder.gds',driver.layout_io.ASSETS/'SG13G2.xml',top_cell=TOP,source_revision=expected['version'])
    scene['source']['path']='decoder.gds';scene.pop('parameters',None);scene.pop('parameter_bounds',None)
    scene.update(terminals=expected['terminals'],component_id=expected['component_id'],physical_qualified=False,scope='Unchanged source masks; private unrouted decoder')
    if not same(scene,json.loads(driver._text(out/'scene.json'))):raise ValueError('Displayed decoder geometry changed')
    witness.current();return expected


def oracle(cell,negative=False):
    cell=_cell(cell)
    if type(negative) is not bool:raise ValueError('Explicit recognition control required')
    devices=[]
    for line in SPICE[cell].splitlines()[1:-1]:
        row=line.split();params=dict(p.split('=') for p in row[6:])
        devices.append(dict(id=row[0],family=row[5],terminals=dict(zip('DGSB',row[1:5])),
            parameters={k: str(controls._si(params[k.lower()])*10**6) for k in ('W','L')}))
    return dict(schema='metahz.rfic-decoder-cell-oracle/1',version=VERSION,cell=cell,
        fixture_id=cell+('_missing_psd' if negative else '_positive')+'_decoder_v1',
        source_devices=devices,external_pins_um=deepcopy(PINS[cell]),negative=negative,
        mutation_layer=[14,0] if negative else None,source_circuit_changed=False,
        scope='Independent W/L graph and complete source M1 pin support; no diffusion/body/timing qualification',physical_qualified=False)


def prepare_fixtures(pdk_source,destination):
    import pya
    _,paths,views,witness=_views(pdk_source);out=_new(destination,pdk_source);records=[]
    for cell in CELLS:
        source,master=_source(paths,cell,pya)
        for negative in (False,True):
            frozen=oracle(cell,negative);folder=out/frozen['fixture_id'];folder.mkdir()
            layout=pya.Layout();layout.dbu=source.dbu;top=layout.create_cell(cell);top.copy_tree(master);top.flatten(True)
            layout.write(str(folder/'original.gds'));area=pya.Region(top.begin_shapes_rec(layout.layer(14,0))).area()
            if area<=0:raise ValueError('Actual PMOS recognition mask absent')
            if negative:layout.clear_layer(layout.layer(14,0))
            layout.write(str(folder/'layout.gds'));(folder/'reference.cir').write_text(views[cell]['spice'],encoding='utf-8',newline='\n')
            record=dict(oracle=frozen,pdk_source=str(Path(pdk_source).resolve()),source_paths={k:str(v) for k,v in paths.items()},
                source_dbu_um=source.dbu,removed_psd_area_dbu2=area if negative else 0,status='PREPARED_NOT_EXECUTED')
            retained=folder/'source';retained.mkdir()
            for key,path in paths.items():(retained/(key+path.suffix)).write_bytes(witness.files[path.absolute()])
            driver._write(folder/'fixture.json',record);validate_fixture(folder);records.append(str(folder))
    witness.current();return records


def validate_fixture(folder):
    import pya
    folder=Path(folder).resolve(strict=True);record=json.loads(driver._text(folder/'fixture.json'))
    frozen=oracle(record['oracle']['cell'],record['oracle']['negative'])
    _,paths,views,witness=_views(record['pdk_source']);witness.tree(folder)
    if not same(record['oracle'],frozen):raise ValueError('Independent decoder oracle changed')
    cell=frozen['cell'];source,master=_source(paths,cell,pya)
    layout=pya.Layout();layout.dbu=source.dbu;top=layout.create_cell(cell);top.copy_tree(master);top.flatten(True)
    area=pya.Region(top.begin_shapes_rec(layout.layer(14,0))).area()
    expected=dict(oracle=frozen,pdk_source=str(Path(record['pdk_source']).resolve()),source_paths={k:str(v) for k,v in paths.items()},
        source_dbu_um=source.dbu,removed_psd_area_dbu2=area if frozen['negative'] else 0,status='PREPARED_NOT_EXECUTED')
    if area<=0 or not same(record,expected) or (folder/'reference.cir').read_text()!=views[cell]['spice']:raise ValueError('Fixture source record changed')
    for key,path in paths.items():
        if (folder/'source'/(key+path.suffix)).read_bytes()!=path.read_bytes():raise ValueError('Fixture source bytes changed')
    for name in ('original.gds','layout.gds'):
        if name=='layout.gds' and frozen['negative']:layout.clear_layer(layout.layer(14,0))
        observed=pya.Layout();observed.read(str(folder/name))
        if observed.dbu!=layout.dbu or [c.name for c in observed.top_cells()]!=[cell]:raise ValueError('Fixture grid/top changed')
        exact._equal(exact._observed(layout,top,pya.Trans()),exact._observed(observed,observed.cell(cell),pya.Trans()))
    witness.current();return record


def prepare_native(folder,*,profile,destination):
    from . import extraction_request, extraction_backend
    record=validate_fixture(folder);frozen=record['oracle'];extraction_profile.validate_profile(profile)
    if profile.get('family_semantics_policy')!=extraction_profile.CONTROL_FAMILY_POLICY:raise ValueError('Explicit base-MOS control profile required')
    extraction_profile.control_authority(Path(record['pdk_source'])/'ihp-sg13g2/libs.tech/klayout/tech/lvs')
    if Path(profile['source_root']).resolve()!=Path(record['pdk_source']).resolve()/'ihp-sg13g2/libs.tech/klayout/tech/lvs':
        raise ValueError('Native profile must use this actual process deck')
    request=extraction_request.prepare('layout.gds','reference.cir',input_root=folder,top_cell=frozen['cell'],profile=profile,destination=destination,
        context={'mode':'process_fixture','parent_obligations':[]},required_families=controls.FAMILIES,
        source_binding={'project_id':'ihp_extractor_qualification','design_id':frozen['fixture_id'],'design_revision_id':VERSION,'architecture':'process_fixture'},
        geometry_artifact_id=frozen['fixture_id'],component_id=frozen['fixture_id'])
    extraction_backend.prepare(request,destination,profile=profile)
    return request


def assess(frozen,devices,supports,*,stage):
    """Independent source graph; observations may be synthetic only in tests."""
    if not same(frozen,oracle(frozen.get('cell'),frozen.get('negative'))):raise ValueError('Frozen cell oracle changed')
    issues=[]
    if (not isinstance(stage,dict) or stage.get('policy')!='source-grid-base-mos-wl-graph/v1'
        or stage.get('status')!='SOURCE_WL_GRAPH_AND_TERMINAL_SUPPORT_MATCH' or stage.get('issues')!=[]
        or stage.get('strict_inventory_replay_promoted') is not False):issues.append('SCOPED_STAGE_RELATION_NOT_ESTABLISHED')
    units=extraction_profile.FAMILIES['sg13_lv_nmos']['parameter_units'];actual=[]
    if len({d['id'] for d in devices})!=len(devices):issues.append('DUPLICATE_DEVICE_ID')
    for d in devices:
        params={p['name']:p['value'] for p in d['parameters']};terms={t['role']:t['net_id'] for t in d['terminals']}
        if (d['family'] not in controls.FAMILIES or set(params)!=set(units) or len(params)!=len(d['parameters'])
            or any(p['unit']!=units.get(p['name']) for p in d['parameters']) or set(terms)!=set('SGDB')
            or len(terms)!=len(d['terminals']) or any(not isinstance(n,str) or not n for n in terms.values())):
            issues.append('DEVICE_SCHEMA_OR_UNITS_INVALID')
        try:
            if any(controls._number(v)<0 for v in params.values()):issues.append('PARAMETER_INVALID')
        except (ValueError,ArithmeticError):issues.append('PARAMETER_INVALID')
        actual.append(dict(family=d['family'],parameters=params,terminals=terms))
    wanted=frozen['source_devices']
    if frozen['negative']:
        wanted=[d for d in wanted if d['family']=='sg13_lv_nmos']
        if len(actual)!=len(wanted) or any(d['family']!='sg13_lv_nmos' for d in actual):issues.append('PMOS_MASK_CONTROL_INVENTORY_CHANGED')
        if not issues and not any(all(controls.parameter_match(w['parameters'],a['parameters']) for w,a in zip(wanted,rows)) for rows in itertools.permutations(actual)):
            issues.append('UNRELATED_NMOS_DIMENSIONS_CHANGED')
    else:
        if len(actual)!=len(wanted):issues.append('DEVICE_COUNT_MISMATCH')
        if set(supports)!=set(frozen['external_pins_um']):issues.append('EXTERNAL_PIN_INVENTORY_CHANGED')
        pins={}
        for pin in frozen['external_pins_um']:
            nets=supports.get(pin,[])
            if not isinstance(nets,list) or len(nets)!=1 or not isinstance(nets[0],str) or not nets[0]:issues.append('FINITE_PIN_SUPPORT_NOT_UNIQUE')
            else:pins[pin]=nets[0]
        if len(set(pins.values()))!=len(pins):issues.append('EXTERNAL_PIN_SHORT')
        def match(index,remaining,nets):
            if index==len(wanted):return True
            w=wanted[index]
            for i in remaining:
                a=actual[i]
                if w['family']!=a['family']:continue
                for swap in (False,True):
                    if not controls.parameter_match(w['parameters'],a['parameters'],swapped=swap):continue
                    bound=dict(nets);okay=True
                    for role,intended in w['terminals'].items():
                        other={'D':'S','S':'D'}.get(role,role) if swap else role;seen=a['terminals'][other]
                        if (intended in bound and bound[intended]!=seen) or (intended not in bound and seen in bound.values()):okay=False;break
                        bound[intended]=seen
                    if okay and match(index+1,[j for j in remaining if j!=i],bound):return True
            return False
        if not issues and not match(0,list(range(len(actual))),pins):issues.append('SOURCE_CELL_GRAPH_MISMATCH')
    return dict(assertion='FAIL' if issues else 'PASS',issues=sorted(set(issues)),
        intended_circuit_verdict='FAIL' if issues or frozen['negative'] else 'PASS',
        defect_observed=not issues if frozen['negative'] else None,
        source_graph_verified=not issues and not frozen['negative'],
        scope=frozen['scope'],strict_inventory_replay_promoted=False,
        physical_qualified=False,body_access_qualified=False,diffusion_parameters_qualified=False,
        driver_timing_qualified=False,rf_qualified=False)


def inspect_native(job,folder):
    """Read existing owned extraction only; never dispatch or rewrite imports."""
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_request,extraction_backend,extraction_database as database
    from .extraction_queries import _read
    folder=Path(folder).resolve(strict=True);root=Path(job).resolve(strict=True)
    record=validate_fixture(folder);frozen=record['oracle'];cell=frozen['cell'];negative=frozen['negative']
    _,paths,_,witness=_views(record['pdk_source']);witness.tree(folder);witness.tree(root)
    request=yaml_io.read_yaml(root/'request.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_request.validate_staged(request,root)
    binding={'project_id':'ihp_extractor_qualification','design_id':frozen['fixture_id'],'design_revision_id':VERSION,'architecture':'process_fixture'}
    if (request['geometry_artifact_id']!=frozen['fixture_id'] or request['component_id']!=frozen['fixture_id']
        or request['top_cell']!=cell or request['source_binding']!=binding or request['source_revision_id']!=VERSION
        or request['required_families']!=controls.FAMILIES or request['context']!={'mode':'process_fixture','parent_obligations':[]}
        or Path(request['inputs']['layout']['source_path']).resolve()!=folder/'layout.gds'
        or Path(request['inputs']['intended']['source_path']).resolve()!=folder/'reference.cir'):
        raise ValueError('Exact decoder fixture/request binding required')
    plan=yaml_io.read_yaml(root/'extraction-plan.yaml',max_bytes=database.MAX_JSON_BYTES);profile=extraction_profile.validate_profile(plan['profile'])
    if profile.get('family_semantics_policy')!=extraction_profile.CONTROL_FAMILY_POLICY:raise ValueError('Exact control family profile required')
    if Path(profile['source_root']).resolve()!=Path(record['pdk_source']).resolve()/'ihp-sg13g2/libs.tech/klayout/tech/lvs':
        raise ValueError('Native profile differs from original process deck')
    seen=set();current=profile
    while True:
        p=Path(current['profile_root']).resolve(strict=True)
        if p in seen:raise ValueError('Cyclic native profile provenance')
        seen.add(p);witness.tree(p);witness.file(current['executable'])
        for member in current['files']:witness.file(Path(current['source_root'])/member['path'])
        if 'family_semantics_parent' not in current:break
        current=yaml_io.read_yaml(p/current['family_semantics_parent']['record'])
    extraction_backend.collect(plan,exit_code=0)
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    if (result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'}
        or result['reduction_map']!=[] or result['recognition']['status']!=('incomplete' if negative else 'complete')):
        raise ValueError('Exact recognition-only scope required')
    for row in result['diagnostics']:
        if row['code'] in ('REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'):continue
        if negative and row['code']=='MANDATORY_FAMILY_NOT_RECOGNIZED' and row.get('families')==['sg13_lv_pmos']:continue
        raise ValueError('Unexpected native fixture diagnostic: '+row['code'])
    raw=json.loads((root/'native/raw-extraction.json').read_text());bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(root/'native/result.l2n'))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=cell,
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    if 'metal1_con' not in bindings or sum(r['name']=='metal1_con' for r in saved['layers'])!=1:raise ValueError('Admitted Metal1 support unavailable')
    layer=_read(native,'polygons_by_name','metal1_con');regions={}
    for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
        if _read(circuit,'name')!=cell:raise ValueError('Exact flat cell required')
        for net in _read(circuit,'each_net'):regions[f'saved.c{ci}.n{_read(net,"cluster_id")}']=_read(native,'shapes_of_net',net,layer,False)
    supports={}
    for pin,rects in frozen['external_pins_um'].items():
        region=pya.Region()
        for rect in rects:region+=controls._box(rect,request['dbu_um'])
        supports[pin]=sorted(n for n,r in regions.items() if r is not None and (region-r).is_empty())
    expected=[d for d in frozen['source_devices'] if not negative or d['family']=='sg13_lv_nmos']
    stage=controls.stage_relation(raw,saved,source_devices=[{'family':d['family'],'parameters':d['parameters']} for d in expected],
        source_dbu_um=record['source_dbu_um'],deck=root/'native/deck')
    assessment=assess(frozen,stage['projected_saved_devices'],supports,stage=stage)
    answer=dict(schema='metahz.rfic-decoder-cell-assessment/1',oracle=frozen,assessment=assessment,
        request_binding={k:request[k] for k in database.IDENTITY},external_pin_native_support=supports,
        raw_saved_comparison=database.compare(raw,saved),source_wl_stage_relation=stage,saved_inventory=saved,
        normalized_diagnostics=deepcopy(result['diagnostics']),physical_qualified=False)
    witness.current();return answer
