"""Unchanged process buffer pair for one canonical control channel.

This creates an inspection candidate, never a routed parent or an evaluated
driver. Two independently driven buffers preserve the controller's both-low
BREAK/FAULT command. No process execution or model installation occurs here.
"""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import re

from metaclaw_core import rfdesign
from metaclaw_core.rfdesign.records import has_errors, identifier
from metaclaw_core.rfic_control import physical as control_physical
from metaclaw_core.rfic_control.register_spec import channel_bit_map, control_interface_spec
from metaclaw_solvers.rfic_amplifier import layout as layout_io

SCHEMA = 'metahz.rfic-process-control-driver/1'
VERSION = 'ihp-independent-buffer-pair-v1'
CELL = 'sg13g2_buf_1'
TOP = 'METACLAW_DRIVER_CH00'
LIBRARY = Path('ihp-sg13g2/libs.ref/sg13g2_stdcell')
LIMIT = 32 * 1024**2
# Reviewed complete source subcircuit: retain all diffusion parameters, not just W/L.
REVIEWED_SPICE = '''.subckt sg13g2_buf_1 X A VDD VSS
XN0 net1 A VSS VSS sg13_lv_nmos w=550.00n l=130.00n ng=1 ad=1.87e-13 as=1.87e-13 pd=1.78e-06 ps=1.78e-06 m=1
XN1 X net1 VSS VSS sg13_lv_nmos w=740.00n l=130.00n ng=1 ad=2.516e-13 as=2.516e-13 pd=2.16e-06 ps=2.16e-06 m=1
XP1 X net1 VDD VDD sg13_lv_pmos w=1.12u l=130.00n ng=1 ad=3.808e-13 as=3.808e-13 pd=2.92e-06 ps=2.92e-06 m=1
XP0 net1 A VDD VDD sg13_lv_pmos w=840.00n l=130.00n ng=1 ad=2.856e-13 as=2.856e-13 pd=2.36e-06 ps=2.36e-06 m=1
.ends'''


def _text(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError('Bounded local process source required: ' + path.name)
    return path.read_text(encoding='utf-8')


def source_views(pdk_source):
    """Inspect only the reviewed actual cell views; no new or inferred models."""
    root = Path(pdk_source).resolve(strict=True)
    library = root / LIBRARY
    spice = _text(library/'spice/sg13g2_stdcell.spice')
    matches = re.findall(r'^\.subckt sg13g2_buf_1\b[^\n]*\n.*?^\.ends[^\n]*', spice, re.M | re.S)
    if len(matches) != 1 or matches[0].split() != REVIEWED_SPICE.split():
        raise ValueError('Reviewed complete buffer SPICE source changed')
    lef_path = library/'lef/sg13g2_stdcell.lef'
    lef = _text(lef_path)
    blocks = re.findall(r'^MACRO sg13g2_buf_1\s*\n.*?^END sg13g2_buf_1\s*$', lef, re.M | re.S)
    site = re.search(r'^SITE\s+CoreSite\s*\n.*?SIZE\s+([\d.]+)\s+BY\s+([\d.]+)\s*;.*?^END\s+CoreSite', lef, re.M | re.S)
    cell = control_physical.read_cell_lef(lef_path).get(CELL)
    if (len(blocks) != 1 or not site or not cell or set(cell['pins']) != {'A', 'X', 'VDD', 'VSS'}
            or [cell['width_um'], cell['height_um']] != [1.92, 3.78]
            or list(map(float, site.groups())) != [.48, 3.78]):
        raise ValueError('Reviewed process cell/site/pin interface changed')
    for pin, direction, use in [('A','INPUT','SIGNAL'), ('X','OUTPUT','SIGNAL'),
                                ('VDD','INOUT','POWER'), ('VSS','INOUT','GROUND')]:
        view = cell['pins'][pin]
        if view['direction'] != direction or view['use'] != use or any(r['layer'] != 'Metal1' for r in view['rectangles']):
            raise ValueError('Reviewed buffer pin role/layer changed')
    obs = re.search(r'^\s+OBS\s*\n(.*?)^\s+END\s*$', blocks[0], re.M | re.S)
    if not obs:
        raise ValueError('Actual cell obstructions are required')
    liberty = _text(library/'lib/sg13g2_stdcell_typ_1p20V_25C.lib')
    if not all(re.search(pattern, liberty) for pattern in
               [r'nom_voltage\s*:\s*1\.2\s*;', r'nom_temperature\s*:\s*25\s*;',
                r'cell\s*\(sg13g2_buf_1\)', r'voltage_unit\s*:\s*"1V"']):
        raise ValueError('Actual nominal standard-cell characterization is missing')
    verilog = _text(library/'verilog/sg13g2_stdcell.v')
    functional = re.search(r'^module sg13g2_buf_1\s*\(X, A\);(.*?)\bendmodule', verilog, re.M | re.S)
    if not functional or not re.search(r'\bbuf\s*\(X, A\)', functional[1]):
        raise ValueError('Reviewed noninverting cell function changed')
    gds = library/'gds/sg13g2_stdcell.gds'
    if not gds.is_file() or gds.stat().st_size > LIMIT:
        raise ValueError('Bounded actual standard-cell GDS required')
    return dict(root=root, gds=gds, spice=matches[0]+'\n', lef=blocks[0]+'\n',
                cell=cell, site_um=[.48, 3.78], obstruction_source=obs[1],
                source_files={key:str(LIBRARY/relative) for key,relative in {
                    'spice':'spice/sg13g2_stdcell.spice', 'lef':'lef/sg13g2_stdcell.lef',
                    'gds':'gds/sg13g2_stdcell.gds', 'verilog':'verilog/sg13g2_stdcell.v',
                    'liberty':'lib/sg13g2_stdcell_typ_1p20V_25C.lib'}.items()})


def _plan(project, views, artifact_id):
    if has_errors(rfdesign.validate_project(project)):
        raise ValueError('Valid canonical RF design project required')
    identifier(artifact_id, 'driver artifact_id')
    mapping = channel_bit_map()[0]
    phase_instances=[row for row in project['design']['instances']
                     if row['channel_id']==mapping['channel_id'] and row['master_id']=='master_phase_cell_placeholder']
    if len(phase_instances)!=1:
        raise ValueError('Canonical channel must contain exactly one phase instance')
    spec = control_interface_spec(project['revision']['design_revision_id'], project['architecture'])
    component = 'control_driver_' + mapping['channel_id']
    pitch = views['cell']['width_um'] + views['site_um'][0]
    instances = []
    for index, name in enumerate(('SEL', 'SEL_N')):
        # Independent inputs are essential: BREAK/FAULT must propagate 0/0.
        instances.append(dict(id=component+'.'+name, cell_type=CELL, origin_um=[round(index*pitch, 6),0.],
            orientation='N', source_output=mapping['driver_outputs'][name],
            circuit_instance='X'+name, connections={'X':'OUT_'+name, 'A':name, 'VDD':'VDD', 'VSS':'VSS'}))
    return dict(schema=SCHEMA, generator_revision=VERSION, artifact_id=artifact_id,
        source_binding={k:project[k] for k in ('project_id','design_id','architecture')} |
            {'design_revision_id':project['revision']['design_revision_id']},
        component_id=component, channel_mapping=mapping, target_phase_component_id=phase_instances[0]['id'], top_cell=TOP,
        control_interface={'source_schema':spec['schema'], 'driver_interface':deepcopy(spec['driver_interface']),
            'ports':['SEL','SEL_N','VDD','VSS','OUT_SEL','OUT_SEL_N'],
            'implemented_transfer':'two independent noninverting standard cells; no complement generated',
            'both_low_command_preserved':True, 'rf_enable_driver_implemented':False},
        nominal_characterization={'voltage_V':1.2,'temperature_C':25,
            'source_file':views['source_files']['liberty'],
            'scope':'Nominal library condition, not target supply, gate-stress or loaded timing qualification'},
        source_files=deepcopy(views['source_files']), instances=instances,
        source_cell=deepcopy(views['cell']), source_site_um=views['site_um'],
        source_obstructions_lef=views['obstruction_source'],
        ownership={'standard_cell':'Actual four-transistor SPICE per occurrence; unchanged GDS master',
            'intrinsic_devices':'Owned by process compact models; no duplicated intrinsic EM model',
            'new_access_routes':[], 'parent_rails':'Intended circuit nets only; the two physical rails are not connected',
            'body_domain':'Existing cell ties only; whole-die substrate identity and return unqualified'},
        parent_routes=[], parent_adopted=False, inspection_only=True,
        native_status='NOT_EXECUTED', electrical_status='NOT_EXECUTED',
        native_ready=False, physical_qualified=False, rf_qualified=False,
        blockers=['STANDARD_CELL_NMOS_PMOS_NATIVE_QUALIFICATION_PENDING','PARENT_CONTROL_ROUTES_MISSING',
                  'SUPPLY_RETURN_GRID_MISSING','ACTUAL_GATE_LOAD_AND_ACCESS_UNEXTRACTED',
                  'LEVEL_COMPATIBILITY_AND_STRESS_UNQUALIFIED','DRC_LVS_TIMING_NOT_EXECUTED'],
        paths={'gds':'driver.gds','circuit':'driver.cir','cell_spice':'source-cell.cir',
               'cell_lef':'source-cell.lef','source_project':'source-project.json','scene':'scene.json','manifest':'driver.json'})


def circuit_text(views):
    return (views['spice']+'\n* Actual independent buffers; rails and parent routes remain external.\n'
            f'.subckt {TOP} SEL SEL_N VDD VSS OUT_SEL OUT_SEL_N\n'
            f'XSEL OUT_SEL SEL VDD VSS {CELL}\n'
            f'XSEL_N OUT_SEL_N SEL_N VDD VSS {CELL}\n'
            f'.ends {TOP}\n')


def _units(value, dbu):
    exact = Fraction(str(value)) / Fraction(str(dbu))
    rounded = round(exact)
    if abs(exact-rounded) > Fraction(1, 1000000):
        raise ValueError('Cell placement or pin is off the exact source DBU')
    return rounded


def _geometry_check(layout, top, source, master, plan, api):
    from .channel_layout import _observed, _equal
    instances = list(top.each_inst())
    if len(instances) != 2 or any(not top.shapes(i).is_empty() for i in layout.layer_indices()):
        raise ValueError('Driver top must contain exactly two unchanged instances and no new shapes')
    observed = []
    for item in instances:
        if layout.cell(item.cell_index).name != CELL or item.is_regular_array():
            raise ValueError('Unexpected driver master or array replication')
        if item.cplx_trans.mag != 1 or item.cplx_trans.angle != 0:
            raise ValueError('Driver scaling/rotation is not permitted')
        observed.append((item.trans.rot, item.trans.is_mirror(), item.trans.disp.x, item.trans.disp.y))
    expected = [(0,False,*[_units(v,layout.dbu) for v in row['origin_um']]) for row in plan['instances']]
    if sorted(observed) != sorted(expected):
        raise ValueError('Driver occurrence transform changed')
    selected = layout.cell(CELL)
    if selected is None or layout.dbu != source.dbu:
        raise ValueError('Source DBU or cell identity changed')
    _equal(_observed(layout,selected,api.Trans()), _observed(source,master,api.Trans()))
    return {'source_master_masks_and_text_preserved':True, 'independent_occurrences':2,
            'native_device_extraction':False, 'electrical_connectivity_verified':False}


def _pins(plan, views, layout, api):
    master=layout.cell(CELL)
    metal=api.Region(master.begin_shapes_rec(layout.layer(8,0)))
    terminals=[]
    for row in plan['instances']:
        x,y=row['origin_um']
        for pin,view in views['cell']['pins'].items():
            polygons=[];region=api.Region()
            for rect in view['rectangles']:
                a,b,c,d=rect['bounds_um']
                region.insert(api.Box(*[_units(v,layout.dbu) for v in (a,b,c,d)]))
                polygons.append({'layer':'Metal1','source_bounds_um':[a,b,c,d],
                    'outer_um':[[x+a,y+b],[x+c,y+b],[x+c,y+d],[x+a,y+d]],'holes_um':[]})
            overlap=region & metal
            support='full' if (region-metal).is_empty() else 'none' if overlap.is_empty() else 'partial'
            terminals.append(dict(id=row['id']+'.'+pin,instance_id=row['id'],terminal=pin,
                intended_net=row['connections'][pin],direction=view['direction'],use=view['use'],
                polygons=polygons,source='actual LEF pin union; checked against unchanged source Metal1',
                source_metal_support=support,physical_net_verified=False,
                external_routing='not_implemented'))
    return terminals


def _write(path, value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def _scene(root, plan):
    scene=layout_io.import_gds(root/'driver.gds',layout_io.ASSETS/'SG13G2.xml',top_cell=TOP,source_revision=plan['generator_revision'])
    scene['source']['path']='driver.gds'  # owned artifact member; relocation is not a geometry edit
    # The shared GDS reader's amplifier-specific default sizing is inapplicable.
    scene.pop('parameters',None);scene.pop('parameter_bounds',None)
    scene.update(component_id=plan['component_id'],design_revision_id=plan['source_binding']['design_revision_id'],
                 terminals=plan['terminals'],physical_qualified=False,
                 coverage={'scope':'Two unchanged process buffer cells; no parent routes',
                           'evidence':'source_only','drc':'not_run','lvs':'not_run',
                           'passive_em':'not_extracted','transistor_mask_correspondence':'unverified'})
    return scene


def build(destination, *, project, pdk_source, artifact_id, layout_api=None):
    """Create a separate copy-on-write source candidate; never launch a solver."""
    views=source_views(pdk_source);plan=_plan(project,views,artifact_id)
    if layout_api is None:
        import pya as layout_api
    source=layout_api.Layout();source.read(str(views['gds']));master=source.cell(CELL)
    if master is None:raise ValueError('Reviewed GDS master is missing')
    native=layout_api.Layout();native.dbu=source.dbu
    selected=native.create_cell(CELL);selected.copy_tree(master)
    top=native.create_cell(TOP)
    for row in plan['instances']:
        xy=[_units(v,native.dbu) for v in row['origin_um']]
        top.insert(layout_api.CellInstArray(selected.cell_index(),layout_api.Trans(0,False,*xy)))
    _geometry_check(native,top,source,master,plan,layout_api)
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    native.write(str(root/'driver.gds'))
    (root/'source-cell.cir').write_text(views['spice'],encoding='utf-8')
    (root/'source-cell.lef').write_text(views['lef'],encoding='utf-8')
    (root/'driver.cir').write_text(circuit_text(views),encoding='utf-8')
    _write(root/'source-project.json',project)
    check=layout_api.Layout();check.read(str(root/'driver.gds'))
    plan['geometry_check']=_geometry_check(check,check.cell(TOP),source,master,plan,layout_api)
    plan['dbu_um']=check.dbu;plan['terminals']=_pins(plan,views,check,layout_api)
    scene=_scene(root,plan)
    # Hierarchy locators are source identity; no per-transistor mask association or nets are invented.
    plan['scene_scope']='Exact source masks and hierarchy; transistor-to-mask correspondence unverified'
    _write(root/'scene.json',scene);_write(root/'driver.json',plan)
    return plan


def verify(destination, *, pdk_source, layout_api=None):
    """Reopen against retained local sources; not a native extraction/LVS claim."""
    root=Path(destination).resolve(strict=True)
    record=json.loads(_text(root/'driver.json'));project=json.loads(_text(root/'source-project.json'))
    views=source_views(pdk_source);expected=_plan(project,views,record.get('artifact_id'))
    if set(record)!=set(expected)|{'geometry_check','dbu_um','terminals','scene_scope'}:
        raise ValueError('Unexpected driver manifest fields')
    for key,value in expected.items():
        if record.get(key)!=value:raise ValueError('Driver metadata/source binding changed: '+key)
    if (_text(root/'source-cell.cir')!=views['spice'] or _text(root/'source-cell.lef')!=views['lef']
            or _text(root/'driver.cir')!=circuit_text(views)):
        raise ValueError('Driver circuit or retained cell source changed')
    if layout_api is None:
        import pya as layout_api
    source=layout_api.Layout();source.read(str(views['gds']))
    native=layout_api.Layout();native.read(str(root/'driver.gds'))
    top=native.cell(TOP);master=source.cell(CELL)
    if top is None or master is None:raise ValueError('Driver/source top cell missing')
    checks=_geometry_check(native,top,source,master,expected,layout_api)
    if record.get('geometry_check')!=checks or record.get('dbu_um')!=native.dbu or record.get('terminals')!=_pins(expected,views,native,layout_api):
        raise ValueError('Driver finite pin/geometry record changed')
    if record['scene_scope']!='Exact source masks and hierarchy; transistor-to-mask correspondence unverified':
        raise ValueError('Driver inspection scope changed')
    scene=_scene(root,record)
    if json.loads(_text(root/'scene.json'))!=scene:raise ValueError('Driver displayed source scene changed')
    return {'schema':'metahz.rfic-control-driver-reopen/1','artifact_id':record['artifact_id'],
            'source_binding':record['source_binding'],'source_reopened':True,**checks,
            'native_ready':False,'physical_qualified':False,'parent_adopted':False}


EXTRACTION_CONTEXT = {'mode':'component_local_with_parent_obligations',
    'parent_obligations':['PARENT_CONTROL_ROUTES_MISSING','SUPPLY_RETURN_GRID_MISSING',
                          'BODY_DOMAIN_UNQUALIFIED','ACTUAL_GATE_LOAD_AND_ACCESS_UNEXTRACTED']}


def _fixture_capability(capability, profile):
    """Reinspect owned fixture jobs; a caller-provided PASS is never authority."""
    from metaclaw_core import yaml_io
    from . import extraction_control_fixtures as controls, extraction_profile
    extraction_profile.validate_profile(profile)
    if profile.get('family_semantics_policy') != extraction_profile.CONTROL_FAMILY_POLICY:
        raise ValueError('Admitted digital control family profile required')
    if not isinstance(capability,dict) or set(capability)!={'positive','negative'}:
        raise ValueError('Both actual source-bound cell controls required')
    evidence={}
    for kind,negative in [('positive',False),('negative',True)]:
        row=capability[kind]
        if not isinstance(row,dict) or set(row)!={'job','fixture'}:
            raise ValueError('Explicit owned job and fixture paths required')
        plan=yaml_io.read_yaml(Path(row['job'])/'extraction-plan.yaml',max_bytes=LIMIT)
        if plan['profile']!=profile:raise ValueError('Fixture capability uses a different profile')
        record=controls.inspect(row['job'],row['fixture'])
        if (record['oracle']['fixture_id']!=controls.fixture_id(negative)
                or record['assessment']['assertion']!='PASS'):
            raise ValueError('Actual buffer recognition/graph capability not established: '+kind)
        evidence[kind]={'job':str(Path(row['job']).resolve()),
                        'fixture':str(Path(row['fixture']).resolve()),
                        'request_binding':record['request_binding'],
                        'scope':record['assessment']['scope']}
    return evidence


def prepare_extraction(driver_root, *, pdk_source, profile, capability, destination):
    """Prepare a source-identical flat analysis view, after actual fixture checks.

    No native launch, rail repair or parent adoption. The unchanged shared-rail
    circuit intent is retained even though the source GDS has separated rails.
    """
    import pya
    from . import extraction_request, extraction_backend, extraction_control_fixtures as controls
    from .channel_layout import _observed, _equal
    source=Path(driver_root).resolve(strict=True)
    record=_verified_candidate_record(source,pdk_source=pdk_source)
    evidence=_fixture_capability(capability,profile)
    # Admission is complete before creating any preparation directory.
    target=Path(destination).resolve();target.mkdir(parents=True,exist_ok=False)
    inputs=target/'source';inputs.mkdir()
    original=pya.Layout();original.read(str(source/'driver.gds'))
    flattened=pya.Layout();flattened.dbu=original.dbu
    top=flattened.create_cell(TOP);top.copy_tree(original.cell(TOP));top.flatten(True)
    _equal(_observed(flattened,top,pya.Trans()),_observed(original,original.cell(TOP),pya.Trans()))
    flattened.write(str(inputs/'driver-flat.gds'))
    reopened=pya.Layout();reopened.read(str(inputs/'driver-flat.gds'))
    _equal(_observed(reopened,reopened.cell(TOP),pya.Trans()),_observed(original,original.cell(TOP),pya.Trans()))
    (inputs/'driver.cir').write_text(_text(source/'driver.cir'),encoding='utf-8')
    request=extraction_request.prepare('driver-flat.gds','driver.cir',input_root=inputs,
        top_cell=TOP,profile=profile,destination=target/'job',context=deepcopy(EXTRACTION_CONTEXT),
        source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],
        component_id=record['component_id'],required_families=controls.FAMILIES)
    # A request alone is not a runnable prepared job. Stage the existing native
    # backend/deck and its bound plan before reporting successful preparation.
    extraction_backend.prepare(request,target/'job',profile=profile)
    _write(target/'preparation.json',{'schema':'metahz.rfic-control-driver-extraction-preparation/1',
        'driver_root':str(source),'pdk_source':str(Path(pdk_source).resolve()),
        'capability':evidence,'request_id':request['request_id'],
        'expected_device_count':8,'analysis_masks_and_text_preserved':True,
        'shared_rails_are_circuit_intent_only':True,'native_executed':False,
        'physical_qualified':False,'parent_adopted':False})
    return request


def assess_occurrences(record, devices, pin_support, *, stage):
    """Bounded graph matching from full finite pin support, never net labels.

    Pure observations may be used in explicitly synthetic tests. File-level
    inspect_extraction establishes their owned native source independently.
    """
    from itertools import combinations
    from . import extraction_control_fixtures as controls
    issues=[];occurrences=[];used=set()
    expected_pins={t['id'] for t in record['terminals']}
    if set(pin_support)!=expected_pins:issues.append('FINITE_PIN_INVENTORY_MISMATCH')
    if len(devices)!=8 or len({d['id'] for d in devices})!=8:issues.append('EIGHT_DISTINCT_DEVICES_REQUIRED')
    if (not isinstance(stage,dict) or stage.get('policy')!='source-grid-base-mos-wl-graph/v1'
        or stage.get('status')!='SOURCE_WL_GRAPH_AND_TERMINAL_SUPPORT_MATCH'
        or stage.get('issues')!=[] or stage.get('strict_inventory_replay_promoted') is not False):
        issues.append('RAW_SAVED_SCOPED_STAGE_RELATION_UNAVAILABLE')
    oracle=controls.frozen_oracle(controls.fixture_id())
    for occurrence in record['instances']:
        pins={pin:pin_support.get(occurrence['id']+'.'+pin,[]) for pin in controls.PINS}
        candidates=[]
        if not issues:
            for rows in combinations(devices,4):
                result=controls.assess(oracle,list(rows),pins,replay_established=False,stage=stage)
                if result['assertion']=='PASS':candidates.append([row['id'] for row in rows])
        unique=len(candidates)==1
        if not unique:issues.append('OCCURRENCE_GRAPH_UNAVAILABLE_OR_AMBIGUOUS:'+occurrence['id'])
        elif used.intersection(candidates[0]):issues.append('DEVICE_REUSED_BETWEEN_OCCURRENCES')
        if unique:used.update(candidates[0])
        occurrences.append({'instance_id':occurrence['id'],'source_cell':CELL,
            'device_ids':candidates[0] if unique else [],'finite_pin_support':pins,
            'source_graph_verified':unique,'physical_qualified':False})
    if len(used)!=8:issues.append('DEVICE_INVENTORY_NOT_EXACTLY_PARTITIONED')
    rails=[]
    for pin in ('VDD','VSS'):
        observed=[pin_support.get(row['id']+'.'+pin,[]) for row in record['instances']]
        relation=('UNAVAILABLE_OR_AMBIGUOUS' if any(len(n)!=1 for n in observed)
                  else 'SAME_SAVED_NATIVE_NET' if observed[0]==observed[1] else 'DISTINCT_SAVED_NATIVE_NETS')
        rails.append({'intended_net':pin,'observed_net_ids':observed,'relation':relation,
                      'shared_circuit_intent_satisfied':relation=='SAME_SAVED_NATIVE_NET'})
    # A shared net label or even saved net identity is not a hard physical bridge.
    # Independent source pin regions are retained for the separate geometry test.
    return {'schema':'metahz.rfic-control-driver-observation/1','occurrences':occurrences,
        'observed_device_count':len(devices),'occurrence_graphs_verified':not issues,
        'issues':sorted(set(issues)),'rail_observations':rails,
        'shared_rail_intent_verdict':('FAIL' if any(r['relation']=='DISTINCT_SAVED_NATIVE_NETS' for r in rails)
            else 'PASS_AT_SAVED_NET_LEVEL_ONLY' if all(r['shared_circuit_intent_satisfied'] for r in rails)
            else 'NOT_ESTABLISHED'),
        'parent_routes_verified':False,'body_access_qualified':False,
        'physical_qualified':False,'rf_qualified':False,'driver_timing_qualified':False,
        'intended_parent_circuit_verdict':'NOT_ESTABLISHED',
        'limitations':['Source shared rails remain circuit intent; no physical route is inferred from labels.',
                      'Cell W/L and topology scope excludes diffusion metrics, timing and body-domain closure.']}


def _finite_pin_support(record, regions, dbu, api):
    """Whole original finite pin unions, including each rectangle; no anchors."""
    supports={}
    for terminal in record['terminals']:
        region=api.Region()
        for polygon in terminal['polygons']:
            points=[api.Point(*[_units(v,dbu) for v in xy]) for xy in polygon['outer_um']]
            region.insert(api.Polygon(points))
        if region.is_empty():raise ValueError('Finite original source pin union required')
        supports[terminal['id']]=sorted(n for n,r in regions.items() if r is not None and (region-r).is_empty())
    return supports


def _rail_island_support(record, regions, dbu, api):
    """A single planar conductor island must contain both complete pin unions."""
    result=[]
    for pin in ('VDD','VSS'):
        union=api.Region()
        for terminal in record['terminals']:
            if terminal['terminal']!=pin:continue
            for polygon in terminal['polygons']:
                union.insert(api.Polygon([api.Point(*[_units(v,dbu) for v in xy]) for xy in polygon['outer_um']]))
        if union.is_empty():raise ValueError('Both complete source rail pins required')
        supports=[]
        for net,region in regions.items():
            if region is None:continue
            merged=region.merged()
            if any((union-api.Region(polygon)).is_empty() for polygon in merged.each()):supports.append(net)
        result.append({'intended_net':pin,'single_island_support_ids':sorted(supports),
            'single_island_covers_both_full_pins':len(supports)==1})
    return result


def inspect_extraction(preparation_root):
    """Read an owned completed extraction, retaining strict and scoped replay.

    Does not launch extraction or mutate the generated driver candidate. Native
    collection/import may create its normal append-only job evidence records.
    """
    import pya
    from metaclaw_core import yaml_io
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_request, extraction_profile, extraction_backend, extraction_results
    from . import extraction_database as database, extraction_control_fixtures as controls
    from .channel_layout import _observed, _equal
    from .extraction_queries import _read
    root=Path(preparation_root).resolve(strict=True)
    preparation=json.loads(_text(root/'preparation.json'));source=Path(preparation['driver_root']).resolve(strict=True)
    if preparation.get('schema')!='metahz.rfic-control-driver-extraction-preparation/1':
        raise ValueError('Exact driver preparation record required')
    record=_verified_candidate_record(source,pdk_source=preparation['pdk_source']);job=root/'job'
    request=yaml_io.read_yaml(job/'request.yaml',max_bytes=LIMIT)
    extraction_request.validate_staged(request,job)
    plan=yaml_io.read_yaml(job/'extraction-plan.yaml',max_bytes=LIMIT)
    profile=extraction_profile.validate_profile(plan['profile'])
    capability={key:{field:value[field] for field in ('job','fixture')}
                for key,value in preparation['capability'].items()}
    if _fixture_capability(capability,profile)!=preparation['capability']:
        raise ValueError('Retained cell capability changed')
    if (request['request_id']!=preparation['request_id'] or request['source_binding']!=record['source_binding']
        or request['source_revision_id']!=record['source_binding']['design_revision_id']
        or request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!=record['component_id']
        or request['top_cell']!=TOP or request['context']!=EXTRACTION_CONTEXT
        or request['required_families']!=controls.FAMILIES
        or request['profile_id']!=profile['profile_id']
        or Path(request['inputs']['layout']['source_path']).resolve()!=root/'source/driver-flat.gds'
        or Path(request['inputs']['intended']['source_path']).resolve()!=root/'source/driver.cir'):
        raise ValueError('Extraction request differs from exact driver source/context')
    if _text(root/'source/driver.cir')!=_text(source/'driver.cir'):
        raise ValueError('Intended circuit changed during preparation')
    original=pya.Layout();original.read(str(source/'driver.gds'))
    flat=pya.Layout();flat.read(str(root/'source/driver-flat.gds'))
    if flat.dbu!=original.dbu or flat.cell(TOP) is None or list(flat.cell(TOP).each_inst()):
        raise ValueError('Exact flat source analysis view required')
    _equal(_observed(flat,flat.cell(TOP),pya.Trans()),_observed(original,original.cell(TOP),pya.Trans()))
    extraction_backend.collect(plan,exit_code=0)
    result=(yaml_io.read_yaml(job/'result.yaml',max_bytes=LIMIT) if (job/'result.yaml').exists()
            else extraction_results.import_result(job,profile=profile))
    extraction_evidence.inspect_result(result,request=request,artifact_root=job)
    if (result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'}
        or result['reduction_map']!=[] or result['recognition']['status']!='complete'):
        raise ValueError('Exact complete unreduced recognition-only scope required')
    parent_diagnostic={'code':'PARENT_CONTEXT_UNCLOSED',
                       'obligations':deepcopy(EXTRACTION_CONTEXT['parent_obligations'])}
    parent_rows=[row for row in result['diagnostics'] if row.get('code')=='PARENT_CONTEXT_UNCLOSED']
    if parent_rows!=[parent_diagnostic]:
        raise ValueError('Driver parent diagnostic must retain exact frozen obligations once')
    for row in result['diagnostics']:
        if row==parent_diagnostic:continue
        if row['code'] not in ('REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'):
            raise ValueError('Unexpected driver native diagnostic: '+row['code'])
    raw=json.loads(_text(job/'native/raw-extraction.json'))
    bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(job/'native/result.l2n'))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=TOP,
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    if 'metal1_con' not in bindings or sum(r['name']=='metal1_con' for r in saved['layers'])!=1:
        raise ValueError('Source-bound saved Metal1 conductor required')
    layer=_read(native,'polygons_by_name','metal1_con');regions={}
    for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
        if _read(circuit,'name')!=TOP:raise ValueError('Only exact flattened driver top admitted')
        for net in _read(circuit,'each_net'):
            regions[f'saved.c{ci}.n{_read(net,"cluster_id")}']=_read(native,'shapes_of_net',net,layer,False)
    supports=_finite_pin_support(record,regions,request['dbu_um'],pya)
    stage=controls.stage_relation(raw,saved,source_devices=deepcopy(controls.DEVICES)*2,
                                 source_dbu_um=record['dbu_um'],deck=job/'native/deck')
    assessed=assess_occurrences(record,stage['projected_saved_devices'],supports,stage=stage)
    # Repeated VDD/VSS text is retained verbatim; this source has no added rails.
    source_m1=pya.Region(flat.cell(TOP).begin_shapes_rec(flat.layer(8,0)))
    source_m1.merge()
    source_support=_rail_island_support(record,{'source_metal1':source_m1},flat.dbu,pya)
    native_support=_rail_island_support(record,regions,request['dbu_um'],pya)
    source_rails=[{'intended_net':row['intended_net'],
        'single_source_metal1_island_covers_both_pins':row['single_island_covers_both_full_pins'],
        'scope':'Exact source Metal1 union only; not a multilayer/body connectivity proof'} for row in source_support]
    rail_assertion=None
    if record.get('rail_repair'):
        negative=record['rail_repair']['variant']=='vdd_gap_cut_control'
        expected={'VDD':not negative,'VSS':True}
        matches=all(row['single_island_covers_both_full_pins']==expected[row['intended_net']]
                    for row in source_support+native_support)
        rail_assertion={'assertion':'PASS' if matches and assessed['occurrence_graphs_verified'] else 'FAIL',
            'scope':'Both full source LEF pin unions on one source and saved Metal1 island per rail',
            'expected_connected':expected,'negative_control':negative,
            'local_rail_conductivity_observed':matches and not negative,
            'physical_qualified':False,'parent_routes_verified':False}
    return {'schema':'metahz.rfic-control-driver-native-assessment/1',
        'artifact_id':record['artifact_id'],'source_binding':record['source_binding'],
        'request_binding':{k:request[k] for k in database.IDENTITY},
        'assessment':assessed,'external_pin_native_support':supports,
        'source_rail_geometry':source_rails,'saved_metal1_island_support':native_support,
        'rail_repair_assertion':rail_assertion,'saved_inventory':saved,
        'raw_saved_comparison':database.compare(raw,saved),'scoped_stage_relation':stage,
        'normalized_diagnostics':deepcopy(result['diagnostics']),
        'raw_diagnostics':deepcopy(raw['diagnostics']),
        'parent_context':deepcopy(request['context']),
        'physical_qualified':False,'parent_adopted':False}


RAIL_VERSION='ihp-independent-buffer-pair-m1-rails-v1'
RAIL_VARIANTS=('both_rails','vdd_gap_cut_control')


def _rail_spec(base, pdk_source, variant):
    if variant not in RAIL_VARIANTS:raise ValueError('Explicit reviewed rail variant required')
    root=Path(pdk_source).resolve(strict=True)
    relative=Path('ihp-sg13g2/libs.tech/klayout/tech/drc/rule_decks')
    values=json.loads(_text(root/relative/'sg13g2_tech_default.json'))['drc_rules']
    if any(values.get(k)!=v for k,v in {'grid':.005,'M1_a':.16,'M1_b':.18}.items()):
        raise ValueError('Reviewed source Metal1 width/spacing/grid rules changed')
    deck=_text(root/relative/'beol/5_16_metal1.drc')
    if any(text not in deck for text in ["drc_rules['M1_a']","drc_rules['M1_b']",
            'metal1_drw.width(m1_a_value.um, euclidian)',
            'metal1_drw.join(metal1_filler).space(m1_b_value.um, euclidian)']):
        raise ValueError('Reviewed Metal1 rule semantics changed')
    rows=[];cut=None
    for pin in ('VDD','VSS'):
        source_pin=base['source_cell']['pins'][pin]['rectangles'][0]['bounds_um']
        x0,y0,x1,y1=source_pin
        if (x0,x1,y1-y0)!=(0,1.92,.44) and not (x0==0 and x1==1.92 and abs(y1-y0-.44)<1e-12):
            raise ValueError('Full source horizontal rail interface changed')
        left=base['instances'][0]['origin_um'][0]+x1
        right=base['instances'][1]['origin_um'][0]+x0
        overlap=values['M1_a']
        if abs(right-left-.48)>1e-12 or y1-y0<values['M1_a']:
            raise ValueError('Reviewed cell gap or rail width changed')
        bounds=[round(left-overlap,6),y0,round(right+overlap,6),y1]
        for value in bounds:_units(value,values['grid'])
        rows.append({'id':'rail_'+pin,'intended_net':pin,'layer':[8,0],
            'bounds_um':bounds,'endpoint_overlap_um':overlap,'width_um':round(y1-y0,6),
            'ownership':'external_interconnect_not_compact_model'})
        if pin=='VDD' and variant=='vdd_gap_cut_control':
            midpoint=(left+right)/2;half=values['M1_b']/2
            cut={'layer':[8,0],'bounds_um':[round(midpoint-half,6),y0,round(midpoint+half,6),y1],
                 'scope':'Remove new bridge metal only; preserve both original cells'}
            for value in cut['bounds_um']:_units(value,values['grid'])
    return {'schema':'metahz.rfic-control-driver-rail-repair/1','variant':variant,'rails':rows,'cut':cut,
        'rules':{'source':str(relative/'sg13g2_tech_default.json'),'rule_deck':str(relative/'beol/5_16_metal1.drc'),
                 'grid_um':values['grid'],'minimum_width_um':values['M1_a'],'minimum_space_um':values['M1_b']},
        'screen_scope':'Exact added rectangles, endpoint overlap and conservative planar Metal1 clearance only',
        'drc_status':'NOT_EXECUTED','physical_qualified':False}


def _rail_geometry(original, base, spec, api):
    layout=api.Layout();layout.dbu=original.dbu
    top=layout.create_cell(TOP);top.copy_tree(original.cell(TOP))
    source=api.Region(top.begin_shapes_rec(layout.layer(8,0))).merged()
    additions=api.Region()
    for rail in spec['rails']:
        shape=api.Region(api.Box(*[_units(v,layout.dbu) for v in rail['bounds_um']]))
        # Determine only original connected rail islands from finite source pins.
        rail_pins=[t for t in base['terminals'] if t['terminal']==rail['intended_net']]
        allowed=api.Region()
        for terminal in rail_pins:
            for island in source.each():
                region=api.Region(island)
                if _finite_pin_support({'terminals':[terminal]},{'island':region},layout.dbu,api)[terminal['id']]:
                    allowed+=region
        if allowed.is_empty():raise ValueError('Source rail pin support absent')
        unrelated=source-allowed
        clearance=_units(spec['rules']['minimum_space_um'],layout.dbu)
        if not (shape.sized(clearance)&unrelated).is_empty():
            raise ValueError('Added bridge violates conservative source Metal1 clearance')
        # Full positive-width overlap at both source rail ends is mandatory.
        x0,y0,x1,y1=rail['bounds_um'];overlap=rail['endpoint_overlap_um']
        for rect in ([x0,y0,round(x0+overlap,6),y1],[round(x1-overlap,6),y0,x1,y1]):
            if not (api.Region(api.Box(*[_units(v,layout.dbu) for v in rect]))-source).is_empty():
                raise ValueError('Bridge lacks full source endpoint overlap')
        additions+=shape
    if spec['cut']:
        cut=api.Region(api.Box(*[_units(v,layout.dbu) for v in spec['cut']['bounds_um']]))
        if not (cut&source).is_empty():raise ValueError('Negative cut would change original cell metal')
        additions-=cut
    for polygon in additions.each():top.shapes(layout.layer(8,0)).insert(polygon)
    observed=_rail_island_support(base,{'source_metal1':source+additions},layout.dbu,api)
    expected={'VDD':spec['variant']=='both_rails','VSS':True}
    if any(row['single_island_covers_both_full_pins']!=expected[row['intended_net']] for row in observed):
        raise ValueError('Generated rail connected-island expectation failed')
    return layout,observed


def _rail_record(base, source, artifact_id, spec, observations):
    record=deepcopy(base);record.update(artifact_id=artifact_id,generator_revision=RAIL_VERSION)
    record['rail_repair']=deepcopy(spec)
    record['rail_repair']['source_driver_root']=str(source)
    record['rail_repair']['source_artifact_id']=base['artifact_id']
    record['rail_repair']['source_metal1_islands']=observations
    record['ownership']['new_access_routes']=[r['id'] for r in spec['rails']]
    record['ownership']['parent_rails']='Two local Metal1 bridges only; no external supply/return or parent routes'
    record['geometry_check']={'source_master_masks_and_text_preserved':True,'independent_occurrences':2,
        'native_device_extraction':False,'electrical_connectivity_verified':False,
        'added_source_metal1_rails':2,'negative_new_metal_cut':spec['cut'] is not None}
    record['scene_scope']='Original two buffer occurrences plus explicit external Metal1 rail candidate; unqualified'
    return record


def build_rail_candidate(driver_root, destination, *, pdk_source, artifact_id, variant='both_rails'):
    """Separate immutable positive or new-metal cut control; original stays intact."""
    import pya
    identifier(artifact_id,'driver rail artifact_id')
    source=Path(driver_root).resolve(strict=True);verify(source,pdk_source=pdk_source)
    base=json.loads(_text(source/'driver.json'))
    spec=_rail_spec(base,pdk_source,variant)
    original=pya.Layout();original.read(str(source/'driver.gds'))
    layout,observations=_rail_geometry(original,base,spec,pya)
    record=_rail_record(base,source,artifact_id,spec,observations)
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    layout.write(str(root/'driver.gds'))
    for name in ('driver.cir','source-cell.cir','source-cell.lef','source-project.json'):
        (root/name).write_bytes((source/name).read_bytes())
    _write(root/'driver.json',record);_write(root/'scene.json',_scene(root,record))
    verify_rail_candidate(root,pdk_source=pdk_source)
    return record


def verify_rail_candidate(destination, *, pdk_source):
    import pya
    from .channel_layout import _observed,_equal
    root=Path(destination).resolve(strict=True);record=json.loads(_text(root/'driver.json'))
    repair=record.get('rail_repair')
    if not isinstance(repair,dict):raise ValueError('Exact rail candidate record required')
    source=Path(repair['source_driver_root']).resolve(strict=True)
    if source==root:raise ValueError('Rail source must remain a separate original')
    verify(source,pdk_source=pdk_source);base=json.loads(_text(source/'driver.json'))
    identifier(record.get('artifact_id'),'driver rail artifact_id')
    spec=_rail_spec(base,pdk_source,repair['variant'])
    original=pya.Layout();original.read(str(source/'driver.gds'))
    expected,observations=_rail_geometry(original,base,spec,pya)
    if record!=_rail_record(base,source,record['artifact_id'],spec,observations):
        raise ValueError('Driver rail source metadata changed')
    actual=pya.Layout();actual.read(str(root/'driver.gds'))
    if (actual.dbu!=expected.dbu or sorted(c.name for c in actual.each_cell())!=[TOP,CELL]
        or len(list(actual.cell(TOP).each_inst()))!=2):
        raise ValueError('Driver rail hierarchy or DBU changed')
    _equal(_observed(actual,actual.cell(TOP),pya.Trans()),_observed(expected,expected.cell(TOP),pya.Trans()))
    _equal(_observed(actual,actual.cell(CELL),pya.Trans()),_observed(original,original.cell(CELL),pya.Trans()))
    for name in ('driver.cir','source-cell.cir','source-cell.lef','source-project.json'):
        if (root/name).read_bytes()!=(source/name).read_bytes():raise ValueError('Rail candidate changed source circuit/views')
    if json.loads(_text(root/'scene.json'))!=_scene(root,record):raise ValueError('Rail candidate display changed')
    return {'schema':'metahz.rfic-control-driver-rail-reopen/1','artifact_id':record['artifact_id'],
            'source_reopened':True,'source_metal1_islands':observations,
            'native_ready':False,'physical_qualified':False,'parent_adopted':False}


def _verified_candidate_record(root, *, pdk_source):
    record=json.loads(_text(Path(root)/'driver.json'))
    if 'rail_repair' in record:verify_rail_candidate(root,pdk_source=pdk_source)
    else:verify(root,pdk_source=pdk_source)
    return record
