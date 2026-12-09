"""Source-bound digital buffer recognition controls, never RF/driver admission.

Preparation and saved-database collection run only in a caller-owned worker.
The four-device oracle and finite LEF access polygons precede native outputs.
"""
from copy import deepcopy
from collections import Counter
from decimal import Decimal
from pathlib import Path
import itertools
import json
import math
import re
import shutil

from metaclaw_core import yaml_io
from . import extraction_profile

SCHEMA='metahz.rfic-control-cell-oracle/1'
REVISION='ihp-digital-buffer-fixture-v1'
TOP='sg13g2_buf_1'
FAMILIES=['sg13_lv_nmos','sg13_lv_pmos']
PINS={'A':[[.285,1.93,.68,2.26]],
      'X':[[1.3,2.02,1.6,3.18],[1.41,.55,1.6,3.18],[1.31,.55,1.6,1.29]],
      'VDD':[[0,3.56,1.92,4],[.77,2.89,1.03,4]],
      'VSS':[[0,-.22,1.92,.22],[.765,-.22,1.015,1.07]]}
DEVICES=[{'id':'XN0','family':FAMILIES[0],'parameters':{'W':'.55','L':'.13'},
          'terminals':{'D':'net1','G':'A','S':'VSS','B':'VSS'}},
         {'id':'XN1','family':FAMILIES[0],'parameters':{'W':'.74','L':'.13'},
          'terminals':{'D':'X','G':'net1','S':'VSS','B':'VSS'}},
         {'id':'XP1','family':FAMILIES[1],'parameters':{'W':'1.12','L':'.13'},
          'terminals':{'D':'X','G':'net1','S':'VDD','B':'VDD'}},
         {'id':'XP0','family':FAMILIES[1],'parameters':{'W':'.84','L':'.13'},
          'terminals':{'D':'net1','G':'A','S':'VDD','B':'VDD'}}]
SOURCES={'gds':'libs.ref/sg13g2_stdcell/gds/sg13g2_stdcell.gds',
         'spice':'libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice',
         'lef':'libs.ref/sg13g2_stdcell/lef/sg13g2_stdcell.lef',
         'model':'libs.tech/ngspice/models/sg13g2_moslv_mod.lib'}


def fixture_id(negative=False):
    if type(negative) is not bool:raise ValueError('Explicit boolean variant required')
    return 'ihp_buf1_'+('missing_psd' if negative else 'positive')+'_v1'


def frozen_oracle(identity):
    if identity not in (fixture_id(),fixture_id(True)):raise ValueError('Unknown buffer oracle')
    return {'schema':SCHEMA,'revision':REVISION,'fixture_id':identity,'top_cell':TOP,
        'expected_devices':deepcopy(DEVICES),'external_pins_um':deepcopy(PINS),
        'source_pin_order':['X','A','VDD','VSS'],'raw_terminal_order':['S','G','D','B'],
        'compact_terminal_order':['d','g','s','b'],'parameter_units':{'W':'um','L':'um'},
        'expected_defect':'PMOS_RECOGNITION_MASK_REMOVED' if identity==fixture_id(True) else None,
        'mutation_layer':[14,0] if identity==fixture_id(True) else None,
        'family_semantics_policy':extraction_profile.CONTROL_FAMILY_POLICY,
        'compared_parameters':['W','L'],'physical_qualified':False,
        'limitations':['Structural digital buffer graph and finite external M1 access only.',
            'AS/AD/PS/PD are retained native observations, not source-qualified diffusion metrics.',
            'Same body net does not prove typed tap access, hard supply/return, reliability or timing.',
            'No logic simulation, RF substitution, driver-load/skew/voltage or full-cell DRC/LVS qualification.',
            'Negative removes intrinsic recognition mask; it is not a metal-open or body-contact control.']}


def validate_oracle(value):
    expected=frozen_oracle(value.get('fixture_id'))
    if json.dumps(value,sort_keys=True,allow_nan=False)!=json.dumps(expected,sort_keys=True):
        raise ValueError('Frozen independent buffer oracle changed')
    return expected


def _number(value):
    if isinstance(value,bool):raise ValueError('Boolean is not a physical parameter')
    value=Decimal(str(value))
    if not value.is_finite():raise ValueError('Finite physical parameter required')
    return value


def _si(value):
    match=re.fullmatch(r'([\d.+eE-]+)([un]?)',value)
    if not match:raise ValueError('Unsupported source dimension')
    return _number(match[1])*{'':Decimal(1),'u':Decimal('1e-6'),'n':Decimal('1e-9')}[match[2]]


def _lef_pins(lef):
    """Read only finite PORT geometry; antenna metadata is not a pin layer."""
    blocks=re.findall(r'(?ms)^MACRO sg13g2_buf_1[ \t]*\r?$(.*?)^END sg13g2_buf_1[ \t]*\r?$',lef)
    if len(blocks)!=1:raise ValueError('One exact source LEF macro required')
    actual={}
    for name,content in re.findall(r'(?ms)^  PIN (\w+)[ \t]*\r?$(.*?)^  END \1[ \t]*\r?$',blocks[0]):
        if name in actual:raise ValueError('Duplicate source LEF pin')
        ports=re.findall(r'(?ms)^    PORT[ \t]*\r?$(.*?)^    END[ \t]*\r?$',content)
        if len(ports)!=1:raise ValueError('One finite source PORT per pin required')
        lines=[line.strip() for line in ports[0].splitlines() if line.strip()]
        if not lines or lines[0]!='LAYER Metal1 ;':raise ValueError('Only source Metal1 ports admitted')
        rectangles=[]
        for line in lines[1:]:
            match=re.fullmatch(r'RECT\s+([^;]+)\s*;',line)
            if match is None:raise ValueError('Unsupported source PORT geometry')
            coordinates=[float(_number(x)) for x in match[1].split()]
            if (len(coordinates)!=4 or not all(math.isfinite(v) for v in coordinates)
                or coordinates[0]>=coordinates[2] or coordinates[1]>=coordinates[3]):
                raise ValueError('Positive finite source pin rectangle required')
            rectangles.append(coordinates)
        if not rectangles:raise ValueError('Finite source PORT geometry absent')
        actual[name]=rectangles
    return actual


def _authority(pdk_root):
    """pdk_root is the existing ihp-sg13g2 directory containing libs.ref/tech."""
    root=Path(pdk_root).resolve(strict=True)
    paths={k:root/v for k,v in SOURCES.items()}
    for path in paths.values():
        if not path.is_file():raise ValueError('Existing buffer source absent: '+str(path))
    spice=paths['spice'].read_text(encoding='utf-8')
    blocks=re.findall(r'(?im)^\.subckt\s+sg13g2_buf_1\s+([^\r\n]+)\r?\n(.*?)^\.ends[^\r\n]*',spice,re.S|re.M)
    if len(blocks)!=1 or blocks[0][0].split()!=['X','A','VDD','VSS']:
        raise ValueError('Exact source buffer subcircuit interface changed')
    rows=[line.split() for line in blocks[0][1].splitlines() if line.strip() and not line.lstrip().startswith('*')]
    if len(rows)!=4:raise ValueError('Exact four source transistors required')
    for row,wanted in zip(rows,DEVICES):
        if row[:6]!=[wanted['id'],*[wanted['terminals'][k] for k in ('D','G','S','B')],wanted['family']]:
            raise ValueError('Source buffer graph changed')
        params=dict(item.split('=',1) for item in row[6:])
        if (_si(params['w'])*10**6!=Decimal(wanted['parameters']['W'])
            or _si(params['l'])*10**6!=Decimal('.13') or params['ng']!='1' or params['m']!='1'):
            raise ValueError('Source buffer dimensions/multiplicity changed')
    model=paths['model'].read_text(encoding='utf-8')
    for family in FAMILIES:
        if len(re.findall(r'(?im)^\.subckt\s+'+family+r'\s+d\s+g\s+s\s+b\s*$',model))!=1:
            raise ValueError('Compact model terminal signature changed')
    lef=paths['lef'].read_text(encoding='utf-8')
    actual=_lef_pins(lef)
    if actual!=PINS:raise ValueError('Source finite LEF pin geometry changed')
    extraction_profile.control_authority(root/'libs.tech/klayout/tech/lvs')
    return paths,'.subckt '+TOP+' X A VDD VSS\n'+blocks[0][1]+'.ends '+TOP+'\n'


def _source(paths):
    import pya
    source=pya.Layout();source.read(str(paths['gds']));cell=source.cell(TOP)
    if cell is None:raise ValueError('Original standard-cell GDS lacks exact buffer')
    layout=pya.Layout();layout.dbu=source.dbu;top=layout.create_cell(TOP);top.copy_tree(cell);top.flatten(True)
    # External finite rectangles are independently specified by LEF, then
    # required to be physically covered by the actual original M1 polygons.
    m1=pya.Region(top.begin_shapes_rec(layout.layer(8,0)))
    for rectangles in PINS.values():
        for rect in rectangles:
            if not (_box(rect,layout.dbu)-m1).is_empty():raise ValueError('LEF pin lacks full original metal support')
    return layout,top


def _box(rect,dbu):
    import pya
    ints=[]
    for coordinate in rect:
        scaled=Decimal(str(coordinate))/Decimal(str(dbu))
        if scaled!=scaled.to_integral_value():raise ValueError('Source pin not on DBU')
        ints.append(int(scaled))
    return pya.Region(pya.Box(*ints))


def _write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def prepare(pdk_root,destination):
    import pya
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    paths,reference=_authority(pdk_root);records=[]
    for negative in (False,True):
        folder=root/fixture_id(negative);folder.mkdir()
        _write(folder/'oracle.json',frozen_oracle(folder.name))
        retained=folder/'source';retained.mkdir()
        for key,path in paths.items():shutil.copyfile(path,retained/(key+path.suffix))
        layout,top=_source(paths);layout.write(str(folder/'original-layout.gds'))
        mask=layout.layer(14,0);area=pya.Region(top.begin_shapes_rec(mask)).area()
        if area<=0:raise ValueError('Actual PMOS recognition source mask absent')
        if negative:layout.clear_layer(mask)
        layout.write(str(folder/'layout.gds'));(folder/'reference.cdl').write_text(reference,encoding='utf-8')
        record={'fixture_id':folder.name,'fixture_revision':REVISION,'top_cell':TOP,'dbu_um':layout.dbu,
            'pdk_root':str(Path(pdk_root).resolve()),'layout':str(folder/'layout.gds'),
            'original_layout':str(folder/'original-layout.gds'),'reference_netlist':str(folder/'reference.cdl'),
            'oracle':str(folder/'oracle.json'),'required_families':FAMILIES[:],
            'source_paths':{k:str(v) for k,v in paths.items()},'removed_psd_area_dbu2':area if negative else 0,
            'source_pin_layer':[8,0],'reference_circuit_changed':False,
            'family_semantics_policy':extraction_profile.CONTROL_FAMILY_POLICY,
            'status':'PREPARED_NOT_EXECUTED','physical_qualified':False}
        _write(folder/'fixture.json',record);validate_prepared(folder/'fixture.json');records.append(record)
    _write(root/'fixtures.json',records);return records


def validate_prepared(fixture_path):
    import pya
    from .extraction_device_fixtures import _compare_geometry
    path=Path(fixture_path).resolve(strict=True);record=yaml_io.read_yaml(path)
    expected=validate_oracle(yaml_io.read_yaml(path.parent/'oracle.json'))
    paths,reference=_authority(record['pdk_root']);layout,top=_source(paths)
    for key,source in paths.items():
        if record['source_paths'][key]!=str(source) or source.read_bytes()!=(path.parent/'source'/(key+source.suffix)).read_bytes():
            raise ValueError('Retained original source bytes changed')
    if (path.parent/'reference.cdl').read_text(encoding='utf-8')!=reference:raise ValueError('Frozen intended source circuit changed')
    for key,name in [('layout','layout.gds'),('original_layout','original-layout.gds'),('reference_netlist','reference.cdl'),('oracle','oracle.json')]:
        if Path(record[key]).resolve()!=path.parent/name:raise ValueError('Fixture member path changed')
    checks={'fixture_id':expected['fixture_id'],'fixture_revision':REVISION,'top_cell':TOP,
        'dbu_um':layout.dbu,'required_families':FAMILIES,'source_pin_layer':[8,0],
        'reference_circuit_changed':False,'status':'PREPARED_NOT_EXECUTED','physical_qualified':False,
        'family_semantics_policy':extraction_profile.CONTROL_FAMILY_POLICY}
    if any(json.dumps(record.get(k),sort_keys=True)!=json.dumps(v,sort_keys=True) for k,v in checks.items()):
        raise ValueError('Fixture metadata differs from exact source')
    original=pya.Layout();original.read(str(path.parent/'original-layout.gds'))
    if _compare_geometry(layout,original):raise ValueError('Original cell masks differ')
    mask=layout.layer(14,0);area=pya.Region(top.begin_shapes_rec(mask)).area()
    negative=expected['expected_defect'] is not None
    if record['removed_psd_area_dbu2']!=(area if negative else 0) or area<=0:raise ValueError('Source mask mutation binding differs')
    if negative:layout.clear_layer(mask)
    current=pya.Layout();current.read(str(path.parent/'layout.gds'))
    if _compare_geometry(layout,current):raise ValueError('Unapproved fixture mask delta')
    return record,expected


def parameter_match(expected,actual,*,swapped=False):
    """Any compared asymmetric diffusion values follow the S/D permutation."""
    exchange={'AS':'AD','AD':'AS','PS':'PD','PD':'PS'} if swapped else {}
    try:return all(abs(_number(actual[exchange.get(k,k)])-_number(v))<=abs(_number(v))*Decimal('1e-12') for k,v in expected.items())
    except (ValueError,ArithmeticError,KeyError):return False


def stage_relation(raw,saved,*,source_devices,source_dbu_um,deck):
    """Narrow source-W/L graph relation; never upgrades strict inventory replay.

    The official post-export base-MOS stage adds rfmode=0. W/L are checked
    against independently supplied source-grid dimensions. Diffusion metrics
    are retained but not qualified; their raw/saved conversion may differ by
    at most two binary64 ULP, a serialization check only, not a process limit.
    """
    from . import extraction_database as database
    rule_path=Path(deck)/'rule_decks/rfmos_model_mapping.lvs'
    text=rule_path.read_text(encoding='utf-8')
    phrases=["device_class.add_parameter(RBA::DeviceParameterDefinition.new('rfmode', 'rf mode', 0, true))",
        'if RF_TO_BASE_MOS_MODEL.value?(source_model)',
        "device.set_parameter('rfmode', RFMODE_TO_BINARY.call(source_rfmode) || 0)",
        "apply_rfmos_model_mapping.call(netlist, 'layout_netlist')"]
    if any(phrase not in text for phrase in phrases):raise ValueError('Reviewed base-MOS stage source changed')
    lines=text.splitlines();authority=[{'path':'rule_decks/rfmos_model_mapping.lvs',
        'declaration':phrase,'lines':[i+1 for i,line in enumerate(lines) if phrase in line]} for phrase in phrases]
    result={'policy':'source-grid-base-mos-wl-graph/v1','status':'NOT_ESTABLISHED',
        'source_authority':authority,'strict_inventory_replay_promoted':False,
        'physical_qualified':False,'diffusion_parameters_qualified':False,
        'body_access_qualified':False,'driver_timing_qualified':False,'rf_qualified':False,
        'scope':'Source W/L, base family, graph and exact terminal-support polygons only',
        'excluded_parameters':['AS','AD','PS','PD'],
        'excluded_parameter_check':'raw/saved binary64 serialization consistency only; no physical metric admission'}
    issues=[];differences=[];step=_number(source_dbu_um)
    if step<=0:raise ValueError('Positive exact source DBU required')
    expected=Counter()
    for device in source_devices:
        if device['family'] not in FAMILIES or set(device['parameters'])!={'W','L'}:
            raise ValueError('Independent base MOS source W/L required')
        dims=tuple(_number(device['parameters'][k]) for k in ('W','L'))
        if any(v<=0 or v/step!=(v/step).to_integral_value() for v in dims):raise ValueError('Independent W/L is not on source grid')
        expected[(device['family'],*dims)]+=1
    units=extraction_profile.FAMILIES['sg13_lv_nmos']['parameter_units']
    def keyed(record):
        rows={};device_ids=set()
        for d in record['devices']:
            key=(d['raw_locator']['circuit_name'],d['name'])
            if any(not isinstance(value,str) or not value for value in (*key,d['id'])):
                raise ValueError('Complete unchanged device identity required')
            if key in rows:raise ValueError('Ambiguous unchanged device identity')
            if d['id'] in device_ids:raise ValueError('Duplicate native device identity')
            device_ids.add(d['id'])
            rows[key]=d
        if any(query['device_id'] not in device_ids for query in record.get('terminal_observations',[])):
            raise ValueError('Terminal observation references an absent native device')
        return rows
    before=keyed(raw);after=keyed(saved)
    if set(before)!=set(after):issues.append('DEVICE_IDENTITY_CHANGED')
    projected_raw=deepcopy(raw);projected_saved=deepcopy(saved)
    left=keyed(projected_raw);right=keyed(projected_saved)
    admitted_saved=[];observed=Counter()
    # These complete records are persisted and compared on independent reopen.
    # A set's iteration order must not change their two ordered device lists.
    for key in sorted(set(before)&set(after)):
        a,b=before[key],after[key]
        if a['family'] not in FAMILIES or a['family']!=b['family']:issues.append('BASE_FAMILY_CHANGED');continue
        pa={p['name']:p for p in a['parameters']};pb={p['name']:p for p in b['parameters']}
        if (len(pa)!=len(a['parameters']) or len(pb)!=len(b['parameters'])
            or set(pa)!=set(units) or set(pb)!=set(units)|{'rfmode'}):
            issues.append('STAGE_PARAMETER_INVENTORY_CHANGED');continue
        if (type(pb['rfmode']['value']) not in (int,float) or pb['rfmode']['value']!=0
            or pb['rfmode']['unit']!='unknown'):
            issues.append('UNREVIEWED_RFMODE_PARAMETER');continue
        quantized={};valid=True
        for name,unit in units.items():
            av,bv=pa[name]['value'],pb[name]['value']
            if (pa[name]['unit']!=unit or pb[name]['unit']!=unit
                or type(av) not in (int,float) or type(bv) not in (int,float)
                or not math.isfinite(av) or not math.isfinite(bv) or av<0 or bv<0):
                issues.append('PARAMETER_VALUE_OR_UNIT_INVALID');valid=False;continue
            if name in ('W','L'):
                # Round to the declared source DBU, then require both encoded
                # floats within two ULP of that same source-grid value.
                exact=(_number(av)/step).to_integral_value()*step;center=float(exact)
                if exact<=0 or any(abs(v-center)>2*math.ulp(center) for v in (av,bv)):
                    issues.append('SOURCE_GRID_WL_MISMATCH');valid=False
                quantized[name]=exact
            elif abs(av-bv)>2*max(math.ulp(av),math.ulp(bv)):
                issues.append('UNQUALIFIED_PARAMETER_SERIALIZATION_CHANGED');valid=False
            if av!=bv:differences.append({'device':list(key),'parameter':name,'raw':av,'saved':bv,
                'source_dimension_checked':name in ('W','L')})
        if not valid:continue
        observed[(a['family'],quantized['W'],quantized['L'])]+=1
        for record in (left[key],right[key]):
            record['parameters']=[{'name':k,'value':float(quantized[k]),'unit':'um'} for k in ('W','L')]
        clean=deepcopy(b);clean['parameters']=[p for p in clean['parameters'] if p['name']!='rfmode']
        admitted_saved.append(clean)
    if observed!=expected:issues.append('SOURCE_DEVICE_DIMENSION_MULTISET_CHANGED')
    comparison=database.compare(projected_raw,projected_saved)
    if (comparison['inventory_relation']!='EXACT_OBSERVED_INVENTORY_MATCH'
        or comparison['terminal_support_relation']!='EXACT_NAMED_LAYER_DBU_POLYGONS' or comparison['issues']):
        issues.append('SOURCE_WL_GRAPH_OR_TERMINAL_SUPPORT_CHANGED')
    result.update(issues=sorted(set(issues)),parameter_serialization_differences=differences,
        projected_comparison=comparison,projected_saved_devices=admitted_saved,
        source_dbu_um=source_dbu_um)
    if not issues:result['status']='SOURCE_WL_GRAPH_AND_TERMINAL_SUPPORT_MATCH'
    return result


def assess(oracle,devices,external_support,*,replay_established,stage=None):
    oracle=validate_oracle(oracle);negative=bool(oracle['expected_defect']);issues=[]
    result={'physical_qualified':False,'body_access_qualified':False,'rf_qualified':False,
            'driver_timing_qualified':False,'scope':'digital cell W/L graph and finite external metal support'}
    if replay_established is not True and not (isinstance(stage,dict)
            and stage.get('policy')=='source-grid-base-mos-wl-graph/v1'
            and stage.get('status')=='SOURCE_WL_GRAPH_AND_TERMINAL_SUPPORT_MATCH'
            and stage.get('issues')==[] and stage.get('strict_inventory_replay_promoted') is False):
        issues.append('RAW_SAVED_REPLAY_NOT_ESTABLISHED')
    if len({d['id'] for d in devices})!=len(devices):issues.append('DUPLICATE_DEVICE_ID')
    required_units=extraction_profile.FAMILIES['sg13_lv_nmos']['parameter_units']
    actual=[]
    for device in devices:
        params={p['name']:p['value'] for p in device['parameters']};terms={t['role']:t['net_id'] for t in device['terminals']}
        if (device['family'] not in FAMILIES or len(params)!=len(device['parameters']) or set(params)!=set(required_units)
            or any(p['unit']!=required_units.get(p['name']) for p in device['parameters'])
            or len(terms)!=len(device['terminals']) or set(terms)!=set('SGDB')
            or any(not isinstance(net,str) or not net for net in terms.values())):
            issues.append('DEVICE_SCHEMA_OR_UNITS_INVALID')
        try:
            if any(_number(v)<0 for v in params.values()):issues.append('NEGATIVE_PHYSICAL_PARAMETER')
        except (ValueError,ArithmeticError):issues.append('NONFINITE_PARAMETER')
        actual.append({'family':device['family'],'parameters':params,'terminals':terms})
    if negative:
        # Intrinsic mask-removal scope only. No topology/body claim is inferred.
        detected=not any(d['family']==FAMILIES[1] for d in actual)
        if not detected:issues.append('PMOS_RECOGNITION_NOT_REMOVED')
        nmos=[d for d in actual if d['family']==FAMILIES[0]]
        if (len(nmos)!=2 or not any(all(parameter_match(w['parameters'],a['parameters'])
                for w,a in zip(DEVICES[:2],rows)) for rows in itertools.permutations(nmos))):
            issues.append('UNRELATED_NMOS_INVENTORY_CHANGED')
        if len(actual)!=2:issues.append('NEGATIVE_DEVICE_INVENTORY_CHANGED')
        return dict(result,assertion='FAIL' if issues else 'PASS',issues=sorted(set(issues)),
            intended_circuit_verdict='FAIL',defect_observed=not issues)
    if len(actual)!=4:issues.append('DEVICE_COUNT_MISMATCH')
    pins={}
    if set(external_support)!=set(PINS):issues.append('EXTERNAL_PIN_INVENTORY_CHANGED')
    for pin in PINS:
        support=external_support.get(pin,[])
        if len(support)!=1 or not isinstance(support[0],str) or not support[0]:issues.append('FINITE_PIN_SUPPORT_NOT_UNIQUE')
        else:pins[pin]=support[0]
    if len(set(pins.values()))!=4:issues.append('EXTERNAL_PIN_SHORT')
    matched=False
    if not issues:
        for permutation in itertools.permutations(actual):
            for swaps in itertools.product((False,True),repeat=4):
                nets=deepcopy(pins);okay=True
                for wanted,observed,swap in zip(DEVICES,permutation,swaps):
                    if wanted['family']!=observed['family'] or not parameter_match(wanted['parameters'],observed['parameters'],swapped=swap):okay=False;break
                    for role,intended in wanted['terminals'].items():
                        other={'S':'D','D':'S'}.get(role,role) if swap else role
                        seen=observed['terminals'][other]
                        if intended in nets and nets[intended]!=seen:okay=False;break
                        if intended not in nets and seen in nets.values():okay=False;break
                        nets[intended]=seen
                    if not okay:break
                if okay:matched=True;break
            if matched:break
        if not matched:issues.append('FROZEN_BUFFER_GRAPH_MISMATCH')
    return dict(result,assertion='FAIL' if issues else 'PASS',issues=sorted(set(issues)),
        source_graph_verified=not issues,intended_circuit_verdict='PASS' if not issues else 'FAIL')


def prepare_request(fixture_path,*,profile,destination):
    from . import extraction_request
    record,oracle=validate_prepared(fixture_path)
    if profile.get('family_semantics_policy')!=extraction_profile.CONTROL_FAMILY_POLICY:
        raise ValueError('Explicit control family policy required')
    identity=oracle['fixture_id']
    return extraction_request.prepare('layout.gds','reference.cdl',
        input_root=Path(fixture_path).resolve().parent,top_cell=TOP,profile=profile,destination=destination,
        source_binding={'project_id':'ihp_extractor_qualification','design_id':identity,
            'design_revision_id':REVISION,'architecture':'process_fixture'},
        geometry_artifact_id=identity,component_id=identity,required_families=FAMILIES,
        context={'mode':'process_fixture','parent_obligations':[]})


def inspect(job_dir,fixture_path):
    """Authentic owned native import plus saved DB, not caller-supplied booleans."""
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_request,extraction_backend,extraction_results,extraction_database as database
    from .extraction_queries import _read
    record,oracle=validate_prepared(fixture_path);root=Path(job_dir).resolve(strict=True)
    request=yaml_io.read_yaml(root/'request.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=oracle['fixture_id'] or request['component_id']!=oracle['fixture_id']
        or request['source_revision_id']!=REVISION or request['top_cell']!=TOP
        or request['source_binding']!={'project_id':'ihp_extractor_qualification','design_id':oracle['fixture_id'],
            'design_revision_id':REVISION,'architecture':'process_fixture'}
        or request['context']!={'mode':'process_fixture','parent_obligations':[]}
        or request['required_families']!=FAMILIES
        or Path(request['inputs']['layout']['source_path']).resolve()!=Path(record['layout'])):
        raise ValueError('Native request not bound to this exact control fixture')
    plan=yaml_io.read_yaml(root/'extraction-plan.yaml',max_bytes=database.MAX_JSON_BYTES)
    profile=extraction_profile.validate_profile(plan['profile'])
    if profile.get('family_semantics_policy')!=extraction_profile.CONTROL_FAMILY_POLICY:raise ValueError('Explicit digital PMOS policy required')
    extraction_backend.collect(plan,exit_code=0)
    result=(yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES) if (root/'result.yaml').exists()
            else extraction_results.import_result(root,profile=profile))
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    if result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'} or result['reduction_map']!=[]:
        raise ValueError('Exact unreduced recognition-only scope required')
    negative=bool(oracle['expected_defect'])
    if result['recognition']['status']!=('incomplete' if negative else 'complete'):
        raise ValueError('Control recognition completeness differs from frozen scope')
    for row in result['diagnostics']:
        if row['code'] in ('REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'):continue
        if negative and row['code']=='MANDATORY_FAMILY_NOT_RECOGNIZED' and row.get('families')==['sg13_lv_pmos']:continue
        raise ValueError('Unexpected native diagnostic: '+row['code'])
    raw=json.loads((root/'native/raw-extraction.json').read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(root/'native/result.l2n'))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=TOP,
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    if 'metal1_con' not in bindings or sum(r['name']=='metal1_con' for r in saved['layers'])!=1:
        raise ValueError('Source-bound native Metal1 conductor unavailable')
    layer=_read(native,'polygons_by_name','metal1_con');regions={}
    for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
        if _read(circuit,'name')!=TOP:raise ValueError('Only flat exact control cell admitted')
        for net in _read(circuit,'each_net'):
            regions[f'saved.c{ci}.n{_read(net,"cluster_id")}']=_read(native,'shapes_of_net',net,layer,False)
    supports={}
    for pin,rectangles in PINS.items():
        region=pya.Region()
        for rect in rectangles:region+=_box(rect,request['dbu_um'])
        supports[pin]=sorted(n for n,r in regions.items() if r is not None and (region-r).is_empty())
    replay=database.compare(raw,saved)
    stage=stage_relation(raw,saved,source_devices=[{'family':d['family'],'parameters':d['parameters']}
        for d in (DEVICES[:2] if negative else DEVICES)],source_dbu_um=record['dbu_um'],deck=root/'native/deck')
    assessed=assess(oracle,stage['projected_saved_devices'],supports,stage=stage,replay_established=(
        replay['inventory_relation']=='EXACT_OBSERVED_INVENTORY_MATCH'
        and replay['terminal_support_relation']=='EXACT_NAMED_LAYER_DBU_POLYGONS' and not replay['issues']))
    return {'schema':'metahz.rfic-control-cell-assessment/1','request_binding':{k:request[k] for k in database.IDENTITY},
        'oracle':oracle,'assessment':assessed,'external_pin_native_support':supports,
        'saved_inventory':saved,'raw_saved_comparison':replay,'source_wl_stage_relation':stage,
        'normalized_diagnostics':deepcopy(result['diagnostics']),'physical_qualified':False}
