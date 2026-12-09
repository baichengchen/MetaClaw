"""Current-source controller placement using existing physical/GDS contracts.

The block is local to digital_control. There is deliberately no die placement,
process-projection alias, opaque replacement macro or inferred power connection.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re

from metaclaw_core import rfdesign, yaml_io
from metaclaw_core.rfdesign import process_geometry
from metaclaw_core.rfdesign.records import same, identifier
from metaclaw_core.rfic_control import physical, rtl, register_spec, verification
from . import engineering_campaign

LIMIT=32*1024**2
VERSION='current-controller-placement-v1'
LIBRARY=Path('ihp-sg13g2/libs.ref/sg13g2_stdcell')
BLOCKERS=['CONTROLLER_PARENT_PLACEMENT_UNRESOLVED','PROCESS_PROJECTION_CONTROLLER_ID_UNSUPPORTED',
    'PROCESS_PROJECTION_HIERARCHY_INSTANCE_LIMIT','CONTROLLER_SIGNAL_ROUTING_MISSING',
    'CONTROLLER_POWER_RAILS_DISCONNECTED','CLOCK_TREE_TIMING_UNVERIFIED',
    'STANDARD_CELL_DEVICE_QUALIFICATION_INCOMPLETE','PAD_LEVEL_SHIFT_RF_LOAD_UNBOUND']


def _bytes(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size>LIMIT:raise ValueError('Bounded controller source required: '+str(path))
    return path.read_bytes()


def _read(path):
    return yaml_io.loads(_bytes(path).decode('utf-8'),max_bytes=LIMIT)


def _require(condition,message):
    if not condition:raise ValueError(message)


def _binding(project):
    _require(not rfdesign.validate_project(project),'Invalid canonical controller project')
    components=rfdesign.generate_physical(project)['components']
    matches=[c for c in components if c['id']=='digital_control']
    _require(len(matches)==1 and matches[0]['host_body_id']=='die' and matches[0]['parent_id']=='tx',
             'Canonical digital_control must be an actual die-hosted transmitter child')
    return dict(project_id=project['project_id'],design_id=project['design_id'],
        design_revision_id=project['revision']['design_revision_id'],architecture=project['architecture'],
        component_id='digital_control',parent_component_id='tx',body_id='die')


def _worker(path,report,expected_command,ledger_rows,policy):
    row=_read(path/'execution.yaml');original=row.get('ledger_receipt',{})
    _require(same(row,report),'Controller stage report differs from its central receipt')
    _require(row.get('status')=='PROCESS_COMPLETED' and type(row.get('exit_code')) is int and row['exit_code']==0
        and same(row.get('command'),expected_command) and row.get('cwd')==str(path)
        and same(row.get('execution_policy'),policy),'Controller command, policy or completion differs')
    _require(original.get('id') in ledger_rows and same(original,ledger_rows[original['id']]),
        'Controller execution is absent or changed in original campaign ledger')
    resources=original.get('resources',{})
    _require(original.get('status')=='process_completed' and original.get('worker_completion_status')=='stopped'
        and resources.get('subject')=='control_mapping' and resources.get('gpu_dispatch') is False
        and resources.get('requested_memory_bytes')==1024**3 and resources.get('memory_bytes',0)>0
        and resources['memory_bytes']<=1024**3,'Controller worker scope or owned completion differs')
    stop=_read(path/'owned-process-stop.yaml')
    _require(same(stop,row.get('stop_observation')),'Controller stop record differs')
    engineering_campaign._validate_stop_record(stop,original,path)
    _require(stop['root_exit_code']==0 and stop['process_tree']['terminated_by_limit']==0,
             'Controller root did not exit successfully without a resource-limit stop')
    return original['id']


def _spice_views(path,names,lef):
    text=_bytes(path).decode('utf-8');result={}
    for name in sorted(names):
        pattern=r'^\.subckt\s+'+re.escape(name)+r'\s+([^\r\n]+)\r?\n(.*?)^\.ends(?:\s+'+re.escape(name)+r')?\s*$'
        blocks=list(re.finditer(pattern,text,re.M|re.S|re.I))
        _require(len(blocks)==1,'Unique actual SPICE master required: '+name)
        pins=blocks[0].group(1).split()
        _require(len(pins)==len(set(pins)) and set(pins)==set(lef[name]['pins']),
                 'Actual SPICE/LEF terminal inventory differs: '+name)
        result[name]={'source_cell':name,'spice_terminal_order':pins,'spice_subcircuit':blocks[0].group(0),
            'lef':deepcopy(lef[name]),'device_recognition_qualified':False,'timing_qualified':False}
    return result


def mapped_correspondence(netlist,verilog):
    """Check the emitted flat scalar-cell graph against Yosys JSON bit IDs.

    This deliberately supports only the retained write_verilog -noattr dialect:
    named scalar cell pins, simple wires, slices, literals and concatenations.
    It checks representation consistency, not HDL synthesis equivalence.
    """
    text=re.sub(r'/\*.*?\*/|//[^\n]*','',verilog,flags=re.S)
    nets=netlist['netnames'];cells=netlist['cells']
    hidden_nets=sorted(n for n,v in nets.items() if v.get('hide_name'))
    hidden_cells=sorted(n for n,v in cells.items() if v.get('hide_name'))
    width=len(str(max(0,len(hidden_nets)+len(hidden_cells)-1)))
    renamed={n:f'_{i:0{width}d}_' for i,n in enumerate(hidden_nets)}
    cell_names={n:f'_{i+len(hidden_nets):0{width}d}_' for i,n in enumerate(hidden_cells)}
    wires={}
    for name,row in nets.items():
        key=renamed.get(name,name)
        _require(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_$]*',key) is not None,'Unsupported mapped wire name')
        _require(not row.get('upto'),'Unsupported ascending mapped vector')
        wires[key]=(list(row['bits']),row.get('offset',0))
    def expression(value):
        value=value.strip()
        if value.startswith('{') and value.endswith('}'):
            parts=value[1:-1].split(',')
            return [bit for part in reversed(parts) for bit in expression(part)]
        literal=re.fullmatch(r"(\d+)'([bh])([0-9a-fA-F]+)",value)
        if literal:
            n,base,digits=literal.groups();n=int(n);number=int(digits,2 if base=='b' else 16)
            _require(n>0 and number<2**n,'Invalid mapped constant')
            return [str((number>>i)&1) for i in range(n)]
        match=re.fullmatch(r'([A-Za-z_][A-Za-z0-9_$]*)(?:\[(\d+)(?::(\d+))?\])?',value)
        _require(match is not None and match[1] in wires,'Unsupported mapped expression: '+value)
        bits,offset=wires[match[1]]
        if match[2] is None:return bits
        high=int(match[2]);low=int(match[3] if match[3] is not None else match[2])
        _require(offset<=low<=high<offset+len(bits),'Mapped slice outside declared wire')
        return bits[low-offset:high-offset+1]
    declarations=re.findall(r'^\s*(input|output|wire)\s+(?:\[(\d+):(\d+)\]\s+)?([A-Za-z_][A-Za-z0-9_$]*)\s*;',text,re.M)
    declared=set()
    for kind,high,low,name in declarations:
        _require(name in wires,'Mapped declaration absent from JSON')
        bits,offset=wires[name]
        _require((int(high)-int(low)+1 if high else 1)==len(bits) and (int(low) if low else 0)==offset,
                 'Mapped wire dimensions differ')
        if kind!='wire':
            _require(name in netlist['ports'] and netlist['ports'][name]['direction']==kind
                and same(netlist['ports'][name]['bits'],bits),'Mapped top port differs')
        declared.add(name)
    _require(declared==set(wires),'Mapped wire declaration inventory differs')
    actual={}
    for match in re.finditer(r'^\s*(sg13g2_\w+)\s+(\w+)\s*\((.*?)\)\s*;',text,re.M|re.S):
        family,name,body=match.groups();pairs=re.findall(r'\.(\w+)\s*\(([^()]+)\)',body)
        _require(name not in actual and pairs and len(pairs)==len({p for p,_ in pairs})
            and re.sub(r'\.(\w+)\s*\(([^()]+)\)|[\s,]','',body)=='','Unsupported mapped cell expression')
        actual[name]={'family':family,'connections':{p:expression(value) for p,value in pairs}}
    _require(all(row.get('parameters')=={} for row in cells.values()),'Unsupported mapped cell parameters')
    expected={cell_names.get(name,name):{'family':row['type'],'connections':row['connections']} for name,row in cells.items()}
    _require(same(actual,expected),'Mapped JSON/Verilog cell terminal graph differs')
    aliases=re.findall(r'^\s*assign\s+([^;=]+)=([^;]+);',text,re.M)
    for left,right in aliases:_require(same(expression(left),expression(right)),'Mapped alias bit graph differs')
    _require(len(aliases)==len(re.findall(r'\bassign\b',text)),'Unsupported mapped assign syntax')
    return {'cells':len(cells),'wire_aliases':len(aliases),'representation_consistent':True,
            'synthesis_equivalence_proven':False}


def placement_correspondence(record,netlist,masters):
    """Independently rebind every placed pin to actual master geometry and bits."""
    expected=[]
    for i,(source,cell) in enumerate(sorted(netlist['cells'].items())):
        _require(all(len(bits)==1 for bits in cell['connections'].values()),'Unsupported mapped multi-bit cell pin')
        expected.append((f'control_cell_{i:05d}',source,cell['type'],{k:v[0] for k,v in cell['connections'].items()}))
    constants={v for _,_,_,pins in expected for v in pins.values() if isinstance(v,str)}
    _require(constants<={'0','1'},'Unsupported mapped tie constant')
    for bit in sorted(constants):
        kind='sg13g2_tiehi' if bit=='1' else 'sg13g2_tielo'
        outputs=[p for p,v in masters[kind]['lef']['pins'].items() if v['direction']=='OUTPUT']
        _require(len(outputs)==1,'Unique actual tie-cell output required')
        expected.append(('control_tie_'+bit,None,kind,{outputs[0]:bit}))
    _require(record['cell_count']==len(expected) and len(record['instances'])==len(expected),'Placed cell inventory differs')
    for row,(identity,source,kind,connections) in zip(record['instances'],expected):
        _require(row['instance_id']==identity and row['source_cell_id']==source and row['cell_type']==kind
            and same(row['connections'],connections) and row.get('canonical_instance_id')=='digital_control/'+identity,
            'Placed source instance identity or circuit connection differs')
        cell=masters[kind]['lef'];x,y=row['origin_um'];h=cell['height_um'];w=cell['width_um']
        _require(row['orientation'] in ('N','FS') and same(row['bounds_um'],[round(v,6) for v in (x,y,x+w,y+h)])
            and set(row['pins'])==set(cell['pins']),'Placed bounds or finite pin inventory differs')
        for pin,view in cell['pins'].items():
            bit=connections.get(pin)
            net=('VDD' if view['use']=='POWER' else 'VSS' if view['use']=='GROUND' else
                 'const_'+bit if isinstance(bit,str) else 'n'+str(bit))
            _require(view['use'] in ('POWER','GROUND') or pin in connections,'Unbound placed signal pin')
            rectangles=[]
            for rect in view['rectangles']:
                a,b,c,d=rect['bounds_um']
                box=[x+a,y+b,x+c,y+d] if row['orientation']=='N' else [x+a,y+h-d,x+c,y+h-b]
                rectangles.append({'layer':rect['layer'],'bounds_um':[round(v,6) for v in box]})
            _require(same(row['pins'][pin],dict(net_id=net,direction=view['direction'],use=view['use'],rectangles=rectangles)),
                     'Placed pin geometry/net differs from actual source master')
    _require(record.get('checks',{}).get('power_rail_continuity') is False and record.get('routing')=='not_implemented'
             and record.get('static_timing')=='not_run' and record.get('drc')=='not_run' and record.get('lvs')=='not_run',
             'Unrouted controller cannot promote physical checks')


def inspect_sources(project, *, controller_root, pdk_source, ledger, authority_ref):
    """Read and bind existing current-source native runs; launches no process."""
    binding=_binding(project);root=Path(controller_root).resolve(strict=True)
    pdk=Path(pdk_source).resolve(strict=True);library=pdk/LIBRARY
    prepared=_read(root/'prepared.yaml')
    _require(prepared.get('schema')=='metahz.controller-current-source-preparation/1'
        and same(prepared.get('source_binding'),{k:v for k,v in binding.items() if k not in
            ('component_id','parent_component_id','body_id')})
        and same(_read(root/'source-project.yaml'),project),'Controller preparation belongs to another canonical source')
    for module in (rtl,register_spec,verification):
        _require(_bytes(root/('source-'+Path(module.__file__).name))==_bytes(module.__file__),
                 'Current controller implementation changed after native run: '+module.__name__)
    for path,wanted in [(root/'synthesis/rfic_phase_control.v',rtl.generate_rtl(core_only=True)),
                        (root/'current-core.v',rtl.generate_rtl(core_only=True)),
                        (root/'rtl/rfic_phase_control.v',rtl.generate_rtl()),
                        (root/'current-complete.v',rtl.generate_rtl()),
                        (root/'rtl/control_tb.v',verification.generate_testbench())]:
        _require(_bytes(path).decode('utf-8').replace('\r\n','\n')==wanted,'Controller RTL/testbench differs: '+str(path))
    synthesis=root/'synthesis';mapped=root/'mapped';functional=root/'rtl'
    views={'liberty':library/'lib/sg13g2_stdcell_typ_1p20V_25C.lib',
           'cell_verilog':library/'verilog/sg13g2_stdcell.v','cell_udp':library/'verilog/sg13g2_udp.v',
           'lef':library/'lef/sg13g2_stdcell.lef','gds':library/'gds/sg13g2_stdcell.gds',
           'spice':library/'spice/sg13g2_stdcell.spice'}
    for path in views.values():_bytes(path)
    for captured,current in [(synthesis/'technology.lib',views['liberty']),(mapped/'cells.v',views['cell_verilog']),
                              (mapped/'udp.v',views['cell_udp']),(mapped/'mapped.v',synthesis/'mapped.v')]:
        _require(_bytes(captured)==_bytes(current),'Controller source view/mapped netlist differs: '+str(captured))
    mapped_bench=verification._GATE_BENCH.replace('@@TRANSFER@@',verification._BENCH.split('task transfer;')[1].split('initial begin')[0])
    _require(_bytes(mapped/'mapped_tb.v').decode('utf-8').replace('\r\n','\n')==mapped_bench,'Mapped assertion source differs')
    authority=engineering_campaign.effective_authority(ledger,authority_ref)
    _require(root.is_relative_to(Path(authority['execution_root']).resolve()),'Controller source lies outside original campaign')
    policy=engineering_campaign.resolve_execution(ledger,authority_ref,'software',120)
    _require(same(prepared['execution_policy'],policy) and policy['deadline']=={'mode':'unbounded'},'Controller execution policy differs')
    rows={r['id']:r for r in ledger.snapshot()['executions']}
    sr=_read(synthesis/'synthesis.yaml');vr=_read(functional/'verification.yaml');mr=_read(mapped/'verification.yaml')
    _require(sr.get('status')=='mapped' and sr.get('unmapped_cell_types')==[] and vr.get('status')=='passed'
        and vr.get('clock_offsets_ns')==[1,7,13,19,24] and mr.get('status')=='passed','Current controller native stages not complete')
    _require(len(vr.get('operations',[]))==11 and len(mr.get('operations',[]))==2,'Exact controller stage inventory required')
    tools=Path(sr['execution']['command'][0]).parent
    exe=lambda name:str(tools/(name+'.exe'))
    stages=[(synthesis/'executions/synthesis',sr['execution'],[exe('yosys'),'-s',str(synthesis/'synthesis.ys')])]
    stages.append((functional/'executions/version',vr['operations'][0],[exe('iverilog'),'-V']))
    for i,offset in enumerate((1,7,13,19,24)):
        stages.append((functional/f'executions/compile-{offset}',vr['operations'][1+i*2],
            [exe('iverilog'),'-g2012','-s','control_tb',f'-Pcontrol_tb.OFFSET={offset}','-o',
             str(functional/f'control-{offset}.vvp'),str(functional/'rfic_phase_control.v'),str(functional/'control_tb.v')]))
        stages.append((functional/f'executions/simulate-{offset}',vr['operations'][2+i*2],
                       [exe('vvp'),str(functional/f'control-{offset}.vvp')]))
        _require(f'CONTROL_RTL_PASS offset={offset}' in _bytes(functional/f'executions/simulate-{offset}/stdout.log').decode(),
                 'Actual current RTL assertion marker missing')
    stages.extend([(mapped/'executions/compile',mr['operations'][0],[exe('iverilog'),'-g2012','-s','mapped_tb','-o',
                    *[str(mapped/name) for name in ('mapped.vvp','udp.v','cells.v','mapped.v','mapped_tb.v')]]),
                   (mapped/'executions/simulate',mr['operations'][1],[exe('vvp'),str(mapped/'mapped.vvp')])])
    _require('CONTROL_MAPPED_PASS' in _bytes(mapped/'executions/simulate/stdout.log').decode(),'Mapped assertion marker missing')
    executions=[_worker(path,report,command,rows,policy) for path,report,command in stages]
    _require(len(set(executions))==14,'Controller stage execution identities reused')
    netlist=_read(synthesis/'mapped.json')['modules']['rfic_phase_control']
    correspondence=mapped_correspondence(netlist,_bytes(synthesis/'mapped.v').decode('utf-8'))
    counts=dict(Counter(c['type'] for c in netlist['cells'].values()))
    _require(counts and all(name.startswith('sg13g2_') for name in counts)
        and same(sr['cell_counts'],counts) and sr['mapped_process_cells']==sum(counts.values()),'Mapped cell inventory differs')
    names=set(counts)
    constants={b for c in netlist['cells'].values() for bits in c['connections'].values() for b in bits if isinstance(b,str)}
    _require(constants<={'0','1'},'Unsupported mapped constant')
    names.update('sg13g2_tiehi' if bit=='1' else 'sg13g2_tielo' for bit in constants)
    lef=physical.read_cell_lef(views['lef']);_require(names<=set(lef),'Actual used LEF master missing')
    masters=_spice_views(views['spice'],names,lef)
    return {'source_binding':binding,'source_input':process_geometry.source_input(project),
        'controller_root':str(root),'pdk_source':str(pdk),'source_views':{k:str(v) for k,v in views.items()},
        'source_master_views':masters,'mapped_cell_counts':counts,'mapped_correspondence':correspondence,'execution_ids':executions,
        'register_interface':register_spec.control_interface_spec(binding['design_revision_id'],binding['architecture']),
        'physical_qualified':False}


def _geometry_check(record,library_gds,gds,api):
    from .channel_layout import _observed,_equal,_units
    source=api.Layout();source.read(str(library_gds));actual=api.Layout();actual.read(str(gds))
    top=actual.cell('METACLAW_CTRL_MAIN')
    _require(top is not None and actual.dbu==source.dbu,'Controller GDS top or DBU differs')
    _require(all(top.shapes(i).is_empty() for i in actual.layer_indices()),'Controller top gained unowned masks or labels')
    observed=[]
    for item in top.each_inst():
        _require(not item.is_regular_array() and item.cplx_trans.mag==1 and item.cplx_trans.angle==0,
                 'Controller occurrence scaling/rotation/array replication differs')
        observed.append((actual.cell(item.cell_index).name,item.trans.is_mirror(),item.trans.disp.x,item.trans.disp.y))
    expected=[]
    for item in record['instances']:
        x,y=item['origin_um'];mirror=item['orientation']=='FS'
        if mirror:y+=record['site']['height_um']
        expected.append((item['cell_type'],mirror,_units(x,actual.dbu),_units(y,actual.dbu)))
    _require(sorted(observed)==sorted(expected),'Controller occurrence identity/transform differs')
    for name in record['source_master_views']:
        a=actual.cell(name);s=source.cell(name)
        _require(a is not None and s is not None,'Actual used GDS master missing')
        _equal(_observed(actual,a,api.Trans()),_observed(source,s,api.Trans()))
    return dict(placed_instances=len(observed),used_master_count=len(record['source_master_views']),
        masks='exact_integer_dbu_xor_equal',texts='exact_source_text_and_anchor_multiset',
        transforms='exact_source_occurrences',native_device_extraction=False,physical_qualified=False)


def build(destination, *, project, controller_root, pdk_source, ledger, authority_ref, artifact_id, layout_api=None):
    """Generate an inspectable local block, preserving all real cells and pins."""
    identifier(artifact_id,'controller artifact')
    binding=inspect_sources(project,controller_root=controller_root,pdk_source=pdk_source,ledger=ledger,authority_ref=authority_ref)
    root=Path(destination).resolve();views=binding['source_views']
    if layout_api is None:
        import pya as layout_api
    record=physical.place(Path(controller_root)/'synthesis/mapped.json',views['lef'],root,
        design_revision_id=project['revision']['design_revision_id'],architecture=project['architecture'],component_id='digital_control')
    record.update(binding,generator_revision=VERSION,artifact_id=artifact_id,implementation_instance_id='ctrl_main',
        coordinate_frame='CONTROLLER_BLOCK_LOCAL_UM',parent_placement=None,canonical_project_adopted=False,
        process_projection_admission='blocked',blockers=list(BLOCKERS),
        controller_source_binding_scope='current RTL and mapping; no placed-parent or routed electrical qualification')
    for row in record['instances']:row['canonical_instance_id']='digital_control/'+row['instance_id']
    placement_correspondence(record,_read(Path(controller_root)/'synthesis/mapped.json')['modules']['rfic_phase_control'],record['source_master_views'])
    gds=physical.assemble_gds(record,views['gds'],root/'control.gds',layout_api=layout_api)
    record['gds']=gds;record['source_geometry_check']=_geometry_check(record,views['gds'],root/'control.gds',layout_api)
    (root/'source-master-views.json').write_text(json.dumps(record['source_master_views'],indent=2),encoding='utf-8')
    # Source views retain their original line endings. The derived text export
    # has explicit LF endings; platform newline translation would turn a
    # retained Windows CRLF into CRCRLF and change the inspected circuit text.
    exported_spice='\n\n'.join(value['spice_subcircuit'].replace('\r\n','\n')
        for value in record['source_master_views'].values())
    (root/'source-used.spice').write_bytes(exported_spice.encode('utf-8'))
    (root/'project.json').write_text(json.dumps(project,indent=2,allow_nan=False),encoding='utf-8')
    text=json.dumps(record,indent=2,allow_nan=False)
    _require(len(text.encode('utf-8'))<=LIMIT,'Controller hierarchy exceeds retained32MiB bound; not truncated')
    (root/'physical.json').write_text(text,encoding='utf-8')
    return record


def verify(destination, *, project, ledger, authority_ref, layout_api=None):
    """Rebind current native/source closure and exact saved GDS, without a solve."""
    root=Path(destination).resolve(strict=True);record=_read(root/'physical.json')
    _require(same(_read(root/'project.json'),project),'Controller project changed')
    expected=inspect_sources(project,controller_root=record['controller_root'],pdk_source=record['pdk_source'],ledger=ledger,authority_ref=authority_ref)
    _require(all(same(record.get(k),v) for k,v in expected.items()),'Controller source binding changed')
    _require(record.get('schema')=='metahz.rfic-control-physical/1' and record.get('generator_revision')==VERSION
        and record.get('component_id')=='digital_control' and record.get('parent_placement') is None
        and record.get('canonical_project_adopted') is False and record.get('physical_qualified') is False
        and record.get('process_projection_admission')=='blocked' and record.get('blockers')==BLOCKERS,
        'Controller attachment scope changed')
    placement_correspondence(record,_read(Path(record['controller_root'])/'synthesis/mapped.json')['modules']['rfic_phase_control'],record['source_master_views'])
    _require(same(_read(root/'source-master-views.json'),record['source_master_views']), 'Captured master views changed')
    exported_spice='\n\n'.join(value['spice_subcircuit'] for value in record['source_master_views'].values())
    _require(_bytes(root/'source-used.spice').decode('utf-8').replace('\r\n','\n')==exported_spice.replace('\r\n','\n'),
             'Inspectable SPICE export differs from actual used source masters')
    for flag in ('rf_qualified','fabrication_ready','body_access_verified','external_ground_connected','timing_qualified'):
        _require(flag not in record or record[flag] is False,'Controller cannot promote '+flag)
    gds=record.get('gds')
    _require(isinstance(gds,dict) and set(gds)=={'schema','path','source_library','top_cell','placed_instances',
        'native_roundtrip','dbu_um','all_library_masters_retained','routing','physical_qualified'},
        'Unexpected controller GDS metadata')
    _require(gds['schema']=='metahz.rfic-control-gds/1' and gds['path']==str((root/'control.gds').resolve())
        and gds['source_library']==str(Path(expected['source_views']['gds']).resolve())
        and gds['top_cell']=='METACLAW_CTRL_MAIN' and type(gds['placed_instances']) is int
        and gds['placed_instances']==record['cell_count'] and gds['native_roundtrip'] is True
        and gds['all_library_masters_retained'] is True and gds['routing']=='not_implemented'
        and gds['physical_qualified'] is False,'Controller GDS metadata differs from actual generated artifact')
    if layout_api is None:
        import pya as layout_api
    observed=_geometry_check(record,expected['source_views']['gds'],root/'control.gds',layout_api)
    _require(same(observed,record.get('source_geometry_check')),'Controller source geometry check changed')
    actual=layout_api.Layout();actual.read(str(root/'control.gds'))
    _require(type(gds['dbu_um']) in (int,float) and gds['dbu_um']==actual.dbu,
             'Controller GDS metadata DBU differs from saved geometry')
    return record


def projection(destination, *, project, ledger, authority_ref, layout_api=None):
    """Export all verified controller cells as deduplicated block-local masks.

    Authoring rechecks retained source/owned execution/GDS. Offline consumers
    check this snapshot's structure only; source references are not embedded or
    opened. Pin rectangles stay source LEF geometry, not inferred mask contacts.
    """
    from metaclaw_core.rfdesign.controller_layout import SCHEMA,validate_projection
    root=Path(destination).resolve(strict=True)
    if layout_api is None:
        import pya as layout_api
    record=verify(root,project=project,ledger=ledger,authority_ref=authority_ref,layout_api=layout_api)
    layout=layout_api.Layout();layout.read(str(root/'control.gds'));masters={}
    for name,view in record['source_master_views'].items():
        cell=layout.cell(name);polygons=[];texts=[]
        _require(cell is not None,'Controller display source master missing')
        for index in sorted(layout.layer_indices(),key=lambda i:(layout.get_info(i).layer,layout.get_info(i).datatype)):
            info=layout.get_info(index)
            iterator=cell.begin_shapes_rec(index);iterator.shape_flags=layout_api.Shapes.SRegions
            region=layout_api.Region(iterator)
            for polygon in region.each():
                polygons.append(dict(id=name+'/mask/'+str(len(polygons)),layer=info.layer,datatype=info.datatype,
                    hull_dbu=[[p.x,p.y] for p in polygon.each_point_hull()],
                    holes_dbu=[[[p.x,p.y] for p in polygon.each_point_hole(h)] for h in range(polygon.holes())]))
            iterator=cell.begin_shapes_rec(index);iterator.shape_flags=layout_api.Shapes.STexts
            for item in iterator.each():
                text=item.shape().text;point=item.trans()*layout_api.Point(text.trans.disp.x,text.trans.disp.y)
                texts.append(dict(layer=info.layer,datatype=info.datatype,text=text.string,point_dbu=[point.x,point.y]))
        masters[name]=dict(id=name,width_um=view['lef']['width_um'],height_um=view['lef']['height_um'],
            pins=deepcopy(view['lef']['pins']),spice_terminal_order=deepcopy(view['spice_terminal_order']),
            spice_subcircuit=view['spice_subcircuit'],polygons=polygons,texts=texts)
    instances=[dict(instance_id=r['instance_id'],canonical_instance_id=r['canonical_instance_id'],
        source_cell_id=r['source_cell_id'],master_id=r['cell_type'],origin_um=deepcopy(r['origin_um']),
        orientation=r['orientation'],connections={pin:v['net_id'] for pin,v in r['pins'].items()}) for r in record['instances']]
    result=dict(schema=SCHEMA,artifact_id=record['artifact_id'],source_binding=deepcopy(record['source_binding']),
        source_input=deepcopy(record['source_input']),coordinate_frame='CONTROLLER_BLOCK_LOCAL_UM',units='um',
        dbu_um=layout.dbu,site=deepcopy(record['site']),bounds_um=deepcopy(record['bounds_um']),
        parent_placement=None,canonical_project_adopted=False,physical_qualified=False,fabrication_ready=False,
        solver_admission='blocked',masters=masters,instances=instances,ports=deepcopy(record['ports']),
        nets=deepcopy(record['nets']),cell_count=len(instances),master_count=len(masters),
        provenance=dict(source_record_ref=str(root/'physical.json'),source_record_bytes=(root/'physical.json').stat().st_size,
            source_gds_ref=str(root/'control.gds'),source_gds_bytes=(root/'control.gds').stat().st_size,
            execution_ids=deepcopy(record['execution_ids']),verification='author_time_source_and_geometry_checked',
            raw_members='reference_only',offline_native_authentication=False),
        limitations=list(record['limitations'])+list(record['blockers'])+[
            'Source mask top view only; no inferred layer elevation or material',
            'Shared logical supply names do not establish connected physical power rails',
            'Offline snapshot is not native execution authentication or source-file revalidation'])
    validate_projection(result,project=project)
    _require(len(json.dumps(result,allow_nan=False).encode('utf-8'))<=16*1024**2,
             'Complete controller projection exceeds existing16MiB transport; no truncation')
    return result
