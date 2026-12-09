"""Source-bound CMIM ngspice preparation/readback. Never dispatches a solver.

This evaluates the generated compact-model component, not extracted access,
substrate parasitics, a complete filter, or a qualified RF device.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import shutil

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw
from metaclaw_solvers.rfic_amplifier.source_model import native_executable
from .channel_circuit import MODEL_ROOT, _contained, _number, _scalar

SCHEMA = 'metahz.learning-cmim-circuit-request/1'
VERSION = 'learning-cmim-native-v1'
FILES = ('component.json', 'component.cir', 'geometry.gds', 'scene.json', 'seed.json')
FREQUENCIES = (1e9, 10e9, 60e9)
LIMIT = 16*1024**2


def _si(value):
    if type(value) in (int,float):
        return _number(value, 'SI dimension')
    match = re.fullmatch(r'([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)([unmp]?)', str(value))
    if not match:
        raise ValueError('Explicit process dimension required')
    return float(match[1])*{'':1.,'u':1e-6,'n':1e-9,'m':1e-3,'p':1e-12}[match[2]]


def _samples(values):
    if not isinstance(values,(list,tuple)) or not 1 <= len(values) <= 128:
        raise ValueError('One to 128 explicit frequency samples required')
    out = [_number(v,'frequency') for v in values]
    if any(v <= 0 for v in out) or out != sorted(set(out)):
        raise ValueError('Unique increasing positive frequency samples required')
    return out


def _component(root):
    root = Path(root).resolve(strict=True)
    for name in FILES:
        _contained(root,name)
    record = yaml_io.read_yaml(root/'component.json',max_bytes=LIMIT)
    scene = yaml_io.read_yaml(root/'scene.json',max_bytes=LIMIT)
    seed = yaml_io.read_yaml(root/'seed.json',max_bytes=LIMIT)
    if (record.get('schema') != 'metahz.learning-process-component/1'
            or record.get('model') != 'cap_cmim' or record.get('primitive') != 'cmim'
            or record.get('physical_qualified') is not False
            or not same(record.get('scene'),scene) or not same(record.get('seed'),seed)
            or record.get('artifact_id') != record.get('design_binding',{}).get('artifact_id')
            or record.get('component_id') != record.get('design_binding',{}).get('component_id')):
        raise ValueError('Exact unqualified generated CMIM component and scene required')
    targets = [r for r in seed.get('targets',[]) if r.get('component_id') == record['component_id']]
    if (len(targets) != 1 or not same(targets[0],record.get('target'))
            or targets[0].get('kind') != 'C' or targets[0].get('unit') != 'F'):
        raise ValueError('Exact canonical capacitor target required')
    sizing = record['sizing']
    for key in ('width_m','length_m','desired_f','estimated_f'):
        if _number(sizing[key],key) <= 0:
            raise ValueError('Positive actual component sizing required')
    if sizing['desired_f'] != targets[0]['requested_value'] or sizing.get('extracted_f') is not None:
        raise ValueError('Requested, estimated and unextracted capacitance must remain distinct')
    for parameter, key in (('w','width_m'),('l','length_m')):
        if not math.isclose(_si(record['pcell_parameters'][parameter]), sizing[key],rel_tol=1e-12,abs_tol=0):
            raise ValueError('Generated physical dimensions differ from compact-model dimensions')
    expected = (f'* Actual generated cmim; {record["artifact_id"]}\n'
        '.subckt learning_cmim P N\n'
        f'XC0 P N cap_cmim w={sizing["width_m"]:.15g} l={sizing["length_m"]:.15g} m=1\n'
        '.ends learning_cmim\n')
    if (root/'component.cir').read_text(encoding='ascii') != expected:
        raise ValueError('Generated CMIM netlist differs from its bound dimensions/port order')
    terminals = record.get('terminals',[])
    if len(terminals) != 2 or {p.get('terminal') for p in terminals} != {'PLUS','MINUS'}:
        raise ValueError('Both exact generated process terminals required')
    for pin in terminals:
        binding = pin.get('circuit_binding',{})
        if (binding.get('pin') != pin['terminal'] or binding.get('device') != 'XC0'
                or binding.get('net') != ('P' if pin['terminal']=='PLUS' else 'N')):
            raise ValueError('Generated process terminal-to-circuit correspondence changed')
    return record


def _models(directory):
    """Snapshot CAP include closure using the established flat source boundary."""
    directory = Path(directory).resolve(strict=True)
    todo = ['cornerCAP.lib'];found = {}
    while todo:
        name=todo.pop()
        if name in found:continue
        path=_contained(directory,name)
        if path.parent != directory:raise ValueError('Model includes must remain in the declared flat source root')
        found[name]=path
        for line in path.read_text(encoding='latin1').splitlines():
            fields=line.strip().split()
            if fields and (fields[0].lower() in ('.include','.inc') or fields[0].lower()=='.lib' and len(fields)>=3):
                if len(fields)<2:raise ValueError('Incomplete model include')
                todo.append(fields[1].strip('"\''))
    corner=found['cornerCAP.lib'].read_text(encoding='latin1')
    model=found['capacitors_mod.lib'].read_text(encoding='latin1')
    if not re.search(r'(?im)^\s*\.lib\s+cap_typ\s*$',corner):raise ValueError('Actual CAP typical corner absent')
    block=re.search(r'(?ims)^\s*\.subckt\s+cap_cmim\s+PLUS\s+MINUS\s*$(.*?)^\s*\.ends\s+cap_cmim\s*$',model)
    if (not block or not re.search(r'(?im)^\s*R1\s+PLUS\s+1\s+r=55m\s*$',block[1])
            or not re.search(r'(?im)^\s*C1\s+1\s+MINUS\s+cmim_core\s+l=l/sf\s+w=w/sf',block[1])):
        raise ValueError('Reviewed actual CMIM model topology/series resistance changed')
    return found


def compile_deck(frequencies_hz, temperature_c):
    frequencies=_samples(frequencies_hz);temperature=_number(temperature_c,'temperature')
    lines=['Generated Learning CMIM compact-model diagnostic; not PEX',
        f'.temp {temperature:.17g}', '.options reltol=1e-9 abstol=1e-15 vntol=1e-12',
        '.lib models/cornerCAP.lib cap_typ','.include source/component.cir',
        'XDUT P 0 learning_cmim','VDRIVE P 0 DC 0 AC 1',
        '.control','set filetype=ascii','set numdgt=17','op','write op.raw all']
    for i,f in enumerate(frequencies):
        lines += [f'ac lin 1 {f:.17g} {f:.17g}',f'write ac_{i}.raw all']
    return '\n'.join(lines+['quit','.endc','.end',''])


def prepare(component_root, destination, *, frequencies_hz=FREQUENCIES, temperature_c=25.0,
            model_root=MODEL_ROOT, executable=None):
    source=Path(component_root).resolve(strict=True);component=_component(source)
    frequencies=_samples(frequencies_hz);temperature=_number(temperature_c,'temperature')
    model_root=Path(model_root).resolve(strict=True);models=_models(model_root/'ngspice')
    declared_model=Path(component['model_source']).resolve(strict=True)
    if declared_model.read_bytes()!=models['capacitors_mod.lib'].read_bytes():
        raise ValueError('Native model source differs from the actual geometry component model')
    tech_path=Path(component['process_source']).resolve(strict=True)/'sg13g2_tech.json'
    tech=json.loads(tech_path.read_text(encoding='utf-8'))['techParams']
    minimum,maximum=_si(tech['cmim_minLW']),_si(tech['cmim_maxLW'])
    if tech['cmim_model']!='cap_cmim' or any(not minimum<=component['sizing'][key]<=maximum for key in ('width_m','length_m')):
        raise ValueError('Actual generated dimensions are outside the declared process geometry domain')
    exe=Path(executable).resolve(strict=True) if executable is not None else native_executable()
    if exe is None or not exe.is_file():raise FileNotFoundError('Configured existing ngspice executable required')
    destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError('Circuit preparation requires a fresh directory')
    destination.mkdir(parents=True);snapshots=[]
    sources={name:source/name for name in FILES}
    sources.update({'sg13g2_tech.json':tech_path,'declared-model.lib':declared_model})
    models['LICENSE']=_contained(model_root,'LICENSE')
    for directory,entries in (('source',sources),('models',models)):
        (destination/directory).mkdir()
        for name,path in entries.items():
            relative=directory+'/'+name;shutil.copyfile(path,destination/relative)
            snapshots.append({'path':relative,'original':str(path.resolve())})
    (destination/'circuit.cir').write_text(compile_deck(frequencies,temperature),encoding='ascii',newline='\n')
    request={'schema':SCHEMA,'version':VERSION,'component_root':str(source),
        'design_binding':deepcopy(component['design_binding']),'component_id':component['component_id'],
        'frequencies_hz':frequencies,'temperature_c':temperature,'corner':'cap_typ',
        'model':'cap_cmim','model_root':str(model_root),'geometry_domain_m':{'minimum':minimum,'maximum':maximum},
        'snapshots':snapshots,'command':[str(exe),'-n','-b','-o','native.log','circuit.cir'],
        'cwd':str(destination),'physical_qualified':False,'rf_qualified':False,
        'required_operation':'component_dc_ac','required_subject':'rfic_component',
        'execution_authority':'Existing parent campaign required; this preparation grants none'}
    yaml_io.write_yaml(destination/'request.yaml',request,max_bytes=LIMIT)
    validate_prepared(destination)
    return request


def validate_prepared(run_dir):
    root=Path(run_dir).resolve(strict=True);request=yaml_io.read_yaml(root/'request.yaml',max_bytes=LIMIT)
    if request.get('schema')!=SCHEMA or request.get('version')!=VERSION:
        raise ValueError('Unknown Learning circuit preparation')
    component=_component(root/'source');current=_component(Path(request['component_root']))
    if (not same(component,current) or not same(request['design_binding'],component['design_binding'])
            or request['component_id']!=component['component_id'] or request.get('corner')!='cap_typ'
            or request.get('model')!='cap_cmim' or request.get('physical_qualified') is not False
            or request.get('rf_qualified') is not False or request.get('required_operation')!='component_dc_ac'
            or request.get('required_subject')!='rfic_component'):
        raise ValueError('Learning circuit source or declared analysis scope changed')
    closure=_models(Path(request['model_root'])/'ngspice')
    expected={**{'source/'+n:Path(request['component_root'])/n for n in FILES},
        'source/sg13g2_tech.json':Path(component['process_source'])/'sg13g2_tech.json',
        'source/declared-model.lib':Path(component['model_source']),
        **{'models/'+n:p for n,p in closure.items()},'models/LICENSE':Path(request['model_root'])/'LICENSE'}
    rows=request['snapshots']
    if len(rows)!=len(expected) or {r['path'] for r in rows}!=set(expected):
        raise ValueError('Complete unique source/model closure snapshots required')
    for row in rows:
        original=expected[row['path']].resolve(strict=True)
        if row['original']!=str(original) or _contained(root,row['path']).read_bytes()!=original.read_bytes():
            raise ValueError('Changed source or model snapshot: '+row['path'])
    if (root/'circuit.cir').read_text(encoding='ascii')!=compile_deck(request['frequencies_hz'],request['temperature_c']):
        raise ValueError('Frozen native circuit or sample scope changed')
    command=request['command']
    if (not isinstance(command,list) or len(command)!=6 or not Path(command[0]).is_absolute()
            or not Path(command[0]).is_file() or command[1:]!=['-n','-b','-o','native.log','circuit.cir']
            or request['cwd']!=str(root)):
        raise ValueError('Exact executable command and owned directory required')
    return request


def campaign_execution(root,request):
    receipt=yaml_io.read_yaml(root/'execution.yaml',max_bytes=LIMIT)
    tree=receipt.get('process_tree',{});charge=receipt.get('ledger_receipt',{});resources=charge.get('resources',{})
    if (receipt.get('schema')!='metahz.rfic-engineering-worker/1' or receipt.get('status')!='PROCESS_COMPLETED'
            or receipt.get('family')!='channel_rf' or receipt.get('authority_ref')!='received_campaign_authority'
            or not same(receipt.get('command'),request['command']) or receipt.get('cwd')!=str(root)
            or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
            or charge.get('status')!='process_completed' or charge.get('worker_completion_status')!='stopped'
            or charge.get('family')!='channel_rf' or resources.get('operation')!='component_dc_ac'
            or resources.get('subject')!='rfic_component' or resources.get('job_dir')!=str(root)
            or not same(resources.get('command'),request['command'])
            or tree.get('scope')!='windows_job_including_descendants'
            or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','root_exit_code','terminated_by_limit'))
            or type(tree.get('total_processes')) is not int or tree['total_processes']<1
            or receipt.get('memory',{}).get('scope')!='windows_job_committed_memory_including_descendants'):
        raise ValueError('Exact successful owned component_dc_ac/rfic_component campaign receipt required')
    return receipt


def _raw(root,name):
    path=_contained(root,name)
    if path.stat().st_size>1024**2:raise ValueError('Component raw output exceeds 1 MiB')
    lines=path.read_text(encoding='utf-8').splitlines()
    # Anchor whole section markers; "No. Variables:" is a different header.
    if lines.count('Variables:')!=1 or lines.count('Values:')!=1:
        raise ValueError('Unique native raw section markers required')
    declarations=[line.split() for line in lines[lines.index('Variables:')+1:lines.index('Values:')] if line.strip()]
    if not declarations or any(len(row)!=3 or row[0]!=str(i) for i,row in enumerate(declarations)):
        raise ValueError('Complete ordered native variable declarations required')
    names=[row[1].lower() for row in declarations]
    if len(names)!=len(set(names)):raise ValueError('Native raw variables must be unique')
    return parse_raw(path)


def parse(run_dir):
    root=Path(run_dir).resolve(strict=True);request=validate_prepared(root)
    receipt=campaign_execution(root,request);component=_component(root/'source')
    log=_contained(root,'native.log')
    if log.stat().st_size>1024**2:raise ValueError('Native log exceeds diagnostic limit')
    if re.search(r'(?im)^\s*(?:fatal|error)\b|unknown parameter|unrecognized parameter|unknown model|timestep too small|singular matrix|no convergence|simulation interrupted|no such vector',log.read_text(encoding='utf-8',errors='replace')):
        raise ValueError('Native log reports a failed or incomplete model evaluation')
    dc=_raw(root,'op.raw')
    voltage=_scalar(dc,'v(p)',real=True);branch=_scalar(dc,'i(vdrive)',real=True)
    if abs(voltage)>1e-12 or abs(branch)>1e-12:raise ValueError('Nominal zero-bias CMIM operating point changed')
    samples=[]
    for i,frequency in enumerate(request['frequencies_hz']):
        raw=_raw(root,f'ac_{i}.raw');actual=_scalar(raw,'frequency',real=True)
        voltage=_scalar(raw,'v(p)');current=-_scalar(raw,'i(vdrive)')
        if not math.isclose(actual,frequency,rel_tol=1e-12,abs_tol=0) or abs(voltage-1)>1e-9:
            raise ValueError('Native frequency/excitation differs from frozen diagnostic')
        if abs(current)==0:raise ValueError('CMIM current is zero; impedance not observable')
        impedance=voltage/current;admittance=current/voltage;omega=2*math.pi*frequency
        if impedance.imag>=0 or impedance.real< -1e-9 or admittance.imag<=0:
            raise ValueError('Native passive CMIM diagnostic violates expected sign conventions')
        samples.append({'frequency_hz':actual,'voltage_V':{'re':voltage.real,'im':voltage.imag},
            'current_into_component_A':{'re':current.real,'im':current.imag},
            'impedance_ohm':{'re':impedance.real,'im':impedance.imag},
            'admittance_S':{'re':admittance.real,'im':admittance.imag},
            'series_equivalent_capacitance_F':-1/(omega*impedance.imag),
            'parallel_equivalent_capacitance_F':admittance.imag/omega,'series_resistance_ohm':impedance.real})
    result={'schema':'metahz.learning-cmim-circuit-result/1','version':VERSION,
        'status':'NATIVE_DIAGNOSTIC_COMPLETE','design_binding':deepcopy(request['design_binding']),
        'component_id':component['component_id'],'artifact_id':component['artifact_id'],
        'requested_capacitance_F':component['sizing']['desired_f'],
        'snapped_geometry_estimate_F':component['sizing']['estimated_f'],
        'model_dimensions_m':{k:component['sizing'][k] for k in ('width_m','length_m')},
        'multiplier':1,'corner':'cap_typ','temperature_c':request['temperature_c'],
        'samples':samples,'sample_scope':'Explicit frequency samples only; no continuous-band certificate',
        'native_receipt':str(root/'execution.yaml'),'execution_id':receipt['ledger_receipt']['id'],
        'evidence_class':'DEVICE_COMPACT_MODEL_DIAGNOSTIC','physical_qualified':False,'rf_qualified':False,
        'model_domain_status':'UNQUALIFIED_FREQUENCY_DOMAIN','extracted_capacitance_F':None,
        'reference_plane':'Unextracted generated subcircuit P/N terminals; N tied to fixture reference 0',
        'phasor':'exp_positive_jwt','current_direction':'Positive into P; negative VDRIVE branch current',
        'series_resistance_model_ohm':0.055,
        'ownership':{'cap_cmim_core':'Actual local compact model; no ideal replacement',
            'series_resistance':'Included once inside model R1',
            'plate_to_substrate':'Not included; requires parasitic extraction',
            'access_return':'Not extracted; terminal fixture only'},
        'limitations':['No frequency validity interval is established by the local CMIM source.',
            'Geometry-domain checks are not RF-domain or fabrication qualification.',
            'Not a full filter, parent interconnect, EM, measured or process-check result.']}
    yaml_io.dumps(result,max_bytes=LIMIT)
    return result
