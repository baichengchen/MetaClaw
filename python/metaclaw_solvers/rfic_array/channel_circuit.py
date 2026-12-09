"""Prepare/parse one current capsule PA schematic diagnostic; never dispatch.

The unchanged DeviceIR subcircuit is surrounded by an explicit 50 ohm circuit
fixture. Neither its lumped passives nor its body resistor become extracted
physical connections. The parent engineering campaign owns every process.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import whitebox
from metaclaw_core.rfdesign.records import same
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw
from metaclaw_solvers.rfic_amplifier.source_model import native_executable
from metaclaw_solvers.rfic_inverse.coupling import measured_network

SCHEMA = 'metahz.rfic-channel-circuit-diagnostic/1'
VERSION = 'channel00-current-pa-dc-ac-20261003-v1'
MODEL_ROOT = Path('D:/MetaClaw/Dependencies/rfic-inverse/ihp-20260921')
FREQUENCY_HZ = 60e9
TEMPERATURE_C = 25.0
REFERENCE_OHM = 50.0
OUTPUTS = ('op.raw', 'ac_0.raw', 'ac_1.raw', 'native.log')
CAPSULE_FILES = ('capsule.yaml', 'project.yaml', 'whitebox.yaml', 'geometry.json',
                 'state-0.yaml', 'state-1.yaml', 'pa_ch_00.sp', 'model-validity.yaml')
MODEL_SECTIONS = {'cornerHBT.lib': 'hbt_typ', 'cornerCAP.lib': 'cap_typ',
                  'cornerRES.lib': 'res_typ'}


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite numeric '+name+' required')
    return float(value)


def _contained(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('Input escapes its declared root: '+str(name))
    return path


def _capsule(root):
    """Bind preserved circuit text to the actual current compiler, not its name."""
    root = Path(root).resolve(strict=True)
    for name in CAPSULE_FILES:
        _contained(root, name)
    capsule = yaml_io.read_yaml(root/'capsule.yaml')
    project = yaml_io.read_yaml(root/'project.yaml')
    compiled = yaml_io.read_yaml(root/'whitebox.yaml')
    projection = json.loads((root/'geometry.json').read_text(encoding='utf-8'))
    whitebox.validate_whitebox(project, compiled, layout_projection=projection)
    if (capsule.get('schema') != 'metahz.rfic-channel-capsule/1'
            or capsule.get('channel_id') != 'ch_00'
            or not same(capsule['source_binding'], compiled['binding'])
            or capsule['geometry_artifact_id'] != projection['artifact_id']):
        raise ValueError('Exact current channel00 capsule binding required')
    cells = [c for c in compiled['components'] if c['component_id'] == 'pa_ch_00']
    if len(cells) != 1:
        raise ValueError('Exactly one current PA required')
    from . import amplifier_feedback_topology as feedback
    variant = feedback.validate_compiled(cells[0], projection)
    text = (root/'pa_ch_00.sp').read_text(encoding='utf-8')
    if text != cells[0]['circuit_text']:
        raise ValueError('Preserved PA source differs from compiled DeviceIR')
    # This adapter is deliberately narrower than the general white-box compiler.
    # A future recipe needs its own reviewed circuit boundary/model closure.
    cards = [line.split() for line in text.splitlines() if line and not line.startswith('*')]
    if cards[0] != ['.subckt', 'pa_ch_00', 'RF_IN', 'RF_OUT', 'VCC', 'VBIAS', 'GND', 'SUBSTRATE']:
        raise ValueError('Reviewed PA port order changed')
    active = [r for r in cards if r[0].upper().startswith('X')]
    expected = {'Xnpn13G3': (['COLLECTOR','BASE','EMITTER','SUBSTRATE'], 'npn13G2'),
                'XCQ': (['RF_IN','MATCH'], 'cap_cmim'),
                'XR1': (['MATCH','BASE','SUBSTRATE'], 'rhigh'),
                'XC13': (['MATCH','BASE'], 'cap_cmim')}
    if variant in feedback.VARIANTS:
        expected['XR_FB'] = (['FB_MID','BASE','SUBSTRATE'], 'rhigh')
        if variant in feedback.POSITIVE_VARIANTS:
            expected['XC_FB'] = (['COLLECTOR','FB_MID'], 'cap_cmim')
    if len(active) != len(expected) or {r[0] for r in active} != set(expected):
        raise ValueError('Reviewed actual process primitive roster changed')
    for row in active:
        terminals, model = expected[row[0]]
        if row[1:2+len(terminals)] != terminals+[model]:
            raise ValueError('Actual process model/terminal correspondence changed')
    states = [yaml_io.read_yaml(root/f'state-{bit}.yaml') for bit in (0, 1)]
    for bit, state in enumerate(states):
        if (state.get('bit') != bit or state.get('channel_id') != 'ch_00'
                or not same(state['source_binding'], capsule['source_binding'])
                or state['fixed_geometry_artifact_id'] != capsule['geometry_artifact_id']
                or not same(state['frozen_requirements'], project['system_spec']['requirements'])):
            raise ValueError('State/source/frozen requirement binding changed')
    if not same(states[0]['amplifier_supplies'], states[1]['amplifier_supplies']):
        raise ValueError('PA supply changes between phase states need a new diagnostic')
    supplies = {}
    for supply in states[0]['amplifier_supplies']:
        voltage = supply['voltage']
        if (supply['net'] in supplies or supply['reference_net'] != '0'
                or supply['source_role'] != 'external_dc' or voltage['unit'] != 'V'
                or voltage['quantity_kind'] != 'voltage'):
            raise ValueError('Unambiguous external DC voltage boundary required')
        supplies[supply['net']] = _number(voltage['value'], 'supply')
    if supplies != {'VCC': 1.4, 'VBIAS': 1.1}:
        raise ValueError('Diagnostic admits only frozen nominal 1.4/1.1 V supplies')
    requirement = next(r for r in project['system_spec']['requirements'] if r['id'] == 'req_amplifier_gain')
    if (requirement['scope']['conditions']['ambient'] != '25 degC'
            or project['system_spec']['frequency']['center_hz'] != FREQUENCY_HZ):
        raise ValueError('Frozen nominal 25 degC / 60 GHz case changed')
    return capsule, supplies, requirement


def _active_model_statements(files):
    """Select the small reviewed .lib/.include grammar, without model evaluation.

    Includes must be global and unconditional. Selected library files contain
    nonnested, uniquely named sections and no executable text outside sections.
    Bare includes contain no library envelopes. Repeated loads and cycles reject
    instead of deduplicating potentially repeated declarations. Device-local
    conditionals remain opaque to this selector and the direct term guards.
    """
    from .whitebox_sources import _compact_model_statements

    visited = set()
    active = []

    def require(condition, detail):
        if not condition:
            raise ValueError('Unsupported active compact model selection: '+detail)

    def argument(value):
        match = re.fullmatch(r'''(?:"([^"\s]+)"|'([^'\s]+)'|([^\s"']+))''', value)
        require(match is not None, 'literal single-token file/section required')
        return next(part for part in match.groups() if part is not None)

    def load(name, section):
        require(name in files, 'active reference absent from retained closure: '+name)
        key = (files[name].resolve(), section.lower() if section is not None else None)
        require(key not in visited, 'repeated or cyclic active load: '+name)
        visited.add(key)
        lines = _compact_model_statements(files[name].read_text(encoding='latin1'), model=name)
        blocks = {}
        outside = []
        selected = None
        for line in lines:
            fields = line.split()
            command = fields[0].lower()
            if command == '.lib' and len(fields) == 2:
                label = argument(fields[1]).lower()
                require(selected is None and label not in blocks, 'nested or duplicate library section: '+name)
                blocks[label] = []
                selected = label
            elif command == '.endl':
                require(len(fields) == 2 and selected is not None
                        and argument(fields[1]).lower() == selected, 'mismatched library section end: '+name)
                selected = None
            else:
                (outside if selected is None else blocks[selected]).append(line)
        require(selected is None, 'unterminated library section: '+name)
        if section is None:
            require(not blocks, 'bare include requires no library envelopes: '+name)
            chosen = outside
        else:
            require(section.lower() in blocks and not outside, 'exact section with no outside statements required: '+name)
            chosen = blocks[section.lower()]
        subcircuit = None
        conditions = []
        for line in chosen:
            fields = line.split()
            prefix = re.match(r'^(\.[a-zA-Z]+)\b', line)
            command = prefix.group(1).lower() if prefix is not None else ''
            if command in ('.include', '.inc', '.lib'):
                require(subcircuit is None and not conditions, 'include/library reference must be unconditional global: '+name)
                require(len(fields) == (3 if command == '.lib' else 2), 'explicit include/library arguments required: '+name)
                load(argument(fields[1]), argument(fields[2]) if command == '.lib' else None)
            elif command == '.subckt':
                require(subcircuit is None and not conditions and len(fields) >= 2, 'nested/malformed subcircuit: '+name)
                subcircuit = fields[1].lower()
                active.append((name, line))
            elif command == '.ends':
                require(subcircuit is not None and not conditions and len(fields) == 2
                        and fields[1].lower() == subcircuit, 'mismatched subcircuit end: '+name)
                subcircuit = None
                active.append((name, line))
            elif command == '.if':
                require(subcircuit is not None, 'global conditional is outside reviewed selection: '+name)
                conditions.append(False)
                active.append((name, line))
            elif command in ('.elseif', '.else'):
                require(bool(conditions) and not conditions[-1], 'unpaired/late conditional branch: '+name)
                if command == '.else':
                    conditions[-1] = True
                active.append((name, line))
            elif command == '.endif':
                require(bool(conditions), 'unpaired conditional end: '+name)
                conditions.pop()
                active.append((name, line))
            else:
                require(command not in ('.control', '.endc', '.end', '.endl'), 'unsupported active control envelope: '+name)
                active.append((name, line))
        require(subcircuit is None and not conditions, 'unterminated subcircuit/conditional: '+name)

    for name, section in MODEL_SECTIONS.items():
        load(name, section)
    return active


def _check_protected_model_definitions(files):
    """Count four protected declarations in the compiled nominal selections.

    Existing resolvers retain all dependency files; the narrow selector follows
    active references inside that mapping without discovering additional paths.
    Inactive library sections stay retained but do not supply declarations.
    Exact direct terms and public scope remain checked by their existing guard.
    """
    import re
    expected = {
        'npn13g2': ('subckt', 'sg13g2_hbt_mod.lib'),
        'rhigh': ('subckt', 'resistors_mod.lib'),
        'cap_cmim': ('subckt', 'capacitors_mod.lib'),
        'cmim_core': ('model', 'capacitors_mod.lib'),
    }
    found = {name: [] for name in expected}
    for filename, line in _active_model_statements(files):
        declaration = re.match(r'^\.(subckt|model)\s+(\S+)', line, re.I)
        if declaration is None:
            continue
        kind, name = (value.lower() for value in declaration.groups())
        if name in found:
            found[name].append((kind, filename))
    for name, owner in expected.items():
        if found[name] != [owner]:
            raise ValueError('Competing or missing protected compact model declaration: '+name)


def _model_closure(root):
    """Resolve real local includes; no omitted transitive files or new models."""
    root = Path(root).resolve(strict=True)
    todo = list(MODEL_SECTIONS)
    found = {}
    while todo:
        name = todo.pop()
        if name in found:
            continue
        path = _contained(root/'ngspice', name)
        if path.parent != root/'ngspice':
            raise ValueError('Reviewed model closure requires flat relative includes')
        found[name] = path
        for line in path.read_text(encoding='latin1').splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0].lower() in ('.include', '.inc') or (parts[0].lower() == '.lib' and len(parts) >= 3):
                if len(parts) < 2:
                    raise ValueError('Incomplete local model include')
                todo.append(parts[1].strip('"\''))
    signatures = [('sg13g2_hbt_mod.lib', r'(?im)^\s*\.subckt\s+npn13G2\s+c\s+b\s+e\s+bn\s*$'),
                  ('capacitors_mod.lib', r'(?im)^\s*\.subckt\s+cap_cmim\s+PLUS\s+MINUS\s*$'),
                  ('resistors_mod.lib', r'(?im)^\s*\.subckt\s+rhigh\s+1\s+2\s+bn\s*$')]
    for name, signature in signatures:
        if name not in found or not re.search(signature, found[name].read_text(encoding='latin1')):
            raise ValueError('Required actual process interface unavailable: '+name)
    for name, section in MODEL_SECTIONS.items():
        if not re.search(r'(?im)^\s*\.lib\s+'+section+r'\s*$', found[name].read_text(encoding='latin1')):
            raise ValueError('Actual nominal process corner missing')
    resistor = found['resistors_mod.lib'].read_text(encoding='latin1')
    if not re.search(r'(?im)^\s*\.model\s+rmod_rhigh\s+r3_cmc\b', resistor):
        raise ValueError('Reviewed rhigh OSDI implementation changed')
    from .whitebox_sources import validate_compact_model_terms
    for name, model in (('sg13g2_hbt_mod.lib', 'npn13G2'),
                        ('capacitors_mod.lib', 'cap_cmim'), ('resistors_mod.lib', 'rhigh')):
        validate_compact_model_terms(found[name].read_text(encoding='latin1'), model)
    _check_protected_model_definitions(found)
    found['r3_cmc.osdi'] = _contained(root/'ngspice', 'r3_cmc.osdi')
    found['LICENSE'] = _contained(root, 'LICENSE')
    return found


def compile_deck(supplies):
    """No independent topology or caller SPICE: include preserved DeviceIR."""
    if supplies != {'VCC': 1.4, 'VBIAS': 1.1}:
        raise ValueError('Frozen nominal external supplies required')
    lines = ['Current channel00 PA schematic diagnostic; not an extracted channel',
             '.temp 25', '.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200']
    lines += [f'.lib models/{name} {section}' for name, section in MODEL_SECTIONS.items()]
    lines += ['.include source/pa_ch_00.sp',
              'XPA RF_IN RF_OUT VCC VBIAS 0 SUBSTRATE pa_ch_00',
              'VCC VCC 0 DC 1.4', 'VBIAS VBIAS 0 DC 1.1',
              'VP0 SOURCE_IN 0 DC 0 AC 1', 'RP0 SOURCE_IN RF_IN 50',
              'VP1 SOURCE_OUT 0 DC 0 AC 0', 'RP1 SOURCE_OUT RF_OUT 50',
              '.control', 'pre_osdi models/r3_cmc.osdi',
              'set filetype=ascii', 'set numdgt=17', 'op', 'write op.raw all',
              'ac lin 1 60000000000 60000000000', 'write ac_0.raw all',
              'alter @vp0[acmag] = 0', 'alter @vp1[acmag] = 1',
              'ac lin 1 60000000000 60000000000', 'write ac_1.raw all',
              'quit', '.endc', '.end', '']
    return '\n'.join(lines)


def prepare(capsule_root, destination, *, model_root=MODEL_ROOT, executable=None):
    """Stage exact source/models and return a command; does not allocate/launch."""
    source = Path(capsule_root).resolve(strict=True)
    capsule, supplies, requirement = _capsule(source)
    models = _model_closure(model_root)
    exe = Path(executable).resolve(strict=True) if executable is not None else native_executable()
    if exe is None or not exe.is_file():
        raise FileNotFoundError('Configured existing ngspice executable required')
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Diagnostic staging requires a new directory')
    destination.mkdir(parents=True)
    snapshots = []
    for directory, entries in [('source', {n: source/n for n in CAPSULE_FILES}), ('models', models)]:
        (destination/directory).mkdir()
        for name, original in entries.items():
            relative = directory+'/'+name
            shutil.copyfile(original, destination/relative)
            snapshots.append({'path': relative, 'original': str(original.resolve())})
    (destination/'circuit.cir').write_text(compile_deck(supplies), encoding='utf-8', newline='\n')
    request = dict(schema=SCHEMA, generator_version=VERSION, scope='schematic_diagnostic',
        component_id='pa_ch_00', channel_id='ch_00', source_binding=deepcopy(capsule['source_binding']),
        geometry_artifact_id=capsule['geometry_artifact_id'], frequency_hz=FREQUENCY_HZ,
        temperature_c=TEMPERATURE_C, corner_sections=deepcopy(MODEL_SECTIONS),
        reference_ohm=[REFERENCE_OHM, REFERENCE_OHM],
        ordered_ports=[{'id':'RF_IN','positive':'RF_IN','negative':'0'},
                       {'id':'RF_OUT','positive':'RF_OUT','negative':'0'}],
        reference_planes='Unextracted schematic subcircuit terminals; no physical de-embedding',
        source_load='Independent 50 ohm Thevenin circuit fixtures; not array/phase loading',
        ac_phasor_convention='Unit RMS diagnostic excitations; linear small-signal normalization only',
        current_direction='Positive into DUT: negative voltage-source branch current',
        supplies=supplies, snapshots=snapshots, frozen_requirement=deepcopy(requirement),
        inherited_blockers=deepcopy(capsule['missing_members']),
        physical_qualified=False, extracted_channel_qualified=False, rf_requirement_evaluated=False,
        expected_outputs=list(OUTPUTS),
        command=[str(exe), '-n', '-b', '-o', 'native.log', 'circuit.cir'],
        cwd=str(destination), proposed_limits={'launches':1,'seconds':120,'memory_bytes':1024**3,'gpu_bytes':0},
        execution_authority='Parent engineering campaign required; this record grants none')
    development = _development_recipe(source)
    if development is not None:
        request['development_recipe'] = development
    yaml_io.write_yaml(destination/'request.yaml', request)
    validate_prepared(destination)
    return request


def validate_prepared(run_dir):
    """Direct source equality, no hashes; fail on changed originals or staging."""
    root = Path(run_dir).resolve(strict=True)
    request = yaml_io.read_yaml(root/'request.yaml')
    if request.get('schema') != SCHEMA or request.get('generator_version') != VERSION:
        raise ValueError('Unknown diagnostic preparation identity')
    capsule, supplies, requirement = _capsule(root/'source')
    if not same(request.get('development_recipe'), _development_recipe(root/'source')):
        raise ValueError('Prepared PA development recipe identity changed')
    if (not same(capsule['source_binding'], request['source_binding'])
            or request['geometry_artifact_id'] != capsule['geometry_artifact_id']
            or not same(requirement, request['frozen_requirement'])
            or not same(request['supplies'], supplies)
            or request['frequency_hz'] != FREQUENCY_HZ or request['temperature_c'] != TEMPERATURE_C
            or request['reference_ohm'] != [REFERENCE_OHM, REFERENCE_OHM]
            or request['scope'] != 'schematic_diagnostic'
            or any(request[k] is not False for k in ('physical_qualified','extracted_channel_qualified','rf_requirement_evaluated'))):
        raise ValueError('Diagnostic preparation scope/source changed')
    if (root/'circuit.cir').read_text(encoding='utf-8') != compile_deck(supplies):
        raise ValueError('Prepared diagnostic deck changed')
    if (request['cwd'] != str(root) or request['expected_outputs'] != list(OUTPUTS)
            or request['corner_sections'] != MODEL_SECTIONS
            or request['command'][1:] != ['-n','-b','-o','native.log','circuit.cir']
            or not Path(request['command'][0]).is_file()):
        raise ValueError('Prepared native command/model/output contract changed')
    paths = [row['path'] for row in request['snapshots']]
    if len(paths) != len(set(paths)) or not set('source/'+n for n in CAPSULE_FILES) <= set(paths):
        raise ValueError('Complete unique frozen source snapshots required')
    for row in request['snapshots']:
        if _contained(root, row['path']).read_bytes() != Path(row['original']).read_bytes():
            raise ValueError('Prepared input differs from its original: '+row['path'])
    # Includes may not be silently removed from the frozen closure.
    closure = _model_closure_staged(root)
    if set('models/'+n for n in closure) != {p for p in paths if p.startswith('models/')}:
        raise ValueError('Frozen model closure differs from included model files')
    return request


def _development_recipe(root):
    from . import amplifier_feedback_topology as feedback
    compiled=yaml_io.read_yaml(Path(root)/'whitebox.yaml')
    cell=next(c for c in compiled['components'] if c['component_id']=='pa_ch_00')
    variant=cell['source']['recipe_version'].split('.')[-1]
    if variant not in feedback.VARIANTS:return None
    return {'version':feedback.VERSION,'variant':variant,'temperature_c':25.,
        'comparison':'capacitor_device_omitted' if variant in feedback.OMITTED_VARIANTS else 'collector_base_ac_feedback',
        'physical_interconnect':'unconnected','physical_qualified':False,'model_domain_qualified':False}


def _model_closure_staged(root):
    # Reuse the same resolver without adding an alternate model representation.
    # It expects ngspice/ + LICENSE, so a small path adapter is unnecessary:
    # inspect every staged include against the already reviewed flat snapshot.
    names = set(MODEL_SECTIONS)
    todo = list(names)
    while todo:
        path = _contained(root/'models', todo.pop())
        for line in path.read_text(encoding='latin1').splitlines():
            parts = line.strip().split()
            if parts and (parts[0].lower() in ('.include','.inc') or (parts[0].lower()=='.lib' and len(parts)>=3)):
                name = parts[1].strip('"\'')
                _contained(root/'models',name)
                if name not in names:
                    names.add(name); todo.append(name)
    from .whitebox_sources import validate_compact_model_terms
    for name, model in (('sg13g2_hbt_mod.lib', 'npn13G2'),
                        ('capacitors_mod.lib', 'cap_cmim'), ('resistors_mod.lib', 'rhigh')):
        if name not in names:
            raise ValueError('Required compact ownership source absent from model closure: '+name)
        validate_compact_model_terms(_contained(root/'models', name).read_text(encoding='latin1'), model)
    _check_protected_model_definitions({name: _contained(root/'models', name) for name in names})
    return names | {'r3_cmc.osdi','LICENSE'}


def _scalar(raw, name, *, real=False):
    values = raw.get(name)
    if values is None or values.shape != (1,):
        raise ValueError('One complete native observation required: '+name)
    value = complex(values[0])
    if not math.isfinite(value.real) or not math.isfinite(value.imag) or (real and value.imag != 0):
        raise ValueError('Invalid native scalar: '+name)
    return value.real if real else value


def campaign_execution(run_dir):
    """Translate the existing bounded runner's saved receipt, never invent release.

    engineering_campaign.run_command records PROCESS_COMPLETED only after its
    owned-process context exits. Its loop first observes root exit AND zero
    active processes in the Windows job. Both that final observation and the
    post-context completion status are required here. This is local controller
    provenance, not authentication against a malicious local receipt writer.
    """
    root=Path(run_dir).resolve(strict=True)
    request=validate_prepared(root)
    receipt=yaml_io.read_yaml(root/'execution.yaml')
    tree=receipt.get('process_tree',{})
    if (receipt.get('schema')!='metahz.rfic-engineering-worker/1'
            or receipt.get('status')!='PROCESS_COMPLETED'
            or receipt.get('family')!='channel_rf'
            or receipt.get('authority_ref')!='received_campaign_authority'
            or not isinstance(receipt.get('ledger_receipt'),dict)
            or not receipt['ledger_receipt']
            or receipt.get('cwd')!=str(root)
            or not same(receipt.get('command'),request['command'])
            or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
            or tree.get('scope')!='windows_job_including_descendants'
            or type(tree.get('active_processes')) is not int or tree['active_processes']!=0
            or type(tree.get('total_processes')) is not int or tree['total_processes']<1
            or type(tree.get('root_exit_code')) is not int or tree['root_exit_code']!=0
            or type(tree.get('terminated_by_limit')) is not int or tree['terminated_by_limit']!=0
            or receipt.get('memory',{}).get('scope')!='windows_job_committed_memory_including_descendants'):
        raise ValueError('Actual completed campaign receipt with observed empty owned tree required')
    return {'status':'completed','exit_code':0,'process_release_verified':True,
        'release_evidence':deepcopy(tree),'native_receipt_file':'execution.yaml',
        'native_receipt':deepcopy(receipt),
        'mapping':'Observed zero active Windows-job processes and zero root exit; PROCESS_COMPLETED recorded after owner context exit'}


def _execution_authorization(root, execution):
    """Report this completed diagnostic's recorded scope, never mint admission.

    A generic parse receipt or historical incomplete ledger charge cannot
    establish this scope. Reading local receipts is provenance consistency,
    not authentication against a malicious local file writer.
    """
    unknown={'status':'NOT_ESTABLISHED','scope':'schematic_diagnostic_dispatch_only',
        'reason':'Exact retained campaign charge with operation, subject and execution policy is unavailable',
        'future_dispatch_authorized':False,'complete_channel_admission_established':False,
        'physical_qualified':False}
    if 'native_receipt' not in execution:return unknown
    retained=campaign_execution(root)
    if not same(execution,retained):raise ValueError('Execution wrapper differs from retained campaign receipt')
    receipt=retained['native_receipt'];charge=receipt['ledger_receipt'];resources=charge.get('resources')
    required=('schema','id','campaign_id','family','case','status','worker_completion_status','execution_policy')
    fields=('job_dir','command','operation','subject','authority_ref','scope_authority_ref')
    if (any(k not in charge for k in required) or not isinstance(resources,dict)
            or any(k not in resources for k in fields) or 'execution_policy' not in receipt):
        return unknown
    if (charge['schema']!='metahz.ado-native-execution/1'
            or any(not isinstance(charge[k],str) or not charge[k] for k in ('id','campaign_id','case'))
            or charge['family']!=receipt['family'] or charge['case']!=receipt.get('case')
            or charge['status']!='process_completed' or charge['worker_completion_status']!='stopped'
            or resources['job_dir']!=str(root) or not same(resources['command'],receipt['command'])
            or resources['operation']!='component_dc_ac' or resources['subject']!='rfic_component'
            or resources['authority_ref']!=receipt['authority_ref']
            or not isinstance(resources['scope_authority_ref'],str) or not resources['scope_authority_ref']
            or not same(charge['execution_policy'],receipt['execution_policy'])):
        raise ValueError('Diagnostic campaign charge identity, operation or scope differs')
    policy=charge['execution_policy'];deadline=policy.get('deadline') if isinstance(policy,dict) else None
    if (not isinstance(policy,dict) or not isinstance(policy.get('policy_id'),str) or not policy['policy_id']
            or not isinstance(policy.get('authority_ref'),str) or not policy['authority_ref']
            or not isinstance(deadline,dict)):
        raise ValueError('Recorded typed diagnostic execution policy required')
    if deadline=={'mode':'unbounded'}:
        valid=policy.get('timeout_seconds','absent') is None
    else:
        valid=(set(deadline)=={'mode','seconds'} and deadline['mode']=='finite'
            and type(deadline['seconds']) in (int,float) and math.isfinite(deadline['seconds']) and deadline['seconds']>0
            and type(policy.get('timeout_seconds')) in (int,float)
            and policy['timeout_seconds']==deadline['seconds'])
    if not valid:raise ValueError('Recorded diagnostic deadline and timeout disagree')
    return {'status':'RECORDED_DIAGNOSTIC_DISPATCH','scope':'schematic_diagnostic_dispatch_only',
        'campaign_id':charge['campaign_id'],'execution_id':charge['id'],
        'family':charge['family'],'case':charge['case'],'operation':resources['operation'],'subject':resources['subject'],
        'base_authority_ref':resources['authority_ref'],'scope_authority_ref':resources['scope_authority_ref'],
        'execution_policy':deepcopy(policy),'receipt_file':'execution.yaml',
        'source_binding_scope':'Exact prepared source snapshots, command and run directory revalidated',
        'future_dispatch_authorized':False,'complete_channel_admission_established':False,'physical_qualified':False,
        'limitations':['Historical local controller provenance, not authentication of arbitrary imported receipts',
            'No new authority, time/count allocation or user approval is created by readback']}


def parse(run_dir, *, execution):
    """Parse only completed parent-owned execution; never rank/qualify a channel.

    The controller must pass its actual bounded-process receipt. This local
    parser is not an authority boundary against a malicious receipt writer.
    """
    root = Path(run_dir).resolve(strict=True)
    request = validate_prepared(root)
    if (execution.get('status') != 'completed' or type(execution.get('exit_code')) is not int
            or execution['exit_code'] != 0 or execution.get('process_release_verified') is not True):
        raise ValueError('Completed zero-exit released native process receipt required')
    execution_authorization=_execution_authorization(root,execution)
    for name in OUTPUTS:
        _contained(root, name)
    log = (root/'native.log').read_text(encoding='utf-8', errors='replace')
    if re.search(r'(?im)^\s*(?:fatal|error)\b|timestep too small|singular matrix|no convergence|simulation interrupted', log):
        raise ValueError('Native log reports incomplete or failed numerical analysis')
    op = parse_raw(root/'op.raw')
    dc = {name: _scalar(op, name, real=True) for name in
          ('v(rf_in)','v(rf_out)','v(vcc)','v(vbias)','v(substrate)',
           'v(xpa.collector)','v(xpa.base)','v(xpa.emitter)','i(vcc)','i(vbias)')}
    for node, nominal in [('v(vcc)',1.4),('v(vbias)',1.1)]:
        if not math.isclose(dc[node], nominal, rel_tol=0, abs_tol=1e-10):
            raise ValueError('Native DC source does not match the frozen fixture')
    voltage = np.empty((1,2,2), dtype=complex)
    current = np.empty_like(voltage)
    for source in range(2):
        raw = parse_raw(root/f'ac_{source}.raw')
        if _scalar(raw,'frequency',real=True) != FREQUENCY_HZ:
            raise ValueError('Native AC frequency differs from the single frozen case')
        for port, node in enumerate(('rf_in','rf_out')):
            voltage[0,port,source] = _scalar(raw, f'v({node})')
            current[0,port,source] = -_scalar(raw, f'i(vp{port})')
            observed_source = _scalar(raw, 'v(source_in)' if port == 0 else 'v(source_out)')
            expected = complex(int(port == source))
            if abs(observed_source-expected) > 1e-10:
                raise ValueError('Native independent source basis changed')
            if abs(expected-voltage[0,port,source]-REFERENCE_OHM*current[0,port,source]) > 1e-8:
                raise ValueError('Native current direction/source resistance identity failed')
    network = measured_network(voltage,current,REFERENCE_OHM)
    matrix = network['S'][0]
    encode = lambda array: np.stack((array.real,array.imag),axis=-1).tolist()
    s21 = abs(matrix[1,0])
    result = dict(schema=SCHEMA, generator_version=VERSION, scope='schematic_diagnostic',
        source_binding=deepcopy(request['source_binding']), component_id='pa_ch_00',
        geometry_artifact_id=request['geometry_artifact_id'], execution=deepcopy(execution),
        native_outputs=list(OUTPUTS), numerical_completion='finite_op_and_two_independent_ac_cases',
        frequency_hz=[FREQUENCY_HZ], temperature_c=TEMPERATURE_C, reference_ohm=request['reference_ohm'],
        ordered_ports=request['ordered_ports'], reference_planes=request['reference_planes'],
        S_ri=encode(network['S']), voltage_ri=encode(voltage), current_into_dut_ri=encode(current),
        incident_condition=network['condition'].tolist(),
        power_identity_absolute_error_W=network['power_identity_absolute_error_W'],
        matched_transducer_gain_db=20*math.log10(s21) if s21 > 0 else None,
        zero_transmission=bool(s21 == 0), dc_observations=dc,
        dc_supplied_power_W=-(1.4*dc['i(vcc)']+1.1*dc['i(vbias)']),
        device_voltage_observations={'vbe_V':dc['v(xpa.base)']-dc['v(xpa.emitter)'],
                                     'vce_V':dc['v(xpa.collector)']-dc['v(xpa.emitter)']},
        device_current_stress='not_observed: supply current is not promoted to intrinsic device current',
        model_validity='unqualified: retained declared model-domain gaps remain',
        blockers=deepcopy(request['inherited_blockers']),
        blocker_scope='inherited_complete_channel_physical_requirements_not_schematic_dispatch',
        physical_allocation_blocker_meaning=('Future case-specific complete-channel physical analysis admission remains unestablished; '
            'this inherited item is not a renewed time/count budget or a request for user approval, '
            'and does not negate the separately recorded schematic diagnostic dispatch'),
        execution_authorization=execution_authorization,
        physical_qualified=False, extracted_channel_qualified=False,
        rf_requirement_evaluated=False, wp28_complete=False,
        limitations=['Single-frequency linearized schematic observation; no band or power sweep',
            'Phase component and actual parent source/load are absent from this diagnostic',
            'Unextracted lumped matching, choke, emitter and substrate fixtures remain',
            'External body resistor is source intent, not a verified physical substrate tie',
            'No thermal, current-stress, stability, process or RF performance qualification'])
    if request.get('development_recipe') is not None:
        result['development_recipe']=deepcopy(request['development_recipe'])
    return result
