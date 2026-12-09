"""Production-bound discrete RFIC proof preparation/import; never launches Lean.

Lean checks a mathematical model. Exhaustive Python conformance and exact source
snapshots bridge its finite domain to current production functions. This is not a
verified Python compiler, RTL equivalence, physical timing or RF qualification.
The trusted owned-worker receipt boundary is not hostile-filesystem authentication.
"""
from copy import deepcopy
from pathlib import Path
import ast
import json
import re

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import conventions
from . import protocol, register_spec

SCHEMA='metahz.rfic-control-formal-request/1'
VERSION='rfic-control-mapping-v1'
LEAN_VERSION='4.19.0'
THEOREMS=('channel_roundtrip','channel_bounds','channel_injective','payload_roundtrip',
          'payload_bounds','nonempty_channel_domain','nonempty_word_domain')
ALLOWED_AXIOMS={'propext','Classical.choice','Quot.sound'}
SOURCE_ROOT=Path(__file__).resolve().parents[1]
SOURCES=('rfdesign/conventions.py','rfdesign/beam.py','rfic_control/register_spec.py',
         'rfic_control/protocol.py','rfic_control/host.py','rfic_control/formal_bridge.py',
         'rfic_control/formal/ControlMapping.lean')
HARNESS='''
-- Independently frozen literal statements prevent a changed model from weakening the target.
example (i : Fin 16) : 4 * (i.val / 4) + i.val % 4 = i.val :=
  RFICControl.channel_roundtrip i
example (i : Fin 16) : i.val / 4 < 4 ∧ i.val % 4 < 4 :=
  RFICControl.channel_bounds i
example (r₁ c₁ r₂ c₂ : Nat) (h₁ : r₁ < 4) (h₂ : c₁ < 4) (h₃ : r₂ < 4) (h₄ : c₂ < 4)
    (h : 4 * r₁ + c₁ = 4 * r₂ + c₂) : r₁ = r₂ ∧ c₁ = c₂ :=
  RFICControl.channel_injective r₁ c₁ r₂ c₂ h₁ h₂ h₃ h₄ h
example (w : Fin 65536) : 256 * (w.val / 256) + w.val % 256 = w.val :=
  RFICControl.payload_roundtrip w
example (w : Fin 65536) : w.val / 256 < 256 ∧ w.val % 256 < 256 :=
  RFICControl.payload_bounds w
example : ∃ i : Fin 16, i.val = 0 := RFICControl.nonempty_channel_domain
example : ∃ w : Fin 65536, w.val = 0 := RFICControl.nonempty_word_domain
'''


def _text(path, maximum=1024**2):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>maximum:
        raise ValueError('Missing, linked or oversized formal input: '+str(path))
    return path.read_bytes().decode('utf-8')


def source_snapshot():
    return {name:_text(SOURCE_ROOT/name) for name in SOURCES}


def _called(text,name):
    return any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==name
               for n in ast.walk(ast.parse(text)))


def production_conformance():
    """Exhaustive finite bridge, explicitly software evidence, not a Lean proof."""
    errors=[];mapping=register_spec.channel_bit_map()
    if (conventions.ROWS,conventions.COLUMNS,conventions.CHANNEL_COUNT,register_spec.PHASE_BITS)!=(4,4,16,16):
        errors.append('PRODUCTION_DIMENSION_CHANGED')
    if len(mapping)!=16:errors.append('CHANNEL_MAP_SIZE_CHANGED')
    for i in range(16):
        expected=(i//4,i%4)
        if conventions.row_column(i)!=expected or conventions.channel_index(*expected)!=i:
            errors.append('CHANNEL_MAPPING_MISMATCH:'+str(i))
        if i<len(mapping):
            row=mapping[i]
            expected_row={'channel_id':f'ch_{i:02d}','index':i,'row':expected[0],'column':expected[1],
                'register_bit':i,'driver_outputs':{'SEL':f'phase_sel[{i}]','SEL_N':f'phase_sel_n[{i}]'},
                'phase_cell_terminal':f'ch_{i:02d}.phase.ctrl'}
            if row!=expected_row:errors.append('REGISTER_CHANNEL_BINDING_MISMATCH:'+str(i))
    if errors:return {'status':'FAIL','errors':errors,'channels_checked':16,'words_checked':0,'physical_qualified':False}
    for word in range(65536):
        bits=conventions.bits_from_word(word)
        frame=protocol.phase_word_request(word)
        if (len(frame)!=5 or frame[0]!=2 or frame[1]!=16
                or frame[2]!=word//256 or frame[3]!=word%256
                or frame[2]*256+frame[3]!=word
                or bits!=[(word//(2**i))%2 for i in range(16)]
                or conventions.word_from_bits(bits)!=word):
            return {'status':'FAIL','errors':['PHASE_PAYLOAD_OR_BIT_MAPPING_MISMATCH:'+str(word)],
                'channels_checked':16,'words_checked':word+1,'physical_qualified':False}
    source=source_snapshot()
    consumers={'rfdesign.beam.word_from_bits':_called(source['rfdesign/beam.py'],'word_from_bits'),
        'rfic_control.host.encode_request':_called(source['rfic_control/host.py'],'encode_request'),
        'register_spec.channel_bit_map':_called(source['rfic_control/register_spec.py'],'enumerate')}
    return {'status':'PASS' if all(consumers.values()) else 'MODEL_ONLY','errors':[],
        'channels_checked':16,'words_checked':65536,'consumer_bindings':consumers,
        'scope':'Exhaustive production/model correspondence; CRC, RTL, hardware timing and RF not proved',
        'physical_qualified':False}


def rendered_proof():
    source=_text(Path(__file__).parent/'formal/ControlMapping.lean')
    if re.search(r'\b(sorry|admit|axiom|unsafe|native_decide|run_tac|implemented_by|extern)\b',source):
        raise ValueError('Unadmitted proof declaration/evaluation escape')
    return source+'\n'+HARNESS+'\n'+'\n'.join(
        f'#check RFICControl.{name}\n#print axioms RFICControl.{name}' for name in THEOREMS)+'\n'


def prepare(destination, *, lean_executable, installation_record):
    """Freeze exact current source/model and checker inputs; run nothing."""
    root=Path(destination).resolve();exe=Path(lean_executable).resolve(strict=True)
    installation=json.loads(_text(installation_record))
    if (installation.get('version')!=LEAN_VERSION or installation.get('status')!='extracted_version_check_pending'
            or installation.get('source_url')!='https://github.com/leanprover/lean4/releases/download/v4.19.0/lean-4.19.0-windows.zip'
            or Path(installation['lean']).resolve()!=exe):
        raise ValueError('Official pinned isolated tool installation record required')
    if root.exists():raise ValueError('Fresh proof preparation directory required')
    source=source_snapshot();bridge=production_conformance()
    if bridge['status']!='PASS':raise ValueError('Production bridge not applicable: '+str(bridge))
    proof=rendered_proof();root.mkdir(parents=True)
    (root/'ControlMapping.lean').write_bytes(proof.encode('utf-8'))
    (root/'lean-toolchain').write_text('leanprover/lean4:v4.19.0\n',encoding='utf-8')
    request={'schema':SCHEMA,'version':VERSION,'id':root.name,'scope':'discrete_control_mapping_only',
        'source_snapshot':source,'lean_source':proof,'lean_version':LEAN_VERSION,'installation':installation,
        'theorems':list(THEOREMS),'allowed_axioms':sorted(ALLOWED_AXIOMS),'bridge':bridge,
        'command':[str(exe),'-o',str(root/'ControlMapping.olean'),str(root/'ControlMapping.lean')],
        'cwd':str(root),'physical_qualified':False,'rf_qualified':False,'status':'PREPARED_NOT_CHECKED'}
    yaml_io.write_yaml(root/'proof-request.yaml',request,max_bytes=2*1024**2)
    return request


def applicability(request):
    if request.get('schema')!=SCHEMA or request.get('version')!=VERSION:raise ValueError('Unknown proof request')
    current=source_snapshot()
    changed=[name for name in SOURCES if request.get('source_snapshot',{}).get(name)!=current[name]]
    if changed:return {'status':'STALE','changed_sources':changed,'physical_qualified':False}
    if (request.get('lean_source')!=rendered_proof() or request.get('theorems')!=list(THEOREMS)
            or request.get('allowed_axioms')!=sorted(ALLOWED_AXIOMS) or request.get('lean_version')!=LEAN_VERSION):
        return {'status':'STALE','changed_sources':['formal_statement_or_assumptions'],'physical_qualified':False}
    bridge=production_conformance()
    return {'status':'APPLICABLE' if bridge['status']=='PASS' else bridge['status'],
        'bridge':bridge,'physical_qualified':False}


def audit_axioms(stdout):
    if not isinstance(stdout,str) or len(stdout)>1024**2:raise ValueError('Bounded checker output required')
    result={}
    for name in THEOREMS:
        qualified='RFICControl.'+name
        pattern=r"['`]?"+re.escape(qualified)+r"['`]? (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)"
        matches=list(re.finditer(pattern,stdout,re.DOTALL))
        if len(matches)!=1:raise ValueError('Exactly one transitive axiom report required: '+qualified)
        axioms=[] if matches[0].group(1) is None else [s.strip() for s in matches[0].group(1).split(',') if s.strip()]
        if not set(axioms)<=ALLOWED_AXIOMS:raise ValueError('Unadmitted transitive axiom: '+qualified)
        result[qualified]=axioms
    if re.search(r'\b(sorryAx|native_decide)\b|error:',stdout):raise ValueError('Unadmitted checker diagnostic')
    return result


def prepare_mutation_cases(proof_job, destination):
    """Prepare negative checker inputs, never admissible positive proof requests."""
    source=Path(proof_job).resolve(strict=True);root=Path(destination).resolve()
    request=yaml_io.read_yaml(source/'proof-request.yaml',max_bytes=2*1024**2)
    if applicability(request)['status']!='APPLICABLE':raise ValueError('Mutation baseline must be current')
    if root.exists():raise ValueError('Fresh mutation output required')
    proof=request['lean_source'];body='  unfold channelIndex rowOf columnOf\n  omega'
    if proof.count(body)!=1:raise ValueError('Reviewed mutation site changed')
    cases={
        'sorry':(proof.replace(body,'  sorry'),'transitive_axiom_rejected'),
        'custom_axiom':(proof.replace('namespace RFICControl','namespace RFICControl\naxiom assumed_goal : False',1)
                       .replace(body,'  exact assumed_goal.elim'),'transitive_axiom_rejected'),
        'wrong_index_stride':(proof.replace('Nat := 4 * row + column','Nat := 5 * row + column',1),
                              'checker_rejects_false_mapping')}
    root.mkdir(parents=True);records=[]
    for name,(text,expected) in cases.items():
        case=root/name;case.mkdir();path=case/'ControlMapping.lean';path.write_text(text,encoding='utf-8',newline='\n')
        records.append({'id':name,'cwd':str(case),'command':[request['command'][0],'-o',str(case/'ControlMapping.olean'),str(path)],
            'expected':expected,'positive_claim_admission':False,'physical_qualified':False})
    result={'schema':'metahz.rfic-control-proof-mutations/1','baseline':str(source),
        'status':'PREPARED_NOT_CHECKED','cases':records,'physical_qualified':False}
    yaml_io.write_yaml(root/'mutations.yaml',result)
    return result


def _owned_receipt(root,command,family):
    receipt=yaml_io.read_yaml(root/'execution.yaml',max_bytes=2*1024**2)
    tree=receipt.get('process_tree',{});charge=receipt.get('ledger_receipt',{})
    if (receipt.get('status')!='PROCESS_COMPLETED' or type(receipt.get('exit_code')) is not int
            or receipt['exit_code']!=0 or receipt.get('command')!=command or receipt.get('cwd')!=str(root)
            or receipt.get('family')!=family or charge.get('worker_completion_status')!='stopped'
            or tree.get('scope')!='windows_job_including_descendants'
            or type(tree.get('active_processes')) is not int or tree['active_processes']!=0
            or charge.get('resources',{}).get('job_dir')!=str(root)
            or charge.get('resources',{}).get('command')!=command):
        raise ValueError('Exact successful owned checker/tool receipt required')
    return receipt


def collect(root, *, version_job):
    root=Path(root).resolve(strict=True);version=Path(version_job).resolve(strict=True)
    request=yaml_io.read_yaml(root/'proof-request.yaml',max_bytes=2*1024**2)
    applicability_result=applicability(request)
    if applicability_result['status']!='APPLICABLE':raise ValueError('Proof source/implementation no longer applicable')
    if _text(root/'ControlMapping.lean')!=request['lean_source']:raise ValueError('Frozen checker source changed')
    expected=[request['installation']['lean'],'-o',str(root/'ControlMapping.olean'),str(root/'ControlMapping.lean')]
    if request['command']!=expected or request['cwd']!=str(root):raise ValueError('Frozen checker command changed')
    tool_receipt=_owned_receipt(version,[expected[0],'--version'],'formal')
    version_text=_text(version/'stdout.log')
    if not re.search(r'\bLean \(version 4\.19\.0(?:,|\))',version_text):raise ValueError('Actual pinned Lean version differs')
    execution=_owned_receipt(root,expected,'formal');stdout=_text(root/'stdout.log')
    axioms=audit_axioms(stdout)
    output=root/'ControlMapping.olean'
    if output.is_symlink() or not output.is_file() or not 0<output.stat().st_size<16*1024**2:
        raise ValueError('Checked declaration library absent or oversized')
    return {'schema':'metahz.rfic-control-formal-result/1','status':'CHECKED_APPLICABLE',
        'scope':'discrete_control_mapping_only','formal_model_checked':True,'production_bridge':applicability_result,
        'axioms':axioms,'tool_version_output':version_text,'checker_receipt':str(root/'execution.yaml'),
        'tool_receipt':str(version/'execution.yaml'),'execution_id':execution['ledger_receipt']['id'],
        'proof_source':str(root/'ControlMapping.lean'),'checked_library':str(output),
        'physical_qualified':False,'rf_qualified':False,'rtl_equivalence_proved':False,
        'limitations':['Python correspondence is exhaustive finite software checking, not a verified language compiler.',
            'CRC correctness, live transport, atomic latch behavior, RTL timing and all analog/EM behavior are outside this theorem.',
            'Checker executable, bundled Lean libraries, kernel and exact source binding are trusted; local records are not malicious-writer authentication.']}


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--out',required=True,type=Path)
    prep.add_argument('--lean',required=True,type=Path);prep.add_argument('--installation',required=True,type=Path)
    read=sub.add_parser('collect');read.add_argument('--job',required=True,type=Path)
    read.add_argument('--version-job',required=True,type=Path);read.add_argument('--out',required=True,type=Path)
    mutations=sub.add_parser('prepare-mutations');mutations.add_argument('--job',required=True,type=Path)
    mutations.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(argv)
    if args.action=='prepare':result=prepare(args.out,lean_executable=args.lean,installation_record=args.installation)
    elif args.action=='collect':
        result=collect(args.job,version_job=args.version_job);yaml_io.write_yaml(args.out,result,max_bytes=2*1024**2)
    else:result=prepare_mutation_cases(args.job,args.out)
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_snapshot','lean_source','installation')},indent=2,allow_nan=False))


if __name__=='__main__':main()
