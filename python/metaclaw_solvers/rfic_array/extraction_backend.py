"""Bounded actual IHP Ruby deck invocation, separate from RF and qualification.

The unchanged recognition rules run on staged GDS. A read-only export hook
captures the native graph before the deck's RF alias mapping. Intended circuit
bytes are retained for independent comparison, never supplied as observations.
"""
from copy import deepcopy
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from metaclaw_core import owned_process,yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from . import extraction_profile as profiles

RAW_SCHEMA='metahz.rfic-native-device-extraction/2'
PLAN_SCHEMA='metahz.rfic-device-extraction-plan/1'
IDENTITY_FIELDS=('request_id','attempt_id','nonce','profile_id','source_revision_id',
                 'geometry_artifact_id','component_id','top_cell','dbu_um')
OUTPUTS=('raw-extraction.json','raw-netlist.txt','extracted.cir','result.l2n','native.log')
OUTPUT_LIMIT_BYTES=64*1024**2  # Existing collect() per-artifact limit.
STREAM_LIMIT_BYTES=64*1024**2  # Existing engineering stdout+stderr limit.
RECEIPT_RESERVE_BYTES=32*1024**2  # Existing collected.yaml envelope.


def _timestamp():return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def _storage_observation(root):
    """Fresh output-volume admission, not a time or solver-progress condition."""
    native=Path(root)/'native'
    sizes={name:(native/name).stat().st_size if (native/name).is_file() else 0
           for name in (*OUTPUTS,'stdout.log','stderr.log')}
    free=shutil.disk_usage(native).free
    streams=sizes['stdout.log']+sizes['stderr.log']
    remaining=sum(max(0,OUTPUT_LIMIT_BYTES-sizes[name]) for name in OUTPUTS)
    required=remaining+max(0,STREAM_LIMIT_BYTES-streams)+RECEIPT_RESERVE_BYTES
    violations=[]
    for name in OUTPUTS:
        if sizes[name]>OUTPUT_LIMIT_BYTES:violations.append('OUTPUT_SIZE_LIMIT:'+name)
    if streams>STREAM_LIMIT_BYTES:violations.append('STDOUT_STDERR_SIZE_LIMIT')
    if free<required:violations.append('INSUFFICIENT_OUTPUT_VOLUME_FREE_SPACE')
    return {'scope':'native output volume; remaining admitted output envelopes plus receipt reserve',
        'output_sizes_bytes':sizes,'free_disk_bytes':free,'required_free_bytes':required,
        'per_output_limit_bytes':OUTPUT_LIMIT_BYTES,'combined_stream_limit_bytes':STREAM_LIMIT_BYTES,
        'receipt_reserve_bytes':RECEIPT_RESERVE_BYTES,'violations':violations}


def _require_storage(observation):
    if observation['violations']:
        raise RuntimeError('Native output storage protection: '+', '.join(observation['violations']))


def _command(profile,request,native):
    options={**profile['strict_options'],'input':str(native/'input.gds'),'topcell':request['top_cell'],
        'report':str(native/'result.l2n'),'log':str(native/'native.log'),
        'target_netlist':str(native/'extracted.cir'),'raw_json':str(native/'raw-extraction.json'),
        'raw_circuit':str(native/'raw-netlist.txt')}
    argv=[profile['executable'],'-b','-r',str(native/'deck/metaclaw_observed.lvs')]
    for key,value in options.items():argv+=['-rd',key+'='+value]
    return argv


def _read_json(path):
    def pairs(rows):
        result={}
        for key,value in rows:
            if key in result:raise ValueError('Duplicate raw extraction key')
            result[key]=value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=pairs,
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite raw value')))


def _legacy_export_hook(request,profile):
    """Ruby uses concrete native objects, never intended device lists or nets."""
    identity={key:request[key] for key in IDENTITY_FIELDS}
    # JSON literals are passed through JSON.parse, not interpreted as Ruby code.
    def literal(value):
        # Ruby double-quoted strings interpolate #{...}; JSON escaping alone
        # is not Ruby quoting. Single-quoted Ruby preserves untrusted names.
        encoded=json.dumps(value,separators=(',',':'),ensure_ascii=True)
        return "'"+encoded.replace('\\','\\\\').replace("'","\\'")+"'"
    payload=literal(identity)
    families=literal(profile['families'])
    return '''require 'json'
native_application_version = RBA::Application.instance.version
raise "Engine version differs from profile: #{native_application_version}" unless native_application_version == 'KLayout 0.30.5'
native_version = native_application_version.delete_prefix('KLayout ')
puts "MetaClaw native application version: #{native_application_version}"
raw_identity = JSON.parse(%s)
family_rules = JSON.parse(%s)
raise 'Native DBU differs from request' unless dbu == raw_identity['dbu_um']
raw_netlist = netlist
raw_devices = []; raw_nets = []; raw_circuits = []; raw_diagnostics = []
ci = 0
raw_netlist.each_circuit do |circuit|
  circuit_id = "c#{ci}"
  raw_circuits << {'id'=>circuit_id,'name'=>circuit.name,'cell_index'=>circuit.cell_index}
  circuit.each_net do |net|
    raw_nets << {'id'=>"#{circuit_id}.n#{net.cluster_id}",'name'=>net.name,'circuit_id'=>circuit_id}
  end
  circuit.each_device do |device|
    klass = device.device_class
    family = klass.name
    rules = family_rules[family]
    parameters = klass.parameter_definitions.map do |parameter|
      unit = rules && rules['parameter_units'][parameter.name]
      unless unit
        raw_diagnostics << {'code'=>'UNMAPPED_PARAMETER_UNIT','device_id'=>"#{circuit_id}.d#{device.id}",'parameter'=>parameter.name}
      end
      {'name'=>parameter.name,'value'=>device.parameter(parameter.id),'unit'=>unit || 'unknown',
       'unit_authority'=>unit ? rules['authority'] : nil}
    end
    terminals = klass.terminal_definitions.map do |terminal|
      net = device.net_for_terminal(terminal.id)
      {'role'=>terminal.name,'net_id'=>net.nil? ? nil : "#{circuit_id}.n#{net.cluster_id}"}
    end
    raw_diagnostics << {'code'=>'UNMAPPED_DEVICE_FAMILY','family'=>family} unless rules
    raw_devices << {'id'=>"#{circuit_id}.d#{device.id}",'family'=>family,
      'name'=>device.expanded_name,'terminals'=>terminals,'parameters'=>parameters,
      'raw_locator'=>{'circuit_id'=>circuit_id,'circuit_name'=>circuit.name,'device_id'=>device.id,
        'source_name'=>device.name,'transform'=>device.trans.to_s,'geometry_support'=>'unavailable_in_this_exporter'}}
  end
  ci += 1
end
raw_diagnostics << {'code'=>'REGION_LOCATORS_UNAVAILABLE','detail'=>'Raw device/net object locators retained; instance semiconductor/tap region association is not exported or qualified'}
raw_result = raw_identity.merge({'schema'=>'metahz.rfic-native-device-extraction/1',
  'producer'=>{'engine'=>'KLayout','version'=>native_version,'scope'=>'actual_geometry_derived_native_graph'},
  'devices'=>raw_devices,'nets'=>raw_nets,'circuits'=>raw_circuits,'regions'=>[],
  'reduction_map'=>[],'diagnostics'=>raw_diagnostics,'recognition_status'=>'completed',
  'comparison_status'=>'not_run','process_rule_status'=>'not_run',
  'raw_boundary'=>'before official RF MOS alias mapping and option reductions'})
File.write($raw_json, JSON.generate(raw_result))
File.write($raw_circuit, raw_netlist.to_s)
''' % (payload,families)


def _export_hook(request,profile):
    hook=_legacy_export_hook(request,profile)
    if profile['schema']==profiles.LEGACY_SCHEMA:return hook
    from . import extraction_instrumentation as instrument
    from metaclaw_core.rfdesign.extraction_modes import build_requested
    if request.get('native_policy')!=build_requested(profile):
        raise ValueError('Request native mode policy differs from profile')
    if request.get('native_layer_declarations')!=profile['layer_declarations']:
        raise ValueError('Request semantic layer declarations differ from profile')
    hook=hook.replace('raw_netlist = netlist','raw_netlist = netlist\n'+instrument.setup(request,profile))
    hook=hook.replace('  circuit_id = "c#{ci}"','  raise "Native circuit limit exceeded" if ci >= 256\n  circuit_id = "c#{ci}"')
    hook=hook.replace('    klass = device.device_class','    raise "Native device limit exceeded" if raw_devices.size >= 10000\n    klass = device.device_class')
    needle="      {'role'=>terminal.name,'net_id'=>net.nil? ? nil : \"#{circuit_id}.n#{net.cluster_id}\"}"
    hook=hook.replace(needle,instrument.TERMINAL_QUERY+'\n'+needle)
    hook=hook.replace("'metahz.rfic-native-device-extraction/1'",repr(RAW_SCHEMA))
    hook=hook.replace("'regions'=>[]", "'regions'=>raw_regions")
    hook=hook.replace("  'reduction_map'=>[]",instrument.RESULT_FIELDS+"  'reduction_map'=>[]")
    hook=hook.replace("raw_diagnostics << {'code'=>'REGION_LOCATORS_UNAVAILABLE','detail'=>'Raw device/net object locators retained; instance semiconductor/tap region association is not exported or qualified'}", "raw_diagnostics << {'code'=>'NATIVE_DOMAIN_IDENTITY_UNAVAILABLE','detail'=>'Terminal support queries do not establish semiconductor domain identity or body access'}")
    return hook


def _instrument_deck(original, profile=None):
    marker='# RF MOS model mapping'
    if original.count(marker)!=1:raise ValueError('Raw observation hook boundary changed')
    if profile is not None and profile['schema'] == profiles.SCHEMA:
        from .extraction_instrumentation import name_source_layers
        boundary='# %include rule_decks/devices_connections.lvs'
        if original.count(boundary)!=1:raise ValueError('Native layer naming boundary changed')
        original=original.replace(boundary,name_source_layers(profile)+'\n'+boundary)
    # IHP's report_lvs is inert under NET_ONLY. Save a LayoutToNetlist database,
    # after official alias/options processing, without manufacturing comparison.
    return original.replace(marker,'# %include metaclaw_raw_export.lvs\n\n'+marker)+'''\n
# MetaClaw extraction-only persistence; comparison remains NOT_REQUESTED.
raise 'Extraction database requires current-layout NET_ONLY mode' unless NET_ONLY && !LAYOUT_NETLIST
report_netlist($report)
'''


def prepare(request,job_dir,*,profile):
    """Consume the caller's frozen relative inputs; stage without any launch."""
    profile=profiles.validate_profile(profile);root=Path(job_dir).resolve()
    from .extraction_request import validate_staged
    validate_staged(request,root)
    if not root.is_dir():raise FileNotFoundError('Prepared request directory absent')
    if request.get('schema')!='metahz.rfic-device-extraction-request/1':raise ValueError('Unknown extraction request')
    if request.get('profile_id')!=profile['profile_id']:raise ValueError('Request/profile identity differs')
    for key in IDENTITY_FIELDS:
        if key not in request:raise ValueError('Missing request identity '+key)
    if not isinstance(request['required_families'],list) or not request['required_families'] or not set(request['required_families'])<=set(profile['families']):
        raise ValueError('Required extraction family unavailable')
    if request.get('checks')!=['device_recognition','net_extraction']:
        raise ValueError('This profile performs strict recognition/net extraction only')
    if request.get('expected_outputs')!=['native/'+name for name in OUTPUTS]:
        raise ValueError('Request/backend expected output contracts differ')
    frozen=yaml_io.read_yaml(root/'request.yaml')
    if frozen!=request:raise ValueError('Caller request differs from frozen request')
    inputs={}
    for key in ('layout','intended'):
        path=profiles.contained(root,request['inputs'][key]['path'])
        if not path.is_file() or path.stat().st_size==0:raise FileNotFoundError('Missing prepared '+key)
        inputs[key]=path
    native=root/'native';native.mkdir(exist_ok=False)
    deck=native/'deck';shutil.copytree(Path(profile['profile_root'])/'deck',deck)
    for key,path in inputs.items():
        name='input.gds' if key=='layout' else 'reference.cir'
        shutil.copyfile(path,native/name)
        if path.read_bytes()!=(native/name).read_bytes():raise ValueError('Input staging changed bytes')
    hook=_export_hook(request,profile)
    (deck/'metaclaw_raw_export.lvs').write_text(hook,encoding='utf-8')
    original=(deck/profile['entry']).read_text(encoding='utf-8')
    instrumented=_instrument_deck(original,profile)
    (deck/'metaclaw_observed.lvs').write_text(instrumented,encoding='utf-8')
    argv=_command(profile,request,native)
    plan={'schema':PLAN_SCHEMA,'job_dir':str(root),'request':deepcopy(request),'profile':profile,
        'command':argv,'outputs':['native/'+name for name in OUTPUTS],
        'observation_hook':'Before official RF MOS model mapping; inserts read-only native export only',
        'status':'PREPARED','execution_permitted':False}
    yaml_io.write_yaml(root/'extraction-plan.yaml',plan)
    return plan


def _validate_staging(plan):
    root=Path(plan['job_dir']).resolve();request=plan['request'];profile=profiles.validate_profile(plan['profile'])
    from .extraction_request import validate_staged
    validate_staged(request,root)
    if plan.get('schema')!=PLAN_SCHEMA or yaml_io.read_yaml(root/'request.yaml')!=request:
        raise ValueError('Frozen extraction request changed')
    if request.get('expected_outputs')!=['native/'+name for name in OUTPUTS]:
        raise ValueError('Request/backend expected output contracts differ')
    if yaml_io.read_yaml(root/'extraction-plan.yaml')!=plan:raise ValueError('Prepared command plan changed')
    if plan['command']!=_command(profile,request,root/'native') or plan['outputs']!=['native/'+name for name in OUTPUTS]:
        raise ValueError('Prepared command/output policy weakened')
    for key,name in [('layout','input.gds'),('intended','reference.cir')]:
        if profiles.contained(root,request['inputs'][key]['path']).read_bytes()!=(root/'native'/name).read_bytes():
            raise ValueError('Prepared native '+key+' differs from frozen input')
    for row in profile['files']:
        if profiles.contained(root/'native/deck',row['path']).read_bytes()!=profiles.contained(Path(profile['profile_root'])/'deck',row['path']).read_bytes():
            raise ValueError('Staged deck dependency changed')
    original=(root/'native/deck'/profile['entry']).read_text(encoding='utf-8')
    expected=_instrument_deck(original,profile)
    if (root/'native/deck/metaclaw_observed.lvs').read_text(encoding='utf-8')!=expected or (root/'native/deck/metaclaw_raw_export.lvs').read_text(encoding='utf-8')!=_export_hook(request,profile):
        raise ValueError('Native observation wrapper changed')
    return root


def collect(plan,*,exit_code,cancelled=False):
    """Output completeness only; semantic specimen qualification is downstream."""
    if cancelled:raise ValueError('Cancelled/late extraction cannot be collected as complete')
    if type(exit_code) is not int or exit_code!=0:raise RuntimeError('Native extraction process failed')
    root=_validate_staging(plan)
    for relative in plan['outputs']:
        path=profiles.contained(root,relative)
        if not path.is_file() or not 0<path.stat().st_size<=OUTPUT_LIMIT_BYTES:
            raise ValueError('Missing, empty or oversized native output: '+relative)
    result=_read_json(root/'native/raw-extraction.json')
    expected_schema=RAW_SCHEMA if plan['profile']['schema']==profiles.SCHEMA else 'metahz.rfic-native-device-extraction/1'
    if result.get('schema')!=expected_schema or any(result.get(k)!=plan['request'][k] for k in IDENTITY_FIELDS):
        raise ValueError('Native output request identity differs')
    if result.get('producer')!={'engine':'KLayout','version':'0.30.5','scope':'actual_geometry_derived_native_graph'}:
        raise ValueError('Unknown native extraction producer')
    return {'schema':'metahz.rfic-extraction-collected/1','execution_outcome':'completed',
        'recognition_outcome':result.get('recognition_status'),'comparison_outcome':'not_run',
        'process_rule_outcome':'not_run','physical_qualified':False,
        'raw_artifacts':[{'path':name,'role':'native_raw_output'} for name in plan['outputs']],
        'raw_result':result,'request_id':plan['request']['request_id'],'attempt_id':plan['request']['attempt_id']}


def run_prepared(plan,*,authorization,cancelled=lambda:False):
    """Require an existing applicable allocation; reserve before owned launch.

    authorization is captured by the trusted controller, not model-provided
    request data: ledger_root,family,timeout_seconds,memory_bytes,authority_ref.
    This function never creates a CampaignLedger allocation or renews RF time.
    """
    keys={'ledger_root','family','timeout_seconds','memory_bytes','authority_ref'}
    if not isinstance(authorization,dict) or set(authorization)!=keys or not authorization['authority_ref']:
        raise ValueError('Explicit static extraction operation authority required')
    if authorization['family']!='static_device_extraction':raise ValueError('Extraction cannot borrow another operation family')
    seconds=authorization['timeout_seconds'];memory=authorization['memory_bytes']
    if (seconds is not None and (type(seconds) is not int or seconds<=0)) or type(memory) is not int or not 0<memory<=8*1024**3:
        raise ValueError('Positive requested extraction time and finite memory required')
    root=_validate_staging(plan)
    ledger_root=Path(authorization['ledger_root']).resolve()
    # CampaignLedger constructor must not materialize a new allocation here.
    if not (ledger_root/'ado.sqlite3').is_file():raise FileNotFoundError('Applicable existing extraction allocation absent')
    ledger=CampaignLedger(ledger_root)
    from .extraction_admission import validate_authority
    admission = validate_authority(ledger,authorization,plan)
    from . import engineering_campaign
    campaign = engineering_campaign.is_engineering_authority(ledger, authorization['authority_ref'])
    if not campaign and (seconds is None or seconds>600):raise ValueError('Legacy bounded extraction time required or exceeded')
    resolved = engineering_campaign.resolve_execution(ledger,authority_ref=authorization['authority_ref'],
        family=authorization['family'],requested_timeout_seconds=seconds) if campaign else {
            'policy_id':None,'deadline':{'mode':'finite','seconds':seconds},
            'timeout_seconds':seconds,'requested_timeout_seconds':seconds}
    _execution_seconds(resolved,requested_seconds=seconds)
    if memory>ledger.allocation['ram_bytes']:raise ValueError('Extraction memory exceeds allocation')
    storage_admission=_storage_observation(root);_require_storage(storage_admission)
    marker=root/'execution-started.yaml'
    # Atomic claim prevents a duplicate caller or crash restart spending again.
    with marker.open('x',encoding='utf-8') as handle:handle.write(json.dumps({'started_at':_timestamp(),'attempt_id':plan['request']['attempt_id']}))
    receipt={**{k:plan['request'][k] for k in IDENTITY_FIELDS},
        'source_binding':deepcopy(plan['request']['source_binding']),
        'producer':'klayout_official_ihp','started_at':_timestamp(),'command':plan['command'],'authority':deepcopy(authorization),
        'operation':'static_device_extraction','native_rf_launches':0,'status':'ADMITTED',
        'execution_policy':deepcopy(resolved),'storage_admission':storage_admission}
    outcome=None;charge=None
    try:
        if cancelled():raise InterruptedError('Extraction cancelled before reservation')
        resource_record={'native_launches':1,'operation':'static_device_extraction','memory_bytes':memory,
                         'job_dir':str(root),'command':list(plan['command'])}
        scope=engineering_campaign.run(ledger,authority_ref=authorization['authority_ref'],
            family=authorization['family'],case=plan['request']['attempt_id'],engine=profiles.ENGINE_VERSION,
            timeout_seconds=seconds,memory_bytes=memory,operation='static_device_extraction',
            subject=admission['subject'],
            resources=resource_record,plan=plan) if campaign else ledger.run(
                family=authorization['family'],case=plan['request']['attempt_id'],engine=profiles.ENGINE_VERSION,
                timeout_seconds=seconds,resources=resource_record,serialize_family=True)
        with scope as charge:
            if campaign:
                memory=charge['resources']['memory_bytes']
                applied=charge.get('execution_policy')
                if applied!=resolved:raise ValueError('Reserved execution policy differs from resolved admission')
                effective_seconds=_execution_seconds(applied,requested_seconds=seconds)
                if charge.get('timeout_seconds')!=effective_seconds:
                    raise ValueError('Reserved native timeout differs from explicit execution policy')
                receipt['execution_policy']=deepcopy(applied)
            else:
                # Current ledgers emit an explicit finite policy. Retain support
                # for older bounded ledger receipts, never for engineering jobs.
                applied=charge.get('execution_policy',resolved)
                effective_seconds=_execution_seconds(applied,requested_seconds=seconds)
                if effective_seconds!=seconds:
                    raise ValueError('Legacy fixture authority cannot remove its approved deadline')
                receipt['execution_policy']=deepcopy(applied)
            receipt['execution_id']=charge['id'];receipt['status']='RUNNING';start=time.monotonic()
            env={k:v for k,v in os.environ.items() if k.upper() in ('SYSTEMROOT','WINDIR','TEMP','TMP','PATH')}
            env['KLAYOUT_HOME']=str(root/'native/isolated-home');Path(env['KLAYOUT_HOME']).mkdir()
            with (root/'native/stdout.log').open('wb') as stdout,(root/'native/stderr.log').open('wb') as stderr:
                # A constructor or __enter__ exception is not proof that an
                # already-created owned process tree has stopped.
                charge['worker_completion_status']='unknown'
                with owned_process.popen(plan['command'],cwd=root/'native',env=env,stdout=stdout,stderr=stderr,max_memory_bytes=memory) as process:
                    receipt['native_pid']=process.pid
                    try:
                        while True:
                            root_exit=process.poll()
                            tree=process.tree_status()
                            receipt['process_tree']=tree
                            if tree['terminated_by_limit']:raise RuntimeError('Owned native process tree exceeded resource limit')
                            if cancelled():raise InterruptedError('Extraction cancelled; owned process tree terminated')
                            receipt['storage_observation']=_storage_observation(root)
                            _require_storage(receipt['storage_observation'])
                            if effective_seconds is not None and time.monotonic()-start>effective_seconds:
                                raise TimeoutError('Extraction deadline reached')
                            if root_exit is not None and tree['active_processes']==0:
                                charge['worker_completion_status']='stopped'
                                break
                            time.sleep(.05)
                        receipt['exit_code']=process.returncode
                        if campaign:
                            receipt['owned_stop']=engineering_campaign.persist_owned_stop(
                                process,charge,job_dir=root,command=plan['command'])
                    except BaseException:
                        receipt['cleanup_observation']=engineering_campaign.stop_owned_process(process,charge)
                        if campaign and receipt['cleanup_observation'].get('state')=='stopped':
                            receipt['owned_stop']=engineering_campaign.persist_owned_stop(
                                process,charge,job_dir=root,command=plan['command'])
                        raise
                    finally:receipt['memory']=process.resource_usage()
            outcome=collect(plan,exit_code=receipt['exit_code'],cancelled=cancelled())
            receipt['status']='COLLECTED';receipt['process_release']='owned context closed'
        receipt['ledger_receipt']=deepcopy(charge)
        yaml_io.write_yaml(root/'collected.yaml',outcome,max_bytes=32*1024**2)
        return outcome
    except BaseException as exc:
        receipt['status']='CANCELLED' if isinstance(exc,InterruptedError) else 'TIMED_OUT' if isinstance(exc,TimeoutError) else 'FAILED'
        receipt['error']={'type':type(exc).__name__,'message':str(exc)}
        raise
    finally:
        if charge is not None:receipt['ledger_receipt']=deepcopy(charge)
        receipt['finished_at']=_timestamp()
        yaml_io.write_yaml(root/'execution.yaml',receipt)


def _execution_seconds(policy,*,requested_seconds):
    """Validate explicit finite/disabled deadline; None alone grants nothing."""
    if (not isinstance(policy,dict) or 'requested_timeout_seconds' not in policy
            or policy['requested_timeout_seconds']!=requested_seconds
            or (requested_seconds is not None and type(policy['requested_timeout_seconds']) is not int)):
        raise ValueError('Execution policy must retain the original requested timeout')
    deadline=policy.get('deadline')
    if not isinstance(deadline,dict):raise ValueError('Explicit deadline mode required')
    if deadline=={'mode':'unbounded'}:
        if not isinstance(policy.get('policy_id'),str) or not policy['policy_id'] or policy.get('timeout_seconds','absent') is not None:
            raise ValueError('Unbounded execution requires the persisted policy identity')
        return None
    seconds=deadline.get('seconds')
    if (set(deadline)!={'mode','seconds'} or deadline['mode']!='finite'
            or requested_seconds is None
            or type(seconds) is not int or seconds<=0 or type(policy.get('timeout_seconds')) is not int
            or policy['timeout_seconds']!=seconds):
        raise ValueError('Invalid finite execution deadline')
    return seconds
