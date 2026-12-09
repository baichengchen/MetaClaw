"""Sealed same-physics continuation of this owned finite reference only."""
from pathlib import Path
import shutil
from . import batch_worker as bw
from .finite_dielectric_solve import validate_source

def stage_checkpoint(previous,runtime,*,simir,request,export_only=False):
 import psutil
 previous=bw.no_reparse(Path(previous)).resolve(strict=True)
 # Historical inspection only: never call the fresh-launch validator on used output.
 runtime_old=bw.contained(previous,'runtime');manifest_path=bw.contained(runtime_old,'input-manifest.yaml')
 manifest=bw.read_data(manifest_path);package=bw.read_data(previous/'package.yaml')
 if (manifest.get('schema')!='metaclaw.hfss_bound_input_manifest/3.0'
     or package.get('manifest_sha256')!=bw.sha(manifest_path)
     or not isinstance(manifest.get('files'),dict)):
  raise ValueError('Historical sealed reference identity differs')
 paths={}
 for relative,digest in manifest['files'].items():
  path=bw.contained(runtime_old,relative)
  if bw.sha(path)!=digest:raise RuntimeError('Historical bound member changed')
  paths[relative]=path
 config={'root':previous,'runtime':runtime_old,'manifest':manifest,'manifest_path':manifest_path,
         'paths':paths,'jobs':bw.read_data(paths['jobs.yaml'])}

 if len(config['jobs'])!=1 or config['manifest'].get('finite_reference',{}).get('request')!=request:
  raise ValueError('Checkpoint is not the exact dedicated reference request')
 _,old=bw.read_bound_job(config,config['jobs'][0]);validate_source(old,request)
 if old!=simir:raise ValueError('Checkpoint and resumed physical source differ')
 lease=bw.read_data(previous/'lease.yaml')
 for pid,created in ((lease['pid'],lease['creation_time']),(lease['runner_pid'],lease['runner_creation_time'])):
  try:process=psutil.Process(pid)
  except psutil.NoSuchProcess:continue
  if process.create_time()==created:raise RuntimeError('Previous owned reference process remains active')
 owned=bw.read_data(previous/'finite-reference-dispatch.owned.yaml')
 if owned.get('finished_at') is None:raise RuntimeError('Prior owned job has no final cleanup receipt')
 for member in owned.get('job_members_before_close',{}).get('members',[]):
  if member.get('identity_stable_during_metadata_query') is not True:
   raise RuntimeError('Prior owned member identity was not verified')
  try:process=psutil.Process(member['pid'])
  except psutil.NoSuchProcess:continue
  if process.create_time()==member['creation_time']:
   raise RuntimeError('A previous owned job member remains active')

 output=bw.contained(previous,config['jobs'][0]['output']);folder=output.parent
 progress=bw.read_data(folder/'reference-native/progress.yaml')
 proof=progress.get('source_after_solve') or progress.get('source_after_checkpoint_save') or progress.get('source_before',{})
 if (progress.get('solve_called') is not True or proof.get('output_sha256')!=bw.sha(output)
     or progress.get('exterior_material',{}).get('verified_properties')!={'permittivity':1.,'permeability':1.,'conductivity':0.,'dielectric_loss_tangent':0.}):
  raise ValueError('Saved project changed or lacks exact pre-solve vacuum/source proof')
 if export_only:
  from .finite_dielectric_profile import converged_profile
  converged_profile((folder/'reference-native/isolated-native.prof').read_text(encoding='latin1'))
 construction_records=None
 if request['refinement']=='fine_vacuum_intermediate':
  if not export_only or progress.get('converged_checkpoint_saved') is not True or progress.get('completed') is not True:
   raise ValueError('Intermediate reuse is saved converged export only')
  prior_report=bw.read_data(previous/'native-report.yaml')
  if prior_report.get('status')!='completed' or prior_report.get('release') is not True or len(prior_report.get('jobs',[]))!=1:
   raise ValueError('Intermediate export requires completed owned native release')
  row=prior_report['jobs'][0];job_report=bw.contained(previous,row['report_path'])
  if bw.sha(job_report)!=row['report_sha256']:raise ValueError('Original construction report binding differs')
  prior_job=bw.read_data(job_report);build=prior_job['build']
  if prior_job.get('reference_solve',{}).get('fields')!=progress.get('fields'):
   raise ValueError('Saved reference probes differ from the bound completed job report')
  construction_records={k:build[k] for k in ('mesh_refinements','native_mesh_readback','setups')}
  from .mesh_operations import verify_saved_mesh
  from .setups import verify_saved_setups
  verify_saved_mesh(output,construction_records['mesh_refinements'],construction_records['native_mesh_readback'])
  verify_saved_setups(output,construction_records['setups'])
 profiles=list((folder/'model.aedtresults').rglob('*.profile'))
 if len(profiles)!=1 or 'Adaptive Pass 4' not in profiles[0].read_text(encoding='latin1'):
  raise ValueError('Expected completed four-pass native checkpoint missing')
 from metaclaw_hfss.preparation import queue
 from metaclaw_hfss.runtime import data_files
 files=[output]+sorted((folder/'model.aedtresults').rglob('*'))
 copied=[]; excluded_locks=[]
 for path in files:
  if not path.is_file():continue
  bw.no_reparse(path)
  if path.suffix.lower() in {'.semaphore','.lock'}:
   excluded_locks.append(path.relative_to(folder).as_posix());continue
  rel=path.relative_to(folder).as_posix();target=runtime/'checkpoint'/rel;target.parent.mkdir(parents=True,exist_ok=True)
  queue._copy_file(path,target,bw.sha(path));copied.append(rel)
 receipt={'schema':'metaclaw.finite-reference-checkpoint/1','previous_root':str(previous),'request':request,
          'project':'model.aedt','project_sha256':bw.sha(output),'files':copied,'excluded_stopped_process_locks':excluded_locks,
          'prior_runtime_manifest_sha256':bw.sha(config['manifest_path']),
          'source_before':proof,'previous_processes_exited':True,
          'prior_dispatch_finished_at':owned['finished_at'],'physical_source_unchanged':True}
 if construction_records is not None:
  receipt['construction_records']=construction_records
  receipt['retained_probe_fields']={k:progress['fields'][k] for k in ('points_m','E_ri','H_ri','phasor','field','normalization')}
 data_files.write_new(runtime/'checkpoint/receipt.yaml',receipt)
 return receipt

def resume_case(config,job,*,desktop,owned_pid,Hfss,stage,write):
 from .finite_dielectric_reference import audit_saved_source
 from .finite_dielectric_solve import run_case
 receipt=bw.read_data(config['paths']['checkpoint/receipt.yaml'])
 _,source=bw.read_bound_job(config,job);reference=validate_source(source,receipt['request'])
 output=bw.contained(config['root'],job['output'],must_exist=False);output.parent.mkdir(parents=True,exist_ok=True)
 for rel in receipt['files']:
  src=config['paths']['checkpoint/'+rel];dest=output.parent/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():raise FileExistsError('Resume target already exists')
  shutil.copyfile(src,dest)
 if bw.sha(output)!=receipt['project_sha256']:raise RuntimeError('Copied checkpoint project differs')
 stage('reference_open_verified_checkpoint')
 hfss=Hfss(version='2024.2',project=str(output),design='Model',new_desktop=False,close_on_exit=False,
           non_graphical=True,machine='127.0.0.1',port=desktop.port,aedt_process_id=owned_pid)
 if hfss.desktop_class.aedt_process_id!=owned_pid:raise RuntimeError('Resume escaped owned Desktop')
 observed=bw.native_readback(hfss.oproject);designs=observed['designs']
 if len(designs)!=1:raise RuntimeError('Checkpoint design roster differs')
 d=designs[0]
 if (set(d['objects'])!={'Region','cell_0_0'} or d['setups']!=['reference_setup']
     or d['objects']['Region']['material']!='"reference_vacuum"'
     or d['objects']['cell_0_0']['material']!='"pla"'):
  raise RuntimeError('Checkpoint native geometry/material/setup identity differs')
 proof=audit_saved_source(reference,output.read_bytes(),design_name='Model',fresh_design={k:d[k] for k in ('name','type','units','excitations')})
 before=output.parent/'checkpoint-profile-before.txt'
 returned=hfss.export_profile('reference_setup',output_file=str(before))
 if not returned or not before.is_file() or before.stat().st_size==0:raise RuntimeError('Native checkpoint profile unavailable')
 raw=before.read_text(encoding='latin1')
 if 'Adaptive Pass 4' not in raw:raise RuntimeError('Native reopened checkpoint lost its four completed passes')
 write(output.parent/'checkpoint-reopen-proof.yaml',{'source':proof,'native':observed,'profile':str(before),'copied_receipt':receipt})
 result=run_case(hfss,reference,project=output,owned_pid=owned_pid,stage=stage,write=write,resume_profile=raw,export_only=config['manifest']['finite_reference'].get('export_only',False),construction_records=receipt.get('construction_records'),retained_probe_fields=receipt.get('retained_probe_fields'),targeted_missing=config['manifest']['finite_reference'].get('resources') in ('vacuum128_intermediate_missing','vacuum128_intermediate_q80'),q80_only=config['manifest']['finite_reference'].get('resources')=='vacuum128_intermediate_q80')
 name=hfss.oproject.GetName();bw.close_project(desktop,name)
 reopened=desktop.odesktop.OpenProject(str(output))
 if not reopened:raise RuntimeError('Completed continuation did not fresh-reopen')
 after=bw.native_readback(reopened);bw.close_project(desktop,reopened.GetName())
 result.update(checkpoint_reused=True,checkpoint_source=receipt['previous_root'],fresh_reopen=after)
 return result
