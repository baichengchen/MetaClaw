"""Explicit controller for the exact finite PLA reference; generic preparation stays unsolved."""
from pathlib import Path
import secrets,shutil,sys
from . import batch_worker
from .finite_dielectric_solve import validate_mode,validate_source
from .model_preparation_cli import _exact_runtime,_run_owned_command

def stage(source,root,*,request,repository,resources="initial16",checkpoint=None,export_only=False):
 from metaclaw_hfss.preparation.construction_package import seal
 return seal(Path(source),Path(root),source_identity=str(Path(source).resolve()),
             repository_root=Path(repository),finite_reference=request,finite_reference_resources=resources,finite_reference_checkpoint=checkpoint,finite_reference_export_only=export_only)

def run_staged(root,*,authorized=False):
 if authorized is not True:raise ValueError('Explicit new reference solve authorization required')
 root=batch_worker.no_reparse(Path(root)).resolve(strict=True)
 config=batch_worker.validate_inputs(root)
 request=validate_mode(config,True)
 for job in config['jobs']:
  _,source=batch_worker.read_bound_job(config,job);validate_source(source,request)
 for name in ('license.yaml','native-report.yaml','supervisor-report.yaml'):
  if (root/name).exists():raise FileExistsError('Use a fresh reference run; never rerun an uncertain attempt')
 _exact_runtime()
 from .finite_dielectric_resources import admit,limits
 budget=limits(config);batch_worker.atomic_yaml(root/'resource-admission.yaml',admit(config))
 script=Path(__file__).resolve().parents[4]/'skills/hfss-desktop-pyaedt/scripts/license_gate_v242.ps1'
 shell=shutil.which('powershell.exe')
 if not shell or not script.is_file():raise FileNotFoundError('Supported native license gate unavailable')
 package=batch_worker.read_data(root/'package.yaml');binding=package['manifest_sha256']
 command=[shell,'-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',str(script),
  '-OutputPath',str(root/'license.yaml'),'-RunId',root.name,'-InputSha256',binding,'-RunnerSha256',config['entrypoint_sha256']]
 if _run_owned_command(command,root,role='license-gate',timeout=180)!=0:raise RuntimeError('Fresh reference license gate did not pass')
 batch_worker.validate_license(config)
 supervisor=config['paths'][config['manifest']['supervisor_entrypoint']]
 command=[sys.executable,'-I',str(supervisor),str(root),'--manifest-sha256',binding,'--nonce',secrets.token_hex(32)]
 cpu_options={} if 'cpu_limit' not in budget else {'max_cpu_equivalents':budget['cpu_limit']}
 code=_run_owned_command(command,root,role='finite-reference-dispatch',timeout=budget['overall_seconds']+100,memory_bytes=budget['memory_bytes'],**cpu_options)
 native=batch_worker.read_data(root/'native-report.yaml');supervised=batch_worker.read_data(root/'supervisor-report.yaml')
 if code!=0 or native.get('status')!='completed' or native.get('release') is not True or supervised.get('reason') is not None:
  raise RuntimeError('Bounded reference native lifecycle incomplete; inspect retained reports')
 jobs=native['jobs']
 case=batch_worker.read_data(batch_worker.contained(root,jobs[0]['report_path']))
 result=case.get('reference_solve')
 if not result or result.get('completed') is not True or not (result.get('solve_called') is True or result.get('retained_solution_converged') is True):
  raise RuntimeError('Reference native solve/export evidence missing')
 if config['manifest']['finite_reference'].get('export_only'):
  trace=batch_worker.read_data(root/'prepare-only-trace.yaml')
  if trace.get('accepted') is not True or trace.get('analyze_calls')!=0 or trace.get('blocked_analysis_attempts')!=[]:
   raise RuntimeError('Retained field extraction did not preserve zero-Analyze fence')
 return {'status':'raw_reference_solve_completed','reference':result,'owned_desktop_released':True,
         'scientifically_qualified':False,'convergence_qualified':False}
