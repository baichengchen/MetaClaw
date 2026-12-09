"""Explicit coupon-only resource profiles; no generic supervisor widening."""
from datetime import datetime,timezone
import shutil

PROFILES={'initial16':{'memory_bytes':16*1024**3,'reserve_bytes':32*1024**3,'analyze_seconds':900,'overall_seconds':1800},
          'extended64':{'memory_bytes':64*1024**3,'reserve_bytes':128*1024**3,'analyze_seconds':3600,'overall_seconds':4200},
          'vacuum128':{'memory_bytes':128*1024**3,'reserve_bytes':128*1024**3,'analyze_seconds':10800,'overall_seconds':11400,'scratch_bytes':40*1024**3,'cpu_limit':4,'cpu_scope':'four logical-processor-equivalent aggregate Windows Job scheduling budget; not native threads or licensing','execution_enabled':True}}

PROFILES['vacuum128_intermediate']={**PROFILES['vacuum128'],'execution_enabled':True}
REGION_PROFILES={'fine_vacuum':'vacuum128','fine_vacuum_intermediate':'vacuum128_intermediate'}
EXPORT_PROFILES={'fine_vacuum_intermediate':'vacuum128_intermediate_export'}
PROFILES['vacuum128_intermediate_export']={**PROFILES['vacuum128_intermediate'],'execution_enabled':True,'analyze_seconds':0}
TARGET_EXPORT_PROFILE='vacuum128_intermediate_missing'
PROFILES[TARGET_EXPORT_PROFILE]={**PROFILES['vacuum128_intermediate_export'],'execution_enabled':True}
Q80_EXPORT_PROFILE='vacuum128_intermediate_q80'
PROFILES[Q80_EXPORT_PROFILE]={**PROFILES[TARGET_EXPORT_PROFILE],'execution_enabled':True}

def limits(config):
 marker=config['manifest'].get('finite_reference')
 if not isinstance(marker,dict):raise ValueError('Dedicated finite reference marker required')
 name=marker.get('resources','initial16')
 if name not in PROFILES:raise ValueError('Unknown closed reference resource profile')
 plan=dict(PROFILES[name])
 refinement=marker.get('request',{}).get('refinement')
 if name in (*EXPORT_PROFILES.values(),TARGET_EXPORT_PROFILE,Q80_EXPORT_PROFILE):
  if (name!=EXPORT_PROFILES.get(refinement) and not (name in (TARGET_EXPORT_PROFILE,Q80_EXPORT_PROFILE) and refinement=='fine_vacuum_intermediate')) or marker.get('checkpoint') is not True or marker.get('export_only') is not True or config['manifest'].get('preparation_only'):
   raise ValueError('Exact converged intermediate export requires its bound checkpoint and zero-Analyze mode')
  return plan
 expected=REGION_PROFILES.get(refinement)
 if (expected is not None or name in REGION_PROFILES.values()) and name!=expected:
  raise ValueError('Region profile and exact mesh control require each other')
 if name in REGION_PROFILES.values() and (marker.get('checkpoint') or marker.get('export_only') or config['manifest'].get('preparation_only')):
  raise ValueError('Vacuum128 requires a fresh dedicated coupon, never generic preparation or continuation')
 return plan

def inspect_capacity(config):
 import psutil
 plan=limits(config);memory=psutil.virtual_memory();disk=shutil.disk_usage(config['root'])
 if memory.available<plan['memory_bytes']+plan['reserve_bytes']:
  raise RuntimeError('Insufficient available RAM for fixed reference cap plus reserve')
 if disk.free<plan.get('scratch_bytes',20*1024**3):raise RuntimeError('Insufficient scratch for the exact reference profile')
 return {'schema':'metaclaw.finite-reference-resource-admission/1','observed_utc':datetime.now(timezone.utc).isoformat(),
         'total_memory_bytes':memory.total,'available_memory_bytes':memory.available,'scratch_free_bytes':disk.free,
         'plan':plan,'admitted':True,'native_launched':False}


def admit(config):
 receipt=inspect_capacity(config)
 if receipt['plan'].get('execution_enabled') is False:
  raise RuntimeError('Vacuum128 execution is disabled pending reviewed CPU enforcement and explicit launch approval')
 return receipt


def require_job_proof(config):
 """Direct supervisor/worker entrypoints cannot rely on controller receipts."""
 plan=limits(config)
 if config['manifest']['finite_reference'].get('resources') not in (*REGION_PROFILES.values(),*EXPORT_PROFILES.values(),TARGET_EXPORT_PROFILE,Q80_EXPORT_PROFILE):
  return None
 from metaclaw_core.owned_process import verify_current_windows_job_limits
 return verify_current_windows_job_limits(max_memory_bytes=plan['memory_bytes'],max_cpu_equivalents=plan['cpu_limit'])


def require_reference_desktop(reference, *, pid, creation_time):
 """Fresh creation-bound Desktop must belong to the exact guarded current Job."""
 from .finite_dielectric_contract import validate_reference
 validate_reference(reference)
 if reference['request']['refinement'] not in REGION_PROFILES:
  return None
 from metaclaw_core.owned_process import verify_current_windows_job_member
 plan=PROFILES[REGION_PROFILES[reference['request']['refinement']]]
 return verify_current_windows_job_member(expected_pid=pid,expected_creation_time=creation_time,
     max_memory_bytes=plan['memory_bytes'],max_cpu_equivalents=plan['cpu_limit'])
