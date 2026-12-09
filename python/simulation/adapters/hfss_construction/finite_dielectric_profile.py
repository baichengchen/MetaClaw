"""Strict evidence parsing for fresh or continued port-free native profiles."""
import re
from datetime import datetime,timedelta

def converged_profile(raw):
 sections=re.split(r'(?=^\s*Solution Process\s+Start Time:)',raw,flags=re.M)
 sections=[s for s in sections if re.search(r'^\s*Solution Process\s+Start Time:',s,re.M)]
 if not sections:raise ValueError('Native solution process header missing')
 last=sections[-1]
 starts=re.findall(r'Start Time:\s*(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}),',last)
 stops=re.findall(r'Stop Time:\s*(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}),\s*Status:\s*Normal Completion',last)
 if len(starts)!=1 or len(stops)!=1 or 'Adaptive Passes converged' not in last:
  raise ValueError('Latest native process did not report normal adaptive convergence')
 rows=[]
 for match in re.finditer(r'^\s*Adaptive Pass\s+(\d+)\s+Frequency:\s*60GHz\s*\n(.*?)(?=^\s*Adaptive Pass\s+\d+\s+Frequency:|\Z)',last,re.M|re.S):
  deltas=re.findall(r'Max Mag\. Delta E:\s*([0-9.eE+-]+)',match[2])
  if int(match[1])==1 and not deltas:continue # First mesh has no prior field for a delta.
  if len(deltas)!=1:raise ValueError('Each continued pass requires one explicit field convergence value')
  rows.append((int(match[1]),float(deltas[0])))
 if len(rows)<2 or rows[-1][0]!=rows[-2][0]+1 or not 3<=rows[-1][0]<=12 or any(not 0<=v<=.005 for _,v in rows[-2:]):
  raise ValueError('Frozen two-consecutive-pass MaxDeltaE criterion not met')
 if 'Matrix Solve' not in last or 'Field Recovery' not in last:raise ValueError('Native matrix solve/field recovery evidence missing')
 start=datetime.strptime(starts[0],'%m/%d/%Y %H:%M:%S');stop=datetime.strptime(stops[0],'%m/%d/%Y %H:%M:%S')
 if stop<start:raise ValueError('Native profile timestamps reversed')
 return {'schema':'metaclaw.finite-reference-convergence/1','native_solver_converged':True,'criterion':'MaxDeltaE',
   'threshold':.005,'required_consecutive_passes':2,'last_two_passes':rows[-2:],'final_pass':rows[-1][0],
   'history_sections':len(sections),'latest_start_local':start.isoformat(),'latest_stop_local':stop.isoformat(),
   'frequency_hz':60e9,'independent_mesh_exterior_verified':False,'scientifically_qualified':False}

def fresh_converged_profile(raw,began,ended,*,prior_raw=None):
 result=converged_profile(raw)
 start=datetime.fromisoformat(result['latest_start_local']);stop=datetime.fromisoformat(result['latest_stop_local'])
 if not began-timedelta(seconds=1)<=start<=stop<=ended+timedelta(seconds=1):
  raise ValueError('Latest native solution does not belong to this Analyze window')
 if prior_raw is not None and raw==prior_raw:raise ValueError('Only unchanged cached profile was returned')
 return {**result,'fresh_native_matrix_solve':True,'historical_sections_preserved':True}
