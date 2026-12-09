"""Unscaled complex-vector comparison of already computed reference fields.

This validates results, not a field solver. A passing comparison alone grants
no convergence, material or million-cell scientific qualification.
"""
import math
from .finite_dielectric_contract import PROBES_MM

def compare(hfss_fields,harp):
 points=[[x*1e-3 for x in p] for p in PROBES_MM]
 if hfss_fields.get('points_m')!=points or harp.get('probe_points_m')!=points:
  raise ValueError('Exact frozen probe roster/order required')
 if (hfss_fields.get('phasor')!='exp(+jwt)' or harp.get('phasor_convention')!='exp(+i omega t)'
     or hfss_fields.get('field')!='total' or hfss_fields.get('normalization')!='unit_incident_electric_field_V_per_m'
     or harp.get('components')!=['Ex','Ey','Ez','Hx','Hy','Hz']):
  raise ValueError('Field type, source normalization or phasor convention differs')
 raw=harp.get('window_b')
 if not isinstance(raw,list) or len(raw)!=42:raise ValueError('42 complex HARP samples required')
 def z(pair):
  if not isinstance(pair,list) or len(pair)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in pair):
   raise ValueError('Finite complex field pair required')
  return complex(*pair)
 result={'schema':'metaclaw.unscaled-fullwave-field-comparison/1','fit_applied':False,'scientifically_qualified':False,'points_m':points}
 for field,offset,incident in [('E',0,1.),('H',3,1/376.730313668)]:
  rows=hfss_fields.get(field+'_ri')
  if not isinstance(rows,list) or len(rows)!=7 or any(len(row)!=3 for row in rows):raise ValueError('Complete HFSS vector roster required')
  errors=[]
  for i,row in enumerate(rows):
   a=[z(v) for v in row];b=[z(raw[6*i+offset+j]) for j in range(3)]
   denominator=max(math.sqrt(sum(abs(v)**2 for v in a)),.05*incident)
   errors.append(math.sqrt(sum(abs(x-y)**2 for x,y in zip(a,b)))/denominator)
  result[field]={'relative_vector_errors':errors,'max_relative_vector_error':max(errors),'below_one_percent':max(errors)<=.01}
 result['raw_agreement_below_one_percent']=all(result[f]['below_one_percent'] for f in ('E','H'))
 return result
