"""Path-free, explicitly finite-window prepared HARP request/response contract."""
from __future__ import annotations

from copy import deepcopy
import math
import re

QUERY_SCHEMA='metaclaw.harp-finite-window-query/1'
RESULT_SCHEMA='metaclaw.harp-finite-window-result/1'
MODES=('direct','hybrid','reduced','adaptive')
IMPLEMENTATIONS=('direct','hybrid','hybrid_response','whole_device_window')
REDUCTION_IMPLEMENTATIONS=('whole_device_window','local_response','auto')


def validate_query(value):
    fields={'schema','family_id','width_mm','frequencies_hz','accuracy_policy','expected_evaluations'}
    if not isinstance(value,dict) or set(value)!=fields or value.get('schema')!=QUERY_SCHEMA:
        raise ValueError('Finite-window query requires only schema, family_id, width_mm, frequencies_hz, accuracy_policy and expected_evaluations')
    if not isinstance(value['family_id'],str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}',value['family_id']) is None:
        raise ValueError('Invalid prepared family ID')
    number=lambda x:type(x) in (int,float) and math.isfinite(x)
    if not number(value['width_mm']) or value['width_mm']<=0:raise ValueError('Positive finite width_mm required')
    f=value['frequencies_hz']
    if (not isinstance(f,list) or not 1<=len(f)<=10001 or any(not number(x) or x<=0 for x in f)
            or any(a>=b for a,b in zip(f,f[1:]))):
        raise ValueError('Finite-window frequencies must be strictly increasing positive finite values')
    if value['accuracy_policy']!='validated_points':
        raise ValueError('Only exact empirically validated finite-window points are admitted; no physical certificate or continuous domain is inferred')
    if type(value['expected_evaluations']) is not int or not 1<=value['expected_evaluations']<=1_000_000:
        raise ValueError('expected_evaluations must be an integer in 1..1000000 for this same queried width')
    return deepcopy(value)


def validate_result(query,result):
    query=validate_query(query)
    if (not isinstance(result,dict) or result.get('schema')!=RESULT_SCHEMA or result.get('query')!=query
            or result.get('actual_mode') not in MODES or result.get('implementation_mode') not in IMPLEMENTATIONS
            or result.get('frequencies_hz')!=query['frequencies_hz']
            or result.get('precision')!='float64/complex128'):
        raise ValueError('Finite-window result does not bind the requested query and actual implementation')
    device=result.get('actual_device')
    if not isinstance(device,str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?',device) is None:
        raise ValueError('Finite-window result requires its actual execution device')
    if result['implementation_mode']=='whole_device_window' and device!='cpu':
        raise ValueError('The finite-window reduced implementation currently executes on CPU only')
    if result['actual_mode']=='direct' and result['implementation_mode']!='direct':
        raise ValueError('Explicit Direct cannot execute a different implementation')
    if result['actual_mode']=='hybrid' and result['implementation_mode']!='hybrid':
        raise ValueError('Explicit Hybrid cannot execute a different implementation')
    if result['actual_mode']=='reduced' and result['implementation_mode'] not in ('whole_device_window','hybrid_response'):
        raise ValueError('Explicit Reduced cannot fall back to a full-order implementation')
    n=len(query['frequencies_hz'])
    finite=lambda pair:isinstance(pair,list) and len(pair)==2 and all(type(x) in (int,float) and math.isfinite(x) for x in pair)
    s=result.get('s11');z=result.get('impedance_ohm');poles=result.get('impedance_pole')
    if not isinstance(s,list) or len(s)!=n or not all(finite(p) for p in s):raise ValueError('Complete finite complex S11 required')
    if (not isinstance(z,list) or len(z)!=n or not isinstance(poles,list) or len(poles)!=n
            or any(type(v) is not bool for v in poles)):
        raise ValueError('Complete impedance and explicit pole roster required')
    if any(pair is not None if pole else not finite(pair) for pair,pole in zip(z,poles)):
        raise ValueError('Impedance must be finite at non-poles and null at explicitly flagged poles')
    evidence=result.get('evidence')
    if (not isinstance(evidence,dict) or type(evidence.get('fresh_solve_count')) is not int
            or evidence['fresh_solve_count']<1):raise ValueError('Finite-window result lacks a fresh solve counter')
    for key in ('planning_solve_count','production_solve_count'):
        if key in evidence and (type(evidence[key]) is not int or evidence[key]<0):
            raise ValueError('Invalid finite-window solve ledger: '+key)
    return deepcopy(result)
