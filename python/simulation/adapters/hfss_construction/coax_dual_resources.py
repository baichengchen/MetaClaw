"""Typed two-sweep resource proof for the closed uniform-coax repair only.

All native Matrix Solve/Field Recovery rows remain accounted for. Network
interpolation is distinct from the eight direct saved-field frequency solves.
No synthetic fixture constitutes native execution or convergence evidence.
"""
from __future__ import annotations
import math
import re
from . import discrete_resources as discrete

SCHEMA='metaclaw.coax-dual-sweep-resource-contract/1'
POLICY='graded_surface_dual_sweep_v1'
NUMBER=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
SCALE={'Hz':1.,'kHz':1e3,'MHz':1e6,'GHz':1e9,'THz':1e12}

def require(condition,message):
    if not condition:raise ValueError('Coax dual resource proof: '+message)

def from_study(study,*,excitation_count):
    sweeps=study.get('sweeps',[])
    require(len(sweeps)==2 and [v.get('name') for v in sweeps]==['ObservationFields','AllHarmonics'], 'Exact ordered two-sweep roster required')
    require(sweeps[0].get('sweep_type')=='Discrete' and sweeps[0].get('save_fields') is True
        and sweeps[1].get('sweep_type')=='Interpolating' and sweeps[1].get('save_fields') is False,
        'Direct saved fields must precede interpolated network data')
    direct=discrete.from_study({'sweeps':[sweeps[0]]},excitation_count=excitation_count)
    frequencies=[float(v['value'])*SCALE[v['unit']] for v in sweeps[1]['frequencies']]
    require(excitation_count==2 and len(frequencies)==51 and frequencies==sorted(set(frequencies))
        and all(math.isfinite(v) for v in frequencies) and frequencies[0]==1e8 and frequencies[-1]==14.01e9,
        'Exact interpolated output/source roster required')
    return dict(schema=SCHEMA,policy=POLICY,direct=direct,network=dict(name='AllHarmonics',
        method='Interpolating',output_frequency_hz=frequencies,maximum_basis_solutions=16,
        interpolation_tolerance_percent=.1),excitation_count=2)

def sections(lines,contract,*,process_start,process_end,adaptive_frequency):
    require(contract.get('schema')==SCHEMA and contract.get('policy')==POLICY
        and contract.get('excitation_count')==2,'Exact typed profile contract required')
    names=[contract['direct']['sweep'],contract['network']['name']]
    spans=[]
    for name,kind in zip(names,['Discrete','Interpolating']):
        prefix=rf'\s*Solution\s*-\s*{re.escape(name)}\s{{2,}}'
        starts=[i for i,line in enumerate(lines) if re.fullmatch(prefix+rf'{kind} HFSS Frequency Sweep(?:,.*)?\s*',line)]
        ends=[i for i,line in enumerate(lines) if re.fullmatch(prefix+r'Elapsed Time:\s*\d+:\d+:\d+\s*',line)]
        require(len(starts)==len(ends)==1 and process_start<starts[0]<ends[0]<process_end,'One completed native '+kind+' phase required')
        spans.append((starts[0],ends[0]))
    require(spans[0][1]<spans[1][0],'Direct saved-field sweep must finish before interpolation')
    solution_rows=[i for i,line in enumerate(lines) if re.match(r'\s*Solution\s*-',line)]
    require(solution_rows==[spans[0][0],spans[0][1],spans[1][0],spans[1][1]],'Unbound native solution phase present')
    # Existing strict Discrete parser sees only its phase, while all original
    # line numbers and process identity/resource evidence remain retained.
    masked=list(lines)
    for i in range(spans[1][0],spans[1][1]+1):masked[i]=''
    summaries=[i for i,line in enumerate(lines) if re.match(r'\s*Frequency Sweep\s{2,}.*Max number of processes/frequency:',line)]
    require(1<=len(summaries)<=2,'Native sweep resource summary missing or ambiguous')
    for index in summaries:
        match=re.fullmatch(r'.*Max number of processes/frequency:\s*(\d+),\s*Total number of cores:\s*(\d+)\s*',lines[index])
        require(match is not None and (int(match[1]),int(match[2]))==(1,4),'Both sweep resources must remain one process/four cores')
    for index in summaries[:-1]:masked[index]=''
    direct=discrete.sections(masked,contract['direct'],process_start=process_start,process_end=process_end,adaptive_frequency=adaptive_frequency)
    start,end=spans[1]
    expected=contract['network']['output_frequency_hz'];lo,hi=expected[0],expected[-1]
    matrix=[];records=[];recovery=[];basis=[]
    frequency=re.compile(rf'\s*Frequency\s*-\s*({NUMBER})(Hz|kHz|MHz|GHz|THz)\s+.+')
    cached=re.compile(rf'\s*Frequency:\s*({NUMBER})(Hz|kHz|MHz|GHz|THz) has already been solved\s*')
    basis_row=re.compile(rf'\s*Basis Element #\s*(\d+), Frequency:\s*({NUMBER})(Hz|kHz|MHz|GHz|THz);\s*(.+)')
    allowed_cache=set(contract['direct']['frequency_hz'])
    adaptive=re.fullmatch(rf'\s*({NUMBER})\s*(Hz|kHz|MHz|GHz|THz)\s*',adaptive_frequency)
    require(adaptive is not None,'Bound adaptive frequency required')
    allowed_cache.add(float(adaptive[1])*SCALE[adaptive[2]])
    for i in range(start+1,end):
        line=lines[i]
        item=basis_row.fullmatch(line)
        if item:
            value=float(item[2])*SCALE[item[3]]
            require(math.isfinite(value) and lo<=value<=hi,'Interpolation basis element outside declared domain')
            basis.append(dict(index=int(item[1]),frequency_hz=value,native_status=item[4],line=i+1))
        if re.match(r'\s*Frequency\s*-',line) or 'has already been solved' in line:
            match=frequency.fullmatch(line);kind='solved_in_current_interpolating_phase'
            if match is None:match=cached.fullmatch(line);kind='reused_current_process_direct_or_adaptive'
            require(match is not None,'Malformed native interpolation basis frequency row')
            value=float(match[1])*SCALE[match[2]]
            require(math.isfinite(value) and lo<=value<=hi,'Interpolation basis frequency outside declared domain')
            require(kind!='reused_current_process_direct_or_adaptive' or value in allowed_cache,'Interpolation reused an unbound historical solution')
            records.append(dict(frequency_hz=value,kind=kind,line=i+1))
        if re.match(r'\s*Matrix Solve(?:\s|$)',line):
            match=re.fullmatch(r'.*\bCores:\s*(\d+),.*',line)
            require(match is not None and int(match[1])==4,'Every interpolation Matrix Solve must prove four cores')
            matrix.append(dict(line=i+1,cores=4))
        if re.match(r'\s*Field Recovery(?:\s|$)',line):
            match=re.fullmatch(r'.*\bExcitations:\s*(\d+)\b.*',line)
            require(match is not None and int(match[1])==2,'Every interpolation recovery must retain both physical excitations')
            recovery.append(i+1)
    require(len(matrix)==len(recovery) and all(m['line']<r for m,r in zip(matrix,recovery)), 'Interpolation matrix/recovery evidence missing or unpaired')
    require(matrix or records,'Interpolation phase has no observed solve or current-process reuse evidence')
    require(basis and [v['index'] for v in basis]==list(range(1,len(basis)+1))
        and len(basis)<=contract['network']['maximum_basis_solutions']
        and sorted(v['frequency_hz'] for v in basis)==sorted(v['frequency_hz'] for v in records),
        'Complete ordered native interpolation basis/source roster required')
    # v242 reports unconverged intermediate criteria on individual basis rows.
    # They are retained, not confused with the final convergence decision.
    require('Scattering matrix quantities converged; Passive within tolerance' in basis[-1]['native_status'],
        'Final native interpolation basis did not converge/pass passivity')
    terminal_stop=next((i for i in range(end+1,process_end)
        if re.match(r'\s*(?:Frequency Sweep|Simulation Summary|Solution\s*-)',lines[i])),process_end)
    terminal=[i for i in range(end+1,terminal_stop)
        if re.fullmatch(r'\s*Interpolating sweep converged and is passive\s*',lines[i])]
    require(len(terminal)==1,'Positive native terminal interpolation convergence/passivity required')
    require(not any(re.search(r'(?i)(?:failed|not)\s+(?:to\s+)?converg|maximum.*solutions.*reached',line)
        and basis_row.fullmatch(line) is None for line in lines[start:terminal_stop]),
        'Contradictory terminal/native interpolation failure')
    return dict(start_index=spans[0][0],end_index=spans[1][1],summary_index=summaries[-1],summary_indices=summaries,
        matrix_rows=direct['matrix_rows']+matrix,reused_current_adaptive_solution_only=False,
        direct_saved_field_phase=direct,interpolating_phase=dict(start_index=start,end_index=end,
            matrix_rows=matrix,basis_frequency_observations=records,output_frequency_hz=expected,
            basis_elements=basis,actual_basis_count=len(basis),terminal_converged_and_passive=True,
            method='Interpolating',direct_fullfield_solution_at_every_output=False),
        all_phases_resource_verified=True,stored_field_presence_verified=False,scientific_validation_verified=False)
