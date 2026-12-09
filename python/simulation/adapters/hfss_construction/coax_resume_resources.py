"""Two explicitly bound native process segments of one resumed coax mesh.

The first segment terminated abnormally after ten adaptive passes and two
completed direct points. The second reuses exactly those results and completes
the remaining direct points and interpolation. Neither segment is rewritten
into a fictitious single fresh solve.
"""
from copy import deepcopy
import math
import re
from . import coax_dual_resources as dual, quantities

SCHEMA = 'metaclaw.coax-composed-resume-resource-contract/1'


def require(ok, message):
    if not ok: raise ValueError('Composed coax resource proof: '+message)


def from_study(study, lineage, *, resumed_native_run_id):
    require(lineage.get('schema') == 'metaclaw.coax-partial-checkpoint-lineage/1'
        and lineage.get('accepted') is True and lineage.get('original_analyze_completed') is False
        and lineage.get('original_engine_seconds_charged') == 300
        and lineage.get('original_converged_adaptive_pass') == 10
        and sorted(lineage.get('original_direct_frequencies_hz', [])) == [12e9,14e9]
        and lineage.get('independent_new_mesh') is False
        and isinstance(resumed_native_run_id,str) and resumed_native_run_id
        and resumed_native_run_id != lineage.get('original_native_run_id'),
        'Exact distinct original partial and resumed native identities required')
    return dict(schema=SCHEMA, dual=dual.from_study(study,excitation_count=2),
        original_native_run_id=lineage['original_native_run_id'],resumed_native_run_id=resumed_native_run_id,
        inherited_adaptive_passes=10,inherited_direct_frequency_hz=[12e9,14e9],
        original_normal_completion=False, original_engine_seconds_charged=300,
        same_mesh_resume=True, independent_new_mesh=False)


def assess(raw, *, expected_project, expected_design, expected_setup, expected_frequency, contract):
    errors=[]; observed={}; lines=bytes(raw).decode('latin-1').splitlines()
    try:
        require(set(contract)=={'schema','dual','original_native_run_id','resumed_native_run_id',
            'inherited_adaptive_passes','inherited_direct_frequency_hz','original_normal_completion',
            'original_engine_seconds_charged','same_mesh_resume','independent_new_mesh'}
            and contract['schema']==SCHEMA and contract['inherited_adaptive_passes']==10
            and contract['inherited_direct_frequency_hz']==[12e9,14e9]
            and contract['original_normal_completion'] is False and contract['original_engine_seconds_charged']==300
            and contract['same_mesh_resume'] is True and contract['independent_new_mesh'] is False
            and all(isinstance(contract[k],str) and contract[k] for k in ['original_native_run_id','resumed_native_run_id'])
            and contract['original_native_run_id']!=contract['resumed_native_run_id'], 'Closed composed contract required')
        for key,value in [('Project',expected_project),('Design',expected_design),('Solution setup',expected_setup)]:
            rows=[re.fullmatch(r'\s*'+re.escape(key)+r':\s*(.*?)\s*',v)for v in lines]
            values=[m[1]for m in rows if m]
            require(values==[str(value)],'Unique exact '+key+' identity required')
        def indices(pattern):return [i for i,l in enumerate(lines)if re.fullmatch(pattern,l)]
        starts=indices(r'\s*Solution Process\s{2,}Start Time:.*')
        aborted=indices(r'\s*Solution Process\s{2,}Terminated abnormally\s*')
        ends=indices(r'\s*Solution Process\s{2,}Elapsed Time:.*')
        normals=indices(r'\s*Stop Time:.*Status:\s*Normal Completion\s*')
        require(len(starts)==2 and len(aborted)==len(ends)==len(normals)==1
            and starts[0]<aborted[0]<starts[1]<ends[0]<normals[0], 'Exactly interrupted original and normally completed resumed segments required')
        require(indices(r'\s*Solution Process\s{2,}.*')==[starts[0],aborted[0],starts[1],ends[0]],'Unknown native process segment')
        require(len(indices(r'\s*Stop Time:.*'))==1,'Unbound native process terminal')
        segments=[]
        for n,(start,end)in enumerate([(starts[0],aborted[0]),(starts[1],ends[0])]):
            block=lines[start:end+1]
            hpc=[l for l in block if re.match(r'\s*HPC\s{2,}',l)]
            machines=[l for l in block if re.match(r'\s*Machine\s{2,}',l)]
            require(len(hpc)==len(machines)==1 and re.fullmatch(r'\s*HPC\s{2,}Type:\s*Manual(?:,.*)?',hpc[0])
                and re.fullmatch(r'.*Tasks:\s*1,\s*Cores:\s*4,.*',machines[0]),'Each native owner must prove manual 1 task/4 cores')
            require([l.strip()for l in block if 'Solution Basis Order:' in l]==['Solution Basis Order: 2'], 'Both native segments must retain basis order two')
            require(not any(re.search(r'UseAutoSettings\s*[:=]\s*(?:true|1)',l,re.I)for l in block),'Automatic HPC settings present')
            for l in block:
                if re.search(r'\bGPU',l,re.I):
                    matches=re.findall(r'\b(?:NumGPUs|GPUs?)\s*[:=]\s*([+-]?\d+)\b',l,re.I)
                    require(matches and all(int(v)==0 for v in matches),'Malformed or nonzero GPU observation')
            segments.append(dict(native_run_id=contract['original_native_run_id' if n==0 else 'resumed_native_run_id'],
                start_line=start+1,end_line=end+1,tasks=1,cores=4,basis_order=2,
                normal_completion=n==1,original_forced_stop_retained=n==0))
        adaptive=[];matrices=[];recoveries=[]
        for i,l in enumerate(lines):
            if re.match(r'\s*Adaptive Pass\b',l):
                m=re.fullmatch(r'\s*Adaptive Pass\s+(\d+)\s{2,}Frequency:\s*(.*?)\s*',l)
                require(m is not None and starts[0]<i<aborted[0]
                    and quantities.quantities_equal(expected_frequency,m[2],dimension='frequency',allow_unit_conversion=True),'Original adaptive frequency/pass malformed or changed')
                adaptive.append((i,int(m[1])))
            if re.match(r'\s*Matrix Solve(?:\s|$)',l):
                require(re.fullmatch(r'.*\bCores:\s*4,.*',l) is not None,'Every native matrix must prove four cores')
                matrices.append(i)
            if re.match(r'\s*Field Recovery(?:\s|$)',l):
                require(re.fullmatch(r'.*\bExcitations:\s*2\b.*',l) is not None,'Every native field recovery must retain both ports')
                recoveries.append(i)
        require([v for _,v in adaptive]==list(range(1,11)), 'Exactly ten inherited adaptive passes, no new adaptive mesh, required')
        phase_rows=[(i,l)for i,l in enumerate(lines)if re.match(r'\s*Solution\s*-',l)]
        require(len(phase_rows)==6,'Exactly interrupted direct, resumed direct and completed interpolation phases required')
        (d0,_),(a0,_),(d1,_),(e1,_),(it,_),(ie,_)=phase_rows
        require(starts[0]<d0<a0<aborted[0]<starts[1]<d1<e1<it<ie<ends[0]
            and re.fullmatch(r'\s*Solution\s*-\s*ObservationFields\s{2,}Discrete HFSS Frequency Sweep,.*',lines[d0])
            and re.fullmatch(r'\s*Solution\s*-\s*ObservationFields\s{2,}Terminated abnormally\s*',lines[a0])
            and re.fullmatch(r'\s*Solution\s*-\s*ObservationFields\s{2,}Discrete HFSS Frequency Sweep,.*',lines[d1])
            and re.fullmatch(r'\s*Solution\s*-\s*ObservationFields\s{2,}Elapsed Time:.*',lines[e1])
            and re.fullmatch(r'\s*Solution\s*-\s*AllHarmonics\s{2,}Interpolating HFSS Frequency Sweep,.*',lines[it])
            and re.fullmatch(r'\s*Solution\s*-\s*AllHarmonics\s{2,}Elapsed Time:.*',lines[ie]),'Unbound native phase identity/order')
        def frequency_records(start,end):
            rows=[]
            for i in range(start+1,end):
                l=lines[i]
                if not(re.match(r'\s*Frequency\s*-',l)or'has already been solved' in l):continue
                m=re.fullmatch(r'\s*Frequency\s*-\s*('+dual.NUMBER+r'(?:Hz|kHz|MHz|GHz|THz))\s+.+',l);kind='solved_in_segment'
                if m is None:m=re.fullmatch(r'\s*Frequency:\s*('+dual.NUMBER+r'(?:Hz|kHz|MHz|GHz|THz)) has already been solved\s*',l);kind='inherited_cache'
                require(m is not None,'Malformed native frequency observation')
                f=quantities.parse_quantity(m[1],dimension='frequency')
                require(f is not None and math.isfinite(f[0])and f[0]>0,'Finite positive native frequency required')
                value=f[0]*f[3]
                require(math.isfinite(value) and value>0,'Native frequency conversion overflow/underflow')
                rows.append(dict(line=i+1,frequency_hz=value,kind=kind))
            return rows
        original=frequency_records(d0,a0);continued=frequency_records(d1,e1);basis=frequency_records(it,ie)
        expected=contract['dual']['direct']['frequency_hz']
        require(sorted(r['frequency_hz']for r in original)==[12e9,14e9]
            and all(r['kind']=='solved_in_segment'for r in original), 'Original two completed points must be explicit solves')
        require(sorted(r['frequency_hz']for r in continued)==expected
            and sorted(r['frequency_hz']for r in continued if r['kind']=='inherited_cache')==[12e9,14e9], 'Resume must reuse exactly original two points and complete exact direct roster')
        accounted=[]
        for j,(first,number)in enumerate(adaptive):
            stop=adaptive[j+1][0]if j+1<len(adaptive)else d0
            ms=[i for i in matrices if first<i<stop];rs=[i for i in recoveries if first<i<stop]
            require(len(ms)==len(rs)==1 and ms[0]<rs[0],'Inherited adaptive matrix/recovery absent or ambiguous')
            accounted.extend(ms)
        for rows,end in [(original,a0),(continued,e1),(basis,ie)]:
            for j,row in enumerate(rows):
                stop=rows[j+1]['line']-1 if j+1<len(rows)else end
                ms=[i for i in matrices if row['line']<=i<stop];rs=[i for i in recoveries if row['line']<=i<stop]
                if row['kind']=='inherited_cache':require(not ms and not rs,'Cached result contains unbound new matrix/recovery')
                else:require(len(ms)==len(rs)==1 and ms[0]<rs[0],'Completed frequency must have one matrix and subsequent two-port recovery')
                accounted.extend(ms)
        require(sorted(accounted)==matrices and len(matrices)==len(recoveries)==20,'Unaccounted matrix/recovery rows or incomplete native work')
        basis_elements=[]
        for i in range(it+1,ie):
            m=re.fullmatch(r'\s*Basis Element #\s*(\d+), Frequency:\s*('+dual.NUMBER+r'(?:Hz|kHz|MHz|GHz|THz));\s*(.+)',lines[i])
            if m:
                value=quantities.parse_quantity(m[2],dimension='frequency')
                require(value is not None,'Finite native basis frequency required')
                basis_elements.append(dict(index=int(m[1]),frequency_hz=value[0]*value[3],native_status=m[3],line=i+1))
        require(basis_elements and len(basis_elements)<=16 and [r['index']for r in basis_elements]==list(range(1,len(basis_elements)+1))
            and sorted(r['frequency_hz']for r in basis_elements)==sorted(r['frequency_hz']for r in basis)
            and all(1e8<=r['frequency_hz']<=14.01e9 for r in basis)
            and all(r['kind']!='inherited_cache'or r['frequency_hz']in expected+[14.01e9]for r in basis)
            and 'Scattering matrix quantities converged; Passive within tolerance'in basis_elements[-1]['native_status'], 'Complete bounded terminal-converged interpolation basis required')
        require(len(indices(r'\s*Interpolating sweep converged and is passive\s*'))==1
            and ie<indices(r'\s*Interpolating sweep converged and is passive\s*')[0]<ends[0], 'Positive terminal interpolation convergence/passivity required')
        summaries=[(i,l)for i,l in enumerate(lines)if 'Max number of processes/frequency:'in l or'Total number of cores:'in l]
        require(len(summaries)==1 and ie<summaries[0][0]<ends[0]
            and re.fullmatch(r'.*Max number of processes/frequency:\s*1,\s*Total number of cores:\s*4\s*',summaries[0][1]),'Completed resumed sweep summary must prove one process/four cores')
        require(len(indices(r'\s*Adaptive Passes converged\s*'))==2,'Both inherited and resumed adaptive convergence observations required')
        observed=dict(project=expected_project,design=expected_design,setup=expected_setup,
            process_segments=segments,adaptive_pass_numbers=list(range(1,11)),adaptive_inherited_only=True,
            original_direct_frequency_observations=original,resumed_direct_frequency_observations=continued,
            interpolating_basis_frequency_observations=basis,interpolating_basis_elements=basis_elements,
            actual_basis_count=len(basis_elements),matrix_rows=[i+1 for i in matrices],field_recovery_rows=[i+1 for i in recoveries],
            tasks=1,cores=4,gpus=0,original_normal_completion=False,resumed_normal_completion=True,
            output_frequency_hz=deepcopy(contract['dual']['network']['output_frequency_hz']),
            independent_new_mesh=False,scientific_validation_verified=False)
    except Exception as exc:errors.append(type(exc).__name__+': '+str(exc))
    return dict(accepted=bool(observed)and not errors,observed=observed,errors=errors,
        line_count=len(lines),gpu_use_claimed=False,composed_process_proof=True)
