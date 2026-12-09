"""Geometry-independent pinned native2D port profile syntax; typed callers bind policy."""
import re
from . import quantities

def require(ok,message):
    if not ok:raise ValueError('Native2D port profile: '+message)

def triangle_statistics(lines):
    """Read actual named port counts; no inference from requested settings."""
    rows=[]
    for i,line in enumerate(lines):
        matches=re.findall(r'\b(P\d+) Triangles:\s*(\S+?)(?=,|\s|$)',line)
        if not matches:continue
        require(len(matches)==2 and {p for p,_ in matches}=={'P1','P2'},
            'Exact two-port native triangle-count roster required')
        require(all(re.fullmatch(r'\d+',n) is not None for _,n in matches),
            'Native triangle counts must be exact positive integer literals')
        counts={p:int(n) for p,n in matches}
        require(all(n>0 for n in counts.values()),'Positive actual native port triangle counts required')
        rows.append({'line':i+1,'raw':line,'counts':counts})
    return {'native_count_rows':rows,'final_reported_counts':rows[-1]['counts'] if rows else None,
        'counts_are_observed_not_inferred_from_properties':True,'mesh_connectivity_identity_verified':False}


def distinct_triangle_refinement(previous,current):
    a=previous.get('final_reported_counts');b=current.get('final_reported_counts')
    valid=all(isinstance(v,dict) and set(v)=={'P1','P2'}
        and all(type(n) is int and n>0 for n in v.values()) for v in [a,b])
    changed=valid and all(b[p]>a[p] for p in ['P1','P2'])
    return {'distinct_spatial_refinement_established':bool(changed),'previous_actual_counts':a,
        'current_actual_counts':b,'criterion':'Strictlyincreased actualtrianglecount on BOTHports; equalcounts leave connectivity/distinctness unknown',
        'native_scalar_DeltaZo_achieved_known':False}


def assess(raw,*,expected_project,expected_design,expected_setup,expected_frequency,contract):
    errors=[];observed={};lines=[]
    try:
        triangle=contract.get('triangle_refinement')
        require(quantities.quantities_equal('14.01GHz',expected_frequency,dimension='frequency',allow_unit_conversion=True),'Bound actual setup frequency differs')
        require(raw and len(raw)<=8*1024**2,'Bounded nonempty native profile required')
        lines=bytes(raw).decode('latin-1',errors='strict').splitlines()
        def unique(pattern,label):
            rows=[(i,re.fullmatch(pattern,line)) for i,line in enumerate(lines) if re.fullmatch(pattern,line)]
            require(len(rows)==1,label+' absent or ambiguous')
            return rows[0]
        for label,value in [('Project',expected_project),('Design',expected_design),('Solution setup',expected_setup)]:
            _,match=unique(r'\s*'+re.escape(label)+r':\s*(.*?)\s*',label)
            require(match[1]==str(value),label+' identity differs')
        start,_=unique(r'\s*Solution Process\s{2,}Start Time:\s*.+','Process start')
        end,_=unique(r'\s*Solution Process\s{2,}Elapsed Time:\s*\d+:\d+:\d+(?:,.*)?\s*','Process end')
        normal,_=unique(r'\s*Stop Time:\s*.+,\s*Status:\s*Normal Completion\s*','Normal completion')
        require(start<end<normal,'Actual process completion order differs')
        hpc,match=unique(r'\s*HPC\s{2,}Type:\s*([^,]+)(?:,.*)?','HPC')
        require(match[1].strip()=='Manual','HPC must be manual')
        machine,match=unique(r'\s*Machine\s{2,}Name:\s*([^,]+),.*\bTasks:\s*(\d+),\s*Cores:\s*(\d+),.*','Machine')
        require((int(match[2]),int(match[3]))==(1,4) and start<hpc<machine<end,'Actual machine must allocate one task/four cores')
        require(not re.search(r'(?i)UseAutoSettings\s*[:=]\s*(?:true|1)','\n'.join(lines)),'Automatic HPC settings forbidden')
        require(any('HFSS Version 2024.2.0' in line for line in lines[start:end]),'Actual engine version missing')
        require(any(r'C:\Program Files\AnsysEM\v242\Win64\HFSSCOMENGINE.exe' in line for line in lines[start:end]),'Actual engine path differs')
        forbidden=[(i+1,line) for i,line in enumerate(lines) if re.match(r'\s*(Adaptive Pass\b|Matrix Solve\b|Field Recovery\b|Frequency Sweep\b|Solution\s*-)',line)]
        require(not forbidden,'3D/adaptive/network phase cannot enter ports-only completion proof')
        adaptations=[(i,line) for i,line in enumerate(lines) if re.match(r'\s*Port Adapt\s{2,}',line)]
        require(len(adaptations)==1 and machine<adaptations[0][0]<end,'One completed actual port adaptation phase required')
        stages=[]
        for i,line in adaptations+[(i,line) for i,line in enumerate(lines) if re.match(r'\s*Port Refine\s{2,}',line)]:
            require(re.fullmatch(r'\s*Port (?:Adapt|Refine)\s+\d+:\d+:\d+\s+\d+:\d+:\d+\s+\S+\s+.*',line) is not None,'Malformed actual2D timing row')
            cores=re.search(r'\bCores:\s*(\d+)\b',line)
            require(cores is None or 1<=int(cores[1])<=4,'Actual2D stage exceeds allocated CPU resources')
            stages.append({'line':i+1,'raw':line,'reported_stage_cores':int(cores[1]) if cores else None,
                'stage_core_count_not_inferred_from_allocation':cores is None})
        require(not any(re.search(r'(?i)\b(?:error|failed|aborted|killed)\b',line) for line in lines[start:normal+1]),'Native port process failure diagnostic present')
        triangles=triangle_statistics(lines)
        require(all(start<row['line']-1<normal for row in triangles['native_count_rows']),
            'Native port triangle counts outside the bound actual solution process')
        if triangle is not None:
            counts=triangles['final_reported_counts']
            require(counts is not None and all(n>=triangle['minimum'] for n in counts.values()),
                'Native counts do not establish the explicitly requested port minimum')
        observed={'project':str(expected_project),'design':str(expected_design),'setup':str(expected_setup),
            'tasks':1,'allocated_cores':4,'configured_gpus':0,'port_stages':stages,
            'native_2d_process_completion_verified':True,'native_3d_matrix_solve_observed':False,
            'native_2d_convergence_verified':False,'port_discretization_statistics':triangles,
            'convergence_limitation':'Profile port-phase completion does not expose achieved DeltaZo; PortAccuracy setting alone is not convergence proof',
            'normal_completion_line':normal+1}
    except (ValueError,TypeError,UnicodeError) as error:errors.append(str(error))
    return {'accepted':bool(observed) and not errors,'observed':observed,'errors':errors,'line_count':len(lines),
        'gpu_use_claimed':False,'native_2d_convergence_verified':False,'scientific_validation_verified':False}

