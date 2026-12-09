"""Small retained-field probe of native complex-vector layout and equivalence.

This diagnostic never replaces a required production export. Each candidate
native column layout is tested against separately exported scalar components.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re
import time

from .antenna_flux_surfaces import physical_and_exterior,UNIT_REFERENCE
from .antenna_port_fields import parse_scalar

INTRINSICS=['Freq:=','60000000000Hz','Phase:=','0deg']
OPTIONS=['NAME:ExportOption','IncludePtInOutput:=',True,'RefCSName:=','Global',
    'PtInSI:=',True,'FieldInRefCS:=',True]


def require(ok,message):
    if not ok:raise ValueError('HFSS complex-vector probe: '+message)


def controls(value):
    require(isinstance(value,dict) and set(value)=={'points_m'},'Explicit point roster required')
    points=value['points_m']
    require(isinstance(points,list) and 2<=len(points)<=64,'Two through64 diagnostic points required')
    require(all(isinstance(p,list) and len(p)==3 and all(type(v) in (int,float)
        and math.isfinite(v) for v in p) for p in points),'Finite SI points required')
    require(len({tuple(p) for p in points})==len(points),'Diagnostic points must be distinct')
    return deepcopy(value)


def parse_vector(path,expected,quantity):
    """Accept only an explicitly labeled XYZ plus six-column complex vector.

Column order remains unresolved until all components match scalar exports;
unknown native formats are retained as failures rather than guessed.
"""
    path=Path(path)
    require(path.is_file() and 0<path.stat().st_size<=1024*1024,'Missing bounded complex-vector file')
    rows=[];headers=[]
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        text=line.strip();parts=re.split(r'[\s,]+',text)
        if not text:continue
        if not re.match(r'^[+-]?(?:\d|\.\d)',parts[0]):
            headers.append(text);continue
        require(len(parts)==9,'Native vector row is not XYZ plus six components')
        try:row=[float(v) for v in parts]
        except ValueError as exc:raise ValueError('Native vector contains nonnumeric values') from exc
        require(all(math.isfinite(v) for v in row),'Native vector contains nonfinite values')
        rows.append(row)
    compact=[''.join(h.split()) for h in headers]
    vector_name='<'+','.join(quantity+a for a in 'xyz')+'>'
    require(any(re.search(r'(?:ComplexVector|VectorComplex)data',h,re.I)
        and vector_name in h for h in compact),'Native complex-vector header does not establish quantity/type')
    require(len(rows)==len(expected),'Native complex-vector point count differs')
    require(all(all(abs(a-b)<=1e-12 for a,b in zip(row[:3],p)) for row,p in zip(rows,expected)),
        'Native complex-vector coordinates differ from requested SI points')
    return {'headers':headers,'rows':rows}


def compare_layouts(parsed,scalars):
    require(isinstance(parsed,dict) and isinstance(parsed.get('rows'),list) and parsed['rows']
        and set(scalars)=={0,1,2} and all(set(scalars[a])=={'Real','Imag'}
            and all(len(scalars[a][part])==len(parsed['rows']) for part in ('Real','Imag')) for a in range(3)),
        'Complete scalar and vector rosters required for layout comparison')
    layouts={'interleaved_real_imag':[(0,1),(2,3),(4,5)],
        'real_xyz_then_imag_xyz':[(0,3),(1,4),(2,5)]}
    candidates={}
    for name,indices in layouts.items():
        differences=[]
        for axis,(real,imag) in enumerate(indices):
            for row,r,i in zip(parsed['rows'],scalars[axis]['Real'],scalars[axis]['Imag']):
                differences.extend((abs(row[3+real]-r),abs(row[3+imag]-i)))
        candidates[name]={'max_absolute_component_difference':max(differences),
            'all_components_exactly_equal':all(v==0. for v in differences)}
    matches=[name for name,value in candidates.items() if value['all_components_exactly_equal']]
    return {'candidates':candidates,'uniquely_verified_layout':matches[0] if len(matches)==1 else None,
        'exact_component_agreement':len(matches)==1}


def export_from_request(hfss,simir,built,rf,output_dir,backend,*,project_path):
    from .antenna_power import source_readback
    request=simir['metadata']['canonical_design']['request']
    spec=controls(request['hfss_numerics']['complex_vector_probe'])
    require('retained_export' in request['hfss_numerics'] and rf['frequencies_hz']==[60e9],
        'Probe requires retained exact60GHz fields')
    physical,exterior=physical_and_exterior(hfss,simir,built)
    require(all(all(exterior[2*a]<p[a]<exterior[2*a+1] for a in range(3))
        and any(p[a]<physical[2*a] or p[a]>physical[2*a+1] for a in range(3)) for p in spec['points_m']),
        'Probe points must be strictly inside vacuum exterior and outside all physical bounds')
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns();files=[]
    record={'schema':'metaclaw.hfss-complex-vector-probe/1','status':'running','controls':spec,
        'solution':rf['solution'],'frequency_hz':60e9,'phasor':'exp(+jwt)','amplitude_convention':'peak',
        'point_units':'m','component_units':{'E':'V/m','H':'A/m'},'production_timing_eligible':False,
        'fresh_solve_performed':False,'geometry_modified':False,'scientifically_qualified':False,
        'exact_component_agreement':False,
        'unit_provenance':{'basis':'documented_driven_hfss_mks_contract','native_unit_getter_used':False,
            'reference':UNIT_REFERENCE},'quantities':{},'native_files':files,'errors':[]}
    point_file=root/'identical-points.pts'
    point_file.write_text('Unit=meter\n'+'\n'.join(' '.join(format(v,'.17g') for v in p)
        for p in spec['points_m'])+'\n');files.append(str(point_file))
    before=source_readback(hfss,project_path);record['native_source_before']=before
    objects=sorted(hfss.modeler.object_names);calc=hfss.odesign.GetModule('FieldsReporter')
    state_error=None
    try:
        for quantity in ('E','H'):
            row={'native_units':record['component_units'][quantity],'scalar_components':{},'vector_exports':[]}
            record['quantities'][quantity]=row;scalars={}
            def native_export(path,operations):
                calc.CalcStack('clear');calc.EnterQty(quantity)
                for op in operations:calc.CalcOp(op)
                calc.ExportToFile(str(path),str(point_file),rf['solution'],list(INTRINSICS),list(OPTIONS))
                calc.CalcStack('clear');files.append(str(path))
                return {'path':str(path),'operations':[['CalcStack',['clear']],['EnterQty',[quantity]]]
                    +[['CalcOp',[op]] for op in operations],
                    'solution':rf['solution'],'intrinsics':list(INTRINSICS),'options':list(OPTIONS)}
            vector_path=root/(quantity+'-complex-vector-before.fld')
            row['vector_exports'].append(native_export(vector_path,[]))
            # Retain every scalar even if the vector format is unsupported.
            for axis in range(3):
                scalar={};scalars[axis]={}
                for part in ('Real','Imag'):
                    path=root/(quantity+str(axis)+'-'+part+'.fld')
                    scalar[part]=native_export(path,[('ScalarX','ScalarY','ScalarZ')[axis],part])
                    scalars[axis][part]=parse_scalar(path,spec['points_m'])
                row['scalar_components'][str(axis)]=scalar
            repeat=root/(quantity+'-complex-vector-after.fld')
            row['vector_exports'].append(native_export(repeat,[]))
            try:
                parsed=parse_vector(vector_path,spec['points_m'],quantity)
                repeated=parse_vector(repeat,spec['points_m'],quantity)
                row['observed_headers']=parsed['headers'];row['observed_row_width']=9
                row['vector_repeat_rows_exactly_equal']=parsed['rows']==repeated['rows']
                row['layout_comparison']=compare_layouts(parsed,scalars)
                require(row['vector_repeat_rows_exactly_equal'],'Repeated native vector rows changed')
            except Exception as exc:
                row['parse_error']={'type':type(exc).__name__,'message':str(exc)}
                record['errors'].append({'quantity':quantity,**row['parse_error']})
        record['exact_component_agreement']=all(q.get('layout_comparison',{}).get('exact_component_agreement') is True
            for q in record['quantities'].values())
        record['status']='failed' if record['errors'] else 'completed'
    except Exception as exc:
        record['status']='failed';record['errors'].append({'type':type(exc).__name__,'message':str(exc)})
    finally:
        try:
            after=source_readback(hfss,project_path);record['native_source_after']=after
            require(after==before and sorted(hfss.modeler.object_names)==objects,
                'Native source or object roster changed during read-only probe')
            record['native_source_unchanged']=True
        except Exception as exc:
            state_error=exc;record['status']='failed'
            record['errors'].append({'type':type(exc).__name__,'message':str(exc)})
        record['elapsed_seconds']=(time.monotonic_ns()-began)/1e9
        path=root/'complex-vector-probe.yaml';files.append(str(path));backend.write_json_create_once(path,record)
    if state_error is not None:raise state_error
    return record
