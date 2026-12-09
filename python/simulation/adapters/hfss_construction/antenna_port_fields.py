"""Read-only point sampling of the existing antenna aperture; no added geometry."""
from __future__ import annotations

import math
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError('HFSS aperture observation: ' + message)


def points(port, n):
    bounds = port['sheet_bounds_m']; start, end = port['integration_line_m']
    active = [i for i in range(3) if start[i] != end[i]]
    normal = [i for i in range(3) if bounds[2*i] == bounds[2*i+1]]
    require(len(active) == len(normal) == 1 and active[0] != normal[0],
            'Axis-aligned line in one rectangular aperture is required')
    axis = active[0]; width = next(i for i in range(3) if i not in (axis, normal[0]))
    require(start[normal[0]]==end[normal[0]]==bounds[2*normal[0]]
            and bounds[2*width]<=start[width]==end[width]<=bounds[2*width+1],
            'Integration line must lie on the actual aperture plane and within its width')
    require(type(n) is int and 4 <= n <= 128, 'Invalid explicit midpoint count')
    require(sorted((start[axis], end[axis])) == [bounds[2*axis], bounds[2*axis+1]],
            'Integration line must span the declared aperture')
    rows = []
    for j in range(n):
        for i in range(n):
            point = list(start)
            point[axis] = start[axis]+(end[axis]-start[axis])*(i+.5)/n
            point[width] = bounds[2*width]+(bounds[2*width+1]-bounds[2*width])*(j+.5)/n
            rows.append(point)
    return rows, axis, width, (end[axis]-start[axis])/n


def sample_vector(calc, sample, rf, root, label):
    """Retain exact SI locations and all native real/imaginary E components."""
    point_file=root/('points-'+label+'.pts')
    from .units import native_length_unit
    point_file.write_text('Unit='+native_length_unit('m')+'\n'+'\n'.join(
        ' '.join(format(v,'.17g') for v in p) for p in sample)+'\n')
    files=[str(point_file)];vector={}
    for component_axis in range(3):
        components=[]
        for part in ('Real','Imag'):
            path=root/f'E{component_axis}-{part}-{label}.fld'
            calc.CalcStack('clear');calc.EnterQty('E');calc.CalcOp(('ScalarX','ScalarY','ScalarZ')[component_axis]);calc.CalcOp(part)
            calc.ExportToFile(str(path),str(point_file),rf['solution'],['Freq:=','60000000000Hz','Phase:=','0deg'],
                ['NAME:ExportOption','IncludePtInOutput:=',True,'RefCSName:=','Global','PtInSI:=',True,'FieldInRefCS:=',True])
            calc.CalcStack('clear')
            components.append(parse_scalar(path,sample));files.append(str(path))
        vector[component_axis]=[complex(a,b) for a,b in zip(*components)]
    return vector,files


def parse_scalar(path, expected, *, max_bytes=8*1024*1024):
    """Require native scalar rows at every requested point in their given order."""
    path = Path(path)
    require(type(max_bytes) is int and 0<max_bytes<=32*1024*1024,'Invalid explicit native scalar byte bound')
    require(path.is_file() and 0 < path.stat().st_size <= max_bytes, 'Missing bounded native scalar file')
    rows = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        parts = re.split(r'[\s,]+', line.strip())
        if not parts or not re.match(r'^[+-]?(?:\d|\.\d)', parts[0]):
            continue
        require(len(parts) == 4, 'Native point scalar row is not XYZ plus one scalar')
        try: row = [float(part) for part in parts]
        except ValueError as exc: raise ValueError('Non-numeric native point scalar') from exc
        require(all(math.isfinite(v) for v in row), 'Nonfinite native point scalar')
        rows.append(row)
    require(len(rows) == len(expected), 'Native point scalar count differs')
    require(all(all(abs(a-b) <= 1e-12 for a,b in zip(row[:3], point))
                for row,point in zip(rows,expected)), 'Native sample coordinates differ from SI points')
    return [row[3] for row in rows]


def export(hfss, simir, rf, output_dir, *, offset_m=0.):
    """Two independent midpoint quadratures of the same unchanged port plane."""
    scene = simir['metadata']['canonical_design']['request']['scene']
    require(scene['frequencies_hz'] == [60e9] and len(scene['ports']) == 1, 'One exact 60GHz port required')
    port = scene['ports'][0]; root = Path(output_dir); root.mkdir(parents=True, exist_ok=False)
    require(type(offset_m) in (float,int) and math.isfinite(offset_m),
            'Normal offset must be an explicit finite signed SI distance')
    normal=next(i for i in range(3) if port['sheet_bounds_m'][2*i]==port['sheet_bounds_m'][2*i+1])
    calc = hfss.odesign.GetModule('FieldsReporter')
    records = []; files = []; line_records=[]
    for n in (16,32):
        sample, axis, width, delta = points(port,n)
        for point in sample:point[normal]+=offset_m
        vector,paths=sample_vector(calc,sample,rf,root,str(n));files.extend(paths)
        start,end=port['integration_line_m']
        line_points=[[start[k]+(end[k]-start[k])*(i+.5)/n+(offset_m if k==normal else 0.)
                      for k in range(3)] for i in range(n)]
        line_vector,paths=sample_vector(calc,line_points,rf,root,'integration-line-'+str(n));files.extend(paths)
        line_voltage=delta*sum(line_vector[axis])
        line_records.append({'samples':n,'points_m':line_points,'quadrature':'midpoint on the declared integration line',
            'voltage_ri':[line_voltage.real,line_voltage.imag],
            'electric_vector_ri_v_m':{str(k):[[v.real,v.imag] for v in values] for k,values in line_vector.items()}})
        field = vector[axis]
        voltages = [delta*sum(field[j*n:(j+1)*n]) for j in range(n)]
        average = sum(voltages)/n
        require(abs(average)>1e-30, 'Zero aperture-average voltage is ill-conditioned')
        mean_field=sum(field)/len(field)
        require(abs(mean_field)>1e-30,'Zero aperture-average field is ill-conditioned')
        line_fields=[sum(field[j*n:(j+1)*n])/n for j in range(n)]
        vector_profiles={}
        for component_axis,values in vector.items():
            mean=sum(values)/len(values)
            vector_profiles['xyz'[component_axis]]={'mean_ri_v_m':[mean.real,mean.imag],
                'max_absolute_magnitude_v_m':max(abs(v) for v in values),
                'max_relative_point_deviation':max(abs(v/mean-1) for v in values) if abs(mean)>1e-30 else None}
        records.append({'samples_per_axis': n, 'quadrature': 'midpoint in gap and aperture width',
            'driven_axis':axis,'electric_vector_component_profiles':vector_profiles,
            'transverse_axis': width, 'transverse_positions_m': [sample[j*n][width] for j in range(n)],
            'line_voltage_ri': [[v.real,v.imag] for v in voltages],
            'area_average_voltage_ri': [average.real,average.imag],
            'mean_gap_field_ri_v_m':[mean_field.real,mean_field.imag],
            'relative_pointwise_field_deviation_max':max(abs(v/mean_field-1) for v in field),
            'relative_within_line_field_deviation_max':max(
                abs(field[j*n+i]/line_fields[j]-1) for j in range(n) for i in range(n))
                if all(abs(v)>1e-30 for v in line_fields) else None,
            'relative_branch_deviation_max': max(abs(v/average-1) for v in voltages)})
    s = complex(*rf['s11'][0]); modal_voltage = math.sqrt(2*port['reference_ohm'])*(1+s)
    a,b = [complex(*r['area_average_voltage_ri']) for r in records]
    return {'schema': 'metaclaw.hfss-antenna-port-field-observation/1', 'native_files': files,
        'frequency_hz': 60e9, 'reference_plane_m': port['sheet_bounds_m'], 'geometry_modified': False,
        'sample_plane_normal_axis':normal,'positive_normal_offset_m':offset_m,
        'is_port_plane':offset_m==0,
        'actual_integration_line_quadratures':line_records,
        'on_sheet_normal_component_interpretation':
            'Two-valued at dielectric interface and source sheet; element-side selection is not established' if offset_m==0 else 'Sampled away from the source sheet',
        'native_incident_power_w': 1., 'quadratures': records,
        'quadrature_relative_change': abs(a-b)/max(abs(b),1e-30),
        'modal_voltage_from_s_ri': [modal_voltage.real,modal_voltage.imag],
        'field_to_modal_voltage_relative_difference': abs(b-modal_voltage)/max(abs(modal_voltage),1e-30) if offset_m==0 else None,
        'integration_line_to_modal_voltage_relative_difference':abs(complex(*line_records[-1]['voltage_ri'])-modal_voltage)/max(abs(modal_voltage),1e-30) if offset_m==0 else None,
        'port_equivalence_qualified': False,
        'interpretation': 'Native E samples on the declared plane; an offset plane is a separate field diagnostic and cannot establish terminal voltage or alter the reference plane'}
