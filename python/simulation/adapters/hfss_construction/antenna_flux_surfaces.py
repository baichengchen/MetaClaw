"""Read-only signed Poynting quadrature on explicit closed boxes in vacuum.

No CAD object, material, field, or source is added. Each sample is an original
native Calculator export. Quadrature changes are indicators, not error bounds.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

from .antenna_port_fields import parse_scalar

UNIT_REFERENCE = 'https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v242/en/Subsystems/HFSS/Content/ReportsandPostProc/UsingtheFieldsCalculator.htm'
SCHEMA='metaclaw.hfss-closed-vacuum-flux/1'
ANCHORS_SCHEMA='metaclaw.hfss-closed-vacuum-flux-anchors/1'
METHOD='closed_vacuum_box_sampled_complex_e_cross_h_v1'
EXPORT_OPTIONS=['NAME:ExportOption','IncludePtInOutput:=',True,'RefCSName:=','Global','PtInSI:=',True,'FieldInRefCS:=',True]


def require(ok,message):
    if not ok:raise ValueError('HFSS nested flux: '+message)


def intrinsics(frequency_hz):
    """Native Calculator intrinsics for one exact declared frequency at zero phase."""
    require(type(frequency_hz) in (int,float) and math.isfinite(frequency_hz) and frequency_hz>0,
            'Finite positive flux frequency required')
    return ['Freq:=',format(frequency_hz,'.17g')+'Hz','Phase:=','0deg']


def physical_and_exterior(hfss,simir,built):
    request=simir['metadata']['canonical_design']['request'];scene=request['scene']
    selected=set(request['candidate']['conductor_ids'])
    bodies=scene['dielectrics']+[c for c in scene['conductors'] if c['role']=='fixed' or c['id'] in selected]
    bodies=bodies+[{'bounds_m':port['sheet_bounds_m']} for port in scene.get('ports',[])]
    physical=[min(b['bounds_m'][2*a] for b in bodies) if side==0 else max(b['bounds_m'][2*a+1] for b in bodies)
              for a in range(3) for side in (0,1)]
    boundaries=built['open_region_boundaries'];require(len(boundaries)==1,'One measured vacuum exterior required')
    boundary=boundaries[0];require(boundary['readback_verified'] is True,'Actual exterior readback missing')
    units=str(hfss.oeditor.GetModelUnits());scale={'m':1.,'meter':1.,'mm':1e-3,'cm':1e-2,'um':1e-6}.get(units)
    require(scale is not None,'Native exterior length unit unavailable')
    native=boundary['region_bounding_box'];exterior=[native[a+3*side]*scale for a in range(3) for side in (0,1)]
    return physical,exterior


def export_from_request(hfss,simir,built,rf,output_dir,backend):
    request=simir['metadata']['canonical_design']['request']
    physical,exterior=physical_and_exterior(hfss,simir,built)
    return export(hfss,request['hfss_numerics']['nested_flux_boxes'],physical,exterior,rf,output_dir,backend)


def validate_boxes(boxes,physical_bounds,exterior_bounds,*,minimum_levels=2):
    require(isinstance(boxes,list) and boxes,'Explicit closed-box roster required')
    seen=set();result=[]
    for box in boxes:
        require(isinstance(box,dict) and set(box)=={'id','bounds_m','samples_per_axis'},'Unknown box control')
        name=box['id'];bounds=box['bounds_m'];counts=box['samples_per_axis']
        require(isinstance(name,str) and name and name.replace('_','').replace('-','').isalnum()
                and name not in seen,'Box identifiers must be unique safe names')
        seen.add(name)
        require(isinstance(bounds,list) and len(bounds)==6 and all(type(v) in (int,float)
            and math.isfinite(v) for v in bounds),'Finite SI box bounds required')
        require(all(exterior_bounds[2*a]<bounds[2*a]<physical_bounds[2*a]
                    <physical_bounds[2*a+1]<bounds[2*a+1]<exterior_bounds[2*a+1]
                    for a in range(3)), 'Each surface must lie wholly in vacuum and enclose every physical body')
        require(isinstance(counts,list) and len(counts)>=minimum_levels and all(type(n) is int and 4<=n<=512 for n in counts)
                and all(a<b for a,b in zip(counts,counts[1:])), 'Increasing explicit quadrature counts required')
        result.append({'id':name,'bounds_m':list(bounds),'samples_per_axis':list(counts)})
    return result


def _closed_box_quadratures(calc,box,solution,frequency_hz,root,files):
    """One box, one native solution, one exact frequency, every declared level.

    Each face sample is an original native ExportToFile of one Cartesian E/H
    component part under this frequency's own intrinsics. Nothing is reused
    or rescaled across frequencies; the caller owns the object-inventory check.
    """
    quadratures=[]
    for n in box['samples_per_axis']:
        faces=[]
        for axis in range(3):
            u,v=(axis+1)%3,(axis+2)%3
            for side in (0,1):
                points,weight,sign=face_points(box['bounds_m'],axis,side,n)
                base=f"{box['id']}-{n}-axis{axis}-side{side}"
                pts=root/(base+'.pts')
                pts.write_text('Unit=meter\n'+'\n'.join(' '.join(format(x,'.17g') for x in p) for p in points)+'\n')
                files.append(str(pts));components={};values={}
                for quantity in ('E','H'):
                    for component in (u,v):
                        key=quantity+str(component);record={'native_units':'V/m' if quantity=='E' else 'A/m'};parts=[]
                        for part in ('Real','Imag'):
                            fld=root/(base+'-'+key+'-'+part+'.fld')
                            export_call={'solution':solution,'intrinsics':intrinsics(frequency_hz),
                                'options':list(EXPORT_OPTIONS)}
                            operations=[('CalcStack',('clear',)),('EnterQty',(quantity,)),
                                ('CalcOp',(('ScalarX','ScalarY','ScalarZ')[component],)),('CalcOp',(part,))]
                            for method,args in operations:getattr(calc,method)(*args)
                            calc.ExportToFile(str(fld),str(pts),export_call['solution'],
                                export_call['intrinsics'],export_call['options'])
                            calc.CalcStack('clear');parts.append(parse_scalar(fld,points,max_bytes=32*1024*1024));files.append(str(fld))
                            record[part.lower()+'_file']=str(fld)
                            record['operations_'+part.lower()]=[[method,list(args)] for method,args in operations]
                            record['export_'+part.lower()]=export_call
                        values[key]=[complex(a,b) for a,b in zip(*parts)];components[key]=record
                signed=sign*weight*.5*sum((eu*hv.conjugate()-ev*hu.conjugate()).real
                    for eu,ev,hu,hv in zip(values['E'+str(u)],values['E'+str(v)],values['H'+str(u)],values['H'+str(v)]))
                require(math.isfinite(signed),'Nonfinite complex E/H face flux')
                faces.append({'axis':axis,'outward_sign':sign,'sample_count':len(points),
                    'sample_area_weight_m2':weight,'points_file':str(pts),'components':components,'signed_power_w':signed})
        quadratures.append({'samples_per_axis':n,'faces':faces,'outward_power_w':sum(f['signed_power_w'] for f in faces)})
    return quadratures


def _record(box,solution,frequency_hz,physical,exterior,quadratures,files,began):
    return {'schema':SCHEMA,'method':METHOD,
        'box':box,'solution':solution,'frequency_hz':frequency_hz,'phasor':'exp(+jwt)','amplitude_convention':'peak',
        'point_units':'m','component_units':{'E':'V/m','H':'A/m'},'physical_bounds_m':physical,'exterior_bounds_m':exterior,
        'unit_provenance':{'basis':'documented_driven_hfss_mks_contract',
            'native_unit_getter_used':False,'reference':UNIT_REFERENCE},
        'quadratures':quadratures,'production_samples_per_axis':box['samples_per_axis'][-1],
        'radiated_power_w':quadratures[-1]['outward_power_w'],'native_files':files,
        'successive_absolute_change_w':[abs(b['outward_power_w']-a['outward_power_w']) for a,b in zip(quadratures,quadratures[1:])],
        'geometry_modified':False,'fresh_solve_performed':False,'qualified':False,
        'quadrature':'Composite midpoint; outward signed 0.5 Re(E cross conjugate(H)); final declared level',
        'remaining_errors':'Point interpolation, field recovery and quadrature indicators are not rigorous bounds',
        'elapsed_seconds':(time.monotonic_ns()-began)/1e9}


def export_production(hfss,simir,built,rf,output_dir,backend):
    """Measured complex E/H flux on one prospectively frozen vacuum box; exact single 60GHz default."""
    request=simir['metadata']['canonical_design']['request']
    physical,exterior=physical_and_exterior(hfss,simir,built)
    box=validate_boxes([request['hfss_numerics']['radiation_flux_box']],physical,exterior,minimum_levels=1)[0]
    require(rf['frequencies_hz']==[60e9],'Production interior flux requires exact single60GHz')
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns()
    calc=hfss.odesign.GetModule('FieldsReporter');files=[]
    original_objects=sorted(hfss.modeler.object_names)
    quadratures=_closed_box_quadratures(calc,box,rf['solution'],60e9,root,files)
    require(sorted(hfss.modeler.object_names)==original_objects,'Flux sampling changed native object inventory')
    result=_record(box,rf['solution'],60e9,physical,exterior,quadratures,files,began)
    path=root/'closed-vacuum-flux.yaml';result['native_files'].append(str(path));backend.write_json_create_once(path,result)
    return result


def anchor_indices(roster,anchors_hz):
    """Exact RF index of every declared anchor; each must be exactly one native sample."""
    require(isinstance(anchors_hz,list) and anchors_hz and all(a<b for a,b in zip(anchors_hz,anchors_hz[1:])),
            'Explicit increasing anchor roster required')
    indices=[]
    for frequency in anchors_hz:
        matches=[i for i,f in enumerate(roster) if f==frequency]
        require(len(matches)==1,'Anchor is not exactly one native RF sample: '+repr(frequency))
        indices.append(matches[0])
    return indices


def export_production_anchors(hfss,simir,built,rf,anchors_hz,output_dir,backend):
    """Per-anchor production closed-box radiation; each anchor is its own native export set.

    ``anchors_hz`` is the explicit declared power roster. Every anchor's exports
    use that frequency's own Calculator intrinsics against the original solved
    sweep. The versioned container binds ordered frequencies, RF indices, every
    per-anchor box/quadrature/face/raw output and the native solution. It never
    replaces the legacy single-frequency record and never infers radiation.
    """
    request=simir['metadata']['canonical_design']['request']
    physical,exterior=physical_and_exterior(hfss,simir,built)
    box=validate_boxes([request['hfss_numerics']['radiation_flux_box']],physical,exterior,minimum_levels=1)[0]
    roster=list(rf['frequencies_hz']);indices=anchor_indices(roster,anchors_hz)
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns()
    calc=hfss.odesign.GetModule('FieldsReporter');files=[];records=[]
    original_objects=sorted(hfss.modeler.object_names)
    for index,frequency in zip(indices,anchors_hz):
        folder=root/f'{index:03d}-{format(frequency,".17g")}Hz';folder.mkdir(exist_ok=False)
        anchor_files=[];anchor_began=time.monotonic_ns()
        quadratures=_closed_box_quadratures(calc,box,rf['solution'],frequency,folder,anchor_files)
        require(sorted(hfss.modeler.object_names)==original_objects,'Flux sampling changed native object inventory')
        record=_record(box,rf['solution'],frequency,physical,exterior,quadratures,anchor_files,anchor_began)
        record['rf_index']=index
        path=folder/'closed-vacuum-flux.yaml';record['native_files'].append(str(path));backend.write_json_create_once(path,record)
        records.append(record);files.extend(record['native_files'])
    require(len(set(files))==len(files),'Anchor exports must be distinct native files')
    result={'schema':ANCHORS_SCHEMA,'method':METHOD,'box':box,'solution':rf['solution'],
        'rf_frequencies_hz':roster,'frequencies_hz':list(anchors_hz),'rf_indices':indices,
        'phasor':'exp(+jwt)','amplitude_convention':'peak','physical_bounds_m':physical,'exterior_bounds_m':exterior,
        'anchors':records,'radiated_power_w':[r['radiated_power_w'] for r in records],'native_files':files,
        'geometry_modified':False,'fresh_solve_performed':False,'qualified':False,
        'selection':'Each anchor is one exact native RF sample with its own Calculator exports; no interpolation or reuse across frequencies',
        'elapsed_seconds':(time.monotonic_ns()-began)/1e9}
    path=root/'closed-vacuum-flux-anchors.yaml';result['native_files'].append(str(path));backend.write_json_create_once(path,result)
    return result


def face_points(bounds,axis,side,n):
    require(axis in (0,1,2) and side in (0,1) and type(n) is int and n>0,'Invalid Cartesian face')
    uv=[i for i in range(3) if i!=axis]
    area=(bounds[2*uv[0]+1]-bounds[2*uv[0]])*(bounds[2*uv[1]+1]-bounds[2*uv[1]])
    require(area>0,'Face area must be positive')
    result=[]
    for j in range(n):
        for i in range(n):
            point=[0.,0.,0.];point[axis]=bounds[2*axis+side]
            for a,index in zip(uv,(i,j)):
                point[a]=bounds[2*a]+(bounds[2*a+1]-bounds[2*a])*(index+.5)/n
            result.append(point)
    return result,area/n**2,2*side-1


def export(hfss,boxes,physical_bounds,exterior_bounds,rf,output_dir,backend):
    boxes=validate_boxes(boxes,physical_bounds,exterior_bounds)
    require(rf['frequencies_hz']==[60e9],'Exact single60GHz diagnostic required')
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns()
    calc=hfss.odesign.GetModule('FieldsReporter');files=[];results=[]
    original_objects=sorted(hfss.modeler.object_names)
    for box in boxes:
        quadratures=[]
        for n in box['samples_per_axis']:
            faces=[]
            for axis in range(3):
                for side in (0,1):
                    points,weight,sign=face_points(box['bounds_m'],axis,side,n)
                    base=f"{box['id']}-{n}-axis{axis}-side{side}"
                    pts=root/(base+'.pts');fld=root/(base+'.fld')
                    pts.write_text('Unit=meter\n'+'\n'.join(' '.join(format(v,'.17g') for v in p) for p in points)+'\n')
                    operations=[('CalcStack',('clear',)),('EnterQty',('Poynting',)),
                        ('CalcOp',('Real',)),('CalcOp',(('ScalarX','ScalarY','ScalarZ')[axis],))]
                    for method,args in operations:getattr(calc,method)(*args)
                    calc.ExportToFile(str(fld),str(pts),rf['solution'],['Freq:=','60000000000Hz','Phase:=','0deg'],
                        ['NAME:ExportOption','IncludePtInOutput:=',True,'RefCSName:=','Global','PtInSI:=',True,'FieldInRefCS:=',True])
                    calc.CalcStack('clear');values=parse_scalar(fld,points,max_bytes=32*1024*1024)
                    signed=sign*weight*sum(values)
                    require(math.isfinite(signed),'Nonfinite signed face flux')
                    files.extend([str(pts),str(fld)])
                    faces.append({'axis':axis,'outward_sign':sign,'sample_count':len(points),
                        'sample_area_weight_m2':weight,'signed_power_w':signed,'native_field_file':str(fld),
                        'native_point_file':str(pts),'native_quantity':'Real(Poynting) Cartesian component',
                        'native_quantity_units':'W/m^2, native SI Poynting definition',
                        'operations':[[method,list(args)] for method,args in operations]})
            quadratures.append({'samples_per_axis':n,'faces':faces,'outward_power_w':sum(f['signed_power_w'] for f in faces)})
        results.append({**box,'quadratures':quadratures,'successive_absolute_change_w':[
            abs(b['outward_power_w']-a['outward_power_w']) for a,b in zip(quadratures,quadratures[1:])]})
    require(sorted(hfss.modeler.object_names)==original_objects,'Field sampling changed native object inventory')
    result={'schema':'metaclaw.hfss-nested-vacuum-flux/1','solution':rf['solution'],'frequency_hz':60e9,
        'boxes':results,'physical_bounds_m':physical_bounds,'exterior_bounds_m':exterior_bounds,
        'native_files':files,'geometry_modified':False,'fresh_solve_performed':False,
        'quadrature':'Independent composite midpoint quadrature on six signed Cartesian faces',
        'remaining_errors':'Point interpolation, field recovery and quadrature remain numerical indicators; no rigorous bound',
        'elapsed_seconds':(time.monotonic_ns()-began)/1e9,'qualified':False}
    path=root/'nested-vacuum-flux.yaml';backend.write_json_create_once(path,result)
    result['native_files'].append(str(path));return result
