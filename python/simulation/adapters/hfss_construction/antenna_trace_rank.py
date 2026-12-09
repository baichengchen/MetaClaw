"""Auxiliary plane-wave/port trace comparison on a native imported final mesh.

The original physical case and its saved answer remain separate. This diagnostic
has another source and never supplies primary S/power or performance evidence.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import time
import traceback

from . import antenna_isolation,antenna_port_fields


def require(ok,message):
    if not ok:raise ValueError('HFSS trace rank: '+message)


CURRENT_SCHEMA='metaclaw.hfss-source-neutral-port-current/1'
CURRENT_REFERENCE_SCHEMA='metaclaw.hfss-source-neutral-port-current-reference/1'
CURRENT_MAX_BYTES=64*1024*1024
VOLTAGE_SCHEMA='metaclaw.hfss-auxiliary-port-trace/2'
VOLTAGE_REFERENCE_SCHEMA='metaclaw.hfss-source-neutral-port-voltage-reference/1'
_STORAGE_TYPES={
    'current':(CURRENT_SCHEMA,CURRENT_REFERENCE_SCHEMA,'source-neutral-current.yaml',CURRENT_MAX_BYTES),
    'voltage':(VOLTAGE_SCHEMA,VOLTAGE_REFERENCE_SCHEMA,'auxiliary-trace.yaml',16*1024*1024)}


def owned_terminal_path(path,folder,kind,quantity):
    """A terminal receipt has one fixed, unlinked path under this extraction."""
    require(quantity in _STORAGE_TYPES,'Unknown terminal artifact quantity')
    _,_,filename,max_bytes=_STORAGE_TYPES[quantity]
    require(kind in ('port','plane1','plane2'),'Unknown terminal source kind')
    path=Path(path);folder=Path(folder)
    require(path.is_absolute() and folder.is_absolute() and '..' not in path.parts
        and '..' not in folder.parts,'Current artifact path must be absolute without traversal')
    require(path==folder/(kind+'-'+quantity)/filename,
        'Current artifact escaped its source-owned location')
    for item in (path,*path.parents):
        require(not item.is_symlink() and not getattr(item.lstat(),'st_file_attributes',0)&0x400,
            'Current artifact path contains a link or reparse point')
    require(path.is_file() and path.stat().st_nlink==1 and 0<path.stat().st_size<=max_bytes,
        'Current artifact must be one bounded, unlinked regular file')
    return path


def terminal_artifact_reference(current,folder,kind,context,*,quantity):
    """Keep raw terminal samples once; native report carries an owned identity."""
    from .canonical_design import file_record
    require(quantity in _STORAGE_TYPES,'Unknown terminal artifact quantity')
    schema,ref_schema,filename,_=_STORAGE_TYPES[quantity]
    path=owned_terminal_path(Path(folder)/(kind+'-'+quantity)/filename,folder,kind,quantity)
    require(current.get('schema')==schema and current.get('source_context')==context
        and context.get('source_kind')==kind and current.get('solution')==context['solution'],
        'Current artifact source/owner differs from its native extraction')
    require(current.get('native_files',[]).count(str(path))==1,
        'Current artifact missing or repeated in its export manifest')
    return dict(schema=ref_schema,storage='owned_yaml_artifact',record_schema=schema,
        artifact=file_record(path),source_kind=kind,analysis_owner_run_id=context['analysis_owner_run_id'],
        analysis_owner_native_root=context['analysis_owner_native_root'],solution=context['solution'])


def read_terminal_artifact(value,folder,kind,context,exported_files,*,quantity):
    """Closed reference storage, plus the retained legacy inline representation."""
    from .canonical_design import file_record
    from .data_protocol import object_bytes
    require(quantity in _STORAGE_TYPES,'Unknown terminal artifact quantity')
    schema,ref_schema,_,max_bytes=_STORAGE_TYPES[quantity]
    require(isinstance(value,dict),'Current storage must be a mapping')
    if value.get('schema')==schema:
        require(value.get('source_context')==context or quantity=='voltage' and 'source_context' not in value,
            'Legacy inline terminal source/owner differs')
        return value
    require(set(value)=={'schema','storage','record_schema','artifact','source_kind',
        'analysis_owner_run_id','analysis_owner_native_root','solution'}
        and value.get('schema')==ref_schema and value.get('storage')=='owned_yaml_artifact'
        and value.get('record_schema')==schema,'Unknown or ambiguous current artifact storage')
    require(value['source_kind']==kind==context.get('source_kind') and all(value[key]==context[key]
        for key in ('analysis_owner_run_id','analysis_owner_native_root','solution')),
        'Referenced current source/owner differs')
    identity=value['artifact']
    require(isinstance(identity,dict) and set(identity)=={'path','sha256','size'}
        and type(identity['size']) is int and 0<identity['size']<=max_bytes,
        'Current artifact identity is malformed or outside its byte budget')
    path=owned_terminal_path(identity['path'],folder,kind,quantity)
    require(str(path) in exported_files,'Current artifact absent from aggregate export manifest')
    require(path.stat().st_size==identity['size'] and file_record(path)==identity,
        'Current artifact identity changed or was truncated')
    # Existing native codec: 64 MiB, one million nodes, depth 64. No global increase.
    current=object_bytes(path.read_bytes(),'Source-neutral terminal artifact',max_bytes=max_bytes)
    require(current.get('schema')==schema and current.get('source_context')==context
        and current.get('solution')==context['solution'],'Current artifact payload source/owner differs')
    require(isinstance(current.get('native_files'),list) and str(path) not in current['native_files']
        and all(p in exported_files for p in current['native_files']),
        'Current raw samples missing from aggregate manifest or receipt self-references')
    # The producer appends its receipt to the returned inventory after serialization.
    # Restore that inventory convention without changing the retained file.
    current['native_files'].append(str(path))
    return current


def current_artifact_reference(current,folder,kind,context):
    return terminal_artifact_reference(current,folder,kind,context,quantity='current')


def read_current_artifact(value,folder,kind,context,exported_files):
    return read_terminal_artifact(value,folder,kind,context,exported_files,quantity='current')


def diagnostic_model_tree(payload,design_name,*,allowed_designs=None):
    """Select one exact design in this owned original/duplicate diagnostic only."""
    from metaclaw_core.aedt_edit.document import AedtDocument
    from .saved_planar import _model_tree
    require(isinstance(payload,bytes) and 0<len(payload)<=32*1024*1024
        and len(payload.splitlines())<=250000,'Saved diagnostic project exceeds parser budget')
    allowed=set(allowed_designs) if allowed_designs is not None else {'HFSSDesign1','MC_TraceRank'}
    require('HFSSDesign1' in allowed and design_name in allowed,'Unexpected diagnostic design name')
    document=AedtDocument(payload);models={}
    for span in document._blocks:
        if span.path!=('AnsoftProject','HFSSModel'):continue
        raw=payload[span.start:span.end]
        # The design Name is a direct scalar before any model child block.
        header=raw.splitlines()[1:];direct=[]
        for line in header:
            if line.lstrip().startswith((b'$begin ',b'$end ')):break
            direct.append(line)
        names=re.findall(rb"^\s*Name='((?:''|[^'])*)'\s*$",b'\n'.join(direct),re.M)
        require(len(names)==1,'Saved diagnostic design name is absent or ambiguous')
        name=names[0].replace(b"''",b"'").decode('utf-8')
        require(name not in models,'Duplicate saved diagnostic design name')
        models[name]=raw
    require('HFSSDesign1' in models and set(models)<=allowed
        and design_name in models,'Saved diagnostic design roster differs')
    # Keep the existing single-model parser and all its strict grammar checks.
    return _model_tree(b"$begin 'AnsoftProject'\n"+models[design_name]+b"\n$end 'AnsoftProject'\n",design_name)


def physical_values(value):
    """Saved line locations differ between copied blocks; physics does not."""
    if isinstance(value,dict):return {k:physical_values(v) for k,v in value.items() if k!='line'}
    if isinstance(value,list):return [physical_values(v) for v in value]
    return value


def wave_controls(value):
    require(isinstance(value,dict) and set(value)=={'polarization','propagation_vector','origin_m','amplitude_v_m'},
        'Explicit auxiliary wave controls required')
    for key in ('polarization','propagation_vector','origin_m'):
        require(isinstance(value[key],list) and len(value[key])==3 and all(type(v) in (float,int)
            and math.isfinite(v) for v in value[key]),'Explicit finite source vector required')
    for key in ('polarization','propagation_vector'):
        require(abs(sum(v*v for v in value[key])-1)<=1e-12,'Source direction must be unit length')
    require(abs(sum(a*b for a,b in zip(value['polarization'],value['propagation_vector'])))<=1e-12,
            'Plane electric field must be transverse')
    require(type(value['amplitude_v_m']) in (float,int) and math.isfinite(value['amplitude_v_m'])
            and value['amplitude_v_m']>0,'Positive finite auxiliary amplitude required')
    return value


def controls(value):
    require(isinstance(value,dict) and set(value)=={'waves','samples_per_axis'},'Explicit auxiliary source controls required')
    require(isinstance(value['waves'],list) and len(value['waves'])==2,'Two distinct auxiliary plane waves required')
    for wave in value['waves']:wave_controls(wave)
    require(value['waves'][0]['propagation_vector']!=value['waves'][1]['propagation_vector']
        and value['waves'][0]['polarization']!=value['waves'][1]['polarization'],
        'Auxiliary waves must differ in both angle and polarization')
    ns=value['samples_per_axis']
    require(isinstance(ns,list) and len(ns)>=2 and all(type(n) is int and 4<=n<=128 for n in ns)
            and all(a<b for a,b in zip(ns,ns[1:])),'Increasing explicit trace quadratures required')
    return value


def source_arguments(kind,spec):
    require(kind in ('port','plane1','plane2'),'Unknown diagnostic excitation')
    return [['FieldType:=','TotalFields','IncludePortPostProcessing:=',False,'SpecifySystemPower:=',False],
        ['Name:=','P1:1','Magnitude:=','1W' if kind=='port' else '0W','Phase:=','0deg']]+[
        ['Name:=','MC_TracePlane'+str(i),'Magnitude:=',
         format(wave['amplitude_v_m'] if kind=='plane'+str(i) else 0.,'.17g')+'V_per_meter','Phase:=','0deg']
        for i,wave in enumerate(spec['waves'],1)]


def saved_source(path,design_name,kind,spec):
    from .saved_planar import child
    from .saved_plane_wave import _source_entry
    from .saved_cylinder import _position
    model=diagnostic_model_tree(Path(path).read_bytes(),design_name);solutions=child(model,'Solutions')
    attributes=solutions['assignments']
    require(attributes.get('FieldType')=='TotalFields' and attributes.get('IncludePortPostProcessing')=='false'
            and attributes.get('UseSpecifiedIncidentPower')=='false','Actual saved total-field/source normalization differs')
    boundaries=child(child(model,'BoundarySetup'),'Boundaries')
    by_name={node['name']:node for node in boundaries['children']}
    require(by_name['P1']['assignments']['BoundType']=='Lumped Port','Source kinds differ')
    flags={'IsCartesian':'true','IsPropagating':'true','IsEvanescent':'false','IsEllipticallyPolarized':'false'}
    expected={by_name['P1']['assignments']['ID']:'1W' if kind=='port' else '0W'};actual_waves=[]
    for i,wanted in enumerate(spec['waves'],1):
        wave=by_name['MC_TracePlane'+str(i)]['assignments']
        require(wave['BoundType']=='Plane Incident Wave' and all(wave.get(k)==v for k,v in flags.items()),
            'Native auxiliary wave type differs')
        actual={'polarization':[float(wave['Eo'+axis]) for axis in 'XYZ'],
            'propagation_vector':[float(wave['k'+axis]) for axis in 'XYZ'],
            'origin_m':[float(_position(wave['Origin'+axis],'m')) for axis in 'XYZ']}
        require(all(all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15) for a,b in zip(actual[k],wanted[k]))
            for k in actual),'Native auxiliary polarization, propagation or origin differs')
        actual_waves.append(actual)
        expected[wave['ID']]=format(wanted['amplitude_v_m'] if kind=='plane'+str(i) else 0.,'.17g')+'V_per_meter'
    rows=[_source_entry(row) for row in solutions['calls'] if row['name']=='SourceEntry']
    require(len(rows)==3 and {r['ID'] for r in rows}==set(expected),'Native source roster differs')
    for row in rows:
        from .quantities import quantities_equal
        require(quantities_equal(expected[row['ID']], row['Magnitude'], rel_tol=0, abs_tol=0)
                and quantities_equal('0deg', row['Phase'], rel_tol=0, abs_tol=0)
                and row['Terminal']==row['Terminated']=='false','Actual source amplitude/phase/termination differs')
    return {'native_solutions_attributes':attributes,'native_source_entries':rows,
        'port_boundary':by_name['P1'],'plane_boundaries':[by_name['MC_TracePlane'+str(i)] for i in (1,2)],
        'actual_wave_vectors':actual_waves,
        'field_type':'TotalFields','normalization':'Measured integration-line voltage only; no S-based terminal voltage or1W plane-wave normalization'}


def sample(hfss,scene,solution,root,counts,backend,*,field_type='TotalFields',source_context=None):
    root=Path(root);root.mkdir(exist_ok=False);port=scene['ports'][0]
    calc=hfss.odesign.GetModule('FieldsReporter');files=[];records=[]
    rf={'solution':solution}
    for n in counts:
        locations,axis,width,delta=antenna_port_fields.points(port,n)
        vector,paths=antenna_port_fields.sample_vector(calc,locations,rf,root,'aperture-'+str(n));files.extend(paths)
        start,end=port['integration_line_m'];line=[[a+(b-a)*(i+.5)/n for a,b in zip(start,end)] for i in range(n)]
        lv,paths=antenna_port_fields.sample_vector(calc,line,rf,root,'line-'+str(n));files.extend(paths)
        voltage=delta*sum(lv[axis]);absolute_sum=abs(delta)*sum(abs(v) for v in lv[axis])
        roundoff_floor=math.ulp(1.)*n*absolute_sum
        require(absolute_sum>0 and abs(voltage)>roundoff_floor,'Auxiliary terminal voltage is numerically ill-conditioned')
        # Divide by complex V, preserving source phase, not merely its magnitude.
        normalized={str(key):[[(v/voltage).real,(v/voltage).imag] for v in values] for key,values in vector.items()}
        records.append({'samples_per_axis':n,'driven_axis':axis,'transverse_axis':width,
            'integration_line_voltage_ri':[voltage.real,voltage.imag],
            'conditioning':{'voltage_magnitude_v':abs(voltage),'absolute_line_integral_v':absolute_sum,
                'cancellation_ratio':abs(voltage)/absolute_sum,'summation_roundoff_scale_v':roundoff_floor,
                'limitation':'Floating point summation scale only; not a bound on native field error'},
            'electric_field_ri_v_m':{str(k):[[v.real,v.imag] for v in values] for k,values in vector.items()},
            'electric_field_over_complex_voltage_ri_per_m':normalized,
            'normal_component_interpretation':'On-sheet normal E is side-dependent and is excluded from the trace decision'})
    result={'schema':'metaclaw.hfss-auxiliary-port-trace/2','quadratures':records,'native_files':files,
        'modal_voltage_from_s':None,'incident_power_normalization':None,'field_type':field_type,'qualified':False}
    result['voltage_quadrature_relative_indicator']=abs(complex(*records[-1]['integration_line_voltage_ri'])-
        complex(*records[-2]['integration_line_voltage_ri']))/abs(complex(*records[-1]['integration_line_voltage_ri']))
    if source_context is not None:
        result.update(source_context=source_context,solution=solution)
    path=root/'auxiliary-trace.yaml';backend.write_json_create_once(path,result);files.append(str(path));return result


def compare(port,plane):
    result=[]
    require(len(port['quadratures'])==len(plane['quadratures']),'Trace quadrature rosters differ')
    for a,b in zip(port['quadratures'],plane['quadratures']):
        require(a['samples_per_axis']==b['samples_per_axis'],'Trace quadratures differ')
        driven=str(a['driven_axis']);transverse=str(a['transverse_axis'])
        va=a['electric_field_over_complex_voltage_ri_per_m'];vb=b['electric_field_over_complex_voltage_ri_per_m']
        require(all(len(va[k])==len(vb[k])==a['samples_per_axis']**2 for k in (driven,transverse)),
            'Trace sample counts differ')
        scale=max(abs(complex(*v)) for v in va[driven]);require(scale>0,'Zero normalized driven trace')
        change={axis:max(abs(complex(*x)-complex(*y)) for x,y in zip(va[axis],vb[axis]))/scale
                for axis in (driven,transverse)}
        result.append({'samples_per_axis':a['samples_per_axis'],'driven_trace_relative_change':change[driven],
            'transverse_trace_change_over_driven_scale':change[transverse],
            'port_transverse_signal_over_driven_scale':max(abs(complex(*v)) for v in va[transverse])/scale,
            'plane_transverse_signal_over_driven_scale':max(abs(complex(*v)) for v in vb[transverse])/scale})
    return {'comparisons':result,'automatic_source_equivalence_decision':None,
        'interpretation':'Use observed Ex/V reproducibility as the precision indicator when interpreting Ey/V; no arbitrary acceptance threshold or error bound'}


def saved_setup(path,design_name,source_design):
    from .saved_planar import child
    model=diagnostic_model_tree(Path(path).read_bytes(),design_name)
    setup=child(child(child(model,'AnalysisSetup'),'SolveSetups'),'study_design')
    actual=setup['assignments'];link=child(setup,'MeshLink')['assignments']
    from .quantities import quantities_equal, integer_equal
    require(all(integer_equal(1, actual.get(k)) for k in ('MaximumPasses','MinimumPasses','MinimumConvergedPasses'))
            and quantities_equal('60GHz', actual.get('Frequency'), rel_tol=0, abs_tol=0),
            'Saved single-pass exact-frequency setup differs')
    expected={'ImportMesh':'true','Project':'This Project*','Design':source_design,
        'Soln':'study_design : LastAdaptive','ForceSourceToSolve':'false','PreservePartnerSoln':'true',
        'ApplyMeshOp':'false','AdaptPort':'false'}
    require(all(link.get(k)==v for k,v in expected.items()),'Saved native final-mesh link differs')
    require(not child(setup,'Sweeps')['children'],'Diagnostic target must not contain a frequency sweep')
    return {'native_setup_assignments':actual,'native_mesh_link':link,'verified':True}


def delete_diagnostic_sweep(hfss):
    """Delete the copied sweep through native API, without PyAEDT's lazy cache."""
    before=hfss.oanalysis.GetSweeps('study_design')
    require(isinstance(before,(list,tuple)) and list(before)==['DesignSweep'],
        'Copied native sweep roster differs before deletion')
    hfss.oanalysis.DeleteSweep('study_design','DesignSweep')
    after=hfss.oanalysis.GetSweeps('study_design')
    require(after is None or isinstance(after,(list,tuple)) and len(after)==0,
        'Copied native sweep remains after deletion')
    return {'api':'AnalysisSetup.GetSweeps/DeleteSweep','before':list(before),
        'after':None if after is None else list(after),
        'saved_empty_sweep_block_verification_required':True}


def physical_snapshot(hfss,project_path,design,*,allowed_designs=None):
    from .saved_planar import child
    objects=[]
    for name in sorted(hfss.modeler.object_names):
        obj=hfss.modeler[name];solid=obj.object_type=='Solid'
        objects.append({'name':name,'type':obj.object_type,'bounds':list(obj.bounding_box),
            'material':hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab',name,'Material') if solid else None,
            'solve_inside':hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab',name,'Solve Inside') if solid else None})
    model=diagnostic_model_tree(Path(project_path).read_bytes(),design,allowed_designs=allowed_designs)
    boundaries=child(child(model,'BoundarySetup'),'Boundaries')
    retained=[node for node in boundaries['children'] if node['name'] not in ('MC_TracePlane1','MC_TracePlane2')]
    require({'P1','open_radiation'}<={node['name'] for node in retained},'Original lumped port or radiation boundary missing')
    return {'objects':objects,'model_length_unit':str(hfss.oeditor.GetModelUnits()),
        'saved_model_setup':physical_values(child(model,'ModelSetup')),
        'physical_boundaries':physical_values(retained)}


def source_profile(hfss,path):
    require(not path.exists(),'Original source profile target exists')
    returned=hfss.export_profile('study_design',variation='',output_file=str(path))
    require(Path(str(returned)).resolve()==path.resolve() and path.is_file(),'Original source profile export failed')
    return path.read_bytes()


def mesh_counts(path):
    raw=Path(path).read_text(encoding='latin-1')
    totals=re.findall(r'^Total number of mesh elements:\s*(\d+)\s*$',raw,re.M)
    objects={m[0]:int(m[1]) for m in re.findall(r'^\s*(\S+)\s*\|\s*(\d+)\s*\|',raw,re.M)}
    return {'total_mesh_elements':int(totals[0]) if len(totals)==1 else None,
        'per_object_tetrahedra':objects or None,'connectivity_identity_verified':False,
        'limitation':'Matching counts do not prove identical element connectivity'}


def off_port_sample(hfss,scene,root,backend):
    from .antenna_port_current import sample_complex
    root=Path(root);root.mkdir(exist_ok=False)
    units=str(hfss.oeditor.GetModelUnits());scale={'m':1.,'meter':1.,'mm':1e-3}.get(units)
    require(scale is not None,'Native off-port point units unavailable')
    bounds=list(hfss.modeler['Region'].bounding_box)
    exterior=[bounds[a+side*3]*scale for a in range(3) for side in (0,1)]
    bodies=scene['dielectrics']+[c for c in scene['conductors'] if c['role']=='fixed']
    require(all(c['role']=='fixed' for c in scene['conductors']),'Off-port control is limited to this fixed coupon')
    physical=[min(b['bounds_m'][2*a] for b in bodies) if side==0 else max(b['bounds_m'][2*a+1] for b in bodies)
        for a in range(3) for side in (0,1)]
    require(all(exterior[2*a]<physical[2*a]<physical[2*a+1]<exterior[2*a+1] for a in range(3)),
        'Vacuum control points require clear separation from physical bodies and exterior')
    center=[(physical[2*a]+physical[2*a+1])/2 for a in range(3)];points=[]
    for a in range(3):
        for side in (0,1):
            p=list(center);p[a]=(physical[2*a+side]+exterior[2*a+side])/2;points.append(p)
    files=[];vectors={};calc=hfss.odesign.GetModule('FieldsReporter')
    for quantity in ('E','H'):
        vectors[quantity]={}
        for component in range(3):
            values,paths=sample_complex(calc,quantity=quantity,component=component,sample=points,
                rf={'solution':'study_design : LastAdaptive'},root=root,label=quantity+str(component))
            files.extend(paths);vectors[quantity][str(component)]=[[v.real,v.imag] for v in values]
    result={'points_m':points,'field_vectors_ri':vectors,'units':{'E':'V/m','H':'A/m'},
        'native_files':files,'purpose':'Off-port vacuum control for actual excitation switching; no inferred power normalization'}
    path=root/'off-port-control.yaml';backend.write_json_create_once(path,result);files.append(str(path));return result


def off_port_compare(port,plane,port_voltage,plane_voltage):
    require(port['points_m']==plane['points_m'],'Off-port control locations differ')
    result={}
    for quantity in ('E','H'):
        a=[complex(*v) for values in port['field_vectors_ri'][quantity].values() for v in values]
        b=[complex(*v) for values in plane['field_vectors_ri'][quantity].values() for v in values]
        require(len(a)==len(b) and a,'Off-port sample roster differs')
        scale=max(abs(v/port_voltage) for v in a);require(scale>0,'Off-port control is ill-conditioned')
        result[quantity]={'maximum_absolute_change':max(abs(x-y) for x,y in zip(a,b)),
            'voltage_normalized_relative_change':max(abs(x/port_voltage-y/plane_voltage) for x,y in zip(a,b))/scale}
    require(any(v['maximum_absolute_change']>0 for v in result.values()),'Off-port fields are unchanged across excitation states')
    return {'fields':result,'exact_cached_field_identity_rejected':True,
        'interpretation':'Inspect the actual normalized spatial changes; exact inequality alone is not a numerical significance test'}


def read_s(hfss,solution,root,label,backend):
    from .antenna_rf import _FREQUENCY
    sources=[str(v) for v in hfss.osolution.GetAllSources()]
    ports=[v for v in sources if v in ('P1','P1:1')]
    require(len(ports)==1,'One unambiguous native port name required for reproduction S')
    expression=f'S({ports[0]},{ports[0]})'
    data=hfss.post.get_solution_data(expressions=[expression],setup_sweep_name=solution,
        domain='Sweep',variations={'Freq':['All']},primary_sweep_variable='Freq')
    require(data is not None and data is not False,'Native reproduction S data unavailable')
    frequency_scale=_FREQUENCY.get(data.units_sweeps.get('Freq'));require(frequency_scale is not None,'Unknown native frequency unit')
    csv=Path(root)/(label+'-native-S.csv')
    require(data.export_data_to_csv(str(csv)) is True and csv.is_file(),'Native reproduction S CSV missing')
    parts=[]
    for formula in ('real','imag'):
        pair=data.get_expression_data(expression,formula=formula,convert_to_SI=False,use_quantity=False,sweeps='Freq')
        require(len(pair)==2 and len(pair[0])==len(pair[1])==1
            and math.isclose(float(pair[0][0])*frequency_scale,60e9,rel_tol=1e-12)
            and math.isfinite(float(pair[1][0])),'Reproduction S frequency or sample differs')
        parts.append(float(pair[1][0]))
    result={'solution':solution,'expression':expression,'native_source_names':sources,'s11_ri':parts,'frequency_hz':60e9,
        'native_csv':str(csv),'units_data':{str(k):str(v) for k,v in data.units_data.items()},
        'units_sweeps':{str(k):str(v) for k,v in data.units_sweeps.items()}}
    path=Path(root)/(label+'-S.yaml');backend.write_json_create_once(path,result)
    result['native_files']=[str(csv),str(path)];return result


def reproduction(original,target,original_s,target_s):
    row_a=original['quadratures'][-1];row_b=target['quadratures'][-1]
    require(row_a['samples_per_axis']==row_b['samples_per_axis'],'Reproduction point rosters differ')
    fields_a=row_a['electric_field_ri_v_m'];fields_b=row_b['electric_field_ri_v_m']
    scale=max(abs(complex(*v)) for v in fields_a[str(row_a['driven_axis'])]);require(scale>0,'Original trace is zero')
    changes={axis:max(abs(complex(*a)-complex(*b)) for a,b in zip(fields_a[axis],fields_b[axis]))/scale
        for axis in (str(row_a['driven_axis']),str(row_a['transverse_axis']))}
    return {'complex_s11_absolute_difference':abs(complex(*original_s['s11_ri'])-complex(*target_s['s11_ri'])),
        'raw_trace_changes_over_original_driven_scale':changes,
        'normalized_trace_comparison':compare(original,target),
        'automatic_solver_precision_acceptance':None,
        'limitation':'Observed copy/target reproduction indicators require assessment against actual solver precision; no fitted shift or arbitrary equivalence tolerance'}


def historical_reference(bound_runtime,scene,root,counts,backend):
    from .antenna_recovery import PREFIX
    from . import data_protocol
    root=Path(root);root.mkdir(exist_ok=False);files=[]
    for name in bound_runtime['manifest']['files']:
        if not name.startswith(PREFIX+'reference/'):continue
        relative=Path(name[len(PREFIX+'reference/'):]);require(len(relative.parts)==1,'Unexpected reference member path')
        path=root/relative
        with path.open('xb') as stream:stream.write(backend.retained_bound_member(bound_runtime,name)[1])
        files.append(str(path))
    rf=data_protocol.loads((root/'antenna-complex-rf.yaml').read_bytes())
    rows=[]
    for n in counts:
        positions,axis,width,delta=antenna_port_fields.points(scene['ports'][0],n)
        vectors={}
        for component in range(3):
            parts=[antenna_port_fields.parse_scalar(root/f'E{component}-{part}-{n}.fld',positions) for part in ('Real','Imag')]
            vectors[str(component)]=[[a,b] for a,b in zip(*parts)]
        # The historical export did not contain actual centerline samples.
        # Compare raw Ex/Ey at identical aperture points; do not invent line V.
        rows.append({'samples_per_axis':n,'driven_axis':axis,'transverse_axis':width,
            'electric_field_ri_v_m':vectors})
    return {'quadratures':rows,'s11_ri':rf['s11'][0],
        'original_solution':rf['solution'],'original_integration_line_samples_available':False,'native_files':files}


def historical_reproduction(historical,current,current_s):
    a=historical['quadratures'][-1];b=current['quadratures'][-1]
    require(a['samples_per_axis']==b['samples_per_axis'],'Historical aperture point roster differs')
    axis=str(a['driven_axis']);width=str(a['transverse_axis']);va=a['electric_field_ri_v_m'];vb=b['electric_field_ri_v_m']
    scale=max(abs(complex(*v)) for v in va[axis]);require(scale>0,'Historical driven trace is zero')
    return {'complex_s11_absolute_difference':abs(complex(*historical['s11_ri'])-complex(*current_s['s11_ri'])),
        'raw_trace_changes_over_historical_driven_scale':{k:max(abs(complex(*x)-complex(*y)) for x,y in zip(va[k],vb[k]))/scale
            for k in (axis,width)},'automatic_solver_precision_acceptance':None}


def retained_terminal_controls(value):
    """Closed operation contract; the caller binds prior artifacts to its run."""
    require(isinstance(value,dict) and set(value)=={'schema','analysis_owner_run_id',
        'analysis_owner_native_root','source_design','solution','samples_per_axis','current_contour'},
        'Explicit retained-terminal operation required')
    require(value['schema']=='metaclaw.hfss-retained-terminal-extraction/1'
        and value['source_design']=='MC_TraceRank' and value['solution']=='study_design : LastAdaptive',
        'Unknown retained auxiliary solution')
    require(isinstance(value['analysis_owner_run_id'],str) and bool(value['analysis_owner_run_id'])
        and isinstance(value['analysis_owner_native_root'],str)
        and Path(value['analysis_owner_native_root']).is_absolute(), 'Explicit original auxiliary owner required')
    counts=value['samples_per_axis']
    require(isinstance(counts,list) and len(counts)>=2 and all(type(n) is int and 4<=n<=128 for n in counts)
        and all(a<b for a,b in zip(counts,counts[1:])), 'Increasing voltage quadratures required')
    from .antenna_port_current import controls as current_controls
    current_controls(value['current_contour'])
    return value


def extract_saved_terminals(hfss,simir,project_path,output_dir,*,operation,prior_record,prior_profile,prior_report,
                            backend,hfss_factory,built):
    """Export three existing auxiliary RHS states; never Analyze or create waves.

    The caller must copy and bind the closed original project/results, prior
    record and native profile before entering its ordinary owned Desktop. This
    function only attaches a wrapper to that Desktop's already present design.
    """
    from . import antenna_port_current
    operation=retained_terminal_controls(operation)
    require(prior_report.get('run_id')==operation['analysis_owner_run_id']
        and prior_report.get('plan',{}).get('run_id')==operation['analysis_owner_run_id']
        and prior_report.get('success') is True
        and prior_report.get('release_desktop',{}).get('success') is True
        and prior_report.get('release_desktop',{}).get('owned_processes_exit_verified') is True,
        'Closed original native auxiliary owner report required')
    require(prior_record.get('schema')=='metaclaw.hfss-auxiliary-trace-rank/2'
        and prior_record.get('status')=='completed' and prior_record.get('original_preservation_verified') is True
        and prior_record.get('three_native_excitation_fields_observed') is True
        and prior_record.get('same_target_solution_for_all_three_states') is True
        and prior_record.get('auxiliary_analyze_calls')==1
        and prior_record['solve']['fresh_profile']['new_matrix_solve_and_field_recovery'] is True,
        'Completed original auxiliary field basis required')
    require(isinstance(prior_profile,bytes) and prior_profile and b'Status: Normal Completion' in prior_profile
        and b'Matrix Solve' in prior_profile, 'Actual original auxiliary solve profile required')
    source_root=Path(operation['analysis_owner_native_root'])
    require(Path(prior_record['solve']['profile_path']).resolve().is_relative_to(source_root.resolve()),
        'Original auxiliary profile escapes declared owner')
    spec=controls(prior_record['source_controls']); request=simir['metadata']['canonical_design']['request']
    require(request['scene']['frequencies_hz']==[60e9], 'Exactly60GHz required')
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns()
    record=dict(schema='metaclaw.hfss-retained-terminal-extraction-result/1',status='running',operation=operation,
        primary_fresh_solve_performed=False,auxiliary_fresh_solve_performed=False,analyze_calls=0,
        production_timing_eligible=False,qualified=False,source_states={},files=[])
    original_kind=None; target=None; before=None; initial_errors=None
    try:
        record['stage']='owned_target_wrapper'
        pid,port=hfss.desktop_class.aedt_process_id,hfss.desktop_class.port
        require(set(hfss.design_list)=={'HFSSDesign1','MC_TraceRank'},'Retained project design roster differs')
        target=hfss_factory(version='2024.2',project=str(hfss.oproject.GetName()),design='MC_TraceRank',
            solution_type='DrivenModal',new_desktop=False,non_graphical=True,close_on_exit=False,
            machine='127.0.0.1',port=port,aedt_process_id=pid)
        require(target.desktop_class.aedt_process_id==pid and target.desktop_class.port==port
            and target.design_name=='MC_TraceRank', 'Retained extraction escaped owned Desktop')
        initial_errors=backend.solver_error_message_snapshot(target)
        record['stage']='retained_native_readback'
        require(list(target.osolution.ListVariations(operation['solution']))==[''], 'Retained field solution absent or ambiguous')
        before=physical_snapshot(target,project_path,'MC_TraceRank')
        require(before==prior_record['physical_readback'], 'Retained auxiliary physical model changed')
        record['saved_setup']=saved_setup(project_path,'MC_TraceRank','HFSSDesign1')
        original_profile=source_profile(target,root/'auxiliary-before.prof');record['files'].append(str(root/'auxiliary-before.prof'))
        require(original_profile==prior_profile,'Native retained auxiliary solve differs from original profile')
        for kind in ('port','plane1','plane2'):
            try:saved_source(project_path,'MC_TraceRank',kind,spec)
            except ValueError:continue
            require(original_kind is None,'Ambiguous original source state');original_kind=kind
        require(original_kind is not None,'Saved auxiliary source state is outside retained roster')
        record['original_source_state']=original_kind
        native=built['open_region_boundaries'];require(len(native)==1 and native[0]['readback_verified'] is True,
            'Actual exterior readback required')
        units=str(target.oeditor.GetModelUnits());scale={'m':1.,'meter':1.,'mm':.001,'cm':.01,'um':1e-6}.get(units)
        require(scale is not None,'Native geometry units unavailable')
        bounds=native[0]['region_bounding_box'];exterior=[bounds[a+3*side]*scale for a in range(3) for side in (0,1)]
        for kind in ('port','plane1','plane2'):
            record['stage']='retained_source_'+kind
            args=source_arguments(kind,spec);target.osolution.EditSources(args)
            require(target.save_project() is True,'Retained source-state save failed')
            from .antenna_resident import capture_project_definition
            captured=capture_project_definition(target,project_path,root/('source-'+kind+'.aedt'))
            record['files'].append(captured['artifact']['path'])
            source=saved_source(captured['artifact']['path'],'MC_TraceRank',kind,spec)
            context=dict(schema='metaclaw.hfss-retained-source-state/1',source_kind=kind,
                analysis_owner_run_id=operation['analysis_owner_run_id'],analysis_owner_native_root=operation['analysis_owner_native_root'],
                solution=operation['solution'],field_type='TotalFields',fresh_solve_performed=False,
                native_source_entries=source['native_source_entries'],native_arguments=args,
                actual_wave_vectors=source['actual_wave_vectors'],port_boundary=source['port_boundary'],
                project_definition=captured)
            voltage=sample(target,request['scene'],operation['solution'],root/(kind+'-voltage'),
                operation['samples_per_axis'],backend,source_context=context)
            current=antenna_port_current.export_source_neutral(target,request['scene'],request['candidate'],
                operation['current_contour'],exterior,operation['solution'],root/(kind+'-current'),backend,
                native_objects=built['node_object_map'],native_background=native[0]['region_object_name'],
                source_context=context,voltage_trace=voltage)
            current_ref=current_artifact_reference(current,root,kind,context)
            voltage_ref=terminal_artifact_reference(voltage,root,kind,context,quantity='voltage')
            record['source_states'][kind]=dict(source=context,voltage=voltage_ref,current=current_ref)
            record['files'].extend(voltage['native_files']+current['native_files'])
            del current,voltage
        record.update(status='completed',stage='completed')
    except BaseException as exc:
        record.update(status='failed',error=dict(type=type(exc).__name__,message=str(exc),
            stage=record.get('stage'),traceback=traceback.format_exc(limit=24)))
    finally:
        if target is not None and original_kind is not None:
            try:
                target.osolution.EditSources(source_arguments(original_kind,spec))
                require(target.save_project() is True,'Original auxiliary source state could not be restored')
                saved_source(project_path,'MC_TraceRank',original_kind,spec)
                after=source_profile(target,root/'auxiliary-after.prof');record['files'].append(str(root/'auxiliary-after.prof'))
                require(after==prior_profile,'Retained extraction changed original auxiliary solve profile')
                require(physical_snapshot(target,project_path,'MC_TraceRank')==before,'Retained extraction changed physical model')
                errors=backend.solver_message_delta(initial_errors,backend.solver_error_message_snapshot(target))
                require(errors==[],'Retained extraction emitted native errors')
                record['preservation_verified']=True
            except BaseException as exc:
                record['preservation_verified']=False;record['status']='failed'
                record['preservation_error']=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(limit=24))
        else:record['preservation_verified']=False
        record['elapsed_seconds']=(time.monotonic_ns()-began)/1e9
        path=root/'retained-terminals.yaml';backend.write_json_create_once(path,record);record['files'].append(str(path))
    return record


def run(hfss,simir,project_path,output_dir,*,backend,hfss_factory,bound_runtime):
    request=simir['metadata']['canonical_design']['request'];spec=controls(request['hfss_numerics']['trace_rank_diagnostic'])
    require(request['scene']['frequencies_hz']==[60e9] and request['scene']['ports'][0]['reference_ohm']==50,
            'One exact60GHz real50ohm port required')
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns();files=[]
    record={'schema':'metaclaw.hfss-auxiliary-trace-rank/2','status':'running','source_controls':spec,
        'primary_fresh_solve_performed':False,'auxiliary_analyze_calls':0,'auxiliary_analyze_calls_attempted':0,
        'production_timing_eligible':False,
        'qualified':False,'files':files,'primary_reference_or_timing_result':False}
    source_design=hfss.design_name;target='MC_TraceRank';original_profile=None;before=None
    try:
        record['stage']='original_readback'
        initial_errors=backend.solver_error_message_snapshot(hfss)
        require(source_design=='HFSSDesign1' and target not in hfss.design_list,'Unexpected source/target design')
        before=physical_snapshot(hfss,project_path,source_design)
        pid,port=hfss.desktop_class.aedt_process_id,hfss.desktop_class.port
        project_name=str(hfss.oproject.GetName())
        record['source_mesh']=antenna_isolation.mesh_statistics(hfss,'study_design',root/'source-mesh.ms')
        files.append(record['source_mesh']['path'])
        record['source_mesh_counts']=mesh_counts(record['source_mesh']['path'])
        original_profile=source_profile(hfss,root/'source-before.prof');files.append(str(root/'source-before.prof'))
        from .saved_planar import child
        original_attributes=child(diagnostic_model_tree(Path(project_path).read_bytes(),source_design),'Solutions')['assignments']
        require(original_attributes.get('FieldType')=='NoIncidentWave','Original source has an unexpected incident-wave field state')
        record['original_source_field_settings']=original_attributes
        record['original_s']=read_s(hfss,'study_design : DesignSweep',root,'original',backend)
        files.extend(record['original_s']['native_files'])
        record['original_trace']=sample(hfss,request['scene'],'study_design : DesignSweep',root/'original',
            spec['samples_per_axis'],backend,field_type='NoIncidentWave')
        files.extend(record['original_trace']['native_files'])
        record['historical_reference']=historical_reference(bound_runtime,request['scene'],root/'historical-reference',
            spec['samples_per_axis'],backend)
        files.extend(record['historical_reference']['native_files'])
        record['copied_original_reproduction']=historical_reproduction(record['historical_reference'],
            record['original_trace'],record['original_s'])
        record['stage']='duplicate_design'
        require(hfss.duplicate_design(target,save_after_duplicate=True) is True and hfss.design_name==target,
                'Owned diagnostic design duplication failed')
        record['stage']='target_wrapper'
        hfss=hfss_factory(version='2024.2',project=project_name,design=target,solution_type='DrivenModal',
            new_desktop=False,non_graphical=True,close_on_exit=False,machine='127.0.0.1',port=port,aedt_process_id=pid)
        require(hfss.desktop_class.aedt_process_id==pid and hfss.desktop_class.port==port
            and hfss.design_name==target,'Diagnostic wrapper escaped the owned target design')
        record['stage']='copied_physical_readback'
        require(physical_snapshot(hfss,project_path,target)==before,'Duplicated target changed original physical model')
        for i,wave_spec in enumerate(spec['waves'],1):
            name='MC_TracePlane'+str(i)
            record['stage']='plane_wave_'+str(i)
            wave=hfss.plane_wave(assignment=[],vector_format='Cartesian',origin=[format(v,'.17g')+'m' for v in wave_spec['origin_m']],
                polarization=wave_spec['polarization'],propagation_vector=wave_spec['propagation_vector'],wave_type='Propagating',name=name)
            require(wave and wave.name==name,'Native auxiliary plane wave creation failed')
            record.setdefault('created_plane_waves',[]).append({'name':wave.name,'requested_assignment':[]})
        record['stage']='target_setup_readback'
        setup=hfss.get_setup('study_design');require(setup is not None,'Copied setup missing')
        setup.auto_update=False
        setup.props['MaximumPasses']=1;setup.props['MinimumPasses']=1;setup.props['MinimumConvergedPasses']=1
        record['stage']='target_setup_update'
        require(setup.update() is True,'Diagnostic single-pass setup update failed');setup.auto_update=True
        record['stage']='delete_target_sweep'
        record['sweep_deletion']=delete_diagnostic_sweep(hfss)
        record['stage']='add_mesh_link'
        require(setup.add_mesh_link(source_design,solution='study_design : LastAdaptive',parameters={},
            force_source_to_solve=False,preserve_partner_solution=True,apply_mesh_operations=False,adapt_port=False) is True,
            'Native fixed-mesh link assignment failed')
        record['stage']='save_mesh_link'
        require(hfss.save_project() is True,'Mesh-linked diagnostic could not be saved')
        require(physical_snapshot(hfss,project_path,target)==before,'Auxiliary source changed original physical model')
        record['physical_readback']=before
        record['requested_mesh_link']=dict(setup.props['MeshLink'])
        record['saved_setup']=saved_setup(project_path,target,source_design)
        record['stage']='auxiliary_analyze';record['auxiliary_analyze_calls_attempted']=1
        record['solve']=antenna_isolation.solve(hfss,setup,root,backend=backend,require_fresh_profile=True)
        record['auxiliary_analyze_calls']=1;files.append(record['solve']['profile_path'])
        record['target_mesh']=antenna_isolation.mesh_statistics(hfss,'study_design',root/'target-mesh.ms');files.append(record['target_mesh']['path'])
        record['target_mesh_counts']=mesh_counts(record['target_mesh']['path'])
        profile_raw=Path(record['solve']['profile_path']).read_text(encoding='latin-1')
        record['native_rhs_or_source_profile_lines']=[line for line in profile_raw.splitlines()
            if re.search(r'\b(?:RHS|right.hand|excitations?|sources?)\b',line,re.I)] or None
        counts=[int(v) for v in re.findall(r'^\s*Field Recovery[^\r\n]*\bExcitations:\s*(\d+)',profile_raw,re.M)]
        record['native_field_recovery_excitation_counts']=counts or None
        record['three_native_excitation_fields_observed']=set(counts)=={3} if counts else None
        require(not counts or set(counts)=={3},'Native field-recovery source count differs from the three required excitations')
        for kind in ('port','plane1','plane2'):
            record['stage']='source_state_'+kind
            args=source_arguments(kind,spec);hfss.osolution.EditSources(args)
            require(hfss.save_project() is True,'Auxiliary source state save failed')
            from .antenna_resident import capture_project_definition
            captured=capture_project_definition(hfss,project_path,root/('source-'+kind+'.aedt'))
            files.append(captured['artifact']['path'])
            record[kind+'_source']=saved_source(captured['artifact']['path'],target,kind,spec)
            record[kind+'_source']['project_definition']=captured
            record[kind+'_source']['native_arguments']=args
            record[kind+'_source']['native_source_names']=list(hfss.osolution.GetAllSources())
            record[kind+'_source']['native_source_magnitudes']=list(hfss.osolution.GetAllSourceMagnitudes())
            record[kind+'_source']['native_source_phases']=list(hfss.osolution.GetAllSourcePhases())
            trace=sample(hfss,request['scene'],'study_design : LastAdaptive',root/kind,
                spec['samples_per_axis'],backend)
            record[kind+'_trace']=trace;files.extend(trace['native_files'])
            record[kind+'_off_port']=off_port_sample(hfss,request['scene'],root/(kind+'-off-port'),backend)
            files.extend(record[kind+'_off_port']['native_files'])
            if kind=='port':
                record['target_port_s']=read_s(hfss,'study_design : LastAdaptive',root,'target-port',backend)
                files.extend(record['target_port_s']['native_files'])
                record['original_reproduction']=reproduction(record['original_trace'],trace,
                    record['original_s'],record['target_port_s'])
                record['target_historical_reproduction']=historical_reproduction(record['historical_reference'],
                    trace,record['target_port_s'])
        record['three_state_comparisons']={};record['off_port_controls']={}
        for kind in ('plane1','plane2'):
            record['three_state_comparisons'][kind]=compare(record['port_trace'],record[kind+'_trace'])
            record['off_port_controls'][kind]=off_port_compare(record['port_off_port'],record[kind+'_off_port'],
                complex(*record['port_trace']['quadratures'][-1]['integration_line_voltage_ri']),
                complex(*record[kind+'_trace']['quadratures'][-1]['integration_line_voltage_ri']))
        record['three_state_comparisons']['plane1_to_plane2']=compare(record['plane1_trace'],record['plane2_trace'])
        require(physical_snapshot(hfss,project_path,target)==before,'Source-state extraction changed the physical model')
        record['fresh_native_errors']=backend.solver_message_delta(initial_errors,backend.solver_error_message_snapshot(hfss))
        require(record['fresh_native_errors']==[],'Fresh native errors appeared in auxiliary solve or extraction')
        record['same_target_solution_for_all_three_states']=True
        record['inter_state_analyze_calls']=0
        record['mesh_statement']='All three source states are postprocessing combinations of the same newly solved target network basis; no geometry, mesh or setup change between their exports'
        record['status']='completed';record['stage']='completed'
    except BaseException as exc:
        record.update(status='failed',error={'type':type(exc).__name__,'message':str(exc),
            'stage':record.get('stage'),'traceback':traceback.format_exc(limit=24)})
    finally:
        if original_profile is not None:
            try:
                original=hfss_factory(version='2024.2',project=project_name,design=source_design,solution_type='DrivenModal',
                    new_desktop=False,non_graphical=True,close_on_exit=False,machine='127.0.0.1',port=port,aedt_process_id=pid)
                require(original.desktop_class.aedt_process_id==pid and original.desktop_class.port==port
                    and original.design_name==source_design,'Source preservation readback escaped the owned original design')
                after_profile=source_profile(original,root/'source-after.prof');files.append(str(root/'source-after.prof'))
                unchanged=after_profile==original_profile
                record['original_source_profile_unchanged']=unchanged
                require(unchanged,'Original source solve profile changed during auxiliary diagnostic')
                require(hfss.save_project() is True,'Diagnostic project preservation save failed')
                require(physical_snapshot(original,project_path,source_design)==before,
                    'Original physical model changed during auxiliary diagnostic')
                record['original_preservation_verified']=True
            except BaseException as exc:
                record['original_preservation_verified']=False
                error={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(limit=24)}
                record['preservation_error']=error
                if record['status']=='completed':record.update(status='failed',error=error)
        record['elapsed_seconds']=(time.monotonic_ns()-began)/1e9
        path=root/'trace-rank.yaml';backend.write_json_create_once(path,record);files.append(str(path))
    return record
