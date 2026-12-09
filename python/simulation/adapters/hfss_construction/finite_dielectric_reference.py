"""Port-free reference source audit and complex-field export primitives.

No launch, Analyze, source edits, resource changes or scientific admission.
Caller must own the fresh native case through the contained runtime. These
primitives are not registered as a solve route and cannot relax that gate.
"""
from pathlib import Path
import hashlib
from .finite_dielectric_contract import validate_reference
from .saved_plane_wave import verify_saved_plane_wave
from .antenna_port_fields import parse_scalar

SOURCE_NAME='reference_plane_wave'

def source_simir(reference):
    validate_reference(reference)
    return {'units':{'length':'mm'},'frames':[{'id':'world','parent':None,'transform':{
        'translation':[0,0,0],'rotation':{'kind':'euler_xyz','value':[0,0,0]},'scale':[1,1,1]}}],
        'excitations':[{'id':SOURCE_NAME,'kind':'plane_wave','frame':'world',
            'frequency':{'value':60,'unit':'GHz'},'polarization':'linear_x',
            'waveform':{'propagation_vector':[0,0,1],'origin':[0,0,0],'wave_type':'propagating'},
            'phase':{'value':0,'unit':'deg'}}]}

def audit_saved_source(reference, saved_bytes, *, design_name, fresh_design):
    """Exact native source proof; not a setup/solve or field-convergence proof."""
    simir=source_simir(reference)
    proof=verify_saved_plane_wave(saved_bytes,expected_sha256=hashlib.sha256(saved_bytes).hexdigest(),
        design_name=design_name,simir=simir,fresh_design=fresh_design)
    if proof['native_field_type']!='TotalFields':
        raise ValueError('Frozen probe contract requires native TotalFields')
    return proof

def export_complex_probes(reference, calc, *, solution, destination, read_source, surface_panels=None, volume_subdivisions=None, surface_name="A", expected_field_type="TotalFields", scalar_stage=None,q80_only=False):
    """Use reviewed FieldsReporter scalar recipe; caller supplies fresh audit.

    read_source must perform audit_saved_source on the current saved owned case.
    No fitted normalization or source changes. Exporting a field is not solving.
    """
    validate_reference(reference)
    if solution!='reference_setup : LastAdaptive':
        raise ValueError('Exact dedicated reference adaptive solution required')
    if expected_field_type not in ('TotalFields','IncidentFields','ScatteredFields'):
        raise ValueError('Explicit closed native field selector required')
    if type(q80_only) is not bool or (surface_panels==80 and not q80_only) or (q80_only and (surface_panels!=80 or surface_name not in ('A','B','C') or volume_subdivisions is not None or reference['request']['refinement']!='fine_vacuum_intermediate' or scalar_stage is None)):
        raise ValueError('Q80 requires explicit exact intermediate surface contract and scalar progress')
    before=read_source()
    required={'native_unit_source_verified':True,'saved_assignment_verified':True,
              'fresh_roster_verified':True,'native_field_type':expected_field_type,'excitation_id':SOURCE_NAME}
    if not isinstance(before,dict) or any(before.get(k)!=v for k,v in required.items()):
        raise ValueError('Fresh verified unit plane-wave TotalFields source required')
    root=Path(destination);root.mkdir(parents=True,exist_ok=False)
    points=[[x*1e-3 for x in p] for p in reference['output']['probes_mm']]
    if surface_panels is not None and volume_subdivisions is not None:
        raise ValueError("Surface and volume sampling are separate contracts")
    if surface_panels is not None:
        points=inner_box_points(surface_panels,surface_name)
    if volume_subdivisions is not None:
        points=pla_volume_points(reference,volume_subdivisions)
    point_file=root/'probes.pts'
    with point_file.open('x',encoding='utf8') as stream:
        stream.write('Unit=meter\n'+'\n'.join(' '.join(format(v,'.17g') for v in p) for p in points)+'\n')
    result={'schema':'metaclaw.finite-dielectric-complex-probes/1','points_m':points,
        'frequency_hz':60e9,'solution':solution,'field':{'TotalFields':'total','IncidentFields':'incident','ScatteredFields':'scattered'}[expected_field_type],'phasor':'exp(+jwt)',
        'normalization':'unit_incident_electric_field_V_per_m','scientifically_qualified':False,
        'solve_performed_by_exporter':False,'native_files':[str(point_file)],'source_before':before}
    options=['NAME:ExportOption','IncludePtInOutput:=',True,'RefCSName:=','Global','PtInSI:=',True,'FieldInRefCS:=',True]
    for quantity in (('E',) if volume_subdivisions is not None else ('E','H')):
        axes=[]
        for axis in ('X','Y','Z'):
            parts=[]
            for part in ('Real','Imag'):
                path=root/f'{quantity}{axis}_{part}.fld'
                if scalar_stage is not None:
                    import time
                    scalar_stage(quantity+axis+'_'+part)
                    scalar_started=time.monotonic()
                calc.CalcStack('clear')
                try:
                    calc.EnterQty(quantity);calc.CalcOp('Scalar'+axis);calc.CalcOp(part)
                    calc.ExportToFile(str(path),str(point_file),solution,['Freq:=','60000000000Hz','Phase:=','0deg'],options)
                finally:calc.CalcStack('clear')
                parts.append(parse_scalar(path,points));result['native_files'].append(str(path))
                if scalar_stage is not None:
                    import json
                    with (root/'scalar-completions.jsonl').open('a',encoding='utf8') as log:
                        log.write(json.dumps({'component':quantity+axis+'_'+part,'completed':True,'parsed_points':len(points),'elapsed_seconds':time.monotonic()-scalar_started,'native_file':str(path)})+'\n')
            axes.append([[a,b] for a,b in zip(*parts)])
        result[quantity+'_ri']=[[axes[a][p] for a in range(3)] for p in range(len(points))]
    after=read_source()
    if before!=after:raise ValueError('Native source state changed during field export')
    result.update(source_after=after,source_unchanged=True,E_units='V/m',completed=True)
    if volume_subdivisions is None:result['H_units']='A/m'
    return result

def pla_volume_points(reference,n):
    """Fixed interior midpoint coordinates, never on cell interfaces."""
    validate_reference(reference)
    if type(n) is not int or n not in (8,12,16):
        raise ValueError('Frozen volume sampling requires 8, 12 or 16 subdivisions')
    points=[]
    for cell in reference['cells']:
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    points.append([(cell['origin_mm'][a]+(v+.5)*cell['size_mm'][a]/n)*1e-3 for a,v in enumerate((i,j,k))])
    return points


def inner_box_points(panels,surface_name="A"):
    """Fixed vacuum-box midpoint sampling; no field calculation or fitting."""
    if type(panels) is not int or panels not in (16,24,32,48,64,80):
        raise ValueError('Frozen inner-box quadrature requires 16, 24, 32, 48 or 64 panels')
    boxes={'A':([-.0025,-.0025,-.0005],[.0025,.0025,.003]),
           'B':([-.003,-.003,-.001],[.003,.003,.0035]),
           'C':([-.004,-.004,-.002],[.004,.004,.0045])}
    if surface_name not in boxes or (surface_name!='A' and panels not in (16,32,64,80)):
        raise ValueError('Frozen nested surfaces require named A/B/C and16,32 or64 panels for B/C')
    lo,hi=boxes[surface_name]
    points=[]
    for axis in range(3):
        transverse=[(axis+1)%3,(axis+2)%3]
        for side in (0,1):
            for i in range(panels):
                for j in range(panels):
                    point=[0.,0.,0.];point[axis]=(lo,hi)[side][axis]
                    for a,k in zip(transverse,(i,j)):
                        point[a]=lo[a]+(k+.5)*(hi[a]-lo[a])/panels
                    points.append(point)
    return points


def construction_simir(reference, *, created_at):
    """Exact preparation-only geometry and source; no canonical solve binding.

    Unite through the tall right-hand bridge before adding the upper-left cell:
    the opposite order creates an intermediate edge-only/non-manifold contact.
    Final volumes are identical. Native convergence and scientific output remain
    separate from this construction document and must not be inferred from it.
    """
    validate_reference(reference)
    if not isinstance(created_at,str) or not created_at:
        raise ValueError('Explicit creation timestamp required')
    s=source_simir(reference)
    s.update(schema={'name':'metaclaw.simir','version':'0.1'},
        metadata={'id':'stepped_pla_reference','created_at':created_at,'intent':{
            'task_type':'antenna_design','summary':'Independent stepped PLA reference; native preparation only.',
            'audience':'engineer','metrics':['complex_fields']}},
        materials=[{'id':'pla','name':'PLA_assumed','provenance':[{'id':'assumed','kind':'generated','label':'Assumed PLA, not measured filament'}],
            'domains':{'em':{'relative_permittivity':{'kind':'constant','value':2.57},'loss_tangent':{'kind':'constant','value':.015}}}}],
        nodes=[],relations=[],sensors=[],boundaries=[{'id':'open','kind':'radiation','target':'domain','properties':{
            'all_sides':True,'padding':{'value':reference['boundary']['clearance_mm'],'unit':'mm'}}}])
    s['materials'].append({'id':'reference_vacuum','name':'reference_vacuum',
        'provenance':[{'id':'vacuum_contract','kind':'generated','label':'Explicit vacuum exterior, not native air default'}],
        'domains':{'em':{'relative_permittivity':{'kind':'constant','value':1.0},
                        'relative_permeability':{'kind':'constant','value':1.0},
                        'conductivity':{'kind':'constant','value':0.0,'unit':'S/m'},
                        'loss_tangent':{'kind':'constant','value':0.0}}}})
    s['units'].update(frequency='GHz',time='ns',temperature='K')
    for cell in reference['cells']:
        frame='frame_'+cell['id']
        s['frames'].append({'id':frame,'parent':'world','transform':{
            'translation':[a+b/2 for a,b in zip(cell['origin_mm'],cell['size_mm'])],
            'rotation':{'kind':'euler_xyz','value':[0,0,0]},'scale':[1,1,1]}})
        s['nodes'].append({'id':cell['id'],'kind':'object','label':cell['id'],'frame':frame,
            'geometry':{'kind':'box','parameters':{'size':list(cell['size_mm'])},'bounds':list(cell['size_mm'])},
            'material_slots':[{'slot':'body','material_id':'pla'}]})
    s['relations']=[{'id':'union_'+name,'kind':'boolean_union','source':name,'target':'cell_0_0'}
        for name in ('cell_1_0','cell_1_1','cell_0_1')]
    s['studies']=[{'id':'reference_setup','kind':'fem_frequency_domain','frequency':{'value':60,'unit':'GHz'},
        'target_nodes':[n['id'] for n in s['nodes']],
        'mesh':{'resolution':'adaptive','local_refinements':[{'target':'cell_0_0','max_cell_size':{
            'value':reference['mesh']['max_cell_edge_mm'],'unit':'mm'}}]},
        'solver_hints':{'evidence_policy':{'max_delta_energy':.005,'minimum_passes':3,'minimum_converged_passes':2,
            'maximum_passes':12,'percent_refinement':20,'basis_order':1,'current_adapter_applies_setup_policy':True}},
        'outputs':[{'kind':'near_field','target':'ancillary_magnitude_not_complex_reference','format':'volume',
            'properties':{'quantity':'ComplexMag_E','grid_samples':[3,3,3],'padding':{'value':1,'unit':'mm'},'coordinate_system':'Global'}}]}]
    if reference['request']['refinement'] in ('fine_vacuum','fine_vacuum_intermediate'):
        # Closed metadata is rebuilt by validate_source before any dedicated construction.
        # Region is generated by the domain builder, not a fictitious SimIR solid.
        s['metadata']['finite_reference_region_mesh']={'schema':'metaclaw.finite-reference-region-mesh/1',
            'target':'Region','name':'reference_vacuum_length','maximum_length_mm':reference['mesh']['region_max_edge_mm'],
            'inside_selection':True,'maximum_elements':None}
    return s

def verify_native_steps(hfss, reference):
    """Read native top-face vertices and match every frozen step in model mm."""
    validate_reference(reference)
    if hfss.oeditor.GetModelUnits()!='mm':raise RuntimeError('Frozen step geometry requires native mm units')
    actual=[]
    for face in hfss.modeler['cell_0_0'].faces:
        vertices=[list(v.position) for v in face.vertices]
        if not vertices or any(len(p)!=3 for p in vertices):raise RuntimeError('Native face vertex roster invalid')
        if max(p[2] for p in vertices)-min(p[2] for p in vertices)<=1e-9 and min(p[2] for p in vertices)>1e-9:
            actual.append([min(p[0] for p in vertices),min(p[1] for p in vertices),
                max(p[0] for p in vertices),max(p[1] for p in vertices),vertices[0][2]])
    expected=[[c['origin_mm'][0],c['origin_mm'][1],c['origin_mm'][0]+c['size_mm'][0],
               c['origin_mm'][1]+c['size_mm'][1],c['size_mm'][2]] for c in reference['cells']]
    if len(actual)!=4 or any(sum(all(abs(a-b)<=1e-9 for a,b in zip(row,wanted)) for row in actual)!=1 for wanted in expected):
        raise RuntimeError('Native union top faces differ from four frozen PLA steps')
    return {'model_unit':'mm','native_top_face_bounds_xyz':actual,'expected':expected,'max_coordinate_tolerance_mm':1e-9,'verified':True}


def verify_retained_probes(actual, expected):
    """Exact fixed-probe replay gate; no phase/amplitude fit or tolerance change."""
    keys=('points_m','E_ri','H_ri','phasor','field','normalization')
    if not isinstance(expected,dict) or set(expected)!=set(keys):
        raise ValueError('Bound retained fixed-probe record is required')
    if any(actual.get(k)!=expected[k] for k in keys):
        raise ValueError('Saved/reopened fixed probes differ from the converged checkpoint')
    return {'verified':True,'comparison':'exact parsed point/vector/phasor/source equality','fit_applied':False}
