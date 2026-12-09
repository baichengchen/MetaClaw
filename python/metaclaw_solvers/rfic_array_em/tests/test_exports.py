from copy import deepcopy
import math
import numpy as np
import pytest
from metaclaw_core.rfdesign import create_project,generate_physical
from metaclaw_core.rfdesign.units import FREE_SPACE_IMPEDANCE_OHM
from metaclaw_solvers.rfic_array_em import lower_aperture,plan_basis_exports,validate_column,assemble_field_bundle,export_basis_column
from metaclaw_solvers.rfic_array_em.exports import prepare_native_rings,_ring_data

STAMP='2026-10-02T06:17:16.373-07:00'


@pytest.fixture(scope='module')
def prepared():
    source=lower_aperture(create_project(),created_at=STAMP,channel_indices=[0,1])
    return source,plan_basis_exports(source,frequency_hz=[60e9],theta_count=4,phi_count=8)


def context(plan):
    return {**{k:deepcopy(plan[k]) for k in ('design_binding','simir_id','port_ids','frequency_hz','setup_sweep','phase_origin_m')},
            'aedt_version':'2024.2','solution_type':'Modal','native_port_references_ohm':[50.]*len(plan['port_ids']),
            'run_id':'fixture_run','owned_session_id':'fixture_owned','saved_geometry_evidence_id':'fixture_geometry',
            'convergence_evidence_id':'fixture_convergence','normalization_qualification_id':'fixture_normalization',
            'field_convention':'peak_exp_positive_jwt_radius_phase_removed','native_field_origin':'Global',
            'radiation_surface':'all_assigned_radiation_surfaces'}


class Data:
    expressions=['rETheta','rEPhi']
    units_sweeps={'Freq':'GHz','Theta':'deg','Phi':'deg'}
    units_data={'rETheta':'V','rEPhi':'V'}
    def __init__(self,plan,ring,source):
        self.intrinsics={'Freq':[plan['frequency_hz']/1e9],'Theta':[ring['theta_deg']]}
        self.phi=np.arange(plan['grid']['quadrature']['phi_count'])*ring['phi_step_deg']
        base=np.sqrt(2*FREE_SPACE_IMPEDANCE_OHM*.2/(4*np.pi))*np.exp(1j*source*self.phi*np.pi/180)
        self.fields={'rETheta':base*math.sqrt(.6),'rEPhi':base*1j*math.sqrt(.4)}
    def get_expression_data(self,expression,*,formula,convert_to_SI,sweeps):
        assert not convert_to_SI and sweeps=='Phi'
        y=self.fields[expression]
        # Deliberately return reversed native order: explicit axes must restore it.
        return self.phi[::-1],(y.real if formula=='real' else y.imag)[::-1]


class Native:
    def __init__(self,source,plan):
        self.source=source;self.plan=plan;self.odesign=self;self.osolution=self;self.post=self
        self.assignment={p+':1':('0W','0deg') for p in plan['port_ids']};self.sources_edited=0;self.rings={}
    def GetSolutionType(self): return 'Modal'
    def GetModule(self,name): assert name=='BoundarySetup';return self
    def GetExcitations(self): return [item for p in self.plan['port_ids'] for item in (p+':1','Lumped Port')]
    def GetAllSources(self): return self.plan['port_ids'][:]
    def GetAllSourceModes(self): return ['1']*len(self.plan['port_ids'])
    def GetAllSourceMagnitudes(self): return [self.assignment[p+':1'][0] for p in self.plan['port_ids']]
    def GetAllSourcePhases(self): return [self.assignment[p+':1'][1] for p in self.plan['port_ids']]
    def GetIncludePortPostProcessing(self): return 0
    def edit_sources(self,assignment,**kwargs):
        assert kwargs==dict(include_port_post_processing=False,max_available_power=None,use_incident_voltage=False)
        self.assignment=assignment;self.sources_edited+=1;return True
    def insert_infinite_sphere(self,**kwargs):
        assert kwargs['theta_start']==kwargs['theta_stop']
        self.rings[kwargs['name']]=kwargs
        return type('Sphere',(),{'name':kwargs['name']})()
    def get_solution_data(self,**kwargs):
        assert kwargs['expressions']==['rETheta','rEPhi'] and kwargs['report_category']=='Far Fields'
        active=[i for i,p in enumerate(self.plan['port_ids']) if self.assignment[p+':1'][0]=='1W']
        assert len(active)==1
        ring=next(r for r in self.plan['rings'] if r['name']==kwargs['context'])
        return Data(self.plan,ring,active[0])


def powers(hfss,source_id,freq):
    return {'source_id':source_id,'frequency_hz':freq,'incident_w':1.,'accepted_w':1.,'radiated_w':.2}


def column(source,plan,ident):
    native=Native(source,plan)
    return export_basis_column(native,source['simir'],plan,source_id=ident,
        readback_context=lambda hfss:context(plan),readback_sphere=lambda hfss,ring:deepcopy(ring),readback_powers=powers)


def test_full_source_geometry_units_ports_returns_and_polarity():
    project=create_project();physical=generate_physical(project)
    source=lower_aperture(project,created_at=STAMP)
    assert source['source_valid'] and source['schema_errors']==[] and source['adapter_compatible']
    assert all(p['valid'] for p in source['construction_setup_policies'])
    assert source['construction_setup_policies'][0]['props']['MaxDeltaS']==.01
    assert len(source['simir']['excitations'])==16 and len(source['simir']['nodes'])==51
    assert not source['reduced_pilot'] and source['native_launches']==0
    shape=next(s for s in physical['shapes'] if s['id']=='shape.ant_ch_00.patch')
    node=next(n for n in source['simir']['nodes'] if n['label']==shape['id'])
    frame=next(f for f in source['simir']['frames'] if f['id']==node['frame'])
    assert frame['transform']['translation']==pytest.approx((np.asarray(shape['bbox_m'][:3])+np.asarray(shape['bbox_m'][3:]))*500)
    port=source['simir']['excitations'][0]
    assert port['waveform']['integration_line']['start'][2]>port['waveform']['integration_line']['end'][2]
    assert 'shape.feed_ch_00.trace_amplifier_side' in source['omitted_shape_ids']
    assert source['radiation_scope']=='antenna_subsystem'


def test_aip_not_silently_replaced():
    with pytest.raises(ValueError,match='AiP'): lower_aperture(create_project('single_die_aip'),created_at=STAMP)


def test_exact_ring_plan_and_source_state_export(prepared):
    source,plan=prepared;native=Native(source,plan)
    prepared_rings=prepare_native_rings(native,plan,readback_sphere=lambda h,r:deepcopy(r))
    assert prepared_rings=={'ring_count':4,'solve_performed':False}
    result=column(source,plan,plan['port_ids'][1])
    check=validate_column(plan,result)
    assert check['integrated_radiated_w']==pytest.approx(.2)
    assert np.max(abs(check['fields_rms'].imag))>0
    assert result['native_source_readback']['native_source_tuple_verified']
    assert not result['solve_performed'] and not result['physical_qualified']


def test_complete_basis_admission_and_network_crosscheck(prepared):
    source,plan=prepared
    columns=[column(source,plan,p) for p in plan['port_ids']]
    network={'port_ids':plan['port_ids'],'frequency_hz':60e9,'design_binding':plan['design_binding'],
             'reference_impedance_ohm':[50.,50.],'reference_plane_ids':plan['reference_plane_ids'],'s':np.zeros((2,2),complex),'run_id':'fixture_run','native_context':context(plan)}
    args=dict(analysis_id='fixture_analysis',geometry_artifact_id='fixture_geometry',network_artifact_id='fixture_s',field_artifact_id='fixture_f')
    bundle=assemble_field_bundle(plan,columns[::-1],network,**args)
    assert bundle['fields'].shape==(2,32,2)
    from metaclaw_solvers.rfic_assembly import validate_field_bundle
    checked=validate_field_bundle(bundle,bundle['network_s'])
    assert checked['radiation_matrix']==pytest.approx(.2*np.eye(2),abs=1e-12)
    bad=deepcopy(network);bad['s'][0,0]=.9
    with pytest.raises(ValueError,match='accepted power'): assemble_field_bundle(plan,columns,bad,**args)
    with pytest.raises(ValueError,match='Missing/duplicate'): assemble_field_bundle(plan,columns[:1],network,**args)
    bad=deepcopy(network);bad['run_id']='different_run'
    with pytest.raises(ValueError,match='run differs'): assemble_field_bundle(plan,columns,bad,**args)


@pytest.mark.parametrize('mutation,match',[
    (lambda c:c['native_context'].update(native_port_references_ohm=[51.,50.]),'renormalization'),
    (lambda c:c['native_powers'].update(radiated_w=.4),'integral'),
    (lambda c:c['native_source_readback']['native_readback']['sources'][1].update(power_w=1.),'power/phase'),
    (lambda c:c['native_context'].update(phase_origin_m=[1.,0.,0.]),'phase_origin'),
    (lambda c:c.update(complete=False),'Complete'),
    (lambda c:c.update(peak_fields=np.ones((2,2))), 'Incomplete')])
def test_native_fail_closed(prepared,mutation,match):
    source,plan=prepared;c=column(source,plan,plan['port_ids'][0]);mutation(c)
    with pytest.raises(ValueError,match=match):validate_column(plan,c)


def test_cancel_does_not_admit_partial_basis(prepared):
    source,plan=prepared;native=Native(source,plan)
    result=export_basis_column(native,source['simir'],plan,source_id=plan['port_ids'][0],
        readback_context=lambda h:context(plan),readback_sphere=lambda h,r:r,readback_powers=powers,cancelled=lambda:True)
    assert result['job_state']=='cancelled' and not result['basis_admitted']


def test_native_units_frequency_grid_and_complex_query_failures(prepared):
    source,plan=prepared;ring=plan['rings'][0]
    d=Data(plan,ring,0);d.units_data={'rETheta':'V/m','rEPhi':'V'}
    with pytest.raises(ValueError,match='unit'): _ring_data(d,ring,60e9,8)
    d=Data(plan,ring,0);d.phi[-1]=360
    with pytest.raises(ValueError,match='phi'): _ring_data(d,ring,60e9,8)
    d=Data(plan,ring,0);d.intrinsics['Freq']=[59.]
    with pytest.raises(ValueError,match='frequency'): _ring_data(d,ring,60e9,8)


def test_retained_quadrature_comparison_requires_same_solve(prepared):
    from metaclaw_solvers.rfic_array_em.refinement import compare_quadrature
    source,coarse_plan=prepared
    fine_plan=plan_basis_exports(source,frequency_hz=[60e9],theta_count=8,phi_count=16)
    def bundle(plan):
        network={'port_ids':plan['port_ids'],'frequency_hz':60e9,'design_binding':plan['design_binding'],
            'reference_impedance_ohm':[50.,50.],'reference_plane_ids':plan['reference_plane_ids'],
            's':np.zeros((2,2),complex),'run_id':'fixture_run','native_context':context(plan)}
        return assemble_field_bundle(plan,[column(source,plan,p) for p in plan['port_ids']],network,
            analysis_id='same_solve',geometry_artifact_id='same_geometry',network_artifact_id='same_s',field_artifact_id='fields')
    coarse,fine=bundle(coarse_plan),bundle(fine_plan)
    result=compare_quadrature(coarse,fine)
    assert result['status']=='pass' and result['maximum_power_change_per_incident_w']<1e-12
    assert result['peak_and_sidelobe_convergence']=='not_evaluated'
    bad=deepcopy(fine);bad['fields']*=.8
    assert compare_quadrature(coarse,bad)['status']=='not_converged'
    bad=deepcopy(fine);bad['binding']['analysis_id']='different_solve'
    with pytest.raises(ValueError,match='solve differs'):compare_quadrature(coarse,bad)


def test_native_basis_roundtrip_requires_admitted_run_and_exact_retained_tensors(prepared):
    from metaclaw_solvers.rfic_array_em.basis_io import import_native_basis
    source,plan=prepared
    columns=[column(source,plan,p) for p in plan['port_ids']]
    network={'port_ids':plan['port_ids'],'frequency_hz':60e9,'design_binding':plan['design_binding'],
        'reference_impedance_ohm':[50.,50.],'reference_plane_ids':plan['reference_plane_ids'],
        's':np.zeros((2,2),complex),'run_id':'fixture_run','native_context':context(plan)}
    bundle=assemble_field_bundle(plan,columns,network,analysis_id='fixture_run',geometry_artifact_id='fixture_run/project',
        network_artifact_id='fixture_run/network',field_artifact_id='fixture_run/basis')
    def serial(value):
        if isinstance(value,np.ndarray):return {'real':value.real.tolist(),'imag':value.imag.tolist()} if np.iscomplexobj(value) else value.tolist()
        if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
        if isinstance(value,list):return [serial(v) for v in value]
        return value
    document=serial({'schema':'metahz.rfdesign-native-array-fields/v1','network':network,'columns':columns,
        'field_bundle':bundle,'scientific_qualified':False})
    source=deepcopy(source['simir']);source['metadata'].update(canonical_design={'kind':'rfic_array'},rfic_array={'export_plan':plan})
    # Mathematical fixture only: the importer verifies consistency, not native authenticity.
    report={'success':True,'solver_execution_verified':True,'convergence_verified':True,'native_reopen':{'verified':True},
        'host_p0_closure':{'terminal_verified':True},'run_id':'fixture_run'}
    imported=import_native_basis(document,source=source,run_report=report)
    assert np.array_equal(imported['field_bundle']['fields'],bundle['fields'])
    assert imported['scientific_qualified'] is False
    with pytest.raises(ValueError,match='Successful owned'):import_native_basis(document,source=source,run_report={**report,'success':False})
    with pytest.raises(ValueError,match='admitted native run'):import_native_basis(document,source=source,run_report={**report,'run_id':'wrong_run'})
    bad=deepcopy(document);bad['field_bundle']['fields']['real'][0][0][0]+=.1
    with pytest.raises(ValueError,match='reconstructed columns'):import_native_basis(bad,source=source,run_report=report)
    bad=deepcopy(document);bad['field_bundle']['fields']['imag'][0].pop()
    with pytest.raises((ValueError,TypeError)):import_native_basis(bad,source=source,run_report=report)
