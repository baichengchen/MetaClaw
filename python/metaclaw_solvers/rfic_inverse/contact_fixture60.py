"""Closed, dependency-free floating-contact current fixture for both solvers."""
from copy import deepcopy
import math

SCHEMA = 'metahz.floating-contact-current-fixture/1'


def fixture_scene():
    """Closed canonical two-port copper/via control, separate from RFIC scenes."""
    bodies=[('LOWER',[-2,-.25,0,.25,.25,.25]),('VIA',[-.25,-.25,.25,.25,.25,.75]),
            ('UPPER',[-.25,-.25,.75,2,.25,1]),('RETURN',[-2,-.75,-.75,2,.75,-.5])]
    ports=[];caps=[]
    for pid,x,upper,positive,direction in [('P1',-2,0,'LOWER',1),('P2',2,.75,'UPPER',-1)]:
        corners=[[x,-.25,-.5],[x,.25,-.5],[x,.25,upper],[x,-.25,upper]]
        ports.append(dict(id=pid,corners_um=corners,width_um=.5,current_direction=[0,0,1],
            negative_contact=pid+'_N',positive_contact=pid+'_P',
            negative_object_id='RETURN',positive_object_id=positive,
            reference_ohm=50.,source='uniform_impressed_tangential_current_sheet',
            current_density='J_s=I_RMS/width',voltage='-integral_sheet(E dot current_direction)dS/width',
            central_line_is_not_voltage_authority=True))
        for suffix,z,obj in [('N',-.5,'RETURN'),('P',upper,positive)]:
            caps.append(dict(id=pid+'_'+suffix,object_id=obj,
                corners_um=[[x,-.25,z],[x,.25,z],[x+direction*.25,.25,z],[x+direction*.25,-.25,z]],
                condition='tangential_E_zero',potential='independent_floating_unknown',
                thickness_um=0.,grounded=False,voltage_fixed=False))
    return dict(schema=SCHEMA,study_id='finite_copper_via_floating_contact_current_control_v2',
        units='um',frequency_hz=60e9,phasor='exp(+j omega t)',field_normalization='RMS',
        epsilon_0_F_m=8.8541878188e-12,mu_0_H_m=1.25663706127e-6,
        domain=dict(bounds_um=[-3,-1.5,-1.5,3,1.5,2],boundary='closed_PEC'),
        copper=dict(conductivity_S_m=5.8e7,relative_permittivity=1.,relative_permeability=1.,loss_tangent=0.),
        vacuum=dict(conductivity_S_m=0.,relative_permittivity=1.,relative_permeability=1.,loss_tangent=0.),
        conductors=[dict(object_id=name,bounds_um=bounds) for name,bounds in bodies],
        ports=ports,contacts=caps,
        source_ribbon_prisms=[dict(id='P1_RIBBON',port_id='P1',bounds_um=[-2,-.25,-.5,-1.75,.25,0],
            role='nonphysical_vacuum_observation_partition',new_material_or_boundary=False),
            dict(id='P2_RIBBON',port_id='P2',bounds_um=[1.75,-.25,-.5,2,.25,.75],
            role='nonphysical_vacuum_observation_partition',new_material_or_boundary=False)],
        sources=dict(order=['basis_P1','basis_P2','actual_coherent'],
            currents_real_A=[[1.,0.,1/math.sqrt(2)],[0.,1.,.5/math.sqrt(2)]],
            currents_imag_A=[[0.,0.,0.],[0.,0.,math.sqrt(3)/math.sqrt(8)]],
            native_peak_or_RMS_conversion='requires_independent_calibration; canonical_current_is_RMS'),
        ownership=dict(contact_faces='explicit_zero_thickness_ideal_fixture',
            finite_copper_material_volume_unchanged=True,contact_cap_potentials_not_grounded=True,
            native_compact_reference_planes_qualified=False),
        physical_qualification=False,native_execution_allowed=False)


def validate_fixture(scene):
    """Accept only the frozen complete fixture, never a caller's status label."""
    def exact(actual,expected):
        if type(expected) is dict:
            return type(actual) is dict and set(actual)==set(expected) and all(exact(actual[k],v) for k,v in expected.items())
        if type(expected) is list:
            return type(actual) is list and len(actual)==len(expected) and all(exact(a,b) for a,b in zip(actual,expected))
        if type(expected) in (int,float):
            return type(actual) in (int,float) and actual==expected
        return type(actual) is type(expected) and actual==expected
    if not exact(scene,fixture_scene()):
        raise ValueError('Exact closed floating-contact fixture contract required')
    return deepcopy(scene)


