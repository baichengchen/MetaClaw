"""Independent standard-library admission fixtures; these are not EM qualification."""
import base64
from copy import deepcopy
import math
import struct

import pytest

from metaclaw_core.flexible_antenna_contract import validate_encoded_array
from metaclaw_core.flexible_antenna_far_field import (
    FAR_FIELD_ARRAYS,FAR_FIELD_CONVENTIONS,FAR_FIELD_SCHEMA,sample_indices,validate_far_field)


def encoded(values,shape):
    return dict(dtype='<f8',shape=shape,data_base64=base64.b64encode(struct.pack('<'+'d'*len(values),*values)).decode())


@pytest.fixture
def fixture():
    eta=376.730313668; directions=[]; electric=[]; magnetic=[]; intensity=[]
    for z in (-1/math.sqrt(3),1/math.sqrt(3)):
        for phi in range(4):
            d=[math.sqrt(1-z*z)*math.cos(phi*math.pi/2),math.sqrt(1-z*z)*math.sin(phi*math.pi/2),z]
            e=[complex((1 if axis==1 else 0)-d[axis]*d[1],0) for axis in range(3)]
            h=[(d[1]*e[2]-d[2]*e[1])/eta,(d[2]*e[0]-d[0]*e[2])/eta,(d[0]*e[1]-d[1]*e[0])/eta]
            directions.extend(d); electric.extend(v for x in e for v in (x.real,x.imag))
            magnetic.extend(v for x in h for v in (x.real,x.imag))
            intensity.append(sum(abs(x)**2 for x in e)/(2*eta))
    values={'directions':directions,'solid_angle_weights':[math.pi/2]*8,
        'electric_far_amplitude':electric,'magnetic_far_amplitude':magnetic,'radiation_intensity':intensity}
    arrays={key:dict(units=unit,layout=layout,byte_length=8*width*8,
        values=encoded(values[key],[8,3,2] if width==6 else [8,3] if width==3 else [8]))
        for key,(unit,layout,width) in FAR_FIELD_ARRAYS.items()}
    frame=dict(run_id='aabbccddeeff',solution_id='native-15',geometry_solution_id='native-15',
        field_solution_id='native-15',backend_id='test_wire',model_id='test_wire',state_index=15,curvature_m_inv=0.,
        project=dict(frequency_hz=2.4e9),current_basis=dict(kind='hat',coefficient_count=115),
        port=dict(radiated_power_w=sum(intensity)*math.pi/2))
    identity={key:frame[key] for key in ('run_id','solution_id','geometry_solution_id','field_solution_id',
        'backend_id','model_id','state_index','curvature_m_inv')}
    identity.update(frequency_hz=2.4e9,current_basis_kind='hat',coefficient_count=115)
    artifact=dict(schema=FAR_FIELD_SCHEMA,identity=identity,conventions=deepcopy(FAR_FIELD_CONVENTIONS),
        quadrature=dict(kind='gauss_legendre_z_uniform_phi',z_order=2,phi_count=4,point_count=8),
        arrays=arrays,eta_ohm=eta,radiated_power_w=frame['port']['radiated_power_w'],source_quadrature_order=4,
        current_coherence=dict(method='saved_current_far_field_reconstruction',sample_indices=sample_indices(8),
            electric_relative_error=0.,magnetic_relative_error=0.,independent_reference_comparison=False))
    return artifact,frame


def test_valid_full_sphere_fixture(fixture):
    artifact,frame=fixture
    assert validate_far_field(artifact,frame,validate_encoded_array) is artifact


@pytest.mark.parametrize('path,value',[
    (('schema',),'unknown'),(('identity','state_index'),14),(('identity','frequency_hz'),2.5e9),
    (('conventions','incident_power_w'),True),(('conventions','phase_origin_m'),[0,0,.001]),
    (('quadrature','z_order'),1000000),(('quadrature','point_count'),True),
    (('source_quadrature_order',),0),(('eta_ohm',),377.),(('radiated_power_w',),float('nan')),
    (('arrays','directions','units'),'m'),(('arrays','electric_far_amplitude','layout'),'complex_rms'),
    (('arrays','electric_far_amplitude','byte_length'),1),
    (('arrays','directions','values','data_base64'),'AAAA'),
    (('current_coherence','electric_relative_error'),float('inf')),
    (('current_coherence','magnetic_relative_error'),.01),
    (('current_coherence','independent_reference_comparison'),True),
    (('current_coherence','sample_indices'),[False,1,2,3,4,5,6,7]),
])
def test_metadata_mutations_rejected(fixture,path,value):
    artifact,frame=fixture; item=artifact
    for key in path[:-1]: item=item[key]
    item[path[-1]]=value
    with pytest.raises(ValueError): validate_far_field(artifact,frame,validate_encoded_array)


@pytest.mark.parametrize('key,offset,value',[
    ('directions',0,0.),('solid_angle_weights',0,0.),('electric_far_amplitude',0,.2),
    ('magnetic_far_amplitude',0,.1),('radiation_intensity',0,.2),
    ('electric_far_amplitude',0,1e308),('electric_far_amplitude',0,float('inf')),
    ('magnetic_far_amplitude',0,1e308),
])
def test_actual_vector_power_and_finite_arithmetic_are_checked(fixture,key,offset,value):
    artifact,frame=fixture; array=artifact['arrays'][key]['values']
    raw=base64.b64decode(array['data_base64']); values=list(struct.unpack('<'+'d'*(len(raw)//8),raw))
    values[offset]=value; artifact['arrays'][key]['values']=encoded(values,array['shape'])
    with pytest.raises(ValueError): validate_far_field(artifact,frame,validate_encoded_array)
