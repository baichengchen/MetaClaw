"""Dependency-free admission of optional, fully typed far-field frame artifacts."""
import math
import struct

FAR_FIELD_SCHEMA = 'metaclaw.flexible-far-field/1'
FAR_FIELD_MAX_POINTS = 8192
FAR_FIELD_RELATIVE_TOLERANCE = 1e-8
FAR_FIELD_CONVENTIONS = {
    'phasor':'exp(+j*omega*t);peak',
    'radial_dependence':'E(r*n)=exp(-j*k*r)*F_E(n)/r+O(r^-2)',
    'coordinate_frame':'world_cartesian_xyz', 'phase_origin_m':[0.,0.,0.],
    'exterior':'homogeneous_free_space', 'incident_power_w':1., 'incident_phase_rad':0.,
    'complex_layout':'interleaved_real_imag_little_endian_float64',
    'direction_order':'ascending_gauss_legendre_z_then_uniform_phi_from_zero',
}
FAR_FIELD_ARRAYS = {
    'directions':('1','real_xyz',3),
    'solid_angle_weights':('sr','real_scalar',1),
    'electric_far_amplitude':('V','complex_xyz',6),
    'magnetic_far_amplitude':('A','complex_xyz',6),
    'radiation_intensity':('W/sr','real_scalar',1),
}


def sample_indices(count):
    size=min(17,count)
    return [i*(count-1)//(size-1) for i in range(size)]


def _same(actual,expected):
    if isinstance(expected,dict):
        return isinstance(actual,dict) and actual.keys()==expected.keys() and all(_same(actual[k],v) for k,v in expected.items())
    if isinstance(expected,list):
        return isinstance(actual,list) and len(actual)==len(expected) and all(_same(a,b) for a,b in zip(actual,expected))
    if type(expected) in (float,int): return type(actual) in (float,int) and actual==expected
    return type(actual) is type(expected) and actual==expected


def validate_far_field(value,frame,decode):
    """Check identity, actual arrays, spherical weights and peak-phasor power.

    Current coherence is a declared backend reconstruction check, not independent
    science or authentication. Backends must reproduce the saved sample vectors.
    """
    if not isinstance(value,dict) or set(value) != {'schema','identity','conventions','quadrature','arrays',
            'eta_ohm','radiated_power_w','source_quadrature_order','current_coherence'} or value['schema'] != FAR_FIELD_SCHEMA:
        raise ValueError('Invalid far-field artifact schema')
    identity={key:frame[key] for key in ('run_id','solution_id','geometry_solution_id','field_solution_id',
        'backend_id','model_id','state_index','curvature_m_inv')}
    identity.update(frequency_hz=frame['project']['frequency_hz'],current_basis_kind=frame['current_basis']['kind'],
                    coefficient_count=frame['current_basis']['coefficient_count'])
    if not _same(value['identity'],identity) or not _same(value['conventions'],FAR_FIELD_CONVENTIONS):
        raise ValueError('Far-field identity or physical convention differs from its solved frame')
    q=value['quadrature']
    if not isinstance(q,dict) or set(q) != {'kind','z_order','phi_count','point_count'} or q.get('kind') != 'gauss_legendre_z_uniform_phi':
        raise ValueError('Invalid far-field spherical quadrature')
    order=q['z_order']; n=q['point_count']
    if (type(order) is not int or not 2<=order<=64 or type(q['phi_count']) is not int or q['phi_count']!=2*order
            or type(n) is not int or n!=2*order*order or n>FAR_FIELD_MAX_POINTS
            or type(value['source_quadrature_order']) is not int or not 1<=value['source_quadrature_order']<=64):
        raise ValueError('Far-field quadrature exceeds the bounded policy')
    eta=value['eta_ohm']
    if type(eta) not in (float,int) or not math.isfinite(eta) or abs(eta-376.730313668)>1e-6:
        raise ValueError('Far field needs the declared lossless free-space impedance')
    arrays=value['arrays']
    if not isinstance(arrays,dict) or arrays.keys()!=FAR_FIELD_ARRAYS.keys():
        raise ValueError('Far field lacks required typed arrays')
    decoded={}
    for name,(unit,layout,width) in FAR_FIELD_ARRAYS.items():
        item=arrays[name]
        if (not isinstance(item,dict) or set(item) != {'units','layout','byte_length','values'}
                or item['units'] != unit or item['layout'] != layout
                or type(item['byte_length']) is not int or item['byte_length']!=n*width*8):
            raise ValueError('Far-field array units, layout or byte length are inconsistent')
        shape=[n,3,2] if width==6 else [n,3] if width==3 else [n]
        raw=decode(item['values'],dtype='<f8',shape=shape)
        numbers=[v[0] for v in struct.iter_unpack('<d',raw)]
        if not all(math.isfinite(x) for x in numbers): raise ValueError('Nonfinite far-field array')
        decoded[name]=numbers
    directions=[decoded['directions'][3*i:3*i+3] for i in range(n)]
    weights=decoded['solid_angle_weights']; intensity=decoded['radiation_intensity']
    if any(w<=0 for w in weights) or abs(sum(weights)-4*math.pi)>1e-10:
        raise ValueError('Far-field weights do not integrate a complete sphere')
    last_z=-2.
    for row in range(order):
        z=directions[row*2*order][2]
        if not -1<z<1 or z<=last_z: raise ValueError('Invalid ordered spherical nodes')
        last_z=z; p0,p1=1.,z
        for degree in range(2,order+1): p0,p1=p1,((2*degree-1)*z*p1-(degree-1)*p0)/degree
        derivative=order*(z*p1-p0)/(z*z-1)
        if abs(p1)>1e-10 or not math.isfinite(derivative) or derivative==0:
            raise ValueError('Spherical nodes do not match the declared Gauss order')
        weight=2/((1-z*z)*derivative*derivative)*math.pi/order
        radius=math.sqrt(1-z*z)
        for phi in range(2*order):
            index=row*2*order+phi; angle=math.pi*phi/order
            expected=(radius*math.cos(angle),radius*math.sin(angle),z)
            if max(abs(a-b) for a,b in zip(directions[index],expected))>1e-10 or abs(weights[index]-weight)>1e-10:
                raise ValueError('Far-field directions or weights differ from their quadrature')
    def vectors(name):
        values=decoded[name]
        return [[complex(values[6*i+2*k],values[6*i+2*k+1]) for k in range(3)] for i in range(n)]
    electric,magnetic=vectors('electric_far_amplitude'),vectors('magnetic_far_amplitude')
    for d,e,h,u in zip(directions,electric,magnetic,intensity):
        norm=sum(x.real*x.real+x.imag*x.imag for x in e)
        if not math.isfinite(norm):
            raise ValueError('Far electric field norm exceeds finite bounds')
        if abs(sum(a*b for a,b in zip(d,e)))>1e-10*max(math.sqrt(norm),1e-20):
            raise ValueError('Far electric field is not transverse')
        cross=[(d[1]*e[2]-d[2]*e[1])/eta,(d[2]*e[0]-d[0]*e[2])/eta,(d[0]*e[1]-d[1]*e[0])/eta]
        differences=[a-b for a,b in zip(h,cross)]
        error=sum(x.real*x.real+x.imag*x.imag for x in differences)
        expected_norm=sum(x.real*x.real+x.imag*x.imag for x in cross)
        if not math.isfinite(error) or error>1e-20*max(expected_norm,1e-40):
            raise ValueError('Far magnetic field differs from the outgoing electric field')
        if u<0 or abs(u-norm/(2*eta))>1e-10*max(norm/(2*eta),1e-20):
            raise ValueError('Far radiation intensity differs from peak vector amplitude')
    power=sum(w*u for w,u in zip(weights,intensity))
    if not math.isfinite(power) or power<=0:
        raise ValueError('Far-field radiation integral exceeds finite bounds')
    for expected in (value['radiated_power_w'],frame['port']['radiated_power_w']):
        if type(expected) not in (float,int) or not math.isfinite(expected) or expected<=0 or abs(power-expected)>FAR_FIELD_RELATIVE_TOLERANCE*max(power,expected):
            raise ValueError('Stored far-field power differs from its solved radiation integral')
    coherence=value['current_coherence']; indices=sample_indices(n)
    if (not isinstance(coherence,dict) or set(coherence) != {'method','sample_indices','electric_relative_error','magnetic_relative_error','independent_reference_comparison'}
            or coherence['method']!='saved_current_far_field_reconstruction' or coherence['sample_indices']!=indices
            or not isinstance(coherence['sample_indices'],list)
            or any(type(index) is not int for index in coherence['sample_indices'])
            or coherence['independent_reference_comparison'] is not False):
        raise ValueError('Far-field artifact lacks its bounded current reconstruction check')
    for key in ('electric_relative_error','magnetic_relative_error'):
        error=coherence[key]
        if type(error) not in (float,int) or not math.isfinite(error) or not 0<=error<=FAR_FIELD_RELATIVE_TOLERANCE:
            raise ValueError('Far-field current reconstruction failed')
    return value
