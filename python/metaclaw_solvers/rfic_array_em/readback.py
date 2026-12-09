"""Read actual native saved sphere settings and frequency-bound report arrays.

No session creation or solve. The caller owns the Desktop and source lifetime.
"""
from pathlib import Path
import math
import re
import numpy as np


def require(ok,message):
    if not ok: raise ValueError(message)


def saved_tree(hfss):
    from simulation.adapters.hfss_construction.saved_planar import _model_tree
    require(hfss.save_project() is True,'Fresh native project save failed')
    path=Path(hfss.project_file)
    require(path.is_file() and path.stat().st_size<=32*1024**2,'Bounded saved native project required')
    return _model_tree(path.read_bytes(),str(hfss.odesign.GetName()))


def _angle(value):
    match=re.fullmatch(r'([+\-0-9.eE]+)deg',str(value))
    require(match is not None,'Saved angle must be literal degrees')
    result=float(match[1]);require(math.isfinite(result),'Nonfinite saved angle')
    return result


def saved_port_paths(simir,root):
    """Validate native serialized port settings and directed integration paths."""
    from simulation.adapters.hfss_construction.saved_planar import child
    boundaries=child(child(root,'BoundarySetup'),'Boundaries')
    rows=[]
    for excitation in simir['excitations']:
        port=child(boundaries,excitation['id']);wave=excitation['waveform']
        require(port['assignments'].get('BoundType')=='Lumped Port'
            and port['assignments'].get('DoDeembed')=='false'
            and port['assignments'].get('Impedance')=='50ohm','Saved native port impedance/type/deembed differs')
        mode=child(child(port,'Modes'),'Mode1')
        require(mode['assignments'].get('UseIntLine')=='true','Saved native integration line missing')
        positions=child(mode,'IntLine')['children']
        require(len(positions)==2,'Saved integration path differs')
        expected=[wave['integration_line'][key] for key in ('start','end')]
        actual=[[float(p['assignments'][axis+'Position']) for axis in 'XYZ'] for p in positions]
        require(np.isfinite(actual).all() and np.allclose(actual,expected,rtol=0,atol=1e-8),
            'Saved integration endpoint differs from source')
        rows.append({'port_id':excitation['id'],'endpoints_model_units':actual,
            'owner_node_ids':[wave['signal_node'],wave['reference_node']]})
    return rows


def readback_sphere(hfss,ring):
    """Use saved native grammar plus fresh radiation-child roster, never props cache."""
    from simulation.adapters.hfss_construction.saved_planar import child
    root=saved_tree(hfss)
    saved=child(child(child(root,'RadField'),'FarFieldSetups'),ring['name'])['assignments']
    require(saved.get('CSDefinition')=='Theta-Phi' and saved.get('Polarization')=='Linear'
            and saved.get('UseCustomRadiationSurface')=='false' and saved.get('UseLocalCS')=='false',
            'Native sphere polarization, surface or coordinate frame differs')
    radiation=hfss.odesign.GetChildObject('Radiation')
    require(ring['name'] in list(radiation.GetChildNames()),'Saved sphere missing from native radiation roster')
    keys={'theta_deg':'ThetaStart','phi_start_deg':'PhiStart','phi_stop_deg':'PhiStop','phi_step_deg':'PhiStep'}
    actual={'name':ring['name'],**{k:_angle(saved[v]) for k,v in keys.items()}}
    require(abs(_angle(saved['ThetaStop'])-actual['theta_deg'])<1e-8 and _angle(saved['ThetaStep'])==1.,
            'Native Gaussian ring is not a single latitude')
    require(all(abs(actual[k]-ring[k])<1e-8 for k in keys),'Saved native sampling differs')
    return dict(ring)


def readback_power_sphere(hfss):
    from simulation.adapters.hfss_construction.saved_planar import child
    root=saved_tree(hfss)
    saved=child(child(child(root,'RadField'),'FarFieldSetups'),'RFIC_PowerSphere')['assignments']
    require(saved.get('CSDefinition')=='Theta-Phi' and saved.get('Polarization')=='Linear'
        and saved.get('UseCustomRadiationSurface')=='false' and saved.get('UseLocalCS')=='false',
        'Native power sphere has different origin, surfaces or polarization')
    for key,value in {'ThetaStart':0.,'ThetaStop':180.,'ThetaStep':5.,'PhiStart':0.,'PhiStop':355.,'PhiStep':5.}.items():
        require(_angle(saved[key])==value,'Native power sphere does not cover the frozen angular domain')
    require('RFIC_PowerSphere' in list(hfss.odesign.GetChildObject('Radiation').GetChildNames()),
        'Native power sphere absent from fresh roster')
    return {'verified':True,'origin':'Global','surface':'all_assigned_radiation_surfaces'}


def report_values(hfss,plan,expressions,*,category='Modal Solution Data',context=None,units=None):
    options={} if context is None else {'context':context}
    data=hfss.post.get_solution_data(expressions=expressions,setup_sweep_name=plan['setup_sweep'],
        domain='Sweep',variations={'Freq':[f"{plan['frequency_hz']:.17g}Hz"]},
        primary_sweep_variable='Freq',report_category=category,**options)
    require(data is not False and data is not None and set(data.expressions)==set(expressions),
            'Native report has missing expressions')
    scale={'Hz':1.,'kHz':1e3,'MHz':1e6,'GHz':1e9}.get(data.units_sweeps.get('Freq'))
    require(scale is not None,'Unknown native report frequency units')
    result={}
    for expression in expressions:
        if units is not None:require(data.units_data.get(expression) in units,'Native report units differ: '+expression)
        parts=[]
        for part in ('real','imag'):
            x,y=data.get_expression_data(expression,formula=part,convert_to_SI=False,sweeps='Freq')
            x=np.asarray(x,float);y=np.asarray(y,float)
            require(x.shape==y.shape==(1,) and np.isfinite(x).all() and np.isfinite(y).all()
                and np.isclose(x[0]*scale,plan['frequency_hz'],rtol=1e-12,atol=0),
                'Native report differs from exact one-frequency request')
            parts.append(float(y[0]))
        result[expression]=complex(*parts)
    return result


def read_network(hfss,plan):
    ports=[plan['native_port_names'][p]+':1' for p in plan['port_ids']]
    expressions=[f'S({o},{i})' for o in ports for i in ports]
    values=report_values(hfss,plan,expressions,units={'','unitless'})
    matrix=np.array([values[e] for e in expressions]).reshape(len(ports),len(ports))
    impedance=[f'Zo({p})' for p in ports]
    observed=report_values(hfss,plan,impedance,units={'ohm','ohms'})
    z=np.array([observed[e] for e in impedance])
    require(np.allclose(z,50.,rtol=0,atol=1e-8),'Native modal references require an explicit S/field renormalization')
    return matrix,z.real.tolist()


def readback_powers(hfss,source_id,frequency_hz,*,plan):
    require(frequency_hz==plan['frequency_hz'],'Native power frequency differs')
    readback_power_sphere(hfss)
    values=report_values(hfss,plan,['IncidentPower','AcceptedPower','RadiatedPower'],
        category='Antenna Parameters',context='RFIC_PowerSphere',units={'W'})
    require(all(abs(v.imag)<1e-12 for v in values.values()),'Native powers are not real')
    return {'source_id':source_id,'frequency_hz':frequency_hz,
            **{k:values[e].real for k,e in [('incident_w','IncidentPower'),('accepted_w','AcceptedPower'),('radiated_w','RadiatedPower')]}}
