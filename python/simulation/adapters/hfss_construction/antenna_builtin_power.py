"""Independent native antenna-parameter reports from an already solved design.

These observations never replace required field integrals or infer a missing
channel. The caller owns the Desktop and charges all postprocessing time.
"""
from __future__ import annotations

import math
from pathlib import Path
import time


def require(ok, message):
    if not ok:
        raise ValueError('HFSS native power diagnostic: ' + message)


def read_quantity(data, expression, frequencies_hz):
    from .antenna_rf import _FREQUENCY
    units = str(data.units_data.get(expression, ''))
    factor = {'W': 1., 'mW': 1e-3, 'uW': 1e-6}.get(units)
    frequency_factor = _FREQUENCY.get(data.units_sweeps.get('Freq'))
    require(factor is not None and frequency_factor is not None,
            'Native power or frequency has no supported explicit unit')
    parts = []
    for formula in ('real', 'imag'):
        pair = data.get_expression_data(expression, formula=formula,
            convert_to_SI=False, use_quantity=False, sweeps='Freq')
        require(isinstance(pair, (list, tuple)) and len(pair) == 2,
                'Native complex quantity shape differs')
        frequency = [float(v)*frequency_factor for v in pair[0]]
        values = [float(v) for v in pair[1]]
        require(len(values) == len(frequency) == len(frequencies_hz)
            and all(math.isfinite(v) for v in values+frequency)
            and all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-3)
                    for a,b in zip(frequency,frequencies_hz)),
            'Native exact frequency roster or values differ')
        parts.append(values)
    return {'expression':expression, 'native_unit':units,
        'native_complex_values': [list(pair) for pair in zip(*parts)],
        'complex_values_w': [[a*factor,b*factor] for a,b in zip(*parts)],
        'frequencies_hz':list(frequencies_hz)}


def export(hfss, rf, output_dir, backend):
    """Observe native reports; retain a precise diagnostic failure if unavailable."""
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns()
    name='MC_IndependentPowerSphere'
    result={'schema':'metaclaw.hfss-native-antenna-power-diagnostic/1',
        'solution':rf['solution'], 'frequencies_hz':rf['frequencies_hz'],
        'quantities':{}, 'errors':[], 'native_files':[], 'geometry_modified':False,
        'fresh_solve_performed':False, 'qualified':False,
        'radiated_power_method_changed':False,
        'radiated_power_method_interpretation':'Native existing method; no setter called; saved native RadPowerMethod must be inspected separately'}
    sphere=None
    original_names=sorted(hfss.modeler.object_names)
    try:
        result['original_field_setups']=[item.name for item in hfss.field_setups]
        require(name not in result['original_field_setups'],'Diagnostic sphere already exists')
        sphere=hfss.insert_infinite_sphere(name=name, definition='Theta-Phi',
            theta_start=0,theta_stop=180,theta_step=2,
            phi_start=0,phi_stop=360,phi_step=2,units='deg')
        require(sphere and sphere.name==name,'Native postprocessing sphere creation failed')
        result['requested_sphere']={'name':name,'theta_deg':[0,180,2],'phi_deg':[0,360,2],
            'custom_radiation_faces':None,'custom_coordinate_system':None}
        # Wrapper properties are explicitly labelled; they are not an independent readback.
        result['wrapper_sphere_properties']=dict(sphere.props)
        for expression in ('IncidentPower','AcceptedPower','RadiatedPower'):
            try:
                report=hfss.post.reports_by_category.antenna_parameters(expression,rf['solution'],name)
                require(report is not None and report is not False,'Native report type unavailable')
                report.variations={'Freq':['All']}
                data=report.get_solution_data()
                require(data is not None and data is not False,'Native report data unavailable')
                csv=root/(expression+'.csv')
                require(data.export_data_to_csv(str(csv)) is True and csv.is_file()
                    and 0<csv.stat().st_size<1024*1024,'Original native report CSV unavailable')
                result['native_files'].append(str(csv))
                result['quantities'][expression]={'native_csv':str(csv),
                    'units_data':{str(k):str(v) for k,v in data.units_data.items()},
                    'units_sweeps':{str(k):str(v) for k,v in data.units_sweeps.items()}}
                result['quantities'][expression].update(read_quantity(data,expression,rf['frequencies_hz']))
            except Exception as exc:
                result['errors'].append({'phase':expression,'type':type(exc).__name__,'message':str(exc)})
    except Exception as exc:
        result['errors'].append({'phase':'sphere','type':type(exc).__name__,'message':str(exc)})
    finally:
        if sphere is not None:
            require(sphere.delete() is True,'Cannot remove owned diagnostic sphere')
            result['sphere_removed']=True
        require(sorted(hfss.modeler.object_names)==original_names,'Power diagnostic changed model geometry')
        result['elapsed_seconds']=(time.monotonic_ns()-began)/1e9
        result['all_native_quantities_observed']=all('complex_values_w' in result['quantities'].get(k,{})
            for k in ('IncidentPower','AcceptedPower','RadiatedPower'))
        if result['all_native_quantities_observed']:
            result['accepted_minus_incident_times_one_minus_s_abs_squared_w']=[
                a[0]-i[0]*(1-abs(complex(*s))**2) for a,i,s in zip(
                    result['quantities']['AcceptedPower']['complex_values_w'],
                    result['quantities']['IncidentPower']['complex_values_w'],rf['s11'])]
        destination=root/'native-antenna-parameters.yaml'
        backend.write_json_create_once(destination,result)
    result['native_files'].append(str(destination))
    return result
