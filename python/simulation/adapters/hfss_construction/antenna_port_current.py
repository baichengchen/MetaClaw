"""Independent read-only Ampere current observations for a rectangular port.

The exp(+j omega t) convention gives I_source = integral(H.dl) -
j omega integral(epsilon_complex E.dA). Native fields are never replaced by
the current inferred from S11. This is a diagnostic, not an accuracy bound.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
import time

from .antenna_port_fields import parse_scalar, points

EPS0 = 8.8541878128e-12
FREQUENCY = 60e9
STATION_WEIGHTS = (5/18, 4/9, 5/18)


def require(ok, message):
    if not ok:
        raise ValueError('HFSS port current: ' + message)


def controls(value):
    require(isinstance(value, dict) and set(value) == {
        'normal_half_span_m', 'width_margin_m', 'samples_per_axis'}, 'Explicit contour controls required')
    for key in ('normal_half_span_m', 'width_margin_m'):
        require(type(value[key]) in (int, float) and math.isfinite(value[key]) and value[key] > 0,
                key + ' must be a positive finite SI distance')
    ns = value['samples_per_axis']
    require(isinstance(ns, list) and len(ns) >= 2 and all(type(n) is int and 4 <= n <= 128 for n in ns)
            and all(a < b for a, b in zip(ns, ns[1:])), 'Increasing quadrature counts required')
    return value


def epsilon_at(scene, point):
    """Exact scalar single-frequency law, including PLA loss, at an interior point."""
    selected = [body for body in scene['dielectrics'] if all(
        body['bounds_m'][2*a] < point[a] < body['bounds_m'][2*a+1] for a in range(3))]
    require(len(selected) <= 1, 'Overlapping dielectric volumes make local constitutive law ambiguous')
    if not selected:
        return complex(EPS0)
    material = next(m for m in scene['materials'] if m['id'] == selected[0]['material_id'])
    er = material['epsilon_r']; loss = material['loss']
    require(type(er) in (int, float) and math.isfinite(er) and er > 0, 'Scalar positive permittivity required')
    require(loss['kind'] in ('loss_tangent', 'conductivity'), 'Unsupported diagnostic dielectric law')
    loss_value = loss['tan_delta'] if loss['kind'] == 'loss_tangent' else loss['sigma_s_m']
    require(type(loss_value) in (int, float) and math.isfinite(loss_value) and loss_value >= 0,
            'Finite nonnegative dielectric loss required')
    imaginary = EPS0*er*loss_value if loss['kind'] == 'loss_tangent' else loss_value/(2*math.pi*FREQUENCY)
    return complex(EPS0*er, -imaginary)


def make_contours(scene, candidate, control, exterior_bounds):
    control = controls(control)
    require(scene['frequencies_hz'] == [FREQUENCY] and len(scene['ports']) == 1,
            'One exact 60 GHz port required')
    port = scene['ports'][0]
    _, axis, width, _ = points(port, 4)
    normal = next(a for a in range(3) if a not in (axis, width))
    start, end = port['integration_line_m']; sheet = port['sheet_bounds_m']
    direction = 1 if start[axis] > end[axis] else -1
    permutation = (axis, width, normal)
    orientation = 1 if permutation in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1
    u = [sheet[2*width]-control['width_margin_m'], sheet[2*width+1]+control['width_margin_m']]
    v = [sheet[2*normal]-control['normal_half_span_m'], sheet[2*normal]+control['normal_half_span_m']]
    selected = set(candidate['conductor_ids'])
    copper = [c for c in scene['conductors'] if c['role'] == 'fixed' or c['id'] in selected]
    result = []
    for station, xi in enumerate((-math.sqrt(3/5), 0., math.sqrt(3/5))):
        x = (sheet[2*axis]+sheet[2*axis+1])/2 + xi*(sheet[2*axis+1]-sheet[2*axis])/2
        fixed = list(start); fixed[axis] = x
        for a, limits in ((width, u), (normal, v)):
            require(exterior_bounds[2*a] < limits[0] < limits[1] < exterior_bounds[2*a+1],
                    'Current contour extends beyond native vacuum exterior')
        require(exterior_bounds[2*axis] < x < exterior_bounds[2*axis+1], 'Station outside native exterior')
        for body in copper:
            b = body['bounds_m']
            intersects = (b[2*axis] <= x <= b[2*axis+1]
                          and max(u[0], b[2*width]) <= min(u[1], b[2*width+1])
                          and max(v[0], b[2*normal]) <= min(v[1], b[2*normal+1]))
            require(not intersects, 'Contour or its enclosed area intersects a physical conductor')
        # Partition area at every material interface. No midpoint is placed on
        # the zero-thickness source sheet or the PLA/air interface.
        splits = [[u[0], sheet[2*width], sheet[2*width+1], u[1]], [v[0], v[1], sheet[2*normal]]]
        for body in scene['dielectrics']:
            b = body['bounds_m']
            if b[2*axis] < x < b[2*axis+1]:
                for j, (a, lim) in enumerate(((width, u), (normal, v))):
                    splits[j].extend(t for t in b[2*a:2*a+2] if lim[0] < t < lim[1])
        splits = [sorted(set(values)) for values in splits]
        result.append(dict(station=station, position_m=x, axis=axis, width=width, normal=normal,
            fixed=fixed, u=u, v=v, area_splits=splits, current_direction=direction,
            contour_orientation=orientation*direction))
    return result


def quadrature(scene, contour, n):
    """Counterclockwise rectangle in (width, normal), with SI weights."""
    u, v = contour['u'], contour['v']; w, z = contour['width'], contour['normal']
    lines = []
    for side, (axis, fixed_axis, fixed_value, lo, hi, sign) in enumerate((
        (w, z, v[0], u[0], u[1], 1), (z, w, u[1], v[0], v[1], 1),
        (w, z, v[1], u[0], u[1], -1), (z, w, u[0], v[0], v[1], -1))):
        splits = contour['area_splits'][0 if axis == w else 1]
        for segment, (left, right) in enumerate(zip(splits, splits[1:])):
            samples = []
            for i in range(n):
                p = list(contour['fixed']); p[fixed_axis] = fixed_value
                p[axis] = left+(right-left)*(i+.5)/n; samples.append(p)
            lines.append(dict(side=side, segment=segment, component=axis, points=samples,
                              weight_m=sign*contour['contour_orientation']*(right-left)/n))
    samples, weights, epsilons = [], [], []
    us, vs = contour['area_splits']
    for ua, ub in zip(us, us[1:]):
        for va, vb in zip(vs, vs[1:]):
            for j in range(n):
                for i in range(n):
                    p = list(contour['fixed']); p[w] = ua+(ub-ua)*(i+.5)/n
                    p[z] = va+(vb-va)*(j+.5)/n
                    samples.append(p); weights.append(contour['current_direction']*(ub-ua)*(vb-va)/n**2)
                    epsilons.append(epsilon_at(scene, p))
    return lines, samples, weights, epsilons


def sample_complex(calc, *, quantity, component, sample, rf, root, label):
    pts = root/(label+'.pts')
    pts.write_text('Unit=meter\n'+'\n'.join(' '.join(format(v, '.17g') for v in p) for p in sample)+'\n')
    files, fields = [str(pts)], []
    operations = [('CalcStack', ['clear']), ('EnterQty', [quantity]),
                  ('CalcOp', [('ScalarX', 'ScalarY', 'ScalarZ')[component]])]
    for part in ('Real', 'Imag'):
        path = root/(label+'-'+part+'.fld')
        for method, arguments in operations:
            getattr(calc, method)(*arguments)
        calc.CalcOp(part)
        calc.ExportToFile(str(path), str(pts), rf['solution'], ['Freq:=', '60000000000Hz', 'Phase:=', '0deg'],
            ['NAME:ExportOption', 'IncludePtInOutput:=', True, 'RefCSName:=', 'Global',
             'PtInSI:=', True, 'FieldInRefCS:=', True])
        calc.CalcStack('clear'); fields.append(parse_scalar(path, sample)); files.append(str(path))
    return [complex(a, b) for a, b in zip(*fields)], files


def ri(value):
    return [value.real, value.imag]


def native_dielectrics(hfss, scene, native_objects, background_object):
    """Uncached native assignments and scalar laws; never trust wrapper caches."""
    records = []
    require(isinstance(background_object, str) and bool(background_object), 'Explicit native exterior object required')
    bodies=scene['dielectrics']+[dict(id='declared_vacuum_exterior',material_id=None)]
    for index, body in enumerate(bodies):
        background=index==len(scene['dielectrics'])
        names = [background_object] if background else native_objects.get('dielectric_'+str(index))
        require(isinstance(names, list) and len(names) == 1, 'One native dielectric body required')
        assignment = hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab', names[0], 'Material')
        require(isinstance(assignment, str) and bool(assignment.strip('"')), 'Native dielectric assignment missing')
        name = assignment.strip('"'); raw = list(hfss.omaterial_manager.GetData(name))
        require(raw and raw[0] == 'NAME:'+name, 'Native dielectric definition identity differs')
        scalars = {}; nested = []; i = 1
        while i < len(raw):
            token = raw[i]
            if isinstance(token, (list, tuple)):
                require(token and isinstance(token[0], str), 'Malformed native dielectric child')
                nested.append(token[0].removeprefix('NAME:').casefold()); i += 1
            else:
                require(isinstance(token, str) and token.endswith(':=') and i+1 < len(raw), 'Malformed native dielectric scalar')
                require(token[:-2] not in scalars, 'Duplicated native dielectric property')
                scalars[token[:-2]] = raw[i+1]; i += 2
        keys = ('permittivity', 'dielectric_loss_tangent', 'conductivity', 'permeability')
        require(not set(nested).intersection((*keys, 'modifierdata')), 'Native tensor or modified dielectric law unsupported')
        values = {}
        for key in keys:
            value = str(scalars.get(key, ''))
            suffix = r'(?:S_per_meter|S/m)?' if key == 'conductivity' else ''
            match = re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'+suffix, value)
            require(match is not None, 'Native dielectric property is not a literal scalar: '+key)
            values[key] = float(match[1])
            require(math.isfinite(values[key]), 'Nonfinite native dielectric property')
        material = (dict(epsilon_r=1.,mu_r=1.,loss={'kind':'conductivity','sigma_s_m':0.}) if background else
                    next(m for m in scene['materials'] if m['id'] == body['material_id']))
        loss = material['loss']
        expected = dict(permittivity=material['epsilon_r'], permeability=material['mu_r'],
                        dielectric_loss_tangent=loss.get('tan_delta', 0.), conductivity=loss.get('sigma_s_m', 0.))
        require(all(math.isclose(values[k], expected[k], rel_tol=1e-12, abs_tol=0.) for k in keys),
                'Native dielectric law differs from the declared scene')
        records.append(dict(body_id=body['id'], native_object=names[0], assignment=assignment,
            native_definition_raw=raw, values=values, expected=expected, verified=True))
    return records


def averaged_current(observations, counts, modal_v, modal_i):
    """Length-average is work-conjugate to the uniform driven voltage.

    Station spread can be physical sheet charge, so it is not a modal error.
    """
    require(len(observations) == 3 and [r['station'] for r in observations] == [0, 1, 2],
            'Three ordered Gauss stations required')
    result = []
    for n in counts:
        currents = [complex(*next(q for q in row['quadratures'] if q['samples_per_subregion_axis'] == n)
                             ['source_current_a_ri']) for row in observations]
        mean = sum(w*i for w, i in zip(STATION_WEIGHTS, currents))
        result.append(dict(samples_per_subregion_axis=n, average_current_a_ri=ri(mean),
            normalized_length_weights=list(STATION_WEIGHTS),
            max_station_spread_from_average_a=max(abs(i-mean) for i in currents),
            modal_current_relative_difference=abs(mean-modal_i)/max(abs(modal_i), 1e-30),
            accepted_power_using_modal_voltage_w=.5*(modal_v*mean.conjugate()).real))
    return result


def _sample_contours(calc, scene, contours, counts, rf, root):
    """Source-neutral integration shared by driven and auxiliary observations."""
    files, records = [], []
    for contour in contours:
        rows = []
        for n in counts:
            lines, area, weights, epsilon = quadrature(scene, contour, n)
            circulation = 0j; line_records = []
            for line in lines:
                values, paths = sample_complex(calc, quantity='H', component=line['component'],
                    sample=line['points'], rf=rf, root=root,
                    label=f"scale{contour['geometry_scale']}-station{contour['station']}-n{n}-side{line['side']}-segment{line['segment']}-H")
                files.extend(paths); contribution = line['weight_m']*sum(values); circulation += contribution
                line_records.append(dict(component=line['component'], signed_weight_m=line['weight_m'],
                    contribution_a_ri=ri(contribution), native_files=paths))
            values, paths = sample_complex(calc, quantity='E', component=contour['axis'], sample=area,
                rf=rf, root=root, label=f"scale{contour['geometry_scale']}-station{contour['station']}-n{n}-area-E")
            files.extend(paths)
            displacement = 2j*math.pi*FREQUENCY*sum(e*v*w for e, v, w in zip(epsilon, values, weights))
            current = circulation-displacement
            rows.append(dict(samples_per_subregion_axis=n, contour_h_a_ri=ri(circulation),
                displacement_a_ri=ri(displacement), source_current_a_ri=ri(current),
                contour_segments=line_records,
                area_native_files=paths, area_sample_count=len(area),
                source_complex_permittivity_ri_f_m=[ri(e) for e in epsilon],
                signed_area_weights_m2=weights))
        records.append(dict(station=contour['station'], position_m=contour['position_m'],
            geometry_scale=contour['geometry_scale'], normalized_length_weight=STATION_WEIGHTS[contour['station']],
            current_axis=contour['axis'], current_direction=contour['current_direction'],
            cross_section_bounds_m={'width': contour['u'], 'normal': contour['v']},
            material_area_partition_m=contour['area_splits'], quadratures=rows,
            successive_current_change_a=[abs(complex(*b['source_current_a_ri'])-complex(*a['source_current_a_ri']))
                                         for a, b in zip(rows, rows[1:])]))
    return records, files


def _two_contour_scales(scene, candidate, control, exterior_bounds):
    controls(control)
    doubled = {**control, 'normal_half_span_m': 2*control['normal_half_span_m'],
               'width_margin_m': 2*control['width_margin_m']}
    contours = make_contours(scene, candidate, control, exterior_bounds)
    contours += make_contours(scene, candidate, doubled, exterior_bounds)
    for index, contour in enumerate(contours):
        contour['geometry_scale'] = 1 if index < 3 else 2
    return contours


def export(hfss, scene, candidate, control, exterior_bounds, rf, output_dir, backend, *, native_objects, native_background):
    material_readback = native_dielectrics(hfss, scene, native_objects, native_background)
    contours = _two_contour_scales(scene, candidate, control, exterior_bounds)
    require(rf['frequencies_hz'] == [FREQUENCY] and len(rf['s11']) == 1, 'One native 60 GHz S11 required')
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=False); began = time.monotonic_ns()
    objects_before = sorted(hfss.modeler.object_names)
    calc = hfss.odesign.GetModule('FieldsReporter')
    s = complex(*rf['s11'][0]); z0 = scene['ports'][0]['reference_ohm']
    require(z0 == 50 and math.isfinite(s.real) and math.isfinite(s.imag), 'Finite 50 ohm native wave response required')
    modal_v = math.sqrt(2*z0)*(1+s); modal_i = math.sqrt(2/z0)*(1-s)
    convergence = root/'native-convergence.txt'
    setup_name=rf['solution'].split(' : ')[0]
    hfss.export_convergence(setup_name, output_file=str(convergence))
    require(convergence.is_file() and convergence.stat().st_size > 0, 'Native convergence/pass export missing')
    records, files = _sample_contours(calc, scene, contours, control['samples_per_axis'], rf, root)
    files.insert(0, str(convergence))
    require(sorted(hfss.modeler.object_names) == objects_before, 'Current diagnostic changed native object inventory')
    averages = {str(scale): averaged_current([r for r in records if r['geometry_scale'] == scale],
                control['samples_per_axis'], modal_v, modal_i) for scale in (1, 2)}
    result = dict(schema='metaclaw.hfss-port-ampere-current/3', frequency_hz=FREQUENCY, solution=rf['solution'],setup_name=setup_name,
        convention='exp(+j omega t), peak complex phasors', native_incident_power_w=1.,
        formula='I_source = closed H line integral - j omega integral(epsilon_complex E dot current_direction dA)',
        material_law='Uncached native scalar law agrees with scene at 60 GHz; material interfaces split before quadrature',
        native_material_readback=material_readback, native_convergence_path=str(convergence),
        modal_voltage_v_ri=ri(modal_v), modal_current_a_ri=ri(modal_i),
        modal_accepted_power_w=1-abs(s)**2, observations=records, native_files=files,
        length_averaged_current=averages,
        modal_voltage_power_interpretation='Projection of the independently observed average-current discrepancy using S-derived voltage; not a second independent power check. Compare separately with field-integrated voltage.',
        contour_geometry_change_a=[abs(complex(*a['average_current_a_ri'])-complex(*b['average_current_a_ri']))
                                   for a,b in zip(averages['1'], averages['2'])],
        station_spread_interpretation='Physical sheet charge can change current along the gap; only its length average is compared with modal current',
        geometry_modified=False, fresh_solve_performed=False, qualified=False,
        elapsed_seconds=(time.monotonic_ns()-began)/1e9,
        limitations='Diagnostic point interpolation, quadrature and native H recovery indicators; no rigorous bound and no substitution for native power channels')
    path = root/'port-ampere-current.yaml'; backend.write_json_create_once(path, result)
    result['native_files'].append(str(path)); return result


def export_source_neutral(hfss, scene, candidate, control, exterior_bounds, solution,
                          output_dir, backend, *, native_objects, native_background,
                          source_context, voltage_trace):
    """Read retained fields under an explicit source vector, without S-derived I.

    This reports independently integrated current and V-line times mean-current
    work. It does not assign total incident plane-wave power or claim exact
    distributed port work before the terminal relation has been qualified.
    """
    require(isinstance(source_context, dict) and source_context.get('schema') == 'metaclaw.hfss-retained-source-state/1'
        and source_context.get('source_kind') in ('port','plane1','plane2')
        and isinstance(source_context.get('analysis_owner_run_id'), str) and bool(source_context['analysis_owner_run_id'])
        and source_context.get('solution') == solution and source_context.get('field_type') == 'TotalFields'
        and source_context.get('fresh_solve_performed') is False
        and isinstance(source_context.get('native_source_entries'), list)
        and len(source_context['native_source_entries']) == 3, 'Explicit retained native source context required')
    require(voltage_trace.get('schema') == 'metaclaw.hfss-auxiliary-port-trace/2'
        and voltage_trace.get('field_type') == 'TotalFields' and voltage_trace.get('quadratures'),
        'Actual source-state field voltage required')
    line = max(voltage_trace['quadratures'], key=lambda row: row['samples_per_axis'])
    voltage = complex(*line['integration_line_voltage_ri'])
    require(math.isfinite(voltage.real) and math.isfinite(voltage.imag), 'Nonfinite observed line voltage')
    material_readback = native_dielectrics(hfss, scene, native_objects, native_background)
    contours = _two_contour_scales(scene, candidate, control, exterior_bounds)
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=False); began = time.monotonic_ns()
    objects_before = sorted(hfss.modeler.object_names)
    records, files = _sample_contours(hfss.odesign.GetModule('FieldsReporter'), scene, contours,
        control['samples_per_axis'], {'solution': solution}, root)
    require(sorted(hfss.modeler.object_names) == objects_before, 'Current extraction changed native objects')
    averages = {}
    for scale in (1,2):
        rows = [r for r in records if r['geometry_scale'] == scale]
        require([r['station'] for r in rows] == [0,1,2], 'Incomplete station roster')
        averages[str(scale)] = []
        for index,n in enumerate(control['samples_per_axis']):
            currents = [complex(*r['quadratures'][index]['source_current_a_ri']) for r in rows]
            mean = sum(w*i for w,i in zip(STATION_WEIGHTS, currents))
            averages[str(scale)].append(dict(samples_per_subregion_axis=n,
                average_current_a_ri=ri(mean), normalized_length_weights=list(STATION_WEIGHTS),
                max_station_spread_from_average_a=max(abs(i-mean) for i in currents),
                field_line_voltage_v_ri=ri(voltage), field_line_voltage_samples=line['samples_per_axis'],
                terminal_work_observation_w=.5*(voltage*mean.conjugate()).real))
    result = dict(schema='metaclaw.hfss-source-neutral-port-current/1', frequency_hz=FREQUENCY,
        solution=solution, source_context=source_context, convention='exp(+j omega t), peak complex phasors',
        formula='I_source = closed H line integral - j omega integral(epsilon_complex E dot current_direction dA)',
        native_material_readback=material_readback, observations=records, native_files=files,
        voltage_native_files=voltage_trace['native_files'], length_averaged_current=averages,
        total_injected_source_work_w=None, incident_power_normalization=None, current_inferred_from_s=False,
        terminal_work_interpretation='0.5 Re(field line V times conjugate length-averaged Ampere I); independent field observation. Uniform-mode/work-conjugacy and quadrature must be qualified; this is not total plane-wave source work.',
        fresh_solve_performed=False, geometry_modified=False, qualified=False, production_timing_eligible=False,
        elapsed_seconds=(time.monotonic_ns()-began)/1e9)
    path = root/'source-neutral-current.yaml'; backend.write_json_create_once(path, result)
    result['native_files'].append(str(path)); return result


def export_from_request(hfss, simir, built, rf, output_dir, backend):
    request = simir['metadata']['canonical_design']['request']
    boundaries = built['open_region_boundaries']
    require(len(boundaries) == 1 and boundaries[0]['readback_verified'] is True, 'Native exterior readback required')
    units = str(hfss.oeditor.GetModelUnits()); scale = {'m': 1., 'meter': 1., 'mm': .001, 'cm': .01, 'um': 1e-6}.get(units)
    require(scale is not None, 'Native exterior length unit unavailable')
    native = boundaries[0]['region_bounding_box']
    exterior = [native[a+3*side]*scale for a in range(3) for side in (0, 1)]
    return export(hfss, request['scene'], request['candidate'], request['hfss_numerics']['port_current_contour'],
                  exterior, rf, output_dir, backend, native_objects=built['node_object_map'],
                  native_background=boundaries[0]['region_object_name'])
