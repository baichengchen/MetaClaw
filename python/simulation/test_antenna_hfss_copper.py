"""No-launch regressions for actual-volume copper and independent loss export."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.test_antenna_hfss import scene
from simulation.simir.antenna_scene import build_antenna_scene, unsupported_antenna_physics
from simulation.adapters.hfss_construction import antenna_power, material_assignment


def compiled():
    value = scene()
    value['frequencies_hz'] = [60e9]
    value['targets'][0].update(start_hz=60e9, stop_hz=60e9)
    value['materials'][0].update(epsilon_r=2.57, loss={'kind': 'loss_tangent', 'tan_delta': .015})
    value['materials'].append({'id': 'copper', 'epsilon_r': 1., 'mu_r': 1.,
        'loss': {'kind': 'conductivity', 'sigma_s_m': 5.8e7}})
    for row in value['conductors']:
        row.update(kind='solid', role='fixed', material_id='copper', constitutive_model='finite_conductivity')
        row['bounds_m'][-1] = 18e-6
    value['initial_conductor_ids'] = []
    request = {'scene': value, 'candidate': {'id': 'copper-test', 'conductor_ids': []},
               'hfss_numerics': {'conductor_model': 'volume', 'port_length_m': 1e-5, 'copper_length_m': 1e-6}}
    return build_antenna_scene(request, created_at='2026-10-09T00:00:00.000-07:00')


def test_explicit_uniform_current_source_cannot_silently_use_native_modal_port():
    value=compiled()['simir']['metadata']['canonical_design']['request']['scene']
    assert unsupported_antenna_physics(value)==[]
    value['ports'][0]['representation']='uniform_current_profile_v1'
    assert any('uniform-current' in message for message in unsupported_antenna_physics(value))
    value['ports'][0]['representation']='uniform_tangential_electric_mode_v1'
    assert unsupported_antenna_physics(value)==[]


def test_explicit_finite_copper_is_preserved_as_solved_volume():
    result = compiled(); doc = result['simir']
    bindings = material_assignment.antenna_finite_volume_policy(doc)
    assert len(bindings) == 3
    assert not any(b['kind'] == 'pec' for b in doc['boundaries'])
    for node in doc['nodes']:
        if node['id'] not in bindings:
            continue
        assert node['geometry']['kind'] == 'box'
        assert node['geometry']['parameters']['size'][2] == pytest.approx(.018)
        mat = next(m for m in doc['materials'] if m['id'] == node['material_slots'][0]['material_id'])
        assert mat['domains']['em']['conductivity']['value'] == 5.8e7
    assert doc['studies'][0]['sweeps'][0]['save_fields'] is True
    mesh = {r['target']: r['max_cell_size']['value'] for r in doc['studies'][0]['mesh']['local_refinements']}
    assert mesh['conductor_0'] == .001
    assert mesh['port_aperture'] == .01


def test_surface_copper_is_explicit_numerical_choice_and_preserves_finite_solid_geometry():
    first = compiled(); request = deepcopy(first['request'])
    request['hfss_numerics']['conductor_model'] = 'surface_impedance'
    doc = build_antenna_scene(request, created_at='2026-10-09T00:00:00.000-07:00')['simir']
    assert doc['nodes'] == first['simir']['nodes']
    assert doc['materials'] == first['simir']['materials']
    assert not any(b['kind'] == 'pec' for b in doc['boundaries'])
    bindings = material_assignment.antenna_finite_volume_policy(doc)
    assert len(bindings) == 3 and all(b['model'] == 'surface_impedance' for b in bindings.values())
    assert doc['metadata']['antenna_finite_conductivity']['approximation_qualified'] is False
    doc['metadata']['antenna_finite_conductivity']['objects'][0].pop('model')
    with pytest.raises(ValueError): material_assignment.antenna_finite_volume_policy(doc)


def test_surface_model_assigns_finite_copper_without_solving_its_interior():
    from simulation.test_hfss_construction_material_assignment import App, contracts
    app = App()
    binding = dict(candidate_id='coupon',node_id='conductor_0',canonical_object_id='left',
                   role='conductor',family='antenna',model='surface_impedance')
    result = material_assignment.try_assign_literal(app,'solid',**contracts(),finite_volume_binding=binding)
    assert result['policy'] == 'antenna_explicit_surface_impedance'
    assert result['solve_inside'] is False and result['raw_solve_inside_readback'] == 'false'
    assert float(result['native_conductivity_s_per_m']) == 5.8e7
    retained, outside = material_assignment._validated_receipts([result])
    assert retained == [result] and outside == []


def test_native_iterative_and_port_controls_are_explicit_and_source_bound():
    from simulation.adapters.hfss_construction.setups import antenna_control_properties
    request = deepcopy(compiled()['request'])
    request['hfss_numerics'].update(linear_solver='iterative', iterative_residual=1e-10, port_accuracy_percent=.1)
    doc=build_antenna_scene(request,created_at='2026-10-09T00:00:00.000-07:00')['simir']
    assert antenna_control_properties(doc)==dict(DrivenSolverType='Iterative Solver',IterativeResidual=1e-10,PortAccuracy=.1)
    request['hfss_numerics']['linear_solver']='direct'
    with pytest.raises(ValueError,match='residual'):build_antenna_scene(request,created_at='2026-10-09T00:00:00.000-07:00')


def test_coupon_thevenin_source_conversion_is_explicit_and_not_fixed_terminal_voltage():
    from metaclaw_core.antenna_coupon_contract import coupon_scene
    doc = build_antenna_scene({'scene': coupon_scene(),
        'candidate': {'id': 'coupon', 'conductor_ids': []}}, created_at='2026-10-09T00:00:00.000-07:00')['simir']
    normal = doc['metadata']['antenna_source_normalization']
    assert normal['physical_source']['amplitude_v'] == 1.
    assert normal['physical_incident_power_w'] == .0025
    assert normal['field_amplitude_scale'] == .05
    assert normal['native_incident_power_w'] == 1.
    assert normal['port_equivalence_qualified'] is False


def exterior_app(*, epsilon=1., mu=1.):
    name = 'mat_antenna_exterior_vacuum'
    raw = ['NAME:' + name, 'permittivity:=', str(epsilon), 'permeability:=', str(mu),
           'conductivity:=', '0', 'dielectric_loss_tangent:=', '0']
    return SimpleNamespace(
        oeditor=SimpleNamespace(GetPropertyValue=lambda tab, obj, prop: '"'+name+'"' if prop == 'Material' else True),
        omaterial_manager=SimpleNamespace(GetData=lambda material: raw),
        assign_material=lambda region, material: material == name)


def test_finite_exterior_is_explicit_vacuum_with_uncached_property_readback():
    doc = compiled()['simir']
    result = antenna_power.assign_exterior(exterior_app(), doc, 'Region')
    assert result['verified'] is True
    assert result['native_properties'] == dict(permittivity=1., permeability=1., conductivity=0., dielectric_loss_tangent=0.)


@pytest.mark.parametrize('kwargs', [dict(epsilon=1.0006), dict(mu=1.0000004)])
def test_builtin_air_cannot_pass_exact_vacuum_contract(kwargs):
    with pytest.raises(ValueError, match='differs from exact vacuum'):
        antenna_power.verify_exterior(exterior_app(**kwargs), compiled()['simir'], 'Region')


def test_missing_native_z_units_are_retained_and_complex_s_impedance_is_explicit(tmp_path, monkeypatch):
    from simulation.adapters.hfss_construction import antenna_rf
    doc = compiled()['simir']; captured = []
    class Data:
        units_sweeps = {'Freq': 'GHz'}
        units_data = {'Z(P1,P1)': ''}
        def get_expression_data(self, expression, *, formula, **kwargs):
            value = (.2 if formula == 'real' else .1) if expression.startswith('S') else 12345.
            return [60.], [value]
    monkeypatch.setattr(antenna_power, 'export', lambda *args, **kwargs: {'diagnostic_fixture': True})
    result = antenna_rf.export(SimpleNamespace(post=SimpleNamespace(get_solution_data=lambda **kwargs: Data())),
        doc, 'study_design', {'native_source_order': ['P1']}, tmp_path/'rf.yaml',
        SimpleNamespace(write_json_create_once=lambda p,v: captured.append(v)), power_context={
            'built': {}, 'source': {}})
    assert result['independent_native_z_verified'] is False
    assert result['native_z_unit'] == ''
    expected = 50*(1+(.2+.1j))/(1-(.2+.1j))
    assert result['impedance_ohm'] == [[expected.real, expected.imag]]
    assert captured[0]['complex_quantities'][1] == [[12345., 12345.]]
    assert result['impedance_method'].startswith('50*')


@pytest.mark.parametrize('mutation', ['missing', 'wrong_candidate', 'wrong_node', 'wrong_representation'])
def test_finite_volume_policy_rejects_incomplete_or_unbound_roster(mutation):
    doc = compiled()['simir']; policy = doc['metadata']['antenna_finite_conductivity']
    if mutation == 'missing': policy['objects'].pop()
    elif mutation == 'wrong_candidate': policy['objects'][0]['candidate_id'] = 'another'
    elif mutation == 'wrong_node': policy['objects'][0]['node_id'] = 'dielectric_0'
    else: policy['representation'] = 'pec'
    with pytest.raises(ValueError): material_assignment.antenna_finite_volume_policy(doc)


class Calculator:
    def __init__(self, value): self.calls = []; self.value = value
    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, args))
            if name == 'CalculatorWrite': Path(args[0]).write_text('Native scalar fixture\n' + self.value + '\n')
        return call


@pytest.mark.parametrize('surface,quantity', [(False, 'VolumeLossDensity'), (True, 'Poynting'), (True, 'SurfaceLossDensity')])
def test_scalar_export_retains_native_integral_without_extra_half(surface, quantity, tmp_path):
    calc = Calculator('1.25e-3')
    hfss = SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda name: calc))
    out = antenna_power.scalar_integral(hfss, quantity=quantity, object_name='bound-object',
        surface=surface, solution='study_design : DesignSweep', frequency_hz=60e9,
        destination=tmp_path/'raw.fld')
    assert out['value_w'] == .00125
    assert ('CalcOp', ('Integrate',)) in calc.calls
    assert not any(method == 'EnterScalar' for method, _ in calc.calls)
    assert ('EnterSurf' if surface else 'EnterVol', ('bound-object',)) in calc.calls
    assert out['intrinsics'] == ['Freq:=', '60000000000Hz', 'Phase:=', '0deg']
    if quantity == 'SurfaceLossDensity':
        assert not any(call in calc.calls for call in [('EnterVol', ('bound-object',)), ('CalcOp', ('Dot',))])


@pytest.mark.parametrize('value', ['nan', 'inf', '', '1 2', 'missing'])
def test_scalar_export_rejects_missing_or_nonfinite_native_payload(value, tmp_path):
    calc = Calculator(value)
    hfss = SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda name: calc))
    with pytest.raises(ValueError):
        antenna_power.scalar_integral(hfss, quantity='VolumeLossDensity', object_name='bound-object',
            surface=False, solution='study_design : DesignSweep', frequency_hz=60e9,
            destination=tmp_path/'raw.fld')


@pytest.mark.parametrize('interior',[False,True])
def test_core_power_is_separately_integrated_not_power_balance_remainder(tmp_path, monkeypatch,interior):
    doc = compiled()['simir']
    names = {n['id']: [n['id']] for n in doc['nodes']}
    built = {'node_object_map': names, 'open_region_boundaries': [{'readback_verified': True,
        'native_boundary_type': 'Radiation', 'region_object_name': 'Region', 'region_bounding_box': [-1]*3+[1]*3}]}
    records = []
    def integral(hfss, **kwargs):
        records.append(kwargs)
        return {'value_w': .8 if kwargs['surface'] else .01, 'raw_path': str(kwargs['destination'])}
    monkeypatch.setattr(antenna_power, 'scalar_integral', integral)
    monkeypatch.setattr(antenna_power, 'outer_face_integrals', lambda *a,**kw: {
        'faces':[],'signed_cartesian_sum_w':.7})
    if interior:
        from simulation.adapters.hfss_construction import antenna_flux_surfaces
        box={'id':'half','bounds_m':[-.5,.5]*3,'samples_per_axis':[64]}
        doc['metadata']['canonical_design']['request'].setdefault('hfss_numerics',{})['radiation_flux_box']=box
        monkeypatch.setattr(antenna_flux_surfaces,'export_production',lambda *a,**k:{
            'box':box,'radiated_power_w':.6,'native_files':[]})
    out = antenna_power.export(None, doc, built, {'frequencies_hz': [60e9], 's11': [[.2,.1]],
        'solution': 'study_design : DesignSweep'}, tmp_path, source={'verified': True, 'incident_power_w': 1.},backend=object())
    assert out['prad_over_pinc'] == [.6 if interior else .7]
    assert out['outer_face_flux_diagnostics'][0]['whole_region_normal_integral_w']==.8
    assert out['radiation_extraction_method']==('closed_vacuum_box_sampled_complex_e_cross_h_v1' if interior
        else 'sum_of_six_outward_cartesian_face_integrals')
    assert out['outer_face_flux_diagnostics'][0]['signed_cartesian_sum_w']==.7
    assert out['outer_boundary_surface']['object']=='Region'
    assert out['pcu_over_pinc'] == [.03]
    assert out['pdiel_over_pinc'] == [.01]
    assert out['power_balance_residual_over_pinc'] == pytest.approx([.31 if interior else .21])
    assert len(records) == 5
    assert out['scientific_qualification'] is False


def test_outer_face_flux_keeps_cartesian_signs_separate_from_native_normals(tmp_path,monkeypatch):
    faces=[]
    for axis in range(3):
        other=[i for i in range(3) if i!=axis]
        for side in (0,1):
            vertices=[]
            for a,b in ((-1,-1),(-1,1),(1,1),(1,-1)):
                p=[0.,0.,0.];p[axis]=2*side-1;p[other[0]]=a;p[other[1]]=b
                vertices.append(SimpleNamespace(position=p))
            center=[0.,0.,0.];center[axis]=2*side-1
            faces.append(SimpleNamespace(id=len(faces)+1,vertices=vertices,center=center,normal=center))
    class Model:
        object_names=['Region'];user_lists=[]
        def __getitem__(self,key):return SimpleNamespace(faces=faces)
        def create_face_list(self,assignment,name):
            row=SimpleNamespace(name=name)
            row.delete=lambda: (self.user_lists.remove(row) is None)
            self.user_lists.append(row);return row
    model=Model();hfss=SimpleNamespace(modeler=model,oeditor=SimpleNamespace(GetFaceIDs=lambda name:list(range(1,7))))
    def integral(*args,**kwargs):
        side=int(kwargs['object_name'][-1])
        return {'value_w':(.1+.1*side) if kwargs.get('component') is not None else .9}
    monkeypatch.setattr(antenna_power,'scalar_integral',integral)
    out=antenna_power.outer_face_integrals(hfss,region='Region',bounds=[-1]*3+[1]*3,
        solution='study_design : DesignSweep',frequency_hz=60e9,root=tmp_path)
    assert out['signed_cartesian_sum_w']==pytest.approx(.3)
    assert out['native_normal_sum_w']==pytest.approx(5.4)
    assert out['qualified'] is False and out['geometry_modified'] is False
    assert model.user_lists==[]


def test_optional_native_image_does_not_query_material_on_port_sheet(tmp_path):
    class Model:
        def __getitem__(self,name):
            return SimpleNamespace(bounding_box=[0,0,0,1,1,1],object_type='Sheet' if name=='port' else 'Solid')
    def property_value(tab,name,prop):
        assert name!='port'
        return 'copper' if prop=='Material' else True
    def export(**kw):
        path=Path(kw['full_name']);path.write_bytes(b'\xff\xd8\xfffixture')
        return str(path)
    hfss=SimpleNamespace(modeler=Model(),oeditor=SimpleNamespace(GetPropertyValue=property_value),
        post=SimpleNamespace(export_model_picture=export))
    result=antenna_power.export_native_model_images(hfss,{'node_object_map':{'cu':['copper'],'p':['port']}},tmp_path/'images')
    assert len(result['images'])==2 and result['physical_readbacks_unchanged'] is True
    assert next(r for r in result['native_objects'] if r['object']=='port')['native_material'] is None


def test_optional_native_image_preread_error_is_retained(tmp_path):
    class Model:
        def __getitem__(self,name):raise RuntimeError('native property unavailable')
    result=antenna_power.export_native_model_images(SimpleNamespace(modeler=Model()),
        {'node_object_map':{'cu':['copper']}},tmp_path/'images')
    assert result['images']==[] and result['physical_readbacks_unchanged'] is None
    assert result['errors'][0]['message']=='native property unavailable'
