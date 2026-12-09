"""Material references resolve to one native project variable across all uses."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script, _hfss_parameter_contract, _hfss_scalar_expression
from simulation.adapters.hfss_construction import parameter_units, material_constitutive, quantities


@pytest.fixture(scope='module')
def backend():
    namespace = {'__name__':'__scope_test__','__file__':__file__}
    exec(compile(render_hfss_pyaedt_script(), '<scope-helper>', 'exec'), namespace)
    return SimpleNamespace(**namespace)


def source():
    return {'parameters':[
        {'id':'gain','dimension':'dimensionless','unit':'1','value':2.,'backend_names':{'hfss':'mc_gain'}},
        {'id':'size','dimension':'length','unit':'mm','value':3.,'backend_names':{'hfss':'mc_size'}}],
        'materials':[{'id':'M','domains':{'em':{'relative_permittivity':{'kind':'constant','value':{'parameter_id':'gain'}}}}}],
        'frames':[{'id':'world','parent':None,'transform':{'translation':[0,0,0],
            'scale':[1,1,1],'rotation':{'kind':'euler_xyz','value':[0,0,0]}}},
            {'id':'scaled','parent':'world','transform':{'translation':[0,0,0],
            'scale':[{'parameter_id':'gain'}]*3,'rotation':{'kind':'euler_xyz','value':[0,0,0]}}}],
        'nodes':[{'id':'body','frame':'scaled','geometry':{'kind':'box','parameters':{'size':[{'parameter_id':'size'}]*3}},
                  'material_slots':[{'slot':'body','material_id':'M'}]}]}


class App:
    def __init__(self, backend, simir):
        self.declarations = {row['backend_name']:row for row in backend.parameter_contract_validation_payload(simir)['contract']['declarations']}
        self.project_values = {}; self.design_values = {}; self.calls = []
        self.oproject = SimpleNamespace(GetName=lambda:'Project', GetVariableValue=lambda name:self.project_values[name])
        self.odesign = SimpleNamespace(GetName=lambda:'Model', GetVariableValue=lambda name:self.design_values[name])
        self.variable_manager = SimpleNamespace(variables={},set_variable=self.set_variable)
    def set_variable(self, **kwargs):
        name = kwargs['name']; self.calls.append(name)
        (self.project_values if name.startswith('$') else self.design_values)[name] = kwargs['expression']
        row = self.declarations[name]
        self.variable_manager.variables[name] = SimpleNamespace(numeric_value=row['value'],units=row['native_storage']['native_variable_unit'])
        return True
    def __getitem__(self, name): return (self.project_values if name.startswith('$') else self.design_values)[name]


def test_one_project_parameter_is_shared_by_geometry_and_material(backend):
    simir = source(); before = deepcopy(simir)
    contract = backend.parameter_contract_validation_payload(simir)['contract']
    assert _hfss_parameter_contract(simir) == contract
    rows = {row['parameter_id']:row for row in contract['declarations']}
    assert rows['gain']['backend_name'] == '$mc_gain'
    assert rows['gain']['native_scope_binding']['requested_backend_name'] == 'mc_gain'
    assert rows['gain']['native_scope_binding']['native_owner'] == 'project'
    assert rows['size']['backend_name'] == 'mc_size'
    assert _hfss_scalar_expression(simir, {'parameter_id':'gain'}, dimension='dimensionless') == '$mc_gain'
    operations = backend.frame_transform_operations({row['id']:row for row in simir['frames']}, 'scaled', simir)
    assert operations[0]['factor_expressions'] == ['$mc_gain']*3
    material = backend.material_definition_spec(simir['materials'][0], simir)
    assert material['property_expressions']['permittivity'] == '$mc_gain'
    app = App(backend, simir); receipt = backend.create_design_parameters(app, simir)
    assert sorted(app.calls) == ['$mc_gain','mc_size']
    assert 'mc_gain' not in app.design_values
    values, owners = parameter_units.read_parameter_expressions(app.oproject, app.odesign, receipt, set(app.calls))
    assert values == {'$mc_gain':'2','mc_size':'3mm'}
    assert owners['$mc_gain']['getter'] == 'oproject.GetVariableValue'
    assert owners['mc_size']['getter'] == 'odesign.GetVariableValue'
    assert simir == before


def test_fresh_project_material_readback_uses_project_not_design_variable(backend):
    simir = source(); app = App(backend, simir)
    receipt = backend.create_design_parameters(app, simir)
    record = backend.material_definition_spec(simir['materials'][0], simir)
    raw = ['NAME:M','permittivity:=','$mc_gain']
    definition_manager = SimpleNamespace(GetManager=lambda _:SimpleNamespace(GetData=lambda _:raw))
    project = SimpleNamespace(GetName=lambda:'SavedProject',GetVariableValue=lambda name:app.project_values[name],
        GetDefinitionManager=lambda:definition_manager,GetDesigns=lambda:[app.odesign])
    app.design_values['mc_gain'] = '999'
    result = material_constitutive.verify_reopened_constitutive(project, {'M':record}, receipt, quantities, parameter_units)
    assert result['verified']
    assert result['native_parameter_owners']['$mc_gain']['owner_name'] == 'SavedProject'
    app.project_values['$mc_gain'] = '3'
    with pytest.raises(RuntimeError):
        material_constitutive.verify_reopened_constitutive(project, {'M':record}, receipt, quantities, parameter_units)


def test_promoted_and_explicit_project_names_cannot_collide(backend):
    simir = source(); simir['parameters'][0]['backend_names']['hfss'] = 'same'
    simir['parameters'][1]['backend_names']['hfss'] = '$same'
    result = backend.parameter_contract_validation_payload(simir)
    assert not result['valid'] and any('collid' in row.get('reason','') for row in result['invalid_parameters'])


def test_sdk_material_serializer_preserves_all_explicit_project_references():
    from ansys.aedt.core.modules.material import CommonMaterial
    props = {name:'$mc_'+name for name in ('permittivity','permeability','conductivity','dielectric_loss_tangent')}
    args = CommonMaterial._get_args(SimpleNamespace(name='M',_props=props))
    assert args == ['NAME:M', *[item for key,value in props.items() for item in (key+':=',value)]]
