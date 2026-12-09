"""Explicit canonical-to-AEDT independent-parameter storage units.

Pinned PyAEDT 1.0.1 generic/constants.py lists valid native variable units.
Its material.py MatProperties.defaultunit separately defines material-property
SI contexts. A material property unit is not an independent variable suffix.
"""
import re

HFSS_PARAMETER_NAME_PATTERN = re.compile(r'^\$?[A-Za-z][A-Za-z0-9_]{0,63}$')
HFSS_PARAMETER_UNITS = {
    'dimensionless': '1', 'length': 'mm', 'frequency': 'GHz', 'angle': 'deg',
    'time': 'ns', 'conductivity': 'S/m', 'density': 'kg/m^3',
    'electric_field': 'V/m', 'impedance': 'ohm', 'power': 'W',
}
HFSS_PARAMETER_BACKEND_UNITS = {
    'dimensionless': '', 'length': 'mm', 'frequency': 'GHz', 'angle': 'deg',
    'time': 'ns', 'conductivity': '', 'density': '',
    'electric_field': 'V_per_meter', 'impedance': 'ohm', 'power': 'W',
}
PARAMETER_UNIT_SYSTEMS = {
    'dimensionless': 'None', 'length': 'Length', 'frequency': 'Freq', 'angle': 'Angle',
    'time': 'Time', 'electric_field': 'E-field', 'impedance': 'Resistance', 'power': 'Power',
}
MATERIAL_SI_CONTEXTS = {
    'conductivity': {'native_property': 'conductivity', 'unit': 'S/m',
                     'documented_default_unit': '[siemens m^-1]', 'em_property_lowering_supported': True},
    'density': {'native_property': 'mass_density', 'unit': 'kg/m^3',
                'documented_default_unit': '[Kg m^-3]', 'em_property_lowering_supported': False},
}


def parameter_backend_requested_name(parameter):
    name = parameter.get('backend_names', {}).get('hfss') if isinstance(parameter, dict) else None
    return name if type(name) is str and HFSS_PARAMETER_NAME_PATTERN.fullmatch(name) else None


def material_parameter_ids(simir):
    result = set()
    def walk(value):
        if isinstance(value, dict):
            if set(value) == {'parameter_id'} and type(value['parameter_id']) is str:
                result.add(value['parameter_id'].casefold())
            else:
                for child in value.values(): walk(child)
        elif isinstance(value, list):
            for child in value: walk(child)
    for material in simir.get('materials', []):
        if isinstance(material, dict): walk(material.get('domains', {}))
    return result


def parameter_scope_binding(simir, parameter):
    requested = parameter_backend_requested_name(parameter)
    if requested is None:
        raise ValueError('Invalid native parameter identifier')
    material_reference = str(parameter.get('id', '')).casefold() in material_parameter_ids(simir)
    project = requested.startswith('$') or material_reference
    resolved = requested if requested.startswith('$') or not project else '$'+requested
    return {'schema':'metaclaw.hfss-parameter-scope/1', 'parameter_id':parameter.get('id'),
        'requested_backend_name':requested, 'resolved_backend_name':resolved,
        'native_owner':'project' if project else 'design',
        'reason':'project_owned_material_reference' if material_reference else 'explicit_project_name' if project else 'design_parameter',
        'native_variable_count':1}


def resolved_parameter_backend_name(simir, parameter):
    return parameter_scope_binding(simir, parameter)['resolved_backend_name'] if parameter_backend_requested_name(parameter) else None


def read_parameter_expressions(project, design, receipt, names):
    if not names:
        return {}, {}
    if not isinstance(receipt, dict) or receipt.get('verified') is not True:
        raise RuntimeError('Verified parameter receipt required for native expression readback')
    rows = {row['backend_name']:row for row in receipt.get('readbacks', [])}
    values, owners = {}, {}
    for name in names:
        row = rows.get(name); scope = row.get('native_scope_binding', {}) if row else {}
        kind = scope.get('native_owner')
        if (scope.get('schema') != 'metaclaw.hfss-parameter-scope/1'
                or scope.get('parameter_id') != row.get('parameter_id')
                or type(scope.get('native_variable_count')) is not int or scope['native_variable_count'] != 1
                or kind not in {'project','design'} or scope.get('resolved_backend_name') != name
                or name.startswith('$') != (kind == 'project')):
            raise RuntimeError('Native parameter name/scope binding differs')
        owner = project if kind == 'project' else design
        values[name] = str(owner.GetVariableValue(name))
        owners[name] = {'native_owner':kind, 'owner_name':str(owner.GetName()),
            'project_name':str(project.GetName()), 'design_name':str(design.GetName()),
            'getter':'oproject.GetVariableValue' if kind == 'project' else 'odesign.GetVariableValue'}
    return values, owners


def parameter_storage_spec(dimension, source_unit):
    """Return a reviewed policy; unknown dimensions/units never fall back."""
    if dimension not in HFSS_PARAMETER_UNITS or source_unit != HFSS_PARAMETER_UNITS[dimension]:
        raise ValueError('Unsupported independent parameter dimension/unit')
    scalar = dimension in MATERIAL_SI_CONTEXTS
    return {'schema': 'metaclaw.hfss-parameter-storage/1',
        'source_dimension': dimension, 'source_unit': source_unit,
        'mode': 'material_si_scalar' if scalar else 'native_quantity',
        'native_variable_unit': HFSS_PARAMETER_BACKEND_UNITS[dimension],
        'native_unit_system': 'None' if scalar else PARAMETER_UNIT_SYSTEMS[dimension],
        'evaluation_dimension': 'dimensionless' if scalar else dimension,
        'canonical_to_native_numeric_scale': 1.,
        'material_property_context': dict(MATERIAL_SI_CONTEXTS[dimension]) if scalar else None,
        'physical_source_units_preserved': True,
        'density_property_lowering_added': False}
