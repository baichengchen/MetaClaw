"""Independent native checks for source-declared constant scalar EM materials.

The quantity implementation is injected so this exact module source is usable
by standalone generated runners. No material law is inferred or evaluated here.
"""
PROPERTIES = {'permittivity': ('dimensionless', ''), 'permeability': ('dimensionless', ''),
              'conductivity': ('conductivity', 'S/m'), 'dielectric_loss_tangent': ('dimensionless', '')}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def scalar_properties(raw, expected_name, requested):
    require(isinstance(raw, (list, tuple)) and raw and raw[0] == 'NAME:'+expected_name,
            'Native constitutive material identity differs')
    result = {}; index = 1
    while index < len(raw):
        value = raw[index]
        if isinstance(value, (list, tuple)):
            require(value and type(value[0]) is str and value[0].startswith('NAME:'), 'Malformed native material child')
            name = value[0][5:]
            require(name not in requested, 'Native scalar property is a tensor/nonlinear definition: '+name)
            require(name != 'ModifierData' or len(value) == 1, 'Native material modifiers are outside the constant scalar subset')
            index += 1
            continue
        require(type(value) is str and value.endswith(':=') and index+1 < len(raw), 'Malformed native material scalar')
        key = value[:-2]
        require(key not in result, 'Duplicate native material scalar: '+key)
        result[key] = raw[index+1]; index += 2
    return result


def verify_scalar_definition(raw, definition, parameter_receipt, native_parameter_expressions, quantities, native_parameter_owners=None):
    """Compare native GetData to untouched source setter bindings and variables."""
    expected = definition.get('properties', {})
    require(type(expected) is dict and not set(expected)-set(PROPERTIES), 'Unsupported source material property subset')
    values = scalar_properties(raw, definition['native_name'], expected)
    if not expected:
        return {'schema':'metaclaw.hfss-native-scalar-material/1', 'verified':False, 'required':False,
                'reason':'Library-only material has no explicit scalar source properties', 'native_name':definition['native_name']}
    setters = definition.get('setters', [])
    require(type(setters) is list and len(setters) == len(expected)
            and {row.get('hfss_property') for row in setters} == set(expected), 'Material setter/source property roster differs')
    parameters = {}
    if parameter_receipt is not None:
        require(type(parameter_receipt) is dict and parameter_receipt.get('verified') is True, 'Parameter receipt is unverified')
        rows = parameter_receipt.get('readbacks')
        require(type(rows) is list and len({row.get('backend_name') for row in rows}) == len(rows), 'Parameter readback roster is malformed')
        parameters = {row['backend_name']: row for row in rows}
    checked = {}
    for setter in setters:
        name = setter['hfss_property']; dimension, unit = PROPERTIES[name]
        require(name in values and type(setter.get('parameterized')) is bool, 'Explicit native scalar is absent: '+name)
        require(quantities.source_values_equal(expected[name], setter.get('nominal')), 'Source material nominal/setter differs: '+name)
        actual = values[name]
        if setter['parameterized']:
            expression = setter.get('expression')
            require(quantities.admitted_expression_equal(expression, actual), 'Native material dependency differs: '+name)
            parameter = parameters.get(expression)
            resolved_parameter_id = setter.get('resolved_parameter_id', setter.get('parameter_id'))
            require(parameter is not None and parameter.get('verified') is True
                    and parameter.get('evaluated_unit_verified') is True
                    and type(setter.get('parameter_id')) is str and type(resolved_parameter_id) is str
                    and setter['parameter_id'].casefold() == resolved_parameter_id.casefold()
                    and parameter.get('parameter_id') == resolved_parameter_id
                    and parameter.get('dimension') == dimension
                    and parameter.get('unit') == ('S/m' if dimension == 'conductivity' else '1')
                    and quantities.source_values_equal(parameter.get('value'), expected[name]),
                    'Native material reference lacks its verified source parameter binding: '+name)
            scope = parameter.get('native_scope_binding', {})
            require(scope.get('schema') == 'metaclaw.hfss-parameter-scope/1'
                    and scope.get('parameter_id') == parameter.get('parameter_id')
                    and type(scope.get('native_variable_count')) is int and scope['native_variable_count'] == 1
                    and scope.get('native_owner') == 'project' and scope.get('resolved_backend_name') == expression
                    and expression.startswith('$'), 'Project material references a design-local parameter: '+name)
            if native_parameter_owners is not None:
                owner = native_parameter_owners.get(expression, {})
                require(owner.get('native_owner') == 'project' and owner.get('getter') == 'oproject.GetVariableValue'
                        and type(owner.get('owner_name')) is str and bool(owner['owner_name']),
                        'Native material parameter was not read from its declared project owner')
            current = native_parameter_expressions.get(expression)
            require(quantities.quantities_equal(parameter.get('initial_expression'), current),
                    'Current native material parameter differs from its declared literal: '+name)
            require(quantities.finite_numeric(parameter.get('evaluated_value_in_source_unit')),
                    'Material parameter has no finite normalized readback')
            storage = parameter.get('native_storage', {})
            require(storage.get('source_dimension') == dimension
                    and storage.get('source_unit') == ('S/m' if dimension == 'conductivity' else '1')
                    and storage.get('native_variable_unit') == ''
                    and storage.get('mode') == ('material_si_scalar' if dimension == 'conductivity' else 'native_quantity')
                    and quantities.source_values_equal(storage.get('canonical_to_native_numeric_scale'), 1.)
                    and storage.get('evaluation_dimension') == 'dimensionless',
                    'Material parameter storage/source-unit binding differs')
            require(quantities.quantities_equal(expected[name], current, dimension='dimensionless'),
                    'Current native material parameter literal differs directly from source: '+name)
            require(quantities.numeric_equal(expected[name], parameter['evaluated_value_in_source_unit'], rel_tol=1e-12, abs_tol=1e-12),
                    'Normalized material parameter readback differs from source: '+name)
            if name == 'conductivity':
                context = storage.get('material_property_context') or {}
                require(storage.get('mode') == 'material_si_scalar' and storage.get('source_unit') == 'S/m'
                        and context.get('native_property') == 'conductivity' and context.get('unit') == 'S/m',
                        'Material conductivity lacks the explicit native SI scalar binding')
                require(quantities.conductivity_class_equal(expected[name], current)
                        and quantities.conductivity_class_equal(expected[name], parameter['evaluated_value_in_source_unit']),
                        'Native conductivity parameter changed conductor classification')
            checked[name] = {'kind':'parameter_reference', 'source_value':expected[name], 'native_expression':actual,
                'native_parameter_expression':current, 'parameter_id':parameter['parameter_id'],
                'source_unit':unit or '1', 'verified':True}
        else:
            require(quantities.quantities_equal(expected[name], actual, dimension=dimension, default_unit=unit),
                    'Native material scalar differs from source: '+name)
            if name == 'conductivity':
                require(quantities.conductivity_class_equal(expected[name], actual), 'Native conductivity changed conductor classification')
            checked[name] = {'kind':'literal', 'source_value':expected[name], 'native_value':actual,
                             'source_unit':unit or '1', 'verified':True}
    return {'schema':'metaclaw.hfss-native-scalar-material/1', 'verified':True, 'required':True,
        'native_name':definition['native_name'], 'properties':checked, 'raw_native_definition':list(raw),
        'readback_source':'native_material_manager_GetData_and_current_independent_variable_expressions',
        'cached_material_properties_used_as_evidence':False}


def verify_reopened_constitutive(project, definitions, parameter_receipt, quantities, parameter_tools):
    manager = project.GetDefinitionManager().GetManager('Material')
    designs = list(project.GetDesigns())
    require(len(designs) == 1, 'Native constitutive check requires one owned design')
    names = {setter['expression'] for record in definitions.values() for setter in record.get('setters', [])
             if setter.get('parameterized') is True}
    expressions, owners = parameter_tools.read_parameter_expressions(project, designs[0], parameter_receipt, names)
    results = {key: verify_scalar_definition(list(manager.GetData(record['native_name'])), record,
               parameter_receipt, expressions, quantities, owners) for key,record in definitions.items()}
    return {'schema':'metaclaw.hfss-reopened-scalar-materials/1', 'verified':all(
                row['verified'] or row.get('required') is False for row in results.values()),
            'materials':results, 'native_parameter_owners':owners, 'fresh_native_readback':True, 'cached_properties_used_as_evidence':False}
