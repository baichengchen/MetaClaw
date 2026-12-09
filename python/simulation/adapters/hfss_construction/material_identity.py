"""Bind source-requested names to the exact native project material namespace.

PyAEDT Materials.exists_material performs a case-insensitive library lookup.
Its returned Material name can therefore differ from the requested spelling.
Native project names and GetData headers remain exact identities after binding.
"""
SCHEMA = 'metaclaw.hfss-native-material-identity/1'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate_wrapper_name(requested_name, wrapper_name):
    require(type(requested_name) is str and bool(requested_name)
            and type(wrapper_name) is str and bool(wrapper_name)
            and requested_name.casefold() == wrapper_name.casefold(),
            f'Native material wrapper is not the requested namespace: {requested_name!r} -> {wrapper_name!r}')


def verify_binding(binding, requested_name, resolved_name):
    require(type(binding) is dict and binding.get('schema') == SCHEMA and binding.get('verified') is True,
            'Native material identity binding is absent or unverified')
    validate_wrapper_name(requested_name, binding.get('wrapper_name'))
    names = binding.get('project_material_names')
    require(type(names) is list and all(type(name) is str and name for name in names),
            'Native project material roster is malformed')
    matches = [name for name in names if name.casefold() == requested_name.casefold()]
    require(len(matches) == 1 and matches[0] == resolved_name
            and binding.get('requested_name') == requested_name and binding.get('resolved_name') == resolved_name,
            'Native material requested/resolved identity or project roster is ambiguous')
    require(binding.get('wrapper_name') == resolved_name,
            'Resolved wrapper material name differs from the exact native project name')
    require(binding.get('native_definition_header') == 'NAME:'+resolved_name,
            f"Native material header differs: {binding.get('native_definition_header')!r}; expected {'NAME:'+resolved_name!r}")
    return True


def resolve_identity(hfss, requested_name, wrapper_name):
    validate_wrapper_name(requested_name, wrapper_name)
    names = list(hfss.odefinition_manager.GetProjectMaterialNames())
    require(all(type(name) is str and name for name in names), 'Native project material roster is malformed')
    matches = [name for name in names if name.casefold() == requested_name.casefold()]
    require(len(matches) == 1,
            f'Expected one native project material for {requested_name!r}; matches={matches!r}; roster={names!r}')
    resolved_name = matches[0]
    raw = list(hfss.omaterial_manager.GetData(resolved_name))
    binding = {'schema': SCHEMA, 'requested_name': requested_name, 'resolved_name': resolved_name,
        'wrapper_name': wrapper_name, 'project_material_names': names,
        'native_definition_header': raw[0] if raw else None, 'verified': True,
        'lookup_policy': 'documented_pyaedt_case_insensitive_material_namespace',
        'native_identity_policy': 'exact_project_name_and_GetData_header'}
    verify_binding(binding, requested_name, resolved_name)
    return binding


def verify_reopened_identities(project, definitions):
    """Recheck the exact bound names against fresh project roster/header getters."""
    selected = [(key, row) for key,row in definitions.items() if 'native_name_binding' in row]
    if not selected:
        return {'verified': False, 'required': False, 'reason': 'No versioned material identity bindings', 'materials': {}}
    definitions_manager = project.GetDefinitionManager()
    names = list(definitions_manager.GetProjectMaterialNames())
    require(all(type(name) is str and name for name in names), 'Fresh project material roster is malformed')
    manager = definitions_manager.GetManager('Material')
    result = {}
    for key, record in selected:
        requested, resolved = record.get('requested_native_name'), record.get('native_name')
        verify_binding(record['native_name_binding'], requested, resolved)
        matches = [name for name in names if name.casefold() == requested.casefold()]
        require(matches == [resolved], 'Fresh native project material namespace is absent, ambiguous or changed')
        raw = list(manager.GetData(resolved))
        require(bool(raw) and raw[0] == 'NAME:'+resolved,
                f'Fresh native material header changed for {resolved!r}: {raw[0] if raw else None!r}')
        result[key] = {'requested_name': requested, 'resolved_name': resolved,
            'native_definition_header': raw[0], 'verified': True}
    return {'schema': 'metaclaw.hfss-reopened-material-identities/1', 'verified': True, 'required': True,
            'project_material_names': names, 'materials': result, 'fresh_native_readback': True}
