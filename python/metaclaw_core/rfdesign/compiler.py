"""Compile the development formulation into geometry and explicit dependency nodes.

No solver is launched here. Real device and EM analyses stay blocked until
component-owned, qualified adapters replace the development placeholders.
"""
from copy import deepcopy

from .design import FORMULATION_CATALOG, FORMULATION_VERSION
from .project import PRODUCTS, PRODUCT_STATUS, generate_physical, provenance_for, validate_project
from .records import RfDesignError, has_errors, issue, sorted_issues
from .units import REGISTRY_VERSION, validate_quantity

COMPILER_VERSION = '1.0.0'


def compile_project(project):
    issues = validate_project(project)
    if has_errors(issues):
        return {'schema': 'metahz.rfdesign-compilation/v1', 'status': 'rejected',
                'compiled_formulation': None, 'analysis_plan': None,
                'physical_model': None, 'diagnostics': sorted_issues(issues)}
    try:
        physical = generate_physical(project)
    except RfDesignError as error:
        return {'schema': 'metahz.rfdesign-compilation/v1', 'status': 'rejected',
                'compiled_formulation': None, 'analysis_plan': None,
                'physical_model': None, 'diagnostics': [error.issue()]}
    issues.extend(physical['diagnostics'])
    blocked_reasons = {
        'aperture_extraction': ('EM_EXTRACTION_REQUIRED', 'finite 16-port antenna network and complex embedded fields'),
        'distribution_extraction': ('EM_EXTRACTION_REQUIRED', 'physical distribution multiport network'),
        'channel_state_models': ('DEVICE_MODELS_REQUIRED', 'actual switch and transistor cells plus passive matching extraction'),
        'loaded_state_solution': ('MODEL_BUNDLE_REQUIRED', 'compatible active and passive models and network solve'),
        'beam_codebook': ('MODEL_BUNDLE_REQUIRED', 'characterized channel states and loaded antenna fields'),
        'requirements_evaluation': ('REQUIREMENT_EVIDENCE_UNAVAILABLE', 'coverage-qualified circuit/EM evidence'),
    }
    nodes = []
    for name, (_, dependencies, state) in PRODUCTS.items():
        blocked = name in blocked_reasons
        node = {'id': name, 'version': COMPILER_VERSION, 'depends_on': list(dependencies),
                'state': 'blocked' if blocked else 'ready',
                'product_status': PRODUCT_STATUS[name], 'depends_on_operating_word': state,
                'input_revision': deepcopy(project['product_inputs'][name]),
                'resource_estimate': None, 'execution_admitted': not blocked,
                'evidence_domain': 'analytical' if name == 'analytical_beam_preview' else None}
        if blocked:
            code, needed = blocked_reasons[name]
            node['missing_capability'] = needed
            issues.append(issue(code, needed, 'analysis_plan.nodes.' + name,
                                severity='warning', affected_commands=['03', '04'],
                                repair_action='bind and qualify the component adapter; no surrogate substitution',
                                related_ids=[name]))
        nodes.append(node)
    bindings = []
    for master_id, master in sorted(project['design']['masters'].items()):
        for parameter, quantity in sorted(master['parameters'].items()):
            bindings.append({'id': master_id + '.' + parameter,
                             'quantity': validate_quantity(quantity), 'scope': 'shared_design'})
    for instance in sorted(project['design']['instances'], key=lambda x: x['id']):
        for parameter, quantity in sorted(instance['overrides'].items()):
            bindings.append({'id': instance['id'] + '.' + parameter,
                             'quantity': validate_quantity(quantity), 'scope': 'per_instance_design'})
    provenance = provenance_for(project, ('system_binding', 'physical_model', 'port_map'))
    plan = {'schema': 'metahz.rfdesign-analysis-plan/v1',
            'id': 'plan_' + project['design_id'] + '_' + project['revision']['design_revision_id'],
            'compiler_version': COMPILER_VERSION, 'nodes': nodes, 'provenance': provenance,
            'execution_policy': 'compile only; native runs require admitted adapter and resource budget',
            'native_jobs_launched': 0, 'requirement_scope': deepcopy(project['system_spec']['requirements'])}
    compiled = {'schema': 'metahz.rfdesign-compiled-formulation/v1',
                'formulation_id': project['design']['formulation_id'],
                'formulation_version': FORMULATION_VERSION, 'unit_registry_version': REGISTRY_VERSION,
                'architecture': project['architecture'], 'bindings': bindings,
                'catalog': deepcopy(FORMULATION_CATALOG), 'channel_map': deepcopy(physical['channel_map']),
                'ownership': deepcopy(physical['ownership']), 'provenance': provenance,
                'circuit_model': None,
                'circuit_model_reason': 'device placeholders and unresolved supply/control routes; no netlist generated'}
    return {'schema': 'metahz.rfdesign-compilation/v1',
            'status': 'rejected' if has_errors(issues) else 'partially_ready',
            'compiled_formulation': compiled, 'analysis_plan': plan,
            'physical_model': physical, 'diagnostics': sorted_issues(issues)}
