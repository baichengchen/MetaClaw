"""Project document, immutable revisions, typed transactions and staleness.

A project is a plain JSON value. ``apply_transaction`` never mutates its
input: it returns a new document or a typed conflict/rejection, so a job that
captured an older document keeps evaluating exactly that revision. Design
edits create ``rev_NNNN``; bit-word edits advance ``state_revision`` only and
leave every geometry product untouched.

Staleness is tracked without hashes: each derived product records the design
revision (and state revision) at which its *input projection* last changed.
"""
from __future__ import annotations

from copy import deepcopy
import re

from . import beam as _beam
from .conventions import (CHANNEL_COUNT, CHANNEL_IDS, bits_from_word, channel_index_from_id,
                          validate_bits, word_from_bits, word_hex)
from .design import (INSTANCE_PREFIX, check_value, development_design, effective_parameters,
                     instance_by_id, validate_design, variable_for)
from .physical import build_physical
from .records import (ARCHITECTURES, RfDesignError, closed, finite_number, has_errors, identifier,
                      issue, same, sorted_issues)
from .system import derived_budget, development_system_spec, validate_spec
from .technology import development_technology, validate_technology, TECHNOLOGY_OPERATIONS, apply_technology_operation
from .units import validate_quantity
from . import process_geometry as _process_geometry

PROJECT_SCHEMA = 'metahz.rfdesign-project/v1'
RESULT_SCHEMA = 'metahz.rfdesign-transaction-result/v1'
REVISION_ID = re.compile(r'rev_[0-9]{4,}\Z')
DESIGN_OPS = ('set_parameter', 'clear_instance_override', 'rename_entity', 'set_requirement_target',
              'set_band', 'bind_component_model', 'bind_process_geometry') + TECHNOLOGY_OPERATIONS
STATE_OPS = ('set_phase_bits', 'set_phase_word', 'toggle_phase_bit')
MAX_OPERATIONS = 256
_KEYS = ('schema', 'project_id', 'design_id', 'architecture', 'development_label', 'revision',
         'system_spec', 'technology', 'design', 'operating_state', 'product_inputs', 'history',
         'idempotency')


# -- dependency graph ----------------------------------------------------------

def _physics_design(project):
    design = project['design']
    return {'architecture': project['architecture'], 'technology': project['technology'],
            'masters': {key: master['parameters'] for key, master in design['masters'].items()},
            'process_geometry_binding': project.get('process_geometry_binding'),
            'overrides': {i['id']: i['overrides'] for i in design['instances'] if i['overrides']}}


def _subset(project, masters, prefixes):
    design = project['design']
    return {'architecture': project['architecture'], 'technology': project['technology'],
            'process_geometry_binding': project.get('process_geometry_binding'),
            'masters': {key: design['masters'][key]['parameters'] for key in masters
                        if key in design['masters']},
            'overrides': {i['id']: i['overrides'] for i in design['instances']
                          if i['overrides'] and i['id'].startswith(prefixes)}}


def _band(project):
    frequency = project['system_spec']['frequency']
    return {'intervals_hz': frequency['intervals_hz'], 'samples_hz': frequency['initial_samples_hz']}


# product -> (own input projection, upstream products, depends on the bit word)
PRODUCTS = {
    'system_binding': (lambda p: p['system_spec'], (), False),
    'register_map': (lambda p: p['system_spec']['control'], (), False),
    'physical_model': (_physics_design, (), False),
    'port_map': (lambda p: p['system_spec']['ports'], ('physical_model',), False),
    'connectivity_report': (lambda p: None, ('physical_model',), False),
    'ownership_ledger': (lambda p: None, ('physical_model',), False),
    'aperture_extraction': (
        lambda p: [_subset(p, ('master_array', 'master_radiator', 'master_feed', 'master_die',
                               'master_package'), ('ant_', 'feed_')),
                   p['system_spec']['ports'], _band(p)], (), False),
    'distribution_extraction': (lambda p: _band(p), ('physical_model',), False),
    'channel_state_models': (
        lambda p: [_subset(p, ('master_amplifier_placeholder', 'master_phase_cell_placeholder',
                               'master_distribution'), ('pa_', 'pc_')), _band(p)], (), False),
    'loaded_state_solution': (
        lambda p: p['operating_state']['phase_bits'],
        ('aperture_extraction', 'distribution_extraction', 'channel_state_models'), True),
    'beam_codebook': (lambda p: p['system_spec']['beam_requests'],
                      ('aperture_extraction', 'distribution_extraction', 'channel_state_models'), False),
    'analytical_beam_preview': (
        lambda p: [p['design']['masters']['master_array']['parameters'],
                   p['operating_state']['phase_bits']], (), True),
    'requirements_evaluation': (lambda p: p['system_spec']['requirements'],
                                ('loaded_state_solution', 'beam_codebook'), True),
}
PRODUCT_STATUS = {
    'system_binding': 'available', 'register_map': 'available', 'physical_model': 'available',
    'port_map': 'available', 'connectivity_report': 'available', 'ownership_ledger': 'available',
    'analytical_beam_preview': 'available_on_request_analytical_only',
    'aperture_extraction': 'not_produced_requires_em_solver',
    'distribution_extraction': 'not_produced_requires_em_solver',
    'channel_state_models': 'not_produced_requires_device_models',
    'loaded_state_solution': 'not_produced_requires_models',
    'beam_codebook': 'not_produced_requires_models',
    'requirements_evaluation': 'not_produced_requires_evidence',
}


def _dependency_order():
    """Validate the production graph; declaration order is not evidence of a DAG."""
    pending = {}
    for name, (_, upstream, _) in PRODUCTS.items():
        if any(parent not in PRODUCTS for parent in upstream):
            raise RfDesignError('UNKNOWN_REFERENCE', 'unknown upstream product', 'products.' + name)
        pending[name] = set(upstream)
    order = []
    while pending:
        ready = [name for name, parents in pending.items() if not parents]
        if not ready:
            raise RfDesignError('DEPENDENCY_CYCLE', 'product dependencies must be acyclic', 'products')
        order.extend(ready)
        pending = {name: parents - set(ready) for name, parents in pending.items() if name not in ready}
    return order


def _changed_products(before, after):
    changed = []
    for name in _dependency_order():
        projection, upstream, _ = PRODUCTS[name]
        if any(u in changed for u in upstream) or not same(projection(before), projection(after)):
            changed.append(name)
    return changed


def product_states(project):
    """Each product with its production status and current input identity."""
    return [{'product': name, 'status': PRODUCT_STATUS[name], 'upstream': list(PRODUCTS[name][1]),
             'depends_on_phase_word': PRODUCTS[name][2], 'inputs': project['product_inputs'][name]}
            for name in PRODUCTS]


def provenance_for(project, products):
    """Provenance snapshot for a record that consumed the named products."""
    _dependency_order()
    if not isinstance(products, (list, tuple)) or not products:
        raise RfDesignError('MISSING_DEPENDENCY', 'at least one consumed product is required', 'products')
    closure, stack = [], list(products)
    while stack:
        name = stack.pop()
        if name not in PRODUCTS:
            raise RfDesignError('UNKNOWN_REFERENCE', f'unknown product {name!r}', 'products')
        if name not in closure:
            closure.append(name)
            stack.extend(PRODUCTS[name][1])
    return {'revision': {'design_id': project['design_id'],
                         'design_revision_id': project['revision']['design_revision_id'],
                         'design_hash': None, 'hash_binding': 'not_computed'},
            'project_id': project['project_id'],
            'state_revision': project['operating_state']['state_revision'],
            'architecture': project['architecture'],
            'technology_id': project['technology']['technology_id'],
            'analysis_plan_hash': None, 'model_bundle_hash': None, 'port_map_hash': None,
            'product_inputs': {name: dict(project['product_inputs'][name]) for name in sorted(closure)}}


def evidence_currency(project, record):
    """Is a record still current evidence for this project document?

    A stale record stays readable against its own revision; it is simply not
    evidence for the current design or operating state.
    """
    provenance = record.get('provenance') if isinstance(record, dict) else None
    if not isinstance(provenance, dict) or 'product_inputs' not in provenance:
        raise RfDesignError('MISSING_FIELD', 'record carries no rfdesign provenance', 'provenance')
    reasons = []
    revision = provenance.get('revision')
    record_revision = revision.get('design_revision_id') if isinstance(revision, dict) else None
    record_state = provenance.get('state_revision')
    try:
        _dependency_order()
        closed(provenance, 'provenance',
               ('revision', 'project_id', 'state_revision', 'architecture', 'technology_id', 'product_inputs'),
               ('analysis_plan_hash', 'model_bundle_hash', 'port_map_hash'))
        closed(revision, 'provenance.revision', ('design_id', 'design_revision_id'),
               ('design_hash', 'hash_binding'))
        identifier(revision['design_id'], 'provenance.revision.design_id')
        known = {row['design_revision_id'] for row in project['history']}
        if not isinstance(record_revision, str) or record_revision not in known:
            raise RfDesignError('UNKNOWN_REVISION', 'evidence revision is absent from project history',
                                'provenance.revision.design_revision_id')
        if type(record_state) is not int or not 0 <= record_state <= project['operating_state']['state_revision']:
            raise RfDesignError('INVALID_REVISION', 'evidence state must be an existing nonnegative integer',
                                'provenance.state_revision')
        inputs = provenance['product_inputs']
        if not isinstance(inputs, dict) or not inputs:
            raise RfDesignError('MISSING_DEPENDENCY', 'evidence must declare consumed products',
                                'provenance.product_inputs')
        roots = {
            'metahz.rfdesign-analytical-beam/v1': ('analytical_beam_preview',),
            'metahz.rfdesign-analytical-word-search/v1': ('analytical_beam_preview',),
            'metahz.rfdesign-physical-model/v1': ('physical_model', 'port_map',
                                                'connectivity_report', 'ownership_ledger'),
        }.get(record.get('schema'), ())
        if any(name not in inputs for name in roots):
            raise RfDesignError('MISSING_DEPENDENCY', 'record omits its required producer inputs',
                                'provenance.product_inputs')
        for name, identity in inputs.items():
            path = 'provenance.product_inputs.' + str(name)
            if name not in PRODUCTS:
                raise RfDesignError('UNKNOWN_REFERENCE', 'unknown consumed product', path)
            closed(identity, path, ('design_revision_id', 'state_revision'))
            source_revision = identity['design_revision_id']
            if (not isinstance(source_revision, str) or source_revision not in known
                    or int(source_revision.split('_')[1]) > int(record_revision.split('_')[1])):
                raise RfDesignError('INVALID_REVISION', 'product identity cannot postdate its record', path)
            state = identity['state_revision']
            if PRODUCTS[name][2]:
                if type(state) is not int or not 0 <= state <= record_state:
                    raise RfDesignError('INVALID_REVISION', 'state-dependent product needs a valid state', path)
            elif state is not None:
                raise RfDesignError('INVALID_REVISION', 'fixed product state must be null', path)
            if any(parent not in inputs for parent in PRODUCTS[name][1]):
                raise RfDesignError('MISSING_DEPENDENCY', 'evidence omits transitive upstream products', path)
    except RfDesignError as error:
        reasons.append({'code': error.code, 'field_path': error.field_path, 'message': error.message})
    if reasons:
        return {'current': False, 'record_revision_id': record_revision,
                'record_state_revision': record_state,
                'current_revision_id': project['revision']['design_revision_id'],
                'current_state_revision': project['operating_state']['state_revision'],
                'stale_reasons': reasons}
    if revision['design_id'] != project['design_id'] or provenance['architecture'] != project['architecture'] or \
            provenance.get('project_id') != project['project_id']:
        reasons.append({'code': 'DIFFERENT_DESIGN', 'record_design_id': revision['design_id'],
                        'record_architecture': provenance['architecture'],
                        'current_design_id': project['design_id'],
                        'current_architecture': project['architecture']})
    elif provenance.get('technology_id') != project['technology']['technology_id']:
        reasons.append({'code': 'DIFFERENT_TECHNOLOGY',
                        'record_technology_id': provenance.get('technology_id'),
                        'current_technology_id': project['technology']['technology_id']})
    else:
        for name, inputs in sorted(provenance['product_inputs'].items()):
            current = project['product_inputs'].get(name)
            if current != inputs:
                reasons.append({'code': 'STALE_MODEL_BUNDLE', 'product': name,
                                'record_inputs': inputs, 'current_inputs': current})
    return {'current': not reasons,
            'record_revision_id': revision['design_revision_id'],
            'record_state_revision': provenance['state_revision'],
            'current_revision_id': project['revision']['design_revision_id'],
            'current_state_revision': project['operating_state']['state_revision'],
            'stale_reasons': reasons}


# -- creation and validation ---------------------------------------------------

def _revision_id(number):
    return f'rev_{number:04d}'


def create_project(architecture='monolithic_on_die', project_id=None):
    """The 60 GHz 4 x 4 development preset at revision ``rev_0001``."""
    if architecture not in ARCHITECTURES:
        raise RfDesignError('ARCHITECTURE_MISMATCH', 'architecture must be monolithic_on_die or '
                            'single_die_aip', 'architecture')
    project_id = identifier(project_id or f'rfic_4x4_binary_tx_dev_{architecture}', 'project_id')
    spec = development_system_spec(architecture)
    technology = development_technology(architecture)
    design = development_design(architecture, technology, spec['frequency']['center_hz'])
    array = design['masters']['master_array']['parameters']
    spec['array']['spacing_m'] = [array['dx']['value'], array['dy']['value']]
    revision = _revision_id(1)
    return {
        'schema': PROJECT_SCHEMA, 'project_id': project_id,
        'design_id': 'design_' + architecture, 'architecture': architecture,
        'development_label': deepcopy(technology['development_label']),
        'revision': {'design_revision_id': revision, 'number': 1, 'parent_revision_id': None},
        'system_spec': spec, 'technology': technology, 'design': design,
        'operating_state': {'phase_bits': [0]*CHANNEL_COUNT, 'register_word': 0, 'state_revision': 0,
                            'meaning': 'requested logical word; not hardware-applied and not '
                                       'fabricated geometry'},
        'product_inputs': {name: {'design_revision_id': revision,
                                  'state_revision': 0 if PRODUCTS[name][2] else None}
                           for name in PRODUCTS},
        'history': [{'design_revision_id': revision, 'parent_revision_id': None, 'operations': [],
                     'changed_entity_ids': [], 'idempotency_key': None}],
        'idempotency': {},
    }


def validate_project(project):
    """Structured issues for the whole document (empty list = valid)."""
    try:
        closed(project, 'project', _KEYS, ('process_geometry_binding',))
    except RfDesignError as error:
        return [error.issue(repair_action='use the rfdesign-project/v1 shape')]
    issues = []
    if 'process_geometry_binding' in project:
        try:
            _process_geometry.validate_binding(project['process_geometry_binding'])
            if project['process_geometry_binding']['architecture'] != project['architecture']:
                raise RfDesignError('ARCHITECTURE_MISMATCH','process geometry belongs to another architecture')
        except RfDesignError as error:
            issues.append(error.issue())
    if project['schema'] != PROJECT_SCHEMA:
        issues.append(issue('UNSUPPORTED_SCHEMA', 'unsupported project schema', 'project.schema'))
    architecture = project['architecture']
    if architecture not in ARCHITECTURES:
        return issues + [issue('ARCHITECTURE_MISMATCH', 'unknown architecture', 'project.architecture')]
    if project['design_id'] != 'design_' + architecture:
        issues.append(issue('ARCHITECTURE_MISMATCH', 'design identity belongs to another architecture; '
                            'the two architectures are separate designs', 'project.design_id',
                            affected_commands=['02', '05']))
    issues.extend(validate_spec(project['system_spec']))
    if isinstance(project['system_spec'], dict) and project['system_spec'].get('architecture') != architecture:
        issues.append(issue('ARCHITECTURE_MISMATCH', 'system spec and project architecture differ',
                            'project.system_spec.architecture', affected_commands=['01', '02']))
    for check, args, commands in ((validate_technology, (project['technology'], architecture), ['02', '05']),
                                  (validate_design, (project['design'], architecture), ['03'])):
        try:
            check(*args)
        except RfDesignError as error:
            issues.append(error.issue(affected_commands=commands))
        except (KeyError, TypeError, AttributeError) as error:
            issues.append(issue('INVALID_TYPE', f'malformed record: {error!r}', 'project',
                                affected_commands=commands))
    if has_errors(issues):
        return sorted_issues(issues)
    label = project['development_label']
    if not isinstance(label, dict) or label.get('process_qualified') is not False or label.get('fabrication_claim_allowed') is not False:
        issues.append(issue('DEVELOPMENT_LABEL_REMOVED', 'the development preset cannot be relabelled '
                            'process-qualified', 'project.development_label', affected_commands=['02', '14']))
    array = project['design']['masters']['master_array']['parameters']
    if project['system_spec']['array']['spacing_m'] != [array['dx']['value'], array['dy']['value']]:
        issues.append(issue('SPEC_DESIGN_SPACING_MISMATCH', 'system spec spacing and the array master '
                            'disagree; spacing has one authority (master_array)',
                            'project.system_spec.array.spacing_m', affected_commands=['01', '03']))
    try:
        state = closed(project['operating_state'], 'project.operating_state',
                       ('phase_bits', 'register_word', 'state_revision', 'meaning'))
        bits = validate_bits(state['phase_bits'], 'project.operating_state.phase_bits')
        if type(state['register_word']) is not int or state['register_word'] != word_from_bits(bits):
            raise RfDesignError('INVALID_PHASE_WORD', 'register word must equal sum(bits[i] << i)',
                                'project.operating_state.register_word')
        if type(state['state_revision']) is not int or state['state_revision'] < 0:
            raise RfDesignError('INVALID_REVISION', 'state revision is a non-negative integer',
                                'project.operating_state.state_revision')
        revision = closed(project['revision'], 'project.revision',
                          ('design_revision_id', 'number', 'parent_revision_id'))
        if type(revision['number']) is not int or revision['number'] < 1 or \
                revision['design_revision_id'] != _revision_id(revision['number']):
            raise RfDesignError('INVALID_REVISION', 'revision id and number disagree', 'project.revision')
        history = project['history']
        if not isinstance(history, list) or len(history) != revision['number'] or \
                [h.get('design_revision_id') for h in history] != \
                [_revision_id(n + 1) for n in range(len(history))]:
            raise RfDesignError('INVALID_REVISION', 'history must list every revision in order',
                                'project.history')
        if set(project['product_inputs']) != set(PRODUCTS):
            raise RfDesignError('INVALID_TYPE', 'product_inputs must cover every product',
                                'project.product_inputs')
        known = {h['design_revision_id'] for h in history}
        for name, inputs in project['product_inputs'].items():
            closed(inputs, f'project.product_inputs.{name}', ('design_revision_id', 'state_revision'))
            if inputs['design_revision_id'] not in known:
                raise RfDesignError('INVALID_REVISION', 'product input names an unknown revision',
                                    f'project.product_inputs.{name}')
        if not isinstance(project['idempotency'], dict):
            raise RfDesignError('INVALID_TYPE', 'idempotency is an object', 'project.idempotency')
    except RfDesignError as error:
        issues.append(error.issue())
    except (KeyError, TypeError, AttributeError) as error:
        issues.append(issue('INVALID_TYPE', f'malformed record: {error!r}', 'project'))
    return sorted_issues(issues)


def generate_physical(project):
    """Generate the PhysicalModel of the document's current design revision."""
    issues = validate_project(project)
    if has_errors(issues):
        first = next(i for i in issues if i['severity'] == 'error')
        raise RfDesignError(first['code'], first['message'], first['field_path'], first['related_ids'])
    provenance = provenance_for(project, ('physical_model', 'port_map', 'connectivity_report',
                                          'ownership_ledger'))
    physical = build_physical(project['architecture'], project['technology'], project['design'],
                              project['system_spec']['ports']['canonical_reference_ohm'],
                              deepcopy(project['development_label']), provenance)
    physical['design_id'] = project['design_id']
    physical['design_revision_id'] = project['revision']['design_revision_id']
    physical['derived']['analytical_budget'] = derived_budget(project['system_spec'])
    if 'process_geometry_binding' in project:
        binding=project['process_geometry_binding']
        physical['process_geometry_binding'] = deepcopy(binding)
        physical['process_geometry_current'] = _process_geometry.current(project,binding)
        physical['diagnostics'].append(issue('PROCESS_GEOMETRY_CANDIDATE',
            'Separately retained process polygons are an unqualified candidate. Shared stack, routes, '
            'device reference planes and extraction are not admitted.', 'process_geometry_binding',
            severity='warning', related_ids=binding['component_ids']))
    return physical


# -- transactions --------------------------------------------------------------

def _result(status, current_project, request, **fields):
    result = {'schema': RESULT_SCHEMA, 'status': status, 'scope': None,
              'expected_revision_id': request.get('expected_revision_id') if isinstance(request, dict) else None,
              'current_revision_id': current_project['revision']['design_revision_id'],
              'new_revision_id': None,
              'state_revision': current_project['operating_state']['state_revision'],
              'changed_entity_ids': [], 'affected_channel_ids': [],
              'invalidation': {'stale_products': [], 'reusable_products': []},
              'conflict': None, 'issues': [], 'project': None}
    result.update(fields)
    return result


def _op_set_parameter(doc, op, path):
    closed(op, path, ('op', 'scope', 'entity_id', 'parameter', 'value'))
    design, scope, entity = doc['design'], op['scope'], op['entity_id']
    if scope not in ('master', 'instance'):
        raise RfDesignError('UNKNOWN_ENUM', 'scope is master or instance', path + '.scope')
    if not isinstance(entity, str) or not isinstance(op['parameter'], str):
        raise RfDesignError('INVALID_TYPE', 'entity_id and parameter are strings', path)
    if scope == 'master':
        if entity not in design['masters']:
            hint = ' (it is an instance: use scope "instance")' if any(
                i['id'] == entity for i in design['instances']) else ''
            raise RfDesignError('UNKNOWN_ENTITY', f'no master {entity!r}{hint}', path + '.entity_id')
        variable = variable_for(design, entity, op['parameter'])
        value = check_value(variable, op['value'], path + '.value')
        parameters = design['masters'][entity]['parameters']
        if parameters[op['parameter']] == value:
            return None
        parameters[op['parameter']] = value
        prefix = INSTANCE_PREFIX.get(entity)
        if prefix is None:
            channels = list(CHANNEL_IDS)
        else:  # instances holding their own override keep it and are unaffected
            channels = [i['channel_id'] for i in design['instances']
                        if i['master_id'] == entity and op['parameter'] not in i['overrides']]
        if entity == 'master_array':
            array = design['masters']['master_array']['parameters']
            doc['system_spec']['array']['spacing_m'] = [array['dx']['value'], array['dy']['value']]
        return entity, channels
    if entity in design['masters']:
        raise RfDesignError('UNKNOWN_ENTITY', f'{entity!r} is a master: use scope "master"; an instance '
                            'edit never becomes a master edit', path + '.entity_id')
    instance = instance_by_id(design, entity)
    variable = variable_for(design, instance['master_id'], op['parameter'])
    if not variable['instance_override_allowed']:
        raise RfDesignError('INSTANCE_OVERRIDE_NOT_ALLOWED', f'{variable["id"]} is a shared design '
                            'parameter; edit the master', path + '.parameter', [variable['id']])
    value = check_value(variable, op['value'], path + '.value')
    if instance['overrides'].get(op['parameter']) == value:
        return None
    instance['overrides'][op['parameter']] = value
    return entity, [instance['channel_id']]


def _op_bind_component_model(doc, op, path):
    from .component_models import catalog
    from .units import KINDS
    closed(op, path, ('op', 'entity_id', 'model_variant'))
    kinds = {'master_amplifier_placeholder': 'amplifier',
             'master_phase_cell_placeholder': 'phase_cell'}
    if op['entity_id'] not in kinds or op['model_variant'] != 'ihp_sg13g2_compact_fixture':
        raise RfDesignError('UNSUPPORTED_COMPONENT_MODEL', 'only the declared IHP compact-fixture '
                            'catalog is available for these component masters', path)
    master = doc['design']['masters'][op['entity_id']]
    if master.get('model_binding', {}).get('model_variant') == op['model_variant']:
        return None
    model = catalog(kinds[op['entity_id']])
    master['model_binding'] = {k: deepcopy(model[k]) for k in (
        'component_kind', 'model_variant', 'physical_qualified', 'fixed_conditions', 'note')}
    master['model_binding']['geometry_scope'] = 'reserved footprint; process polygons are separate artifacts'
    for row in model['parameters']:
        name, unit, kind = row['parameter'], row['unit'], row['quantity_kind']
        master['parameters'][name] = deepcopy(row['default'])
        doc['design']['variables'].append({'id': master['id'] + '.' + name,
            'kind': 'integer' if row['integer'] else 'continuous',
            'dimension_id': KINDS[kind][0], 'quantity_kind': kind,
            'canonical_unit_id': unit, 'lower': row['minimum'], 'upper': row['maximum'],
            'binding': {'component_id': master['id'], 'parameter_path': name},
            'scope': 'per_instance_design', 'instance_override_allowed': True,
            'source': 'declared_native_compact_fixture_catalog', 'editable': True,
            'display': {'label': name.replace('_', ' '), 'unit': unit, 'group': master['id']}})
    return master['id'], list(CHANNEL_IDS)


def _op_clear_override(doc, op, path):
    closed(op, path, ('op', 'entity_id', 'parameter'))
    instance = instance_by_id(doc['design'], op['entity_id'])
    if op['parameter'] not in instance['overrides']:
        raise RfDesignError('NO_INSTANCE_OVERRIDE', 'this instance has no override for the parameter',
                            path + '.parameter')
    del instance['overrides'][op['parameter']]
    return instance['id'], [instance['channel_id']]


def _op_rename(doc, op, path):
    closed(op, path, ('op', 'entity_id', 'name'))
    name = op['name']
    if not isinstance(name, str) or not name.strip() or len(name) > 120 or name != name.strip():
        raise RfDesignError('INVALID_TYPE', 'name is a trimmed non-empty string of at most 120 characters',
                            path + '.name')
    design = doc['design']
    target = design['masters'].get(op['entity_id']) if isinstance(op['entity_id'], str) else None
    if target is None:
        target = instance_by_id(design, op['entity_id'])
    if target['name'] == name:
        return None
    target['name'] = name
    return target['id'], [target['channel_id']] if 'channel_id' in target else []


def _op_requirement(doc, op, path):
    closed(op, path, ('op', 'requirement_id', 'target', 'rationale'))
    requirement = next((r for r in doc['system_spec']['requirements']
                        if r['id'] == op['requirement_id']), None)
    if requirement is None:
        raise RfDesignError('UNKNOWN_ENTITY', 'no such requirement', path + '.requirement_id')
    if requirement['origin'] == 'user':
        raise RfDesignError('USER_REQUIREMENT_FIXED', 'a user-fixed requirement cannot be changed by a '
                            'design transaction', path + '.requirement_id', [requirement['id']])
    if requirement['target'] is None or requirement['comparator'] == 'between':
        raise RfDesignError('REQUIREMENT_TARGET_KIND', 'this requirement has no single threshold to edit',
                            path + '.requirement_id', [requirement['id']])
    if not isinstance(op['rationale'], str) or not op['rationale'].strip():
        raise RfDesignError('MISSING_FIELD', 'a threshold change records its rationale', path + '.rationale')
    target = validate_quantity(op['target'], path + '.target', requirement['target']['quantity_kind'])
    if target == requirement['target']:
        return None
    requirement['target'] = target
    requirement['rationale'] = op['rationale'].strip()
    return requirement['id'], []


def _op_band(doc, op, path):
    closed(op, path, ('op', 'interval_hz'), ('samples_hz',))
    interval = op['interval_hz']
    if not isinstance(interval, list) or len(interval) != 2:
        raise RfDesignError('INVALID_TYPE', 'interval_hz is [low, high]', path + '.interval_hz')
    low, high = (finite_number(v, path + '.interval_hz') for v in interval)
    if not 0 < low < high:
        raise RfDesignError('OUT_OF_DOMAIN', 'band endpoints must be positive and ordered',
                            path + '.interval_hz')
    frequency = doc['system_spec']['frequency']
    samples = op.get('samples_hz')
    if samples is None:
        samples = [low + (high - low)*n/4 for n in range(4)] + [high]
    elif not isinstance(samples, list):
        raise RfDesignError('INVALID_TYPE', 'samples_hz is a list', path + '.samples_hz')
    old = frequency['intervals_hz']
    new = {'intervals_hz': [[low, high]],
           'initial_samples_hz': [finite_number(s, path + '.samples_hz') for s in samples]}
    if frequency['intervals_hz'] == new['intervals_hz'] and \
            frequency['initial_samples_hz'] == new['initial_samples_hz']:
        return None
    frequency.update(new)
    for requirement in doc['system_spec']['requirements']:  # band-scoped requirements follow the band
        if requirement['scope'].get('frequency_band_hz') in old:
            requirement['scope']['frequency_band_hz'] = [low, high]
    return 'system_spec.frequency', []


def _op_state(doc, op, path):
    state = doc['operating_state']
    if op['op'] == 'set_phase_bits':
        closed(op, path, ('op', 'bits'))
        bits = validate_bits(op['bits'], path + '.bits')
    elif op['op'] == 'set_phase_word':
        closed(op, path, ('op', 'word'))
        bits = bits_from_word(op['word'], path + '.word')
    else:
        closed(op, path, ('op', 'channel_id'))
        bits = list(state['phase_bits'])
        bits[channel_index_from_id(op['channel_id'], path + '.channel_id')] ^= 1
    changed = [CHANNEL_IDS[i] for i in range(CHANNEL_COUNT) if bits[i] != state['phase_bits'][i]]
    state['phase_bits'], state['register_word'] = bits, word_from_bits(bits)
    return changed


_DESIGN_HANDLERS = {'set_parameter': _op_set_parameter, 'clear_instance_override': _op_clear_override,
                    'rename_entity': _op_rename, 'set_requirement_target': _op_requirement,
                    'set_band': _op_band, 'bind_component_model': _op_bind_component_model,
                    'bind_process_geometry': _process_geometry.bind}
_DESIGN_HANDLERS.update({name: apply_technology_operation for name in TECHNOLOGY_OPERATIONS})


def _entities_of(operations):
    out = []
    for op in operations:
        entity = op.get('entity_id') or op.get('requirement_id') or (
            'system_spec.frequency' if op.get('op') == 'set_band' else None)
        if op.get('op') in TECHNOLOGY_OPERATIONS:
            entity = ('material.' + str(op.get('material_id')) if op['op'] in TECHNOLOGY_OPERATIONS[:2]
                      else 'layer.' + str(op.get('layer_id')))
        if entity and entity not in out:
            out.append(entity)
    return out


def apply_transaction(project, request):
    """Apply typed operations against an expected revision.

    Returns a result record with ``status``:
    ``applied`` (``project`` is the new document), ``replayed`` (same
    idempotency key and operations as an earlier request), ``conflict``
    (expected revision is not current; nothing is overwritten) or ``rejected``
    (typed issues; the caller's document remains the valid one).
    """
    base_issues = validate_project(project)
    if has_errors(base_issues):
        raise RfDesignError('INVALID_PROJECT', 'the base document is invalid: '
                            + next(i for i in base_issues if i['severity'] == 'error')['message'], 'project')

    def reject(error_or_issues, **fields):
        issues = error_or_issues if isinstance(error_or_issues, list) else [
            error_or_issues.issue(affected_commands=['03'],
                                  repair_action='correct the operation named in field_path')]
        return _result('rejected', project, request, issues=sorted_issues(issues), **fields)

    try:
        closed(request, 'request', ('expected_revision_id', 'idempotency_key', 'operations'),
               ('expected_state_revision',))
        key = request['idempotency_key']
        if not isinstance(key, str) or not 1 <= len(key) <= 120:
            raise RfDesignError('INVALID_TYPE', 'idempotency_key is a string of 1..120 characters',
                                'request.idempotency_key')
        expected = request['expected_revision_id']
        if not isinstance(expected, str) or not REVISION_ID.match(expected):
            raise RfDesignError('INVALID_REVISION', 'expected_revision_id looks like rev_0001',
                                'request.expected_revision_id')
        operations = request['operations']
        if not isinstance(operations, list) or not 1 <= len(operations) <= MAX_OPERATIONS:
            raise RfDesignError('INVALID_TYPE', f'operations is a list of 1..{MAX_OPERATIONS} typed '
                                'operations', 'request.operations')
        kinds = set()
        for index, op in enumerate(operations):
            if not isinstance(op, dict) or not isinstance(op.get('op'), str):
                raise RfDesignError('INVALID_TYPE', 'each operation is an object with an "op" string',
                                    f'request.operations[{index}]')
            if op['op'] in DESIGN_OPS:
                kinds.add('design')
            elif op['op'] in STATE_OPS:
                kinds.add('operating_state')
            else:
                raise RfDesignError('UNKNOWN_OPERATION', f'unknown operation {op["op"]!r}',
                                    f'request.operations[{index}].op')
        if len(kinds) != 1:
            raise RfDesignError('MIXED_TRANSACTION_SCOPE', 'a transaction is either a design edit or an '
                                'operating-state edit; a phase word is not fabricated geometry',
                                'request.operations')
        scope = kinds.pop()
        if scope == 'operating_state':
            state_expected = request.get('expected_state_revision')
            if type(state_expected) is not int or state_expected < 0:
                raise RfDesignError('MISSING_FIELD', 'operating-state edits need expected_state_revision',
                                    'request.expected_state_revision')
        same(operations, operations)  # finite, JSON-serializable operations only
    except RfDesignError as error:
        return reject(error)

    previous = project['idempotency'].get(key)
    if previous is not None:
        if previous['scope'] == scope and same(previous['operations'], operations):
            return _result('replayed', project, request, scope=scope,
                           new_revision_id=previous['result_revision_id'],
                           changed_entity_ids=list(previous['changed_entity_ids']), project=project)
        return reject(RfDesignError('IDEMPOTENCY_KEY_REUSED', 'this idempotency key was already used '
                                    'for different operations', 'request.idempotency_key'), scope=scope)

    current = project['revision']['design_revision_id']
    known = [h['design_revision_id'] for h in project['history']]
    if expected != current:
        since = []
        for entry in project['history'][known.index(expected) + 1:] if expected in known else []:
            since += [e for e in entry['changed_entity_ids'] if e not in since]
        mine = _entities_of(operations)
        return _result('conflict', project, request, scope=scope, conflict={
            'expected_revision_id': expected, 'current_revision_id': current,
            'expected_revision_known': expected in known,
            'changed_since_expected_entity_ids': since,
            'conflicting_entity_ids': [e for e in mine if e in since],
            'resolution': 'reload the current revision and reapply; nothing was overwritten'})
    state_revision = project['operating_state']['state_revision']
    if scope == 'operating_state' and request['expected_state_revision'] != state_revision:
        return _result('conflict', project, request, scope=scope, conflict={
            'expected_revision_id': expected, 'current_revision_id': current,
            'expected_state_revision': request['expected_state_revision'],
            'current_state_revision': state_revision,
            'changed_since_expected_entity_ids': ['operating_state'],
            'conflicting_entity_ids': ['operating_state'],
            'resolution': 'reload the current operating state and reapply; nothing was overwritten'})

    doc = deepcopy(project)
    changed, channels = [], []
    try:
        for index, op in enumerate(operations):
            path = f'request.operations[{index}]'
            if scope == 'operating_state':
                for channel in _op_state(doc, op, path):
                    if channel not in channels:
                        channels.append(channel)
                continue
            effect = _DESIGN_HANDLERS[op['op']](doc, op, path)
            if effect is None:
                continue
            entity, affected = effect
            if entity not in changed:
                changed.append(entity)
            channels += [c for c in affected if c not in channels]
    except RfDesignError as error:
        return reject(error, scope=scope)

    if scope == 'operating_state':
        if doc['operating_state']['phase_bits'] == project['operating_state']['phase_bits']:
            return reject(RfDesignError('NO_CHANGE', 'the requested word equals the current word',
                                        'request.operations'), scope=scope)
        doc['operating_state']['state_revision'] = state_revision + 1
        changed, new_revision = ['operating_state'], current
    else:
        if not changed:
            return reject(RfDesignError('NO_CHANGE', 'the operations do not change the design',
                                        'request.operations'), scope=scope)
        number = project['revision']['number'] + 1
        new_revision = _revision_id(number)
        doc['revision'] = {'design_revision_id': new_revision, 'number': number,
                           'parent_revision_id': current}
        doc['history'].append({'design_revision_id': new_revision, 'parent_revision_id': current,
                               'operations': deepcopy(operations), 'changed_entity_ids': list(changed),
                               'idempotency_key': key})
    try:
        stale = _changed_products(project, doc)
    except RfDesignError as error:
        return reject(error, scope=scope)
    for name in stale:
        inputs = doc['product_inputs'][name]
        if scope == 'design':
            inputs['design_revision_id'] = new_revision
        elif PRODUCTS[name][2]:
            inputs['state_revision'] = doc['operating_state']['state_revision']
    doc['idempotency'][key] = {'scope': scope, 'operations': deepcopy(operations),
                               'result_revision_id': new_revision,
                               'result_state_revision': doc['operating_state']['state_revision'],
                               'changed_entity_ids': list(changed)}
    issues = validate_project(doc)
    if not has_errors(issues) and 'physical_model' in stale:
        # A failed rebuild leaves the last valid revision in place; no half-updated geometry.
        try:
            issues = issues + [i for i in generate_physical(doc)['diagnostics'] if i['severity'] == 'error']
        except RfDesignError as error:
            issues = issues + [error.issue(affected_commands=['05'],
                                           repair_action='the proposed geometry cannot be built; '
                                                         'the previous revision is unchanged')]
    if has_errors(issues):
        return reject([i for i in issues if i['severity'] == 'error'], scope=scope,
                      changed_entity_ids=changed, affected_channel_ids=sorted(channels))
    return _result('applied', doc, request, scope=scope, new_revision_id=new_revision,
                   current_revision_id=new_revision, changed_entity_ids=changed,
                   affected_channel_ids=sorted(channels),
                   invalidation={'stale_products': stale,
                                 'reusable_products': [n for n in PRODUCTS if n not in stale]},
                   issues=[i for i in issues if i['severity'] != 'error'], project=doc)


# -- analytical beam -----------------------------------------------------------

def _spacing(project):
    """Requested pitch metadata; actual snapped centres are passed separately."""
    array = effective_parameters(project['design'], 'master_array')
    return [array['dx'], array['dy']]


def evaluate_beam_analytical(project, request):
    """Ideal array-factor evaluation of a word; analytical, not physical RF."""
    issues = validate_project(project)
    if has_errors(issues):
        raise RfDesignError('INVALID_PROJECT', 'the project document is invalid', 'project')
    settings = _beam.validate_beam_request(request, project['system_spec'])
    bits, source = _beam.resolve_bits(request, project['operating_state']['phase_bits'])
    provenance = provenance_for(project, ('analytical_beam_preview',))
    result = _beam.evaluate(_spacing(project), bits, settings['frequency_hz'], settings['theta_rad'],
                            settings['phi_rad'], sector_half_angle_rad=settings['sector_half_angle_rad'],
                            theta_count=settings['theta_count'], phi_count=settings['phi_count'],
                            provenance=provenance, include_cuts=settings['include_cuts'],
                            positions_m=generate_physical(project)['derived']['aperture_element_centres_m'])
    result['beam_request_id'] = settings['beam_request_id']
    result['phase_bits_source'] = source
    result['matches_project_operating_state'] = bits == project['operating_state']['phase_bits']
    result['design_id'] = project['design_id']
    result['architecture'] = project['architecture']
    result['cannot_satisfy'] = 'any requirement whose required_evidence is device_circuit, ' \
                               'em_extracted, integrated_cosim or measured'
    return result


def search_binary_word_analytical(project, request):
    """Choose a word by the ideal array factor only; the project is not changed."""
    issues = validate_project(project)
    if has_errors(issues):
        raise RfDesignError('INVALID_PROJECT', 'the project document is invalid', 'project')
    settings = _beam.validate_beam_request(request, project['system_spec'], search=True)
    method = request.get('method', 'exhaustive')
    positions = generate_physical(project)['derived']['aperture_element_centres_m']
    args = (positions, settings['frequency_hz'], settings['theta_rad'], settings['phi_rad'])
    if method == 'exhaustive':
        word, power, ties = _beam.exhaustive_word(*args)
        evaluated = 1 << CHANNEL_COUNT
    elif method == 'quantized_seed':
        word, power = _beam.quantize_seed(*args)
        ties, evaluated = None, 180
    else:
        raise RfDesignError('UNKNOWN_ENUM', 'method is exhaustive or quantized_seed', 'request.method')
    bits = bits_from_word(word)
    evaluation = _beam.evaluate(
        _spacing(project), bits, settings['frequency_hz'], settings['theta_rad'], settings['phi_rad'],
        sector_half_angle_rad=settings['sector_half_angle_rad'], theta_count=settings['theta_count'],
        phi_count=settings['phi_count'], provenance=provenance_for(project, ('analytical_beam_preview',)),
        include_cuts=settings['include_cuts'], positions_m=positions)
    evaluation['phase_bits_source'] = 'analytical_search'
    evaluation['matches_project_operating_state'] = bits == project['operating_state']['phase_bits']
    return {
        'schema': _beam.SEARCH_SCHEMA, 'evidence_domain': 'analytical', 'physical_rf_evidence': False,
        'label': 'Ideal analytical word search (not a calibrated codebook entry)',
        'method': method, 'candidates_evaluated': evaluated,
        'objective': 'maximize |AF(u_target)|^2 of the ideal isotropic array factor',
        'tie_count': ties,
        'tie_note': 'a word and its bitwise complement are equivalent; ties resolve to the smallest word',
        'beam_request_id': settings['beam_request_id'],
        'selected': {'phase_bits': bits, 'register_word': word, 'register_word_hex': word_hex(word),
                     'objective_response': power/(CHANNEL_COUNT**2)},
        'applies_to_project': False,
        'apply_with': {'op': 'set_phase_word', 'word': word},
        'evaluation': evaluation,
    }
