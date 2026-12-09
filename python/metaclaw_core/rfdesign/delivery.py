"""Portable snapshots with transaction replay and regenerated geometry.

Reopening does not invoke any solver or resolve private process models. Replay
and exact structural comparisons establish software consistency, not physical
accuracy, authenticity or fabrication readiness.
"""
from copy import deepcopy
import re

from .physical import geometry_manifest
from .project import apply_transaction, create_project, generate_physical, validate_project
from .records import RfDesignError, closed, has_errors, issue, loads, same
from .process_geometry import validate_projection
from .diagnostics import validate_native_diagnostics
from .bundle_transport import decode_bundle_transport,load_bundle_transport,encode_bundle_transport,plain_bundle_json,bounded_bundle_tree

BUNDLE_SCHEMA = 'metahz.rfdesign-bundle/v1'


def _replay(project, *, capture_revision_id=None):
    regenerated = create_project(project['architecture'], project['project_id'])
    captured=deepcopy(regenerated) if capture_revision_id==regenerated['revision']['design_revision_id'] else None
    journal = project['idempotency']
    if not isinstance(journal, dict) or len(journal) > 10000:
        raise RfDesignError('INVALID_HISTORY', 'bounded transaction journal required')
    for key, entry in journal.items():
        if (not isinstance(entry,dict) or not isinstance(entry.get('result_revision_id'),str)
                or not re.fullmatch(r'rev_[0-9]{4,}',entry['result_revision_id'])
                or type(entry.get('result_state_revision')) is not int or entry['result_state_revision']<0
                or entry.get('scope') not in ('design','operating_state')
                or not isinstance(entry.get('operations'),list)):
            raise RfDesignError('INVALID_HISTORY','malformed transaction journal entry','project.idempotency.'+str(key))
    entries = sorted(journal.items(), key=lambda item: (
        int(item[1]['result_revision_id'].split('_')[1]),
        item[1]['result_state_revision'], item[1]['scope'] != 'design', item[0]))
    for key, entry in entries:
        request = {'expected_revision_id': regenerated['revision']['design_revision_id'],
                   'idempotency_key': key, 'operations': entry['operations']}
        if entry['scope'] == 'operating_state':
            request['expected_state_revision'] = regenerated['operating_state']['state_revision']
        result = apply_transaction(regenerated, request)
        if result['status'] != 'applied':
            raise RfDesignError('HISTORY_REPLAY_FAILED', 'saved transaction does not replay',
                                'project.idempotency.' + key)
        regenerated = result['project']
        if regenerated['revision']['design_revision_id']==capture_revision_id:
            captured=deepcopy(regenerated)
    if not same(project, regenerated):
        raise RfDesignError('HISTORY_REPLAY_MISMATCH', 'document differs from its replayed transactions',
                            'project')
    if capture_revision_id is not None:
        if captured is None:raise RfDesignError('SOURCE_REVISION_MISSING','source revision is absent from verified history')
        return captured
    return regenerated


def source_at_revision(project, revision_id):
    """Recover an actual historical design through verified transaction replay.

    The last saved operating state at that design revision is retained. Whitebox
    recipes depend on design parameters, not a later selected beam word. This
    helper never substitutes a revision label onto current project contents.
    """
    if has_errors(validate_project(project)):raise RfDesignError('INVALID_PROJECT','valid canonical project required')
    if not isinstance(revision_id,str) or not re.fullmatch(r'rev_[0-9]{4,}',revision_id):
        raise RfDesignError('SOURCE_REVISION_INVALID','canonical historical revision ID required')
    return _replay(project,capture_revision_id=revision_id)


def validate_embedded_whitebox(project, artifact):
    """Validate physical inspection against its real, replayed source revision."""
    if 'whitebox' not in artifact:return None
    from .whitebox import validate_whitebox
    source=source_at_revision(project,artifact.get('source_revision_id'))
    try:return validate_whitebox(source,artifact['whitebox'],layout_projection=artifact)
    except (ValueError,TypeError,KeyError,AttributeError) as error:
        raise RfDesignError('WHITEBOX_ARTIFACT_INVALID',str(error),'process_geometry.whitebox') from None


def validate_process_artifacts(project, artifacts):
    """Retain at most eight actual current/historical inspection attachments.

    Every artifact must match a real binding in the replayed project journal;
    arbitrary unbound geometry cannot travel beside a current result. Historical
    artifacts remain historical and never stand in for the current binding.
    """
    if not isinstance(artifacts,dict) or len(artifacts)>8:
        raise RfDesignError('PROCESS_ARTIFACTS_INVALID','at most eight process attachments required')
    bindings=[project.get('process_geometry_binding')]
    for entry in project['idempotency'].values():
        bindings.extend(op.get('binding') for op in entry['operations'] if op.get('op')=='bind_process_geometry')
    for key,artifact in artifacts.items():
        if not isinstance(artifact,dict) or key!=artifact.get('artifact_id'):
            raise RfDesignError('PROCESS_ARTIFACTS_INVALID','attachment key and artifact identity differ')
        matches=[b for b in bindings if b is not None and b.get('artifact_id')==key]
        if not matches or any(not same(b,matches[0]) for b in matches):
            raise RfDesignError('PROCESS_ARTIFACTS_INVALID','unique recorded inspection binding required')
        binding=matches[0]
        validate_projection(artifact,binding=binding)
        source=source_at_revision(project,binding['source_revision_id'])
        from .process_geometry import source_input
        if not same(source_input(source),binding['source_input']):
            raise RfDesignError('PROCESS_ARTIFACTS_INVALID','attachment historical inputs differ')
        validate_embedded_whitebox(project,artifact)
    return artifacts


def _evaluation_issues(project, evaluations):
    issues = []
    if not isinstance(evaluations, list) or len(evaluations) > 256:
        return [issue('INVALID_EVALUATIONS', 'evaluations must be a list of at most 256 records')]
    for index, record in enumerate(evaluations):
        result = record.get('evaluation', record) if isinstance(record, dict) else {}
        provenance = result.get('provenance', {})
        revision = provenance.get('revision', {})
        if revision.get('design_id') != project['design_id'] or \
                provenance.get('architecture') != project['architecture'] or \
                provenance.get('project_id') != project['project_id']:
            issues.append(issue('EVALUATION_BINDING_MISMATCH', 'result belongs to another design',
                                f'evaluations[{index}]'))
        if result.get('evidence_domain') != 'analytical' or result.get('physical_rf_evidence') is not False:
            issues.append(issue('UNSUPPORTED_EVIDENCE', 'this development bundle admits analytical '
                                'fixtures only; native model export needs its own qualified adapter',
                                f'evaluations[{index}]'))
    return issues


def export_bundle(project, evaluations=(), *, process_geometry_artifacts=None, native_diagnostics=None,
                  process_geometry_evidence=None, controller_layout_artifacts=None, circuit_diagnostics=None):
    problems = validate_project(project)
    if has_errors(problems):
        raise RfDesignError('INVALID_PROJECT', 'cannot export an invalid document')
    _replay(project)
    values = deepcopy(list(evaluations))
    problems = _evaluation_issues(project, values)
    if problems:
        raise RfDesignError(problems[0]['code'], problems[0]['message'], problems[0]['field_path'])
    physical = generate_physical(project)
    diagnostics = validate_native_diagnostics([] if native_diagnostics is None else native_diagnostics, project, physical)
    bundle = {'schema': BUNDLE_SCHEMA, 'project': deepcopy(project), 'physical_model': physical,
            'geometry_manifest': geometry_manifest(physical), 'evaluations': values,
            'delivery': {'kind': 'portable_development_snapshot', 'process_models_embedded': False,
                         'solver_required_to_reopen': False, 'fabrication_ready': False,
                         'evaluation_verification': 'retained records; not independently recalculated'}}
    if diagnostics:
        bundle['native_diagnostics'] = deepcopy(diagnostics)
    assets=validate_process_artifacts(project,process_geometry_artifacts or {})
    if assets:bundle['process_geometry_artifacts']=deepcopy(assets)
    binding=project.get('process_geometry_binding')
    if binding:
        artifact=assets.get(binding['artifact_id'])
        bundle['delivery']['native_geometry_embedded']=artifact is not None
        bundle['delivery']['external_geometry_required']=[] if artifact is not None else [binding['artifact_id']]
    if process_geometry_evidence:
        from .process_evidence import validate_entries
        bundle['process_geometry_evidence']=validate_entries(process_geometry_evidence,project=project,
            artifacts=bundle.get('process_geometry_artifacts',{}))
    if controller_layout_artifacts:
        from .controller_layout import validate_entries
        bundle['controller_layout_artifacts']=validate_entries(controller_layout_artifacts,project=project)
    if circuit_diagnostics is not None:
        from .circuit_diagnostic import validate_entries
        entries=validate_entries(circuit_diagnostics,project=project)
        if entries:bundle['circuit_diagnostics']=entries
    return bundle


def reopen_bundle(bundle_or_text):
    issues, project, physical, evaluations, bundle = [], None, None, [], None
    native_diagnostics = []
    process_evidence = {}
    controller_artifacts = {}
    circuit_diagnostics = {}
    verification = {'history_replayed': False, 'geometry_regenerated': False,
                    'stored_geometry_matches': False, 'solver_executed': False,
                    'physical_qualification': 'not_evaluated'}
    try:
        bundle = load_bundle_transport(bundle_or_text) if isinstance(bundle_or_text, str) else deepcopy(decode_bundle_transport(bundle_or_text))
        closed(bundle, 'bundle', ('schema', 'project', 'physical_model', 'geometry_manifest',
                                 'evaluations', 'delivery'), ('process_geometry_artifacts', 'native_diagnostics',
                                 'process_geometry_evidence','controller_layout_artifacts','circuit_diagnostics'))
        if bundle['schema'] != BUNDLE_SCHEMA:
            raise RfDesignError('UNSUPPORTED_SCHEMA', 'unsupported bundle schema', 'bundle.schema')
        issues = validate_project(bundle['project'])
        if has_errors(issues):
            return {'project': None, 'physical_model': None, 'evaluations': [],
                    'verification': verification, 'issues': issues}
        project = _replay(bundle['project'])
        verification['history_replayed'] = True
        physical = generate_physical(project)
        verification['geometry_regenerated'] = True
        if not same(physical, bundle['physical_model']) or \
                not same(geometry_manifest(physical), bundle['geometry_manifest']):
            raise RfDesignError('GEOMETRY_REGENERATION_MISMATCH', 'stored geometry or manifest '
                                'differs from regenerated canonical design', 'physical_model')
        verification['stored_geometry_matches'] = True
        evaluations = bundle['evaluations']
        issues.extend(_evaluation_issues(project, evaluations))
        native_diagnostics = validate_native_diagnostics(bundle.get('native_diagnostics', []), project, physical)
        validate_process_artifacts(project,bundle.get('process_geometry_artifacts',{}))
        binding=project.get('process_geometry_binding')
        if binding:
            artifact=bundle.get('process_geometry_artifacts',{}).get(binding['artifact_id'])
            verification['native_geometry_embedded']=artifact is not None
            if artifact is not None:
                validate_projection(artifact,binding=binding)
                validate_embedded_whitebox(project,artifact)
            else:
                issues.append(issue('PROCESS_GEOMETRY_EXTERNAL','This reference-only snapshot needs the retained native geometry artifact',
                    'process_geometry_binding',severity='warning'))
        from .process_evidence import validate_entries
        process_evidence=validate_entries(bundle.get('process_geometry_evidence',{}),project=project,
            artifacts=bundle.get('process_geometry_artifacts',{}))
        from .controller_layout import validate_entries as validate_controller_entries
        controller_artifacts=validate_controller_entries(bundle.get('controller_layout_artifacts',{}),project=project)
        from .circuit_diagnostic import validate_entries as validate_circuit_entries
        circuit_diagnostics=validate_circuit_entries(bundle.get('circuit_diagnostics',{}),project=project)
    except RfDesignError as error:
        issues.append(error.issue())
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        issues.append(issue('INVALID_BUNDLE', 'malformed bundle: ' + str(error)))
    return {'project': project, 'physical_model': physical, 'evaluations': evaluations,
            'native_diagnostics': native_diagnostics if not has_errors(issues) else [],
            'process_geometry_evidence': process_evidence if not has_errors(issues) else {},
            'controller_layout_artifacts': controller_artifacts if not has_errors(issues) else {},
            'circuit_diagnostics': circuit_diagnostics if not has_errors(issues) else {},
            'process_geometry_artifacts': bundle.get('process_geometry_artifacts',{}) if isinstance(bundle,dict) else {},
            'verification': verification, 'issues': issues}


def serialize_bundle(bundle,*,compact=False):
    """Validate canonical content, then emit bounded plain or key-dictionary JSON.

    Compact encoding changes transport only. Every canonical attachment and its
    independent limits remain present and validated; no solver is executed.
    """
    if type(compact)is not bool:raise ValueError('Explicit compact transport switch required')
    canonical=bounded_bundle_tree(decode_bundle_transport(bundle))
    opened=reopen_bundle(canonical)
    if has_errors(opened['issues']):raise RfDesignError('INVALID_BUNDLE','Cannot serialize a bundle that does not reopen')
    return encode_bundle_transport(canonical) if compact else plain_bundle_json(canonical)
