"""Worker/CLI boundary of the array process package.

The runtime reaches this package only by starting this module as a process.
Exit codes: 0 success, 1 error, 2 blocked (a ``job_state: blocked`` record is
still written). Native circuit and device-extraction commands require their
existing applicable campaign allocation. Preparation and import never launch.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import traceback

from metaclaw_core import yaml_io

from . import records
from .records import Blocked

MAX_REQUEST_BYTES = 256 * 1024
MAX_RESULT_BYTES = 16 * 1024 * 1024


def describe():
    """Capabilities, parameter and optimization interfaces, and local asset presence. No launch."""
    from . import amplifier, phase_cell, technology, component_mapping
    resolver = technology.resolve_local()
    return {
        'schema': 'metahz.rfic-array-description/1', 'request_schema': records.REQUEST_SCHEMA,
        'result_schema': records.RESULT_SCHEMA, 'architectures': list(records.ARCHITECTURES),
        'technology': {'technology_id': technology.TECHNOLOGY_ID, 'manifest_revision': technology.REVISION,
                       'fabrication_qualified': False},
        'local_assets': resolver,
        'device_extraction': {'preparation': 'implemented', 'backend': 'KLayout0.30.5_IHP_SG13G2',
            'native_qualification': 'requires_applicable_fixture_evidence',
            'prepared_primitive_families': ['cap_cmim','npn13G2','rfnmos','rhigh'],
            'fixture_scope': 'source-bound primitive recognition specimens; no qualified body or channel scope',
            'native_observations': 'mode, semantic layers, scoped terminal query outcomes and integer-DBU polygons',
            'recognition_only': True, 'physical_qualified': False,
            'requires': 'existing applicable allocation and explicit user approval event for exact frozen fixture plans',
            'limitations': ['No qualified body/parent region association',
                'No extracted channel, LVS, PEX, DRC or RF qualification']},
        'components': {
            'amplifier': {
                'adapter_revision': amplifier.REVISION, 'evidence_domain': amplifier.EVIDENCE_DOMAIN,
                'analyses': {'small_signal': {'status': 'implemented', 'launches_native': True,
                                              'requires': f'campaign ledger family {amplifier.FAMILY}'},
                             'nonlinear_power': {'status': 'blocked', 'reason_code': 'LARGE_SIGNAL_ROUTE_UNBOUND'}},
                'model_resolved': resolver['project.technology.rf_gain_device']['resolved']
                                  and resolver['project.tools.ngspice']['resolved'],
                'parameters': amplifier.parameter_interface(), 'optimization': amplifier.optimization_interface(),
                'scope': amplifier.SCOPE, 'limitations': list(amplifier.LIMITATIONS)},
            'phase_cell': {
                'adapter_revision': phase_cell.REVISION, 'evidence_domain': phase_cell.EVIDENCE_DOMAIN,
                'analyses': {'surrogate_small_signal': {'status': 'implemented', 'launches_native': False},
                             'native_small_signal': {'status': 'blocked',
                                                     'reason_code': 'PASSIVE_EXTRACTION_MISSING'},
                             'native_circuit_fixture': {'status':'executed_exploratory','launches_native':True,
                                 'command':'switch-evaluate','family':'array_switch','physical_qualified':False}},
                'parameters': phase_cell.parameter_interface(), 'optimization': phase_cell.optimization_interface(),
                'truth_table': phase_cell.truth_table(), 'topology': phase_cell.topology_decision(),
                'explanatory_surrogate': phase_cell.explanatory_surrogate(),
                'scope': phase_cell.SCOPE, 'limitations': list(phase_cell.LIMITATIONS)},
        },
        'canonical_component_catalog':{kind:component_mapping.catalog(kind) for kind in ('amplifier','phase_cell')},
    }


def _adapter(request):
    from . import amplifier, phase_cell
    name = request.get('component') if isinstance(request, dict) else None
    if name not in ('amplifier', 'phase_cell'):
        raise ValueError('request component must be amplifier or phase_cell')
    return amplifier if name == 'amplifier' else phase_cell


def _blocked(request, exc, plan=None):
    return records.transport({
        'schema': records.RESULT_SCHEMA, 'job_state': 'blocked',
        'component_kind': request.get('component'), 'architecture': request.get('architecture'),
        'design_revision_id': request.get('design_revision_id'), 'analysis_plan': plan,
        'failure': {'code': exc.blockers[0]['code'], 'message': str(exc),
                    'repair_action': exc.blockers[0]['repair_action']},
        'blockers': exc.blockers, 'metrics': [],
        'evidence': {'domain': None, 'physical_qualified': False, 'scope': 'No evaluation was performed'}})


def _usage(message):
    # argparse's own error exit is 2, which this boundary reserves for "blocked".
    raise ValueError(message)


def _ledger(root):
    """Open an existing campaign ledger; a missing root is never initialised here."""
    from metaclaw_core.ado.campaign import CampaignLedger
    if not Path(root).is_dir():
        raise FileNotFoundError('--campaign-root must be an existing campaign ledger directory')
    return CampaignLedger(root)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m metaclaw_solvers.rfic_array', description=__doc__)
    parser.add_argument('command', choices=['describe', 'manifest', 'plan', 'phase-cell',
                                            'amplifier-evaluate', 'amplifier-replay',
                                            'switch-evaluate','switch-replay','phase-cell-build','matching-build','process-build','channel-capsule',
                                            'extraction-profile','extraction-fixtures','device-extraction-prepare',
                                            'device-fixture-prepare','device-fixture-check','extraction-findings',
                                            'device-extraction-run','device-extraction-import',
                                            'process-rule-run','process-rule-collect',
                                            'phase-repair-register','phase-repair-plan','phase-repair-prepare'])
    parser.add_argument('--request', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--campaign-root', type=Path)
    parser.add_argument('--authority-ref')
    parser.add_argument('--model-snapshot', type=Path)
    parser.add_argument('--pdk-source', type=Path)
    parser.add_argument('--projection', type=Path)
    parser.add_argument('--channel', default='ch_00')
    parser.add_argument('--artifact-id')
    parser.add_argument('--z-translation-m',type=float)
    parser.add_argument('--capsule',type=Path)
    parser.add_argument('--geometry-root',type=Path)
    parser.add_argument('--profile',type=Path)
    parser.add_argument('--component-id')
    parser.add_argument('--pdk-root',type=Path)
    parser.add_argument('--executable',type=Path)
    parser.add_argument('--authorization',type=Path)
    parser.add_argument('--fixture',type=Path)
    parser.add_argument('--access-variant',choices=['parallel_fingers_v1'])
    parser.add_argument('--gate-bias-routes',action='store_true')
    parser.add_argument('--gate-escapes',action='store_true')
    parser.add_argument('--gate-metal2-routes',action='store_true')
    parser.add_argument('--gate-metal3-bridge',action='store_true')
    parser.add_argument('--body-variant',choices=['common_substrate_finite_return_v1'])
    parser.add_argument('--body-escapes',action='store_true')
    parser.add_argument('--body-metal2-trunk',action='store_true')
    parser.add_argument('--body-metal3-bridge',action='store_true')
    parser.add_argument('--fixture-family',choices=['cap_cmim','npn13G2','rfnmos','rhigh'],default='cap_cmim')
    parser.add_argument('--fixture-variant',choices=['recognition_pair','cmim_r90'],default='recognition_pair')
    parser.add_argument('--oracle',type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command.startswith('phase-repair-'):
            from . import phase_repair
            if args.request is None or args.campaign_root is None or not args.authority_ref or args.pdk_source is None:
                _usage('Phase repair requires --request, existing --campaign-root, --authority-ref and --pdk-source')
            if not (args.campaign_root/'ado.sqlite3').is_file():_usage('Existing campaign ledger required')
            request=yaml_io.read_yaml(args.request,max_bytes=1024**2);ledger=_ledger(args.campaign_root)
            if args.command=='phase-repair-register':
                if set(request)!={'source_id','refs'}:_usage('Registration requires source_id and closed refs')
                result=phase_repair.register_source(ledger,args.authority_ref,request['source_id'],refs=request['refs'],pdk_source=args.pdk_source)
            elif args.command=='phase-repair-plan':
                if set(request)!={'source_id','operation'}:_usage('Plan requires source_id and operation')
                result=phase_repair.plan(ledger,args.authority_ref,request['source_id'],request['operation'],pdk_source=args.pdk_source)
            else:
                if set(request) not in ({'source_id','operation','conductor_open'}, {'source_id','operation','conductor_open','diagnostic_control'}) or args.run_dir is None or args.artifact_id is None:
                    _usage('Preparation requires source_id, operation, conductor_open, --run-dir and --artifact-id')
                if 'diagnostic_control' in request and request['operation']!='selector_complement':
                    _usage('Indexed diagnostic_control is only admitted for selector_complement')
                result=phase_repair.prepare(ledger,args.authority_ref,request['source_id'],request['operation'],args.run_dir,
                    args.artifact_id,pdk_source=args.pdk_source,conductor_open=request['conductor_open'],diagnostic_control=request.get('diagnostic_control'))
            if args.output is not None:yaml_io.write_yaml(args.output,result,max_bytes=phase_repair.LIMIT)
            print(yaml_io.dumps(result,max_bytes=phase_repair.LIMIT))
            return 2 if str(result.get('status','')).startswith('blocked') else 0
        if args.command in ('process-rule-run','process-rule-collect'):
            from . import process_rule_check
            if args.run_dir is None:
                _usage('Process-rule commands require an existing prepared --run-dir')
            plan=yaml_io.read_yaml(args.run_dir/'process-rule-plan.yaml',max_bytes=process_rule_check.MAX_FILE)
            if Path(plan['job_dir']).resolve()!=args.run_dir.resolve():
                _usage('Process-rule plan belongs to another prepared directory')
            if args.command=='process-rule-run':
                if args.output is not None or args.campaign_root is None or not args.authority_ref:
                    _usage('process-rule-run requires --campaign-root and --authority-ref; output is retained in --run-dir')
                if not (args.campaign_root/'ado.sqlite3').is_file():
                    _usage('Existing populated campaign ledger required; never initialize a new allocation')
                result=process_rule_check.run(plan,ledger=_ledger(args.campaign_root),authority_ref=args.authority_ref)
            else:
                if args.output is None or args.campaign_root is not None or args.authority_ref is not None:
                    _usage('Read-only process-rule-collect requires a fresh --output; no campaign or authority')
                if args.output.exists():_usage('Existing output must be preserved')
                result=process_rule_check.collect(plan)
                yaml_io.write_yaml(args.output,result,max_bytes=process_rule_check.MAX_FILE)
            print(yaml_io.dumps({k:result[k] for k in ('rule_status','violation_count','physical_qualified')}))
            return 0 if result['rule_status']=='NO_VIOLATIONS_IN_SELECTED_SCOPE' else 2
        if args.access_variant is not None and args.command not in ('phase-cell-build','process-build'):
            _usage('--access-variant applies only to phase-cell-build or process-build')
        if args.gate_bias_routes and args.command!='process-build':
            _usage('--gate-bias-routes applies only to process-build with canonical gate resistance')
        if args.gate_escapes and (args.command!='process-build' or args.gate_bias_routes):
            _usage('--gate-escapes requires a separate process-build candidate with canonical gate resistance')
        if args.gate_metal2_routes and (args.command!='process-build' or not args.gate_escapes):
            _usage('--gate-metal2-routes requires process-build --gate-escapes')
        if args.gate_metal3_bridge and (args.command!='process-build' or not args.gate_metal2_routes):
            _usage('--gate-metal3-bridge requires process-build --gate-metal2-routes')
        if args.body_variant or args.body_escapes or args.body_metal2_trunk or args.body_metal3_bridge:
            if args.command!='process-build':_usage('Body variant and repair options apply only to process-build')
            from .physical_components import validate_body_repair_options
            validate_body_repair_options(body_variant=args.body_variant,access_variant=args.access_variant,
                gate_metal3_bridge=args.gate_metal3_bridge,body_escapes=args.body_escapes,
                body_metal2_trunk=args.body_metal2_trunk,body_metal3_bridge=args.body_metal3_bridge)
        if args.command in ('extraction-profile','extraction-fixtures','device-extraction-prepare',
                            'device-fixture-prepare','device-fixture-check','extraction-findings',
                            'device-extraction-run','device-extraction-import'):
            if args.run_dir is None:
                _usage('Extraction commands require --run-dir')
            if args.campaign_root or args.model_snapshot:
                _usage('Structural extraction cannot borrow an RF campaign or model snapshot')
            if args.command=='extraction-findings':
                if args.request is None:_usage('extraction-findings requires --request retained routing audit')
                from .finding_reconciliation import from_routing_audit, candidate_overlaps
                baseline=from_routing_audit(yaml_io.read_yaml(args.request,max_bytes=16*1024**2),source_ref=str(args.request.resolve()))
                baseline['candidate_overlaps']=candidate_overlaps(baseline)
                args.run_dir.mkdir(parents=True,exist_ok=False)
                yaml_io.write_yaml(args.run_dir/'finding-baseline.yaml',baseline,max_bytes=16*1024**2,overwrite=False)
                return 0
            if args.command=='device-fixture-check':
                if args.oracle is None:_usage('device-fixture-check requires --oracle independent frozen expectation')
                from metaclaw_core.rfdesign.extraction_evidence import inspect_result
                from .extraction_fixtures import evaluate_imported_result
                from .extraction_request import validate_staged
                request=yaml_io.read_yaml(args.run_dir/'request.yaml',max_bytes=16*1024**2)
                validate_staged(request,args.run_dir)
                result=yaml_io.read_yaml(args.run_dir/'result.yaml',max_bytes=32*1024**2)
                inspected=inspect_result(result,request=request,artifact_root=args.run_dir)
                evaluation=evaluate_imported_result(yaml_io.read_yaml(args.oracle),result,request=request)
                evaluation['evidence_class']=inspected['evidence_class']
                yaml_io.write_yaml(args.run_dir/'fixture-assertion.yaml',evaluation,overwrite=False)
                return 0 if evaluation['assertion']=='PASS' else 2
            if args.command=='extraction-profile':
                if args.pdk_root is None or args.executable is None:
                    _usage('extraction-profile requires --pdk-root and --executable')
                from .extraction_profile import build_profile
                build_profile(args.pdk_root,args.executable,args.run_dir)
                return 0
            if args.command=='extraction-fixtures':
                if args.pdk_root is None:_usage('extraction-fixtures requires --pdk-root')
                if args.fixture_variant=='cmim_r90':
                    if args.fixture_family!='cap_cmim':_usage('cmim_r90 requires the cap_cmim family')
                    from .extraction_cap_variants import prepare_variants
                    prepare_variants(args.pdk_root,args.run_dir)
                    print('Anchored original/rotated capacitor specimens prepared; native qualification not executed.')
                    return 0
                if args.fixture_family!='cap_cmim':
                    from .extraction_device_fixtures import prepare_family_pair
                    prepare_family_pair(args.pdk_root,args.run_dir,args.fixture_family)
                    print('Independent process specimens prepared; native qualification not executed.')
                    return 0
                from .extraction_fixtures import prepare_cmim_pair
                prepare_cmim_pair(args.pdk_root,args.run_dir)
                return 0
            if args.command=='device-extraction-run':
                if args.authorization is None:_usage('device-extraction-run requires an existing operation --authorization')
                from .extraction_backend import run_prepared
                plan=yaml_io.read_yaml(args.run_dir/'extraction-plan.yaml',max_bytes=16*1024**2)
                authorization=yaml_io.read_yaml(args.authorization,max_bytes=MAX_REQUEST_BYTES)
                run_prepared(plan,authorization=authorization)
                return 0
            if args.profile is None:_usage('Structural preparation/import require --profile')
            profile=yaml_io.read_yaml(args.profile,max_bytes=16*1024**2)
            if args.command=='device-fixture-prepare':
                if args.fixture is None:_usage('device-fixture-prepare requires --fixture prepared fixture.json')
                from .extraction_request import from_fixture
                from .extraction_backend import prepare as prepare_backend
                request=from_fixture(args.fixture,profile=profile,destination=args.run_dir)
                prepare_backend(request,args.run_dir,profile=profile)
                print('Process fixture request prepared; extraction not executed or qualified.')
                return 2
            if args.command=='device-extraction-prepare':
                if args.capsule is None or args.geometry_root is None or args.component_id is None:
                    _usage('device-extraction-prepare requires --capsule, --geometry-root and --component-id')
                from .channel_capsule import prepare_device_extraction
                from .extraction_backend import prepare as prepare_backend
                request=prepare_device_extraction(args.capsule,args.geometry_root,profile=profile,
                    component_id=args.component_id,destination=args.run_dir)
                prepare_backend(request,args.run_dir,profile=profile)
                print('Structural request prepared; no extraction executed, parent and RF obligations remain.')
                return 2
            from .extraction_results import import_result
            import_result(args.run_dir,profile=profile)
            return 0
        if args.command=='channel-capsule':
            if args.request is None or args.projection is None or args.pdk_source is None or args.run_dir is None:
                _usage('channel-capsule requires --request project, --projection actual geometry, --pdk-source and new --run-dir')
            if args.campaign_root or args.model_snapshot or args.output:
                _usage('channel-capsule has no native dispatch, budget or result admission arguments')
            import json
            from . import channel_capsule
            if args.projection.stat().st_size>16*1024**2:raise ValueError('Projection exceeds16MiB')
            project=yaml_io.read_yaml(args.request,max_bytes=16*1024**2)
            projection=json.loads(args.projection.read_text(encoding='utf-8'))
            capsule=channel_capsule.prepare(project,projection,pdk_source=args.pdk_source,channel_id=args.channel)
            channel_capsule.write(capsule,args.run_dir)
            print('Channel source and retained geometry written; physical qualification and RF execution blocked.')
            return 2
        if args.command in ('describe', 'manifest'):
            if args.output is None or args.request or args.run_dir or args.campaign_root:
                _usage(f'{args.command} takes only --output')
            from . import technology
            value = describe() if args.command == 'describe' else technology.technology_manifest()
            yaml_io.write_yaml(args.output, records.transport(value), max_bytes=MAX_RESULT_BYTES)
            return 0
        if args.command == 'matching-build':
            if args.run_dir is None or args.pdk_source is None:
                _usage('matching-build requires --run-dir and --pdk-source')
            from .physical_components import build_matching_library
            build_matching_library(args.run_dir,pdk_source=args.pdk_source)
            return 0
        if args.command == 'process-build':
            if args.run_dir is None or args.pdk_source is None or args.request is None or args.artifact_id is None or args.z_translation_m is None:
                _usage('process-build requires --request project.json, --run-dir, --pdk-source, --artifact-id and explicit --z-translation-m')
            import json
            from .physical_design import build,geometry_projection
            if args.request.stat().st_size>16*1024**2:raise ValueError('Project snapshot exceeds 16 MiB')
            project=json.loads(args.request.read_text(encoding='utf-8'))
            result=build(project,args.run_dir,pdk_source=args.pdk_source,phase_access_variant=args.access_variant,
                         component_ids=[args.component_id] if args.component_id else None,
                         phase_gate_bias_routes=args.gate_bias_routes,phase_gate_escapes=args.gate_escapes,
                         phase_gate_metal2_routes=args.gate_metal2_routes,phase_gate_metal3_bridge=args.gate_metal3_bridge,
                         phase_body_variant=args.body_variant,phase_body_escapes=args.body_escapes,
                         phase_body_metal2_trunk=args.body_metal2_trunk,phase_body_metal3_bridge=args.body_metal3_bridge)
            projection=geometry_projection(result,artifact_id=args.artifact_id,z_translation_m=args.z_translation_m)
            (args.run_dir/'geometry-projection.json').write_text(json.dumps(projection,indent=2),encoding='utf-8')
            return 0
        if args.request is None:
            _usage(f'{args.command} requires --request')
        request = yaml_io.read_yaml(args.request, max_bytes=MAX_REQUEST_BYTES)
        if args.command in ('switch-evaluate','switch-replay'):
            if args.run_dir is None:
                _usage('switch commands require --run-dir')
            from . import switch_native
            if args.command == 'switch-replay':
                if args.output is None or args.campaign_root:
                    _usage('switch-replay requires --output and cannot launch a campaign')
                yaml_io.write_yaml(args.output,switch_native.replay(request,args.run_dir),max_bytes=MAX_RESULT_BYTES)
                return 0
            if args.output is not None:
                _usage('switch-evaluate writes result.yaml in --run-dir')
            try:
                switch_native.evaluate(request,args.run_dir,ledger=_ledger(args.campaign_root) if args.campaign_root else None)
            except Blocked as exc:
                args.run_dir.mkdir(parents=True,exist_ok=False)
                yaml_io.write_yaml(args.run_dir/'result.yaml',_blocked(request,exc),max_bytes=MAX_RESULT_BYTES)
                return 2
            return 0
        if args.command == 'phase-cell-build':
            if args.run_dir is None or args.pdk_source is None:
                _usage('phase-cell-build requires --run-dir and --pdk-source')
            from .physical_components import build_phase_cell
            build_phase_cell(request,args.run_dir,pdk_source=args.pdk_source,access_variant=args.access_variant)
            return 0
        adapter = _adapter(request)
        if args.command == 'plan':
            if args.output is None or args.run_dir:
                _usage('plan takes --request, --output and optionally --campaign-root')
            if adapter.COMPONENT == 'amplifier':
                allocation = None
                if args.campaign_root is not None:
                    allocation = _ledger(args.campaign_root).allocation
                plan = adapter.analysis_plan(request, ledger_allocation=allocation)
            else:
                plan = adapter.analysis_plan(request)
            yaml_io.write_yaml(args.output, records.transport(plan), max_bytes=MAX_RESULT_BYTES)
            return 2 if plan['blockers'] else 0
        if args.command == 'phase-cell':
            if adapter.COMPONENT != 'phase_cell' or args.output is None or args.run_dir or args.campaign_root:
                _usage('phase-cell takes a phase_cell --request and --output')
            try:
                yaml_io.write_yaml(args.output, adapter.evaluate(request), max_bytes=MAX_RESULT_BYTES)
                return 0
            except Blocked as exc:
                yaml_io.write_yaml(args.output, _blocked(request, exc, records.transport(adapter.analysis_plan(request))),
                                   max_bytes=MAX_RESULT_BYTES)
                return 2
        if adapter.COMPONENT != 'amplifier' or args.run_dir is None:
            _usage(f'{args.command} takes an amplifier --request and --run-dir')
        if args.command == 'amplifier-replay':
            if args.output is None or args.campaign_root:
                _usage('amplifier-replay takes --request, --run-dir and --output')
            yaml_io.write_yaml(args.output, adapter.replay(request, args.run_dir), max_bytes=MAX_RESULT_BYTES)
            return 0
        # amplifier-evaluate: an existing ledger is opened, never created or reset.
        if args.output is not None:
            _usage('amplifier-evaluate writes result.yaml inside --run-dir')
        ledger = None
        if args.campaign_root is not None:
            ledger = _ledger(args.campaign_root)
        try:
            result = adapter.evaluate(request, args.run_dir, ledger=ledger, model_snapshot=args.model_snapshot)
        except Blocked as exc:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            allocation = getattr(ledger, 'allocation', None)
            plan = records.transport(adapter.analysis_plan(request, ledger_allocation=allocation))
            yaml_io.write_yaml(args.run_dir / 'result.yaml', _blocked(request, exc, plan), max_bytes=MAX_RESULT_BYTES)
            return 2
        yaml_io.write_yaml(args.run_dir / 'result.yaml', result, max_bytes=MAX_RESULT_BYTES)
        return 0
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
