"""Reproducible development workflow; owned files and stdout use YAML."""
import argparse
import math
import sys

from metaclaw_core import yaml_io
from .archive import inspect_archive, write_archive
from . import (RfDesignError, apply_transaction, compile_project, create_project, dumps,
               evaluate_beam_analytical, export_bundle, generate_physical,
               reopen_bundle, search_binary_word_analytical, validate_project)


def main(argv=None):
    parser = argparse.ArgumentParser(description='RFIC 4x4 canonical development workflow (not RF qualification)')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze-requirement', 'claim'):
        command = commands.add_parser(name)
        command.add_argument('--input', required=True, help='Frozen case contract inputs or artifact references; never raw admitted metrics')
        command.add_argument('--out')
        if name == 'claim':
            command.add_argument('--expected-frozen', help='Independently retained frozen contract; no raw-evidence adapter is exposed by this CLI')
    whitebox_command=commands.add_parser('whitebox')
    whitebox_command.add_argument('--project',required=True)
    whitebox_command.add_argument('--sources',required=True,help='Captured source cells and primitive bindings YAML/JSON')
    whitebox_command.add_argument('--projection',help='Exact source-bound process geometry candidate YAML/JSON')
    whitebox_command.add_argument('--out')
    adoption_command=commands.add_parser('whitebox-adoption')
    for flag in ('project','request','baseline','candidate'):
        adoption_command.add_argument('--'+flag,required=True)
    adoption_command.add_argument('--baseline-projection')
    adoption_command.add_argument('--candidate-projection')
    adoption_command.add_argument('--out')
    dataset_command=commands.add_parser('dataset-metric')
    dataset_command.add_argument('--input', required=True, help='Bounded named-axis request, dataset view and expected binding YAML')
    dataset_command.add_argument('--out')
    archive_command=commands.add_parser('archive')
    archive_command.add_argument('--bundle', required=True)
    archive_command.add_argument('--destination', required=True)
    archive_command.add_argument('--routing-audit', help='Optional retained routing audit YAML bound to embedded process geometry')
    archive_command.add_argument('--out')
    inspection_command=commands.add_parser('inspect-archive')
    inspection_command.add_argument('--archive', required=True)
    inspection_command.add_argument('--out')
    reprocess_command=commands.add_parser('reprocess')
    reprocess_command.add_argument('--bundle', required=True)
    reprocess_command.add_argument('--max-samples', type=int, default=1_000_000)
    reprocess_command.add_argument('--out')
    for name in ('preset', 'validate', 'physical', 'compile', 'transact', 'beam', 'export', 'reopen'):
        command = commands.add_parser(name)
        command.add_argument('--out', help='write an owned YAML artifact; otherwise print YAML')
        if name not in ('preset', 'reopen'):
            command.add_argument('--project', required=True, help='saved project YAML')
        if name == 'preset':
            command.add_argument('--architecture', choices=('monolithic_on_die', 'single_die_aip'),
                                 default='monolithic_on_die')
            command.add_argument('--project-id')
        if name == 'transact':
            command.add_argument('--request', required=True, help='typed transaction YAML')
        if name == 'reopen':
            command.add_argument('--bundle', required=True)
        if name == 'beam':
            command.add_argument('--theta-deg', type=float, default=0)
            command.add_argument('--phi-deg', type=float, default=0)
            command.add_argument('--frequency-hz', type=float)
            choice = command.add_mutually_exclusive_group()
            choice.add_argument('--word', type=lambda s: int(s, 0))
            choice.add_argument('--search', choices=('exhaustive', 'quantized_seed'))
    args = parser.parse_args(argv)
    try:
        project = yaml_io.read_yaml(args.project) if hasattr(args, 'project') else None
        code = 0
        if args.command in ('freeze-requirement', 'claim'):
            from .claims import freeze_requirement, evaluate_claim
            from .records import closed
            try:
                source = yaml_io.read_yaml(args.input, max_bytes=16*1024**2)
                if args.command == 'freeze-requirement':
                    output = freeze_requirement(**source)
                else:
                    closed(source, 'input', ('frozen', 'case_results', 'expected_binding'))
                    expected = yaml_io.read_yaml(args.expected_frozen, max_bytes=16*1024**2) if args.expected_frozen else None
                    output = evaluate_claim(**source, expected_frozen=expected)
                    code = 0 if output['verdict'] == 'PASS' else 1 if output['verdict'] == 'FAIL' else 2
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                raise RfDesignError('CLAIM_CONTRACT_INVALID', str(error), 'input') from None
        elif args.command == 'whitebox-adoption':
            from .whitebox_adoption import prepare_adoption
            try:
                def read(path):return yaml_io.read_yaml(path,max_bytes=16*1024**2) if path else None
                output=prepare_adoption(project,read(args.request),baseline=read(args.baseline),candidate=read(args.candidate),
                    baseline_projection=read(args.baseline_projection),candidate_projection=read(args.candidate_projection))
            except (ValueError,TypeError,KeyError,AttributeError) as error:
                raise RfDesignError('WHITEBOX_ADOPTION_INVALID',str(error),'candidate') from None
        elif args.command == 'whitebox':
            from .whitebox import compile_whitebox
            from .records import closed
            try:
                source=closed(yaml_io.read_yaml(args.sources,max_bytes=16*1024**2),'sources',('cells','primitive_bindings'))
                geometry=yaml_io.read_yaml(args.projection,max_bytes=16*1024**2) if args.projection else None
                output=compile_whitebox(project,**source,layout_projection=geometry)
            except (ValueError,TypeError,KeyError,AttributeError) as error:
                raise RfDesignError('WHITEBOX_SOURCE_INVALID',str(error),'sources') from None
        elif args.command == 'dataset-metric':
            from .dataset_metrics import evaluate_dataset_metric, evaluate_dataset_requirement
            from .records import closed
            source=closed(yaml_io.read_yaml(args.input,max_bytes=16*1024**2),'input',
                          ('request','dataset','expected_binding'),('requirement',))
            try:
                output=evaluate_dataset_metric(source['request'],dataset=source['dataset'],expected_binding=source['expected_binding'])
                if 'requirement' in source:
                    output['requirement_evaluation']=evaluate_dataset_requirement(source['requirement'],output)
            except (ValueError,TypeError,KeyError,AttributeError) as error:
                raise RfDesignError('DATASET_METRIC_INVALID',str(error),'input') from None
        elif args.command == 'reprocess':
            from .reprocess import reprocess_bundle
            output=reprocess_bundle(yaml_io.read_yaml(args.bundle,max_bytes=16*1024**2),max_sample_evaluations=args.max_samples)
            code=0 if output['status']=='completed' else 1
        elif args.command == 'archive':
            audit=yaml_io.read_yaml(args.routing_audit,max_bytes=16*1024**2) if args.routing_audit else None
            output=write_archive(yaml_io.read_yaml(args.bundle,max_bytes=16*1024**2),args.destination,routing_audit=audit)
        elif args.command == 'inspect-archive':
            inspected=inspect_archive(args.archive)
            output={'manifest':inspected['manifest'],'verification':inspected['reopened']['verification'],
                    'issues':inspected['reopened']['issues']}
        elif args.command == 'preset':
            output = create_project(args.architecture, args.project_id)
        elif args.command == 'validate':
            problems = validate_project(project)
            output = {'issues': problems, 'valid': not any(i['severity'] == 'error' for i in problems)}
            code = 0 if output['valid'] else 1
        elif args.command == 'physical':
            output = generate_physical(project)
        elif args.command == 'compile':
            output = compile_project(project)
            code = 1 if output['status'] == 'rejected' else 0
        elif args.command == 'transact':
            result = apply_transaction(project, yaml_io.read_yaml(args.request))
            code = 0 if result['status'] in ('applied', 'replayed') else 1
            output = result['project'] if code == 0 else result
        elif args.command == 'beam':
            request = {'target': {'theta_rad': math.radians(args.theta_deg),
                                  'phi_rad': math.radians(args.phi_deg)}}
            if args.frequency_hz is not None:
                request['frequency_hz'] = args.frequency_hz
            if args.search:
                request['method'] = args.search
                output = search_binary_word_analytical(project, request)
            else:
                if args.word is not None:
                    request['register_word'] = args.word
                output = evaluate_beam_analytical(project, request)
        elif args.command == 'export':
            output = export_bundle(project)
        else:
            output = reopen_bundle(yaml_io.read_yaml(args.bundle, max_bytes=16*1024*1024))
            code = 1 if output['issues'] else 0
    except RfDesignError as error:
        output, code = {'issues': [error.issue()]}, 1
    except (OSError, yaml_io.YamlError) as error:
        output, code = {'issues': [{'code': 'FILE_ERROR', 'message': str(error)}]}, 1
    if args.out:
        yaml_io.write_yaml(args.out, output, max_bytes=16*1024*1024)
    else:
        sys.stdout.write(dumps(output))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
