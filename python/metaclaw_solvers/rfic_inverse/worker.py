"""Known RFIC worker used by the existing runtime's owned subprocess lifecycle."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import traceback
import uuid

from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.rfic_inverse_contract import validate_campaign,validate_specification,identifier


ENVELOPE_SCHEMA='metahz.rfic-inverse-campaign-envelope/1'


def describe(request):
    from .retained_campaign import configured_root,describe as describe_retained,unconfigured
    retained = configured_root()
    if retained is not None:
        return describe_retained(retained,request)
    if importlib.util.find_spec(__package__+'.campaign') is None:
        return unconfigured()
    try:
        from .campaign import resolve,DEFAULTS
        from .evaluator import CandidateEvaluator
    except ImportError as exc:
        raise RuntimeError('Physical RFIC campaign execution dependencies are not installed. Configure the retained physical campaign to view its geometry and history.') from exc
    from .circuit_view import circuit_payload
    from .partition import native_spec
    # This request is built by the runtime, never directly from browser fields.
    catalog=Path(request['catalog_root']).resolve();catalog.mkdir(parents=True,exist_ok=True)
    current=catalog/'current.yaml'
    if request.get('specification') is not None:
        specification=validate_specification(request['specification'])
        root=catalog/('draft_'+uuid.uuid4().hex[:12])
        campaign=resolve(DEFAULTS,root,specification=specification)
        yaml_io.write_yaml(catalog/(campaign['id']+'.yaml'),dict(root=str(root)))
        yaml_io.write_yaml(current,dict(campaign_id=campaign['id']),overwrite=current.exists())
    else:
        requested=request.get('campaign_id')
        if requested is None and current.exists():requested=yaml_io.read_yaml(current)['campaign_id']
        if requested is not None:
            identifier(requested)
            pointer=catalog/(requested+'.yaml')
            if not pointer.is_file():raise KeyError('Unknown resolved campaign')
            root=Path(yaml_io.read_yaml(pointer)['root']).resolve()
            campaign=validate_campaign(yaml_io.read_yaml(root/'campaign.yaml',max_bytes=2*1024*1024))
            if campaign['id']!=requested:raise ValueError('Campaign catalog identity differs')
        else:
            root=catalog/'default'
            campaign=resolve(DEFAULTS,root)
            yaml_io.write_yaml(catalog/(campaign['id']+'.yaml'),dict(root=str(root)))
            yaml_io.write_yaml(current,dict(campaign_id=campaign['id']))
    ledger=CampaignLedger(root,campaign['allocation']);evaluator=CandidateEvaluator(campaign,root,ledger)
    readiness=evaluator.readiness();seed=evaluator.seed
    spec=native_spec(seed['dc_branches'],collector_supply_V=campaign['analysis']['collector_supply_V'],
                     base_bias_supply_V=campaign['analysis']['bias_supply_V'])
    return dict(schema=ENVELOPE_SCHEMA,campaign=campaign,
        resolution=dict(status='resolved',blockers=readiness['blockers']),
        search_space=campaign['search_space'],seed_layout=seed['layout'],seed_circuit=circuit_payload(spec),
        readiness=readiness)


def execute(directory):
    from .retained_campaign import configured_root,READ_ONLY_REASON
    if configured_root() is not None:
        raise RuntimeError(READ_ONLY_REASON)
    from .evaluator import CandidateEvaluator
    from .report import project_result
    directory=Path(directory).resolve()
    request=yaml_io.read_yaml(directory/'request.yaml',max_bytes=2*1024*1024)
    root=Path(request['campaign_root']).resolve()
    campaign=validate_campaign(yaml_io.read_yaml(root/'campaign.yaml',max_bytes=2*1024*1024))
    if request['campaign']!=campaign:raise ValueError('Runtime request differs from frozen headless campaign')
    ledger=CampaignLedger(root,campaign['allocation']);evaluator=CandidateEvaluator(campaign,root,ledger)
    # The parent owns cancellation; numerical children consult this exact flag.
    evaluator.cancel_path=directory/'cancel.requested'
    from .ado_adapter import RficAdoDomain
    from metaclaw_core.ado.controller import domain_feedback_controller
    domain=RficAdoDomain(campaign,evaluator,ledger,root)
    domain.cancel_path=directory/'cancel.requested'
    state=domain_feedback_controller(ledger.store,campaign,domain).run()
    result=project_result(state,ledger,root,request['run_id'])
    yaml_io.write_yaml(directory/'result.yaml',result,max_bytes=24*1024*1024)
    if state['status']!='completed':raise RuntimeError(state.get('error') or 'Campaign did not complete')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--describe',action='store_true')
    parser.add_argument('--project',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    try:
        if args.describe and args.project and args.output and not args.run_dir:
            yaml_io.write_yaml(args.output,describe(yaml_io.read_yaml(args.project)),max_bytes=24*1024*1024)
        elif args.run_dir and not args.describe and not args.project and not args.output:execute(args.run_dir)
        else:parser.error('Use --describe --project --output, or --run-dir')
        return 0
    except Exception:traceback.print_exc();return 1


if __name__=='__main__':raise SystemExit(main())
