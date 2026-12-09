"""Finite source-backed RFIC ADO/PNGF command line; no public connection needed."""
from __future__ import annotations

import argparse
from pathlib import Path
import traceback

from metaclaw_core import yaml_io


def context(campaign_path,out):
    from metaclaw_core.ado.campaign import CampaignLedger
    from .campaign import resolve
    from .evaluator import CandidateEvaluator
    root=Path(out).resolve();root.mkdir(parents=True,exist_ok=True)
    campaign=resolve(campaign_path,root)
    ledger=CampaignLedger(root,campaign['allocation'])
    return campaign,ledger,CandidateEvaluator(campaign,root,ledger)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['resolve','doctor','status','qualify','requalify','evaluate','optimize','verify','export','resume','all'])
    parser.add_argument('--campaign',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--candidate',type=Path)
    parser.add_argument('--parameters',type=Path)
    parser.add_argument('--physical-checks',type=Path,help='Explicit exact-candidate physical60 scoped native DRC/LVS evidence directory')
    parser.add_argument('--evidence',type=Path,help='Extracted self-contained physical60 native evidence packet for verify')
    parser.add_argument('--replay-seconds',type=float,help='Explicit finite retained-evidence replay limit')
    parser.add_argument('--memory-mib',type=int,help='Explicit retained-evidence memory allocation in MiB')
    parser.add_argument('--allocation',type=Path,help='Explicit immutable physical60 stage campaign allocation; never inferred or reset')
    parser.add_argument('--study',choices=['ihp_sg13g2_50ghz_ado_pngf_v1','ihp_sg13g2_60ghz_sft_pngf_v1'],
                        default='ihp_sg13g2_50ghz_ado_pngf_v1',help='Explicit physical study; 60 GHz never dispatches the older evaluator')
    parser.add_argument('--reconcile',type=Path,help='Explicit reconciliation receipt for an interrupted operation')
    parser.add_argument('--reason',help='Explicit reason for an immutable recovery qualification attempt')
    args=parser.parse_args(argv)
    try:
        if args.study=='ihp_sg13g2_60ghz_sft_pngf_v1':
            from .study60 import main_command
            return main_command(args)
        if any(x is not None for x in (args.evidence,args.replay_seconds,args.memory_mib,args.allocation)):
            raise ValueError('Portable native evidence options belong to physical60 verify')
        if args.command=='status':
            raise ValueError('Status belongs to the physical60 study; use doctor for the older campaign')
        from .campaign import DEFAULTS
        from .ado_adapter import optimize
        from .report import project_result
        from .objectives import rank_key
        if args.campaign is None:args.campaign=DEFAULTS
        if args.physical_checks is not None:
            raise ValueError('--physical-checks belongs to the explicit physical60 study')
        campaign,ledger,evaluator=context(args.campaign,args.out)
        if args.command=='resolve':return 0
        if args.command in {'doctor','all'}:
            readiness=evaluator.readiness()
            yaml_io.write_yaml(args.out/'readiness.yaml',readiness,overwrite=(args.out/'readiness.yaml').exists())
            if args.command=='doctor':
                print(yaml_io.dumps(readiness));return 0 if readiness['ready'] else 2
        if args.command in {'qualify','requalify','all'}:
            if args.command=='requalify' and not args.reason:parser.error('requalify requires --reason')
            proof=evaluator.qualify(recovery_reason=args.reason if args.command=='requalify' else None)
            if proof.get('passed') is not True:
                state=optimize(campaign,evaluator,ledger,args.out)
                state['verification']=dict(passed=False,gates={'P2':dict(status='blocked',evidence=proof)})
                state=ledger.store.save('domain_campaign',state,state['revision'],'qualification_dependency_blocked')
                result=project_result(state,ledger,args.out,'headless_'+campaign['id'])
                yaml_io.write_yaml(args.out/'result.yaml',result,overwrite=(args.out/'result.yaml').exists(),max_bytes=24*1024*1024)
                yaml_io.write_yaml(args.out/'usage.yaml',ledger.snapshot(),overwrite=(args.out/'usage.yaml').exists())
                print(yaml_io.dumps(dict(status=result['status'],reason=proof.get('reason'),
                    live_ADO_rounds=result['live_ADO_rounds'],result=str(args.out/'result.yaml'))))
                return 2
            if args.command in {'qualify','requalify'}:return 0
        if args.command=='evaluate':
            candidate=yaml_io.read_yaml(args.candidate) if args.candidate else evaluator.create_candidate(
                yaml_io.read_yaml(args.parameters) if args.parameters else evaluator.seed['parameters'],
                parent_id=None,proposal_source='explicit_headless_evaluation')
            result=evaluator.evaluate(candidate,fresh=True)
            print(yaml_io.dumps({k:result[k] for k in ('id','candidate_id','status','metrics')}));return 0
        if args.command=='resume' and args.reconcile:
            from .recovery import reconcile
            reconcile(campaign,ledger,args.out,yaml_io.read_yaml(args.reconcile))
        if args.command in {'optimize','resume','all'}:
            state=optimize(campaign,evaluator,ledger,args.out)
        else:
            state=ledger.store.get(campaign['id'])
        if args.command=='verify':
            baseline=next(c for c in state['candidates'] if c['id']==state['baseline_id'])
            candidates={c['id']:c for c in state['candidates']}
            ranked=sorted((e for e in state['evaluations'] if e.get('eligible')),key=rank_key)
            selected=[]
            for entry in ranked:
                if entry['candidate_id']!=baseline['id'] and entry['candidate_id'] not in [c['id'] for c in selected]:
                    selected.append(candidates[entry['candidate_id']])
            state['verification']=evaluator.verify(baseline,selected[:campaign['search']['maximum_finalists']])
            state=ledger.store.save('domain_campaign',state,state['revision'],'explicit_final_verification')
        result=project_result(state,ledger,args.out,'headless_'+campaign['id'])
        yaml_io.write_yaml(args.out/'result.yaml',result,overwrite=(args.out/'result.yaml').exists(),max_bytes=24*1024*1024)
        yaml_io.write_yaml(args.out/'usage.yaml',ledger.snapshot(),overwrite=(args.out/'usage.yaml').exists())
        print(yaml_io.dumps(dict(campaign_id=campaign['id'],status=result['status'],live_ADO_rounds=result['live_ADO_rounds'],
            result=str(args.out/'result.yaml'),gates=result['gates'])))
        return 0 if state['status']=='completed' else 2
    except Exception:
        traceback.print_exc();return 1


if __name__=='__main__':raise SystemExit(main())
