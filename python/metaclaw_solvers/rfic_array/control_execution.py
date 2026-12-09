"""Explicit campaign-owned controller synthesis and functional HDL verification.

This adapter consumes an existing admitted completion campaign. It neither
creates authority nor starts a second scheduler, and makes no timing claim.
"""
from pathlib import Path
import argparse

from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.rfic_control import verification
from . import engineering_campaign


def execution_adapter(ledger, *, authority_ref, case_prefix):
    return verification.CampaignExecution(ledger, authority_ref=authority_ref,
        case_prefix=case_prefix, resolve_execution=engineering_campaign.resolve_execution,
        run_command=engineering_campaign.run_command)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger',required=True)
    parser.add_argument('--authority-ref',required=True)
    parser.add_argument('--case-prefix',required=True)
    sub=parser.add_subparsers(dest='operation',required=True)
    for name in ('verify-rtl','synthesize','verify-mapped'):
        item=sub.add_parser(name)
        item.add_argument('--out',required=True)
        item.add_argument('--tools-directory',required=True)
        if name=='synthesize':item.add_argument('--liberty-file',required=True)
        if name=='verify-mapped':
            for field in ('mapped-netlist','cell-verilog','cell-udp'):
                item.add_argument('--'+field,required=True)
    args=parser.parse_args(argv)
    ledger=CampaignLedger(Path(args.ledger).resolve())
    execution=execution_adapter(ledger,authority_ref=args.authority_ref,case_prefix=args.case_prefix)
    # Validate the persisted amendment and campaign-owned output root before
    # creating RTL or invoking any executable. Per-stage admission is repeated
    # by the authoritative runner, including uncertain-worker and scope checks.
    execution.policy()
    authority=engineering_campaign.effective_authority(ledger,args.authority_ref)
    output=Path(args.out).resolve()
    if not output.is_relative_to(Path(authority['execution_root']).resolve()):
        raise ValueError('Controller outputs must be inside the existing campaign execution root')
    kwargs=dict(tools_directory=args.tools_directory,execution=execution)
    if args.operation=='synthesize':
        verification.synthesize(output,liberty_file=args.liberty_file,**kwargs)
    elif args.operation=='verify-mapped':
        verification.verify_mapped(output,mapped_netlist=args.mapped_netlist,
            cell_verilog=args.cell_verilog,cell_udp=args.cell_udp,**kwargs)
    else:verification.verify(output,**kwargs)
    return 0


if __name__=='__main__':raise SystemExit(main())
